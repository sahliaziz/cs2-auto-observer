//! Pure-Rust stateful `ST-ObsNet` inference engine + `.obsbin` loader + Heuristic fallback.
//!
//! Bit-for-bit aligned with `src/auto_observer/models/st_obsnet.py` (causal O(1)-per-step GRU).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::Deserialize;

use crate::features::{
    OnlineStepFeatures, EDGE_DIM, EDGE_HAS_CLEAR_LOS, EDGE_IS_SAME_TEAM, EDGE_I_KILLED_J_3S,
    EDGE_LOG_DIST_3D, GLOBAL_DIM, N_PLAYERS, OBS_DIM, PLAYER_DIM, P_DMG_DEALT_20S, P_DMG_TAKEN_20S,
    P_HAS_CLEAR_LOS, P_HAS_FUTURE_LOS_05, P_IS_BLINDED, P_IS_CLUTCHER, P_IS_DEFUSING,
    P_IS_MULTIKILL_STREAK, P_IS_PLANTING, P_LOG_MIN_ENEMY_DIST_3D, P_MIN_AIM_ANGLE_TO_ENEMY,
    P_SHOTS_05S,
};

const MAGIC: &[u8; 8] = b"OBSBN01\0";

#[derive(Debug, Clone, Deserialize)]
pub struct ModelCfg {
    pub player_dim: usize,
    pub edge_dim: usize,
    pub global_dim: usize,
    pub obs_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_blocks: usize,
    #[serde(default)]
    pub use_map_spatial: bool,
    #[serde(default = "default_num_maps")]
    pub num_maps: usize,
}

fn default_num_maps() -> usize {
    10
}

#[derive(Debug, Clone, Deserialize)]
struct TensorEntry {
    name: String,
    #[allow(dead_code)]
    shape: Vec<usize>,
    offset: usize,
    len: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct ObsBinHeader {
    version: u32,
    model_cfg: ModelCfg,
    best_stay_scale: f32,
    min_dwell_steps: usize,
    source_checkpoint: String,
    /// Trained with the line of sight signals (see los.rs)
    #[serde(default)]
    needs_line_of_sight: bool,
    tensors: Vec<TensorEntry>,
}

// ---------------------------------------------------------------------------
// Core Math Primitives (exact PyTorch float32 definitions)
// ---------------------------------------------------------------------------

#[inline]
fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn gelu(x: f32) -> f32 {
    const INV_SQRT2: f64 = 0.7071067811865475;
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf_approx(xd * INV_SQRT2))) as f32
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct Linear {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>, // [out_dim, in_dim]
    bias: Vec<f32>,   // [out_dim]
}

impl Linear {
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }
}

struct LayerNorm {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let inv_n = 1.0 / (self.dim as f32);
        let mut mean = 0.0f32;
        for &v in x {
            mean += v;
        }
        mean *= inv_n;

        let mut var = 0.0f32;
        for &v in x {
            let d = v - mean;
            var += d * d;
        }
        var *= inv_n;
        let inv_std = 1.0 / (var + 1e-5).sqrt();

        for i in 0..self.dim {
            out[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }
}

struct GruCell1Layer {
    d: usize,
    w_ih: Vec<f32>, // [3*d, d]
    w_hh: Vec<f32>, // [3*d, d]
    b_ih: Vec<f32>, // [3*d]
    b_hh: Vec<f32>, // [3*d]
}

impl GruCell1Layer {
    /// Exact PyTorch `nn.GRU` 1-step forward (`r, z, n` gate order).
    fn step(&self, x: &[f32], h_prev: &[f32], h_next: &mut [f32]) {
        let d = self.d;
        let mut gi = vec![0.0f32; 3 * d];
        let mut gh = vec![0.0f32; 3 * d];

        for o in 0..(3 * d) {
            let ri = &self.w_ih[o * d..(o + 1) * d];
            let rh = &self.w_hh[o * d..(o + 1) * d];
            let mut ai = self.b_ih[o];
            let mut ah = self.b_hh[o];
            for i in 0..d {
                ai += ri[i] * x[i];
                ah += rh[i] * h_prev[i];
            }
            gi[o] = ai;
            gh[o] = ah;
        }

        for i in 0..d {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[d + i] + gh[d + i]);
            let n = (gi[2 * d + i] + r * gh[2 * d + i]).tanh();
            h_next[i] = (1.0 - z) * n + z * h_prev[i];
        }
    }
}

struct EdgeBiasedSpatialAttention {
    d_model: usize,
    n_heads: usize,
    d_head: usize,
    scale: f32,
    norm1: LayerNorm,
    qkv: Linear,
    edge_bias_0: Linear,
    edge_bias_2: Linear,
    edge_val_proj: Linear,
    out_proj: Linear,
    norm2: LayerNorm,
    ffn_0: Linear,
    ffn_3: Linear,
}

impl EdgeBiasedSpatialAttention {
    fn forward(&self, h: &mut [[f32; 256]; N_PLAYERS], x_edge: &[[[f32; EDGE_DIM]; N_PLAYERS]; N_PLAYERS], is_alive: &[bool; N_PLAYERS]) {
        let d = self.d_model;
        let nh = self.n_heads;
        let dh = self.d_head;

        let any_alive = is_alive.iter().any(|&a| a);
        let mut safe_alive = [true; N_PLAYERS];
        if any_alive {
            safe_alive = *is_alive;
        }

        // Q, K, V for all 10 players: shape [10, nh, dh]
        let mut q = vec![0.0f32; N_PLAYERS * nh * dh];
        let mut k = vec![0.0f32; N_PLAYERS * nh * dh];
        let mut v = vec![0.0f32; N_PLAYERS * nh * dh];
        let mut norm_buf = vec![0.0f32; d];
        let mut qkv_buf = vec![0.0f32; 3 * d];

        for i in 0..N_PLAYERS {
            self.norm1.forward(&h[i][..d], &mut norm_buf);
            self.qkv.forward(&norm_buf, &mut qkv_buf);
            // PyTorch view(N, 3, H, Dh) -> q=0..d, k=d..2d, v=2d..3d
            q[i * d..(i + 1) * d].copy_from_slice(&qkv_buf[0..d]);
            k[i * d..(i + 1) * d].copy_from_slice(&qkv_buf[d..2 * d]);
            v[i * d..(i + 1) * d].copy_from_slice(&qkv_buf[2 * d..3 * d]);
        }

        // Precompute edge attention bias [10, 10, nh] and edge val proj [10, 10, dh]
        let mut e_bias = vec![0.0f32; N_PLAYERS * N_PLAYERS * nh];
        let mut e_val = vec![0.0f32; N_PLAYERS * N_PLAYERS * dh];
        let mut eb_mid = vec![0.0f32; nh * 2];

        for i in 0..N_PLAYERS {
            for j in 0..N_PLAYERS {
                let edge = &x_edge[i][j];
                self.edge_bias_0.forward(edge, &mut eb_mid);
                for v_m in &mut eb_mid {
                    *v_m = gelu(*v_m);
                }
                let bo = (i * N_PLAYERS + j) * nh;
                self.edge_bias_2.forward(&eb_mid, &mut e_bias[bo..bo + nh]);

                let vo = (i * N_PLAYERS + j) * dh;
                self.edge_val_proj.forward(edge, &mut e_val[vo..vo + dh]);
            }
        }

        // Attention per player i & head head_idx
        let mut ctx_all = vec![0.0f32; N_PLAYERS * d];
        let mut logits = [0.0f32; N_PLAYERS];
        let mut weights = [0.0f32; N_PLAYERS];

        for i in 0..N_PLAYERS {
            for head_idx in 0..nh {
                let qi = &q[i * d + head_idx * dh..i * d + (head_idx + 1) * dh];
                let mut max_l = f32::NEG_INFINITY;
                for j in 0..N_PLAYERS {
                    if !safe_alive[j] {
                        logits[j] = -1e4;
                    } else {
                        let kj = &k[j * d + head_idx * dh..j * d + (head_idx + 1) * dh];
                        let mut dot = 0.0f32;
                        for m in 0..dh {
                            dot += qi[m] * kj[m];
                        }
                        let b = e_bias[(i * N_PLAYERS + j) * nh + head_idx];
                        logits[j] = dot * self.scale + b;
                    }
                    if logits[j] > max_l {
                        max_l = logits[j];
                    }
                }
                let mut sum_exp = 0.0f32;
                for j in 0..N_PLAYERS {
                    let e = (logits[j] - max_l).exp();
                    weights[j] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-12);
                for j in 0..N_PLAYERS {
                    weights[j] *= inv_sum;
                }

                let dst = &mut ctx_all[i * d + head_idx * dh..i * d + (head_idx + 1) * dh];
                for m in 0..dh {
                    let mut acc = 0.0f32;
                    for j in 0..N_PLAYERS {
                        let vj = v[j * d + head_idx * dh + m];
                        let ev = e_val[(i * N_PLAYERS + j) * dh + m];
                        acc += weights[j] * (vj + ev);
                    }
                    dst[m] = acc;
                }
            }
        }

        // Residual out_proj + FFN
        let mut proj_buf = vec![0.0f32; d];
        let mut ffn_mid = vec![0.0f32; d * 2];
        let mut ffn_out = vec![0.0f32; d];

        for i in 0..N_PLAYERS {
            self.out_proj.forward(&ctx_all[i * d..(i + 1) * d], &mut proj_buf);
            for m in 0..d {
                h[i][m] += proj_buf[m];
            }
            self.norm2.forward(&h[i][..d], &mut norm_buf);
            self.ffn_0.forward(&norm_buf, &mut ffn_mid);
            for v_m in &mut ffn_mid {
                *v_m = gelu(*v_m);
            }
            self.ffn_3.forward(&ffn_mid, &mut ffn_out);
            for m in 0..d {
                h[i][m] += ffn_out[m];
            }
        }
    }
}

struct SpatioTemporalBlock {
    spatial: EdgeBiasedSpatialAttention,
    t_norm: LayerNorm,
    gru: GruCell1Layer,
}

pub struct NormStats {
    pub player_mean: [f32; PLAYER_DIM],
    pub player_std: [f32; PLAYER_DIM],
    pub edge_mean: [f32; EDGE_DIM],
    pub edge_std: [f32; EDGE_DIM],
    pub global_mean: [f32; GLOBAL_DIM],
    pub global_std: [f32; GLOBAL_DIM],
}

pub struct STObsNetRunner {
    pub cfg: ModelCfg,
    pub name: String,
    pub model_path: String,
    pub default_stay_scale: f32,
    pub default_min_dwell_steps: usize,
    needs_line_of_sight: bool,
    norm: NormStats,
    in_proj_0: Linear,
    in_proj_1: LayerNorm,
    in_proj_4: Linear,
    in_proj_5: LayerNorm,
    blocks: Vec<SpatioTemporalBlock>,
    final_norm: LayerNorm,
    intrinsic_0: Linear,
    intrinsic_3: Linear,
    stay_0: Linear,
    stay_3: Linear,
    trans_0: Linear,
    trans_3: Linear,
    // Stateful per-block GRU hidden states: [n_blocks][10][d_model]
    hx: Vec<Vec<Vec<f32>>>,
}

impl STObsNetRunner {
    pub fn load_obsbin(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        if bytes.len() < 12 || &bytes[0..8] != MAGIC {
            return Err("Invalid .obsbin file (bad magic header)".to_string());
        }
        let hdr_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if bytes.len() < 12 + hdr_len {
            return Err("Truncated .obsbin header".to_string());
        }
        let header: ObsBinHeader = serde_json::from_slice(&bytes[12..12 + hdr_len])
            .map_err(|e| format!("Invalid .obsbin JSON header: {e}"))?;
        if header.version != 1 {
            return Err(format!("Unsupported .obsbin version {}", header.version));
        }

        let cfg = header.model_cfg;
        if cfg.d_model > 256 {
            return Err(format!("d_model={} exceeds max 256", cfg.d_model));
        }
        if cfg.player_dim != PLAYER_DIM || cfg.edge_dim != EDGE_DIM || cfg.global_dim != GLOBAL_DIM || cfg.obs_dim != OBS_DIM {
            return Err("Model feature dimensions do not match canonical schema".to_string());
        }

        let data_bytes = &bytes[12 + hdr_len..];
        if data_bytes.len() % 4 != 0 {
            return Err("Corrupt .obsbin float payload alignment".to_string());
        }
        let n_floats = data_bytes.len() / 4;
        let mut all_floats = vec![0.0f32; n_floats];
        for (i, chunk) in data_bytes.chunks_exact(4).enumerate() {
            all_floats[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }

        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for t in &header.tensors {
            if t.offset + t.len > all_floats.len() {
                return Err(format!("Tensor {} out of bounds", t.name));
            }
            map.insert(t.name.clone(), all_floats[t.offset..t.offset + t.len].to_vec());
        }

        let take = |k: &str| -> Result<Vec<f32>, String> {
            map.get(k)
                .cloned()
                .ok_or_else(|| format!("Missing tensor '{k}' in .obsbin"))
        };
        let take_lin = |prefix: &str, in_d: usize, out_d: usize| -> Result<Linear, String> {
            let weight = take(&format!("{prefix}.weight"))?;
            let bias = take(&format!("{prefix}.bias"))?;
            if weight.len() != in_d * out_d || bias.len() != out_d {
                return Err(format!("Shape mismatch on Linear '{prefix}'"));
            }
            Ok(Linear { in_dim: in_d, out_dim: out_d, weight, bias })
        };
        let take_ln = |prefix: &str, dim: usize| -> Result<LayerNorm, String> {
            let weight = take(&format!("{prefix}.weight"))?;
            let bias = take(&format!("{prefix}.bias"))?;
            if weight.len() != dim || bias.len() != dim {
                return Err(format!("Shape mismatch on LayerNorm '{prefix}'"));
            }
            Ok(LayerNorm { dim, weight, bias })
        };

        let to_arr = |v: Vec<f32>, name: &str| -> Result<Vec<f32>, String> { Ok(v).map_err(|_: String| name.to_string()) };
        let _ = to_arr;

        let norm = NormStats {
            player_mean: take("norm.player_mean")?.try_into().map_err(|_| "norm.player_mean len")?,
            player_std: take("norm.player_std")?.try_into().map_err(|_| "norm.player_std len")?,
            edge_mean: take("norm.edge_mean")?.try_into().map_err(|_| "norm.edge_mean len")?,
            edge_std: take("norm.edge_std")?.try_into().map_err(|_| "norm.edge_std len")?,
            global_mean: take("norm.global_mean")?.try_into().map_err(|_| "norm.global_mean len")?,
            global_std: take("norm.global_std")?.try_into().map_err(|_| "norm.global_std len")?,
        };

        let d = cfg.d_model;
        let nh = cfg.n_heads;
        let dh = d / nh;

        let in_proj_0 = take_lin("in_proj.0", cfg.player_dim + cfg.global_dim, d)?;
        let in_proj_1 = take_ln("in_proj.1", d)?;
        let in_proj_4 = take_lin("in_proj.4", d, d)?;
        let in_proj_5 = take_ln("in_proj.5", d)?;

        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for b in 0..cfg.n_blocks {
            let pfx = format!("blocks.{b}");
            let spatial = EdgeBiasedSpatialAttention {
                d_model: d,
                n_heads: nh,
                d_head: dh,
                scale: 1.0 / (dh as f32).sqrt(),
                norm1: take_ln(&format!("{pfx}.spatial.norm1"), d)?,
                qkv: take_lin(&format!("{pfx}.spatial.qkv"), d, 3 * d)?,
                edge_bias_0: take_lin(&format!("{pfx}.spatial.edge_attn_bias.0"), cfg.edge_dim, nh * 2)?,
                edge_bias_2: take_lin(&format!("{pfx}.spatial.edge_attn_bias.2"), nh * 2, nh)?,
                edge_val_proj: take_lin(&format!("{pfx}.spatial.edge_val_proj"), cfg.edge_dim, dh)?,
                out_proj: take_lin(&format!("{pfx}.spatial.out_proj"), d, d)?,
                norm2: take_ln(&format!("{pfx}.spatial.norm2"), d)?,
                ffn_0: take_lin(&format!("{pfx}.spatial.ffn.0"), d, d * 2)?,
                ffn_3: take_lin(&format!("{pfx}.spatial.ffn.3"), d * 2, d)?,
            };
            let t_norm = take_ln(&format!("{pfx}.t_norm"), d)?;
            let gru = GruCell1Layer {
                d,
                w_ih: take(&format!("{pfx}.gru.weight_ih_l0"))?,
                w_hh: take(&format!("{pfx}.gru.weight_hh_l0"))?,
                b_ih: take(&format!("{pfx}.gru.bias_ih_l0"))?,
                b_hh: take(&format!("{pfx}.gru.bias_hh_l0"))?,
            };
            blocks.push(SpatioTemporalBlock { spatial, t_norm, gru });
        }

        let final_norm = take_ln("final_norm", d)?;
        let intrinsic_0 = take_lin("intrinsic_head.0", d, d / 2)?;
        let intrinsic_3 = take_lin("intrinsic_head.3", d / 2, 1)?;
        let stay_0 = take_lin("stay_head.0", d + cfg.obs_dim, d / 2)?;
        let stay_3 = take_lin("stay_head.3", d / 2, 1)?;
        let trans_0 = take_lin("trans_head.0", 3 * d + cfg.edge_dim + cfg.obs_dim, d)?;
        let trans_3 = take_lin("trans_head.3", d, 1)?;

        let hx = (0..cfg.n_blocks)
            .map(|_| (0..N_PLAYERS).map(|_| vec![0.0f32; d]).collect())
            .collect();

        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&header.source_checkpoint)
            .to_string();

        Ok(Self {
            cfg,
            name: format!("ST-ObsNet ({fname})"),
            model_path: path.to_string_lossy().to_string(),
            default_stay_scale: header.best_stay_scale,
            default_min_dwell_steps: header.min_dwell_steps,
            needs_line_of_sight: header.needs_line_of_sight,
            norm,
            in_proj_0,
            in_proj_1,
            in_proj_4,
            in_proj_5,
            blocks,
            final_norm,
            intrinsic_0,
            intrinsic_3,
            stay_0,
            stay_3,
            trans_0,
            trans_3,
            hx,
        })
    }

    pub fn reset_round(&mut self) {
        for blk_h in &mut self.hx {
            for p_h in blk_h {
                p_h.fill(0.0);
            }
        }
    }

    /// Run one strictly causal step, returning `(u_scores [10], policy_scores [10])`.
    pub fn score_raw(
        &mut self,
        x_player: &[[f32; PLAYER_DIM]; N_PLAYERS],
        x_edge: &[[[f32; EDGE_DIM]; N_PLAYERS]; N_PLAYERS],
        x_global: &[f32; GLOBAL_DIM],
        is_alive: &[bool; N_PLAYERS],
        time_since_death: &[f32; N_PLAYERS],
        prev_obs: i32,
        dwell_s: f32,
        time_since_obs: &[f32; N_PLAYERS],
        stay_scale: f32,
    ) -> ([f32; N_PLAYERS], [f32; N_PLAYERS]) {
        let d = self.cfg.d_model;

        // Normalize inputs (clip to [-6, 6] matching NormStats.normalize)
        let mut xg_n = [0.0f32; GLOBAL_DIM];
        for k in 0..GLOBAL_DIM {
            xg_n[k] = ((x_global[k] - self.norm.global_mean[k]) / self.norm.global_std[k]).clamp(-6.0, 6.0);
        }
        let mut xe_n = [[[0.0f32; EDGE_DIM]; N_PLAYERS]; N_PLAYERS];
        for i in 0..N_PLAYERS {
            for j in 0..N_PLAYERS {
                for k in 0..EDGE_DIM {
                    xe_n[i][j][k] =
                        ((x_edge[i][j][k] - self.norm.edge_mean[k]) / self.norm.edge_std[k]).clamp(-6.0, 6.0);
                }
            }
        }

        // Input projection: concat(xp_norm, xg_norm) -> Linear -> LN -> GELU -> Linear -> LN -> GELU
        let mut h = [[0.0f32; 256]; N_PLAYERS];
        let mut in_cat = [0.0f32; PLAYER_DIM + GLOBAL_DIM];
        let mut tmp0 = vec![0.0f32; d];
        let mut tmp1 = vec![0.0f32; d];

        for i in 0..N_PLAYERS {
            for k in 0..PLAYER_DIM {
                in_cat[k] = ((x_player[i][k] - self.norm.player_mean[k]) / self.norm.player_std[k]).clamp(-6.0, 6.0);
            }
            in_cat[PLAYER_DIM..].copy_from_slice(&xg_n);
            self.in_proj_0.forward(&in_cat, &mut tmp0);
            self.in_proj_1.forward(&tmp0, &mut tmp1);
            for v in &mut tmp1 {
                *v = gelu(*v);
            }
            self.in_proj_4.forward(&tmp1, &mut tmp0);
            self.in_proj_5.forward(&tmp0, &mut h[i][..d]);
            for m in 0..d {
                h[i][m] = gelu(h[i][m]);
            }
        }

        // SpatioTemporal blocks (Spatial Attention + Per-Player Stateful GRU)
        let mut norm_buf = vec![0.0f32; d];
        let mut next_h = vec![0.0f32; d];
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            blk.spatial.forward(&mut h, &xe_n, is_alive);
            for i in 0..N_PLAYERS {
                blk.t_norm.forward(&h[i][..d], &mut norm_buf);
                blk.gru.step(&norm_buf, &self.hx[b_idx][i], &mut next_h);
                self.hx[b_idx][i].copy_from_slice(&next_h);
                for m in 0..d {
                    h[i][m] += next_h[m];
                }
            }
        }

        // Final norm + intrinsic head u_t(i)
        let mut h_final = [[0.0f32; 256]; N_PLAYERS];
        let mut u = [0.0f32; N_PLAYERS];
        let mut mid_half = vec![0.0f32; d / 2];
        let mut out1 = [0.0f32; 1];

        for i in 0..N_PLAYERS {
            self.final_norm.forward(&h[i][..d], &mut h_final[i][..d]);
            self.intrinsic_0.forward(&h_final[i][..d], &mut mid_half);
            for v in &mut mid_half {
                *v = gelu(*v);
            }
            self.intrinsic_3.forward(&mid_half, &mut out1);
            u[i] = out1[0];
        }

        // Build obs_state (10, 9) matching build_torch_obs_state_step
        let obs_state = build_obs_state_step(prev_obs, dwell_s, time_since_obs, is_alive, time_since_death, x_edge);

        let has_prev = prev_obs >= 0 && (prev_obs as usize) < N_PLAYERS;
        let safe_prev = prev_obs.clamp(0, (N_PLAYERS - 1) as i32) as usize;
        let mut h_prev = vec![0.0f32; d];
        if has_prev {
            h_prev.copy_from_slice(&h_final[safe_prev][..d]);
        }

        let mut stay_in = vec![0.0f32; d + OBS_DIM];
        let mut trans_in = vec![0.0f32; 3 * d + EDGE_DIM + OBS_DIM];
        let mut trans_mid = vec![0.0f32; d];
        let mut s = [0.0f32; N_PLAYERS];
        let any_alive = is_alive.iter().any(|&a| a);

        for i in 0..N_PLAYERS {
            let is_cur = has_prev && i == safe_prev;
            let b_stay = if is_cur {
                stay_in[..d].copy_from_slice(&h_final[i][..d]);
                stay_in[d..].copy_from_slice(&obs_state[i]);
                self.stay_0.forward(&stay_in, &mut mid_half);
                for v in &mut mid_half {
                    *v = gelu(*v);
                }
                self.stay_3.forward(&mid_half, &mut out1);
                out1[0]
            } else {
                0.0
            };

            let b_trans = if has_prev && !is_cur {
                trans_in[0..d].copy_from_slice(&h_final[i][..d]);
                trans_in[d..2 * d].copy_from_slice(&h_prev);
                for m in 0..d {
                    trans_in[2 * d + m] = h_final[i][m] - h_prev[m];
                }
                trans_in[3 * d..3 * d + EDGE_DIM].copy_from_slice(&x_edge[i][safe_prev]);
                trans_in[3 * d + EDGE_DIM..].copy_from_slice(&obs_state[i]);
                self.trans_0.forward(&trans_in, &mut trans_mid);
                for v in &mut trans_mid {
                    *v = gelu(*v);
                }
                self.trans_3.forward(&trans_mid, &mut out1);
                out1[0]
            } else {
                0.0
            };

            let logit = u[i] + stay_scale * b_stay + b_trans;
            s[i] = if any_alive && !is_alive[i] { -1e4 } else { logit };
        }

        for i in 0..N_PLAYERS {
            if !is_alive[i] {
                u[i] = -1e9;
                s[i] = -1e9;
            }
        }
        (u, s)
    }
}

pub fn build_obs_state_step(
    prev_obs: i32,
    dwell_s: f32,
    time_since_obs: &[f32; N_PLAYERS],
    is_alive: &[bool; N_PLAYERS],
    time_since_death: &[f32; N_PLAYERS],
    edge_raw: &[[[f32; EDGE_DIM]; N_PLAYERS]; N_PLAYERS],
) -> [[f32; OBS_DIM]; N_PLAYERS] {
    let mut out = [[0.0f32; OBS_DIM]; N_PLAYERS];
    let has_prev = prev_obs >= 0 && (prev_obs as usize) < N_PLAYERS;
    let safe_prev = prev_obs.clamp(0, (N_PLAYERS - 1) as i32) as usize;
    let prev_alive = has_prev && is_alive[safe_prev];
    let log_dwell = if has_prev { dwell_s.max(0.0).ln_1p() } else { 0.0 };
    let cur_dead = if prev_alive { 0.0 } else { 1.0 };
    let log_cur_died = if has_prev && !prev_alive {
        time_since_death[safe_prev].max(0.0).ln_1p()
    } else {
        0.0
    };

    for i in 0..N_PLAYERS {
        out[i][0] = if has_prev && i == safe_prev { 1.0 } else { 0.0 };
        out[i][1] = log_dwell;
        out[i][2] = time_since_obs[i].clamp(0.0, 60.0).ln_1p();
        out[i][3] = cur_dead;
        out[i][4] = log_cur_died;
        if has_prev {
            out[i][5] = edge_raw[i][safe_prev][EDGE_I_KILLED_J_3S];
            out[i][6] = edge_raw[i][safe_prev][EDGE_IS_SAME_TEAM];
            out[i][7] = edge_raw[i][safe_prev][EDGE_LOG_DIST_3D];
            out[i][8] = edge_raw[i][safe_prev][EDGE_HAS_CLEAR_LOS];
        }
    }
    out
}

fn score_heuristic(
    feat: &OnlineStepFeatures,
    prev_obs: i32,
    stay_scale: f32,
) -> ([f32; N_PLAYERS], [f32; N_PLAYERS]) {
    let mut u = [-1e9f32; N_PLAYERS];
    for i in 0..N_PLAYERS {
        if !feat.is_alive[i] {
            continue;
        }
        let f = &feat.x_player[i];
        u[i] = 2.5 * f[P_HAS_CLEAR_LOS]
            + 1.5 * f[P_HAS_FUTURE_LOS_05]
            + 2.2 * f[P_SHOTS_05S]
            + 3.0 * f[P_DMG_DEALT_20S]
            + 1.8 * f[P_DMG_TAKEN_20S]
            + 3.5 * f[P_IS_PLANTING]
            + 4.0 * f[P_IS_DEFUSING]
            + 1.2 * f[P_IS_CLUTCHER]
            + 0.8 * f[P_IS_MULTIKILL_STREAK]
            - 1.5 * f[P_LOG_MIN_ENEMY_DIST_3D]
            - 1.2 * f[P_MIN_AIM_ANGLE_TO_ENEMY]
            - 0.6 * f[P_IS_BLINDED];
    }
    let mut s = u;
    if prev_obs >= 0 && (prev_obs as usize) < N_PLAYERS && feat.is_alive[prev_obs as usize] {
        s[prev_obs as usize] += stay_scale * 1.15;
    }
    (u, s)
}

#[derive(Debug, Clone)]
pub struct ObserverDecision {
    pub target_idx: i32,
    pub target_observer_slot: i32,
    pub target_name: String,
    pub target_team: String,
    pub switched: bool,
    pub reason: String,
    pub dwell_s: f32,
    pub latency_ms: f32,
    pub intrinsic_scores: [f32; N_PLAYERS],
    pub policy_scores: [f32; N_PLAYERS],
}

pub struct LiveObserverEngine {
    runner: Option<STObsNetRunner>,
    /// Used instead of a line of sight model on maps without a map file
    fallback: Option<STObsNetRunner>,
    pub cur_obs: i32,
    pub dwell_steps: usize,
    pub dwell_s: f32,
    pub time_since_obs: [f32; N_PLAYERS],
}

impl LiveObserverEngine {
    pub fn new() -> Self {
        Self {
            runner: None,
            fallback: None,
            cur_obs: -1,
            dwell_steps: 0,
            dwell_s: 0.0,
            time_since_obs: [30.0; N_PLAYERS],
        }
    }

    pub fn model_name(&self) -> String {
        self.runner
            .as_ref()
            .map(|r| r.name.clone())
            .unwrap_or_else(|| "Heuristic Fallback".to_string())
    }

    pub fn is_neural(&self) -> bool {
        self.runner.is_some()
    }

    pub fn model_path(&self) -> String {
        self.runner
            .as_ref()
            .map(|r| r.model_path.clone())
            .unwrap_or_default()
    }

    pub fn needs_line_of_sight(&self) -> bool {
        self.runner.as_ref().is_some_and(|r| r.needs_line_of_sight)
    }

    pub fn has_fallback(&self) -> bool {
        self.fallback.is_some()
    }

    pub fn load_obsbin(&mut self, path: Option<&Path>) -> Result<(f32, usize), String> {
        match path {
            None => {
                self.runner = None;
                self.fallback = None;
                self.reset_round();
                Ok((1.0, 3))
            }
            Some(p) => {
                let r = STObsNetRunner::load_obsbin(p)?;
                // `<name>.fallback` beside `<name>.obsbin` is an ordinary model
                let fb = p.with_extension("fallback");
                self.fallback = if r.needs_line_of_sight && fb.is_file() {
                    Some(STObsNetRunner::load_obsbin(&fb)?)
                } else {
                    None
                };
                let defaults = (r.default_stay_scale, r.default_min_dwell_steps);
                self.runner = Some(r);
                self.reset_round();
                Ok(defaults)
            }
        }
    }

    pub fn reset_round(&mut self) {
        for r in self.runner.iter_mut().chain(self.fallback.iter_mut()) {
            r.reset_round();
        }
        self.cur_obs = -1;
        self.dwell_steps = 0;
        self.dwell_s = 0.0;
        self.time_since_obs = [30.0; N_PLAYERS];
    }

    pub fn step(
        &mut self,
        feat: &OnlineStepFeatures,
        stay_scale: f32,
        min_dwell_steps: usize,
        min_dwell_bonus: f32,
        instant_switch_on_death: bool,
    ) -> ObserverDecision {
        let t0 = Instant::now();
        if feat.new_round {
            self.reset_round();
        }

        if !feat.is_alive.iter().any(|&a| a) {
            self.cur_obs = -1;
            self.dwell_steps = 0;
            self.dwell_s = 0.0;
            return ObserverDecision {
                target_idx: -1,
                target_observer_slot: -1,
                target_name: String::new(),
                target_team: String::new(),
                switched: false,
                reason: "none".to_string(),
                dwell_s: 0.0,
                latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
                intrinsic_scores: [-1e9; N_PLAYERS],
                policy_scores: [-1e9; N_PLAYERS],
            };
        }

        // Start a live round with nobody on screen, as in training. Otherwise the model holds on to
        // whoever was left over from freeze time.
        let goes_live = feat.new_round && feat.round_phase == "live";
        if !goes_live && self.cur_obs < 0 && feat.observed_idx >= 0 && (feat.observed_idx as usize) < N_PLAYERS {
            self.cur_obs = feat.observed_idx;
            self.dwell_steps = 1;
            self.dwell_s = feat.dt_step;
        }

        let prev_obs = self.cur_obs;
        let prev_was_dead = prev_obs >= 0
            && (prev_obs as usize) < N_PLAYERS
            && !feat.is_alive[prev_obs as usize];

        let runner = match &mut self.fallback {
            Some(fallback) if !feat.has_line_of_sight => Some(fallback),
            _ => self.runner.as_mut(),
        };
        let (u_scores, mut s_scores) = if let Some(runner) = runner {
            runner.score_raw(
                &feat.x_player,
                &feat.x_edge,
                &feat.x_global,
                &feat.is_alive,
                &feat.time_since_death,
                prev_obs,
                self.dwell_s,
                &self.time_since_obs,
                stay_scale,
            )
        } else {
            score_heuristic(feat, prev_obs, stay_scale)
        };

        if prev_obs >= 0
            && (prev_obs as usize) < N_PLAYERS
            && feat.is_alive[prev_obs as usize]
            && self.dwell_steps < min_dwell_steps
        {
            s_scores[prev_obs as usize] += min_dwell_bonus;
        }

        let mut nxt: usize = 0;
        let mut best_v = f32::NEG_INFINITY;
        for i in 0..N_PLAYERS {
            if !feat.is_alive[i] {
                s_scores[i] = -1e9;
            }
            if s_scores[i] > best_v {
                best_v = s_scores[i];
                nxt = i;
            }
        }
        let nxt_i32 = nxt as i32;

        let (reason, switched) = if prev_obs < 0 {
            self.cur_obs = nxt_i32;
            self.dwell_steps = 1;
            self.dwell_s = feat.dt_step;
            ("initial", true)
        } else if nxt_i32 == prev_obs {
            self.dwell_steps += 1;
            self.dwell_s += feat.dt_step;
            ("stay", false)
        } else if prev_was_dead && instant_switch_on_death {
            self.cur_obs = nxt_i32;
            self.dwell_steps = 1;
            self.dwell_s = feat.dt_step;
            ("death_switch", true)
        } else {
            self.cur_obs = nxt_i32;
            self.dwell_steps = 1;
            self.dwell_s = feat.dt_step;
            ("switch", true)
        };

        for tso in &mut self.time_since_obs {
            *tso = (*tso + feat.dt_step).min(60.0);
        }
        if self.cur_obs >= 0 && (self.cur_obs as usize) < N_PLAYERS {
            self.time_since_obs[self.cur_obs as usize] = 0.0;
        }

        ObserverDecision {
            target_idx: nxt_i32,
            target_observer_slot: feat.slot_observer_keys[nxt],
            target_name: feat.slot_names[nxt].clone(),
            target_team: feat.slot_teams[nxt].clone(),
            switched,
            reason: reason.to_string(),
            dwell_s: self.dwell_s,
            latency_ms: t0.elapsed().as_secs_f32() * 1000.0,
            intrinsic_scores: u_scores,
            policy_scores: s_scores,
        }
    }
}
