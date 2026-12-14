"""Tier 3 Model: ST-ObsNet — Factorized Spatio-Temporal CS2 Observer Network.

Guarantees:
  1. Exact permutation equivariance over the N=10 player slots.
  2. Strict temporal causality when `lookahead_steps == 0` (live observer conditions),
     with an optional `lookahead_steps > 0` ablation flag for offline demo observing.
  3. Factorized additive scoring:
       s_t(i) = u_t(i) + stay_scale * b_stay(h_t(i), obs_t) + b_trans(h_t(i), h_t(prev), edge)
     so intrinsic watchability `u_t` cannot cheat by copying `y_{t-1}`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from auto_observer.features.schema import (
    EDGE_FEATURES,
    EDGE_IDX,
    GLOBAL_FEATURES,
    OBS_IDX,
    OBS_STATE_FEATURES,
    PLAYER_FEATURES,
)


@dataclass
class STObsNetConfig:
    player_dim: int = len(PLAYER_FEATURES)
    edge_dim: int = len(EDGE_FEATURES)
    global_dim: int = len(GLOBAL_FEATURES)
    obs_dim: int = len(OBS_STATE_FEATURES)
    d_model: int = 128
    n_heads: int = 4
    n_blocks: int = 2
    dropout: float = 0.15
    lookahead_steps: int = 0


class EdgeBiasedSpatialAttention(nn.Module):
    """Permutation-equivariant multi-head attention over N=10 players with pairwise edge bias."""

    def __init__(self, d_model: int, edge_dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_attn_bias = nn.Sequential(
            nn.Linear(edge_dim, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.edge_val_proj = nn.Linear(edge_dim, self.d_head)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,          # (B, T, 10, D)
        x_edge: torch.Tensor,     # (B, T, 10, 10, F_e)
        is_alive: torch.Tensor,   # (B, T, 10) bool
    ) -> torch.Tensor:
        B, T, N, D = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(B, T, N, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, :, 0], qkv[:, :, :, 1], qkv[:, :, :, 2]  # (B, T, N, H, Dh)

        q = q.permute(0, 1, 3, 2, 4)  # (B, T, H, N, Dh)
        k = k.permute(0, 1, 3, 2, 4)
        v = v.permute(0, 1, 3, 2, 4)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, T, H, N, N)
        e_bias = self.edge_attn_bias(x_edge).permute(0, 1, 4, 2, 3)      # (B, T, H, N, N)
        attn_logits = attn_logits + e_bias

        # Mask dead key players (keep self-attention unmasked if all players dead on a pad step)
        any_alive = is_alive.any(dim=-1, keepdim=True)                   # (B, T, 1)
        safe_alive = torch.where(any_alive, is_alive, torch.ones_like(is_alive))
        key_mask = safe_alive[:, :, None, None, :]                       # (B, T, 1, 1, N)
        attn_logits = attn_logits.masked_fill(~key_mask, -1e4)

        attn = F.softmax(attn_logits, dim=-1)
        attn = self.drop(attn)

        # Standard value aggregation + edge-conditioned message passing
        node_ctx = torch.matmul(attn, v)                                 # (B, T, H, N, Dh)
        e_val = self.edge_val_proj(x_edge)                               # (B, T, N, N, Dh)
        edge_ctx = torch.einsum("bthij,btijd->bthid", attn, e_val)       # (B, T, H, N, Dh)

        ctx = (node_ctx + edge_ctx).permute(0, 1, 3, 2, 4).contiguous().view(B, T, N, D)
        h = h + self.drop(self.out_proj(ctx))
        h = h + self.ffn(self.norm2(h))
        return h


class SpatioTemporalBlock(nn.Module):
    """Interleaved Edge-Biased Spatial Attention + Per-Player Causal GRU."""

    def __init__(self, d_model: int, edge_dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.spatial = EdgeBiasedSpatialAttention(d_model, edge_dim, n_heads, dropout)
        self.t_norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True)
        self.t_drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,          # (B, T, 10, D)
        x_edge: torch.Tensor,     # (B, T, 10, 10, F_e)
        is_alive: torch.Tensor,   # (B, T, 10) bool
    ) -> torch.Tensor:
        h = self.spatial(h, x_edge, is_alive)
        B, T, N, D = h.shape
        # Per-player causal temporal pass: exact weight sharing over all 10 slots
        h_in = self.t_norm(h).permute(0, 2, 1, 3).contiguous().view(B * N, T, D)
        gru_out, _ = self.gru(h_in)
        gru_out = gru_out.view(B, N, T, D).permute(0, 2, 1, 3).contiguous()
        return h + self.t_drop(gru_out)


class STObsNet(nn.Module):
    """Factorized Spatio-Temporal Observer Network."""

    def __init__(self, cfg: STObsNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or STObsNetConfig()
        d = self.cfg.d_model

        self.in_proj = nn.Sequential(
            nn.Linear(self.cfg.player_dim + self.cfg.global_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList(
            [
                SpatioTemporalBlock(d, self.cfg.edge_dim, self.cfg.n_heads, self.cfg.dropout)
                for _ in range(self.cfg.n_blocks)
            ]
        )

        # Optional offline lookahead ablation layer (disabled when lookahead_steps == 0)
        self.lookahead_steps = int(self.cfg.lookahead_steps)
        if self.lookahead_steps > 0:
            k = self.lookahead_steps + 1
            self.lookahead_conv = nn.Conv1d(d, d, kernel_size=k, groups=d)
            self.lookahead_proj = nn.Linear(d, d)
            self.lookahead_norm = nn.LayerNorm(d)
        else:
            self.lookahead_conv = None

        self.final_norm = nn.LayerNorm(d)

        # Head 1: State-Only Intrinsic Watchability u_t(i) — zero access to y_{t-1}
        self.intrinsic_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d // 2, 1),
        )

        # Head 2a: Context-dependent Stay Inertia b_stay(h_t(i), obs_t(i))
        self.stay_head = nn.Sequential(
            nn.Linear(d + self.cfg.obs_dim, d // 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d // 2, 1),
        )

        # Head 2b: Pairwise Transition Affinity b_trans(h_t(i), h_t(prev), edge, obs_t(i))
        trans_in = 3 * d + self.cfg.edge_dim + self.cfg.obs_dim
        self.trans_head = nn.Sequential(
            nn.Linear(trans_in, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )

    def encode_backbone(
        self,
        x_player: torch.Tensor,   # (B, T, 10, F_p)
        x_edge: torch.Tensor,     # (B, T, 10, 10, F_e)
        x_global: torch.Tensor,   # (B, T, F_g)
        is_alive: torch.Tensor,   # (B, T, 10) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute contextual embeddings `h (B,T,10,D)` and intrinsic scores `u (B,T,10)`."""
        B, T, N, _ = x_player.shape
        g_broad = x_global[:, :, None, :].expand(B, T, N, -1)
        h = self.in_proj(torch.cat([x_player, g_broad], dim=-1))

        for blk in self.blocks:
            h = blk(h, x_edge, is_alive)

        if self.lookahead_conv is not None and self.lookahead_steps > 0:
            # Right-pad by lookahead_steps so position t attends to [t .. t + lookahead_steps]
            h_t = h.permute(0, 2, 3, 1).contiguous().view(B * N, self.cfg.d_model, T)
            h_pad = F.pad(h_t, (0, self.lookahead_steps))
            h_la = self.lookahead_conv(h_pad).view(B, N, self.cfg.d_model, T).permute(0, 3, 1, 2)
            h = h + self.lookahead_proj(self.lookahead_norm(h_la))

        h = self.final_norm(h)
        u = self.intrinsic_head(h).squeeze(-1)  # (B, T, 10)
        return h, u

    def score_step(
        self,
        h_t: torch.Tensor,          # (B, 10, D)
        u_t: torch.Tensor,          # (B, 10)
        edge_raw_t: torch.Tensor,   # (B, 10, 10, F_e)
        obs_state_t: torch.Tensor,  # (B, 10, F_o)
        prev_obs: torch.Tensor,     # (B,) int64 (-1 if none)
        is_alive_t: torch.Tensor,   # (B, 10) bool
        *,
        stay_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute factorized logits `s_t = u_t + stay_scale*b_stay + b_trans` for one step."""
        B, N, D = h_t.shape
        device = h_t.device

        has_prev = (prev_obs >= 0) & (prev_obs < N)  # (B,)
        safe_prev = prev_obs.clamp(min=0, max=N - 1)  # (B,)
        batch_idx = torch.arange(B, device=device)

        # Gather prev_obs embedding & directed edges (candidate i -> prev_obs)
        h_prev = h_t[batch_idx, safe_prev]  # (B, D)
        h_prev = h_prev * has_prev.unsqueeze(-1).to(h_prev.dtype)
        h_prev_broad = h_prev.unsqueeze(1).expand(B, N, D)

        # Edge features edge_raw_t[b, i, prev_obs[b], :]
        e_to_prev = edge_raw_t[batch_idx, :, safe_prev, :]  # (B, N, F_e)
        e_to_prev = e_to_prev * has_prev[:, None, None].to(e_to_prev.dtype)

        # Current-observer binary indicator (B, N)
        is_cur = F.one_hot(safe_prev, num_classes=N).to(h_t.dtype) * has_prev.unsqueeze(-1).to(h_t.dtype)

        # Stay bias applies strictly on i == prev_obs
        stay_raw = self.stay_head(torch.cat([h_t, obs_state_t], dim=-1)).squeeze(-1)  # (B, N)
        b_stay = stay_raw * is_cur

        # Transition affinity applies strictly on candidate switches i != prev_obs (when has_prev)
        trans_in = torch.cat([h_t, h_prev_broad, h_t - h_prev_broad, e_to_prev, obs_state_t], dim=-1)
        trans_raw = self.trans_head(trans_in).squeeze(-1)  # (B, N)
        b_trans = trans_raw * (1.0 - is_cur) * has_prev.unsqueeze(-1).to(h_t.dtype)

        logits = u_t + float(stay_scale) * b_stay + b_trans

        # Mask dead players strictly (leave unmasked only if all 10 are dead on a pad step)
        any_alive = is_alive_t.any(dim=-1, keepdim=True)
        safe_alive = torch.where(any_alive, is_alive_t, torch.ones_like(is_alive_t))
        logits = logits.masked_fill(~safe_alive, -1e4)
        return logits, b_stay, b_trans


def build_torch_obs_state_step(
    prev_obs: torch.Tensor,              # (B,) int64
    dwell_s: torch.Tensor,               # (B,) float32
    time_since_player_obs: torch.Tensor, # (B, 10) float32
    is_alive_t: torch.Tensor,            # (B, 10) bool
    time_since_death_t: torch.Tensor,    # (B, 10) float32
    edge_raw_t: torch.Tensor,            # (B, 10, 10, F_e)
) -> torch.Tensor:
    """Vectorized GPU/CPU equivalent of `compute_obs_state_features` returning `(B, 10, 9)`."""
    B = prev_obs.shape[0]
    device = prev_obs.device
    out = torch.zeros((B, 10, len(OBS_STATE_FEATURES)), dtype=torch.float32, device=device)

    out[:, :, OBS_IDX["log_time_since_i_obs"]] = torch.log1p(time_since_player_obs.clamp(0.0, 60.0))

    has_prev = (prev_obs >= 0) & (prev_obs < 10)
    safe_prev = prev_obs.clamp(0, 9)
    b_idx = torch.arange(B, device=device)

    is_cur = F.one_hot(safe_prev, num_classes=10).float() * has_prev.unsqueeze(-1).float()
    out[:, :, OBS_IDX["is_currently_observed"]] = is_cur

    log_dwell = torch.log1p(dwell_s.clamp(min=0.0)) * has_prev.float()
    out[:, :, OBS_IDX["log_dwell_time_s"]] = log_dwell.unsqueeze(-1).expand(B, 10)

    prev_alive = is_alive_t[b_idx, safe_prev] & has_prev
    cur_dead = (~prev_alive).float()
    out[:, :, OBS_IDX["cur_obs_is_dead"]] = cur_dead.unsqueeze(-1).expand(B, 10)

    prev_tsd = time_since_death_t[b_idx, safe_prev] * (has_prev & (~prev_alive)).float()
    out[:, :, OBS_IDX["log_time_since_cur_died"]] = torch.log1p(prev_tsd.clamp(min=0.0)).unsqueeze(-1).expand(B, 10)

    e_to_prev = edge_raw_t[b_idx, :, safe_prev, :]  # (B, 10, F_e)
    hp_mask = has_prev.unsqueeze(-1).float()
    out[:, :, OBS_IDX["i_killed_cur_obs"]] = e_to_prev[:, :, EDGE_IDX["i_killed_j_3s"]] * hp_mask
    out[:, :, OBS_IDX["same_team_as_cur"]] = e_to_prev[:, :, EDGE_IDX["is_same_team"]] * hp_mask
    out[:, :, OBS_IDX["log_dist_to_cur_3d"]] = e_to_prev[:, :, EDGE_IDX["log_dist_3d"]] * hp_mask
    out[:, :, OBS_IDX["has_los_to_cur"]] = e_to_prev[:, :, EDGE_IDX["has_clear_los"]] * hp_mask
    return out
