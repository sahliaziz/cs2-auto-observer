"""Closed-loop autoregressive decoding and validation stickiness calibration."""

from __future__ import annotations

import numpy as np
import torch

from auto_observer.dataset.builder import NormStats, RoundSample
from auto_observer.eval.metrics import EvaluationReport, evaluate_predictions
from auto_observer.features.schema import map_name_to_id, normalize_map_positions
from auto_observer.models.st_obsnet import STObsNet, build_torch_obs_state_step


@torch.no_grad()
def rollout_st_obsnet(
    model: STObsNet,
    sample: RoundSample,
    norm_stats: NormStats,
    device: torch.device | str = "cpu",
    *,
    stay_scale: float = 1.0,
    min_dwell_steps: int = 3,
    min_dwell_bonus: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run strictly closed-loop autoregressive inference on one round.

    Feeds the model's OWN predicted `y_{t-1}` (never ground truth).
    Returns `(pred_y [T], intrinsic_logits [T,10], closed_loop_logits [T,10])`.
    """
    model.eval()
    dev = torch.device(device)

    xp, xe, xg = norm_stats.normalize(sample.X_player, sample.X_edge, sample.X_global)
    xp_t = torch.from_numpy(xp).unsqueeze(0).to(dev)
    xe_t = torch.from_numpy(xe).unsqueeze(0).to(dev)
    xe_raw_t = torch.from_numpy(sample.X_edge).unsqueeze(0).to(dev)
    xg_t = torch.from_numpy(xg).unsqueeze(0).to(dev)
    alive_t = torch.from_numpy(sample.is_alive).unsqueeze(0).to(dev)
    tsd_t = torch.from_numpy(sample.time_since_death).unsqueeze(0).to(dev)
    map_pos_np = normalize_map_positions(sample.positions, sample.map_name, sample.is_alive)
    map_pos_t = torch.from_numpy(map_pos_np).unsqueeze(0).to(dev)
    map_id_t = torch.tensor([map_name_to_id(sample.map_name)], dtype=torch.long, device=dev)

    h, u = model.encode_backbone(xp_t, xe_t, xg_t, alive_t, map_pos=map_pos_t, map_id=map_id_t)  # (1, T, 10, D), (1, T, 10)
    T = sample.ticks.shape[0]
    dt_step = sample.sample_every_ticks / sample.tick_rate

    preds = np.full(T, -1, dtype=np.int64)
    u_masked = u.squeeze(0).float().cpu().numpy()
    u_masked[~sample.is_alive] = -1e9
    s_out = np.full((T, 10), -1e9, dtype=np.float32)

    prev_obs = torch.tensor([-1], dtype=torch.long, device=dev)
    dwell_s = torch.tensor([0.0], dtype=torch.float32, device=dev)
    dwell_steps = 0
    time_since_obs = torch.full((1, 10), 30.0, dtype=torch.float32, device=dev)

    for t in range(T):
        if not sample.is_alive[t].any():
            prev_obs.fill_(-1)
            dwell_s.fill_(0.0)
            dwell_steps = 0
            continue

        obs_st = build_torch_obs_state_step(
            prev_obs=prev_obs,
            dwell_s=dwell_s,
            time_since_player_obs=time_since_obs,
            is_alive_t=alive_t[:, t],
            time_since_death_t=tsd_t[:, t],
            edge_raw_t=xe_raw_t[:, t],
        )
        logits, _, _ = model.score_step(
            h_t=h[:, t],
            u_t=u[:, t],
            edge_raw_t=xe_raw_t[:, t],
            obs_state_t=obs_st,
            prev_obs=prev_obs,
            is_alive_t=alive_t[:, t],
            stay_scale=stay_scale,
        )
        step_logits = logits.squeeze(0).float().cpu().numpy()

        cur_i = int(prev_obs.item())
        if 0 <= cur_i < 10 and sample.is_alive[t, cur_i] and dwell_steps < min_dwell_steps:
            step_logits[cur_i] += min_dwell_bonus

        step_logits[~sample.is_alive[t]] = -1e9
        s_out[t] = step_logits
        nxt = int(np.argmax(step_logits))

        if nxt == cur_i:
            dwell_steps += 1
            dwell_s.fill_(dwell_steps * dt_step)
        else:
            prev_obs.fill_(nxt)
            dwell_steps = 1
            dwell_s.fill_(dt_step)

        time_since_obs = (time_since_obs + dt_step).clamp(max=60.0)
        time_since_obs[0, nxt] = 0.0
        preds[t] = nxt

    return preds, u_masked, s_out


def calibrate_stay_scale(
    predict_fn,
    val_samples: list[RoundSample],
    *,
    stay_scale_grid: list[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0),
    target_spm_range: tuple[float, float] = (10.0, 22.0),
) -> tuple[float, EvaluationReport]:
    """Grid-search `stay_scale` on validation split to optimize KCR + Accuracy within pro cadence."""
    best_scale = 1.0
    best_score = -1e9
    best_report: EvaluationReport | None = None

    lo_spm, hi_spm = target_spm_range
    for scale in stay_scale_grid:
        preds: list[np.ndarray] = []
        u_list: list[np.ndarray] = []
        s_list: list[np.ndarray] = []
        for sample in val_samples:
            p, u, s = predict_fn(sample, stay_scale=float(scale))
            preds.append(p)
            u_list.append(u)
            s_list.append(s)
        rep = evaluate_predictions(
            f"calib_{scale:.2f}",
            val_samples,
            preds,
            intrinsic_logits_by_round=u_list,
            policy_logits_by_round=s_list,
        )
        # Composite objective: reward Kill Capture Rate & exact match; penalize excessive flicker/cadence
        cadence_pen = 0.0
        if rep.switches_per_min < lo_spm:
            cadence_pen = 0.015 * (lo_spm - rep.switches_per_min)
        elif rep.switches_per_min > hi_spm:
            cadence_pen = 0.025 * (rep.switches_per_min - hi_spm)
        obj = 0.55 * rep.kcr_duel_pov + 0.45 * rep.exact_match_acc - cadence_pen - 0.1 * rep.short_flicker_rate
        if obj > best_score:
            best_score = obj
            best_scale = float(scale)
            best_report = rep

    assert best_report is not None
    return best_scale, best_report
