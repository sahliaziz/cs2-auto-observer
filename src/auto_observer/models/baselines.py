"""Tier 1 Baselines: Valve's hltv_chase auto-director and a CS2 domain-heuristic observer."""

from __future__ import annotations

import numpy as np

from auto_observer.dataset.builder import RoundSample
from auto_observer.features.schema import PLAYER_IDX


def predict_auto_director_baseline(sample: RoundSample) -> np.ndarray:
    """Replay Valve's `hltv_chase` target from the demo, falling back to first alive player."""
    T = sample.ticks.shape[0]
    preds = sample.auto_director_target.astype(np.int64).copy()
    last_valid = -1
    for t in range(T):
        p = int(preds[t])
        if 0 <= p < 10 and sample.is_alive[t, p]:
            last_valid = p
            continue
        if 0 <= last_valid < 10 and sample.is_alive[t, last_valid]:
            preds[t] = last_valid
            continue
        alive = np.where(sample.is_alive[t])[0]
        preds[t] = int(alive[0]) if alive.size > 0 else -1
        last_valid = int(preds[t])
    return preds


def compute_heuristic_intrinsic_scores(sample: RoundSample) -> np.ndarray:
    """Compute interpretable domain-rule watchability scores `(T, 10)` from game state alone."""
    xp = sample.X_player
    T = xp.shape[0]
    scores = np.zeros((T, 10), dtype=np.float32)

    # Strong pro-observer magnets: active combat, imminent/direct LOS, clutch, objective, AWP scope
    scores += 3.5 * xp[:, :, PLAYER_IDX["is_clutcher"]]
    scores += 3.0 * xp[:, :, PLAYER_IDX["is_defusing"]]
    scores += 2.5 * xp[:, :, PLAYER_IDX["is_planting"]]
    scores += 2.2 * xp[:, :, PLAYER_IDX["has_clear_los"]]
    scores += 1.4 * xp[:, :, PLAYER_IDX["has_future_los_05"]]
    scores += 0.8 * xp[:, :, PLAYER_IDX["has_future_los_10"]]
    scores += 1.8 * xp[:, :, PLAYER_IDX["shots_05s"]]
    scores += 1.6 * xp[:, :, PLAYER_IDX["dmg_dealt_20s"]]
    scores += 1.2 * xp[:, :, PLAYER_IDX["dmg_taken_20s"]]
    scores += 1.5 * xp[:, :, PLAYER_IDX["is_multikill_streak"]]
    scores += 1.1 * xp[:, :, PLAYER_IDX["is_scoped"]]
    scores += 0.7 * xp[:, :, PLAYER_IDX["wep_sniper"]]
    scores += 0.5 * xp[:, :, PLAYER_IDX["wep_rifle"]]
    scores += 0.5 * xp[:, :, PLAYER_IDX["flashed_enemy_20s"]]
    # Prefer close proximity to enemies and crosshair near an enemy
    scores += 1.2 * (1.0 - xp[:, :, PLAYER_IDX["min_aim_angle_to_enemy"]])
    scores += 1.0 * (1.0 - xp[:, :, PLAYER_IDX["log_min_enemy_nav_dist"]])
    # Mild penalty for holding knife or being heavily blinded
    scores -= 0.8 * xp[:, :, PLAYER_IDX["wep_knife"]]
    scores -= 0.6 * xp[:, :, PLAYER_IDX["is_blinded"]]

    scores[~sample.is_alive] = -1e9
    return scores


def predict_heuristic_observer(
    sample: RoundSample,
    *,
    stay_bonus: float = 1.6,
    min_dwell_steps: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-loop heuristic observer returning `(pred_y [T], intrinsic_scores [T, 10])`."""
    u = compute_heuristic_intrinsic_scores(sample)
    T = u.shape[0]
    preds = np.full(T, -1, dtype=np.int64)
    cur = -1
    dwell = 0

    for t in range(T):
        alive = sample.is_alive[t]
        if not alive.any():
            preds[t] = -1
            cur = -1
            dwell = 0
            continue

        step_scores = u[t].copy()
        if cur >= 0 and alive[cur]:
            # Stronger commitment early in dwell; eases off after min_dwell_steps
            effective_stay = stay_bonus * (1.4 if dwell < min_dwell_steps else 1.0)
            step_scores[cur] += effective_stay

        nxt = int(np.argmax(step_scores))
        if nxt == cur:
            dwell += 1
        else:
            cur = nxt
            dwell = 1
        preds[t] = cur

    return preds, u
