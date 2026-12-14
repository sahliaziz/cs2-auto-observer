"""Pass 4: Sub-second per-round synchronization (Timer RANSAC + Death-Step Cross-Correlation)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from auto_observer.vod.extract import RoundVodObservations


@dataclass
class TickInterval:
    """Resolution-independent run-length encoded observer label in demo ticks."""

    round_num: int
    start_tick: int
    end_tick: int
    observed_player_idx: int      # 0..9 or -1
    observed_steamid: int         # 0 if none
    camera_state: str             # "in_eye" | "free_cam" | "non_live"
    confidence: float


@dataclass
class AlignedRound:
    """Sub-second aligned VOD round with alignment diagnostics & tick intervals."""

    round_num: int
    freeze_end_tick: int
    end_tick: int
    t0_vod_final: float           # exact VOD timestamp (s) matching freeze_end_tick
    t0_vod_timer: float | None
    t0_vod_death: float | None
    timer_n_transitions: int
    timer_inlier_ratio: float
    timer_rmse_ms: float
    timer_vs_death_lag_ms: float | None
    bomb_lag_ms: float | None
    aligned_ticks: np.ndarray     # (M,) int32 demo tick per VOD frame
    intervals: list[TickInterval]


def _ransac_1d_median(
    samples: np.ndarray,
    tol_s: float = 0.25,
) -> tuple[float, float, float]:
    """Robust 1D consensus estimator returning `(center, inlier_ratio, rmse_ms)`."""
    if samples.size == 0:
        return 0.0, 0.0, 9999.0
    if samples.size == 1:
        return float(samples[0]), 1.0, 0.0

    best_inliers = np.zeros(samples.size, dtype=np.bool_)
    best_count = -1
    for c in samples:
        inliers = np.abs(samples - c) <= tol_s
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    inlier_vals = samples[best_inliers]
    center = float(np.mean(inlier_vals))
    inlier_ratio = float(best_count / samples.size)
    rmse_ms = float(np.sqrt(np.mean((inlier_vals - center) ** 2)) * 1000.0)
    return center, inlier_ratio, rmse_ms


def _fit_timer_transitions(
    timestamps: np.ndarray,
    timer_s: np.ndarray,
    round_time_s: float,
) -> tuple[float | None, int, float, float]:
    """Detect integer countdown tick-down edges (k+1 -> k) and RANSAC-fit `t0_freeze_end`."""
    valid = ~np.isnan(timer_s)
    idx_valid = np.where(valid)[0]
    if idx_valid.size < 4:
        return None, 0, 0.0, 9999.0

    ts = timestamps[idx_valid]
    tm = timer_s[idx_valid]

    # Skip pre-live freeze-time segment if timer jumps UP by > 40s
    start_pos = 0
    for k in range(1, tm.size):
        if tm[k] - tm[k - 1] > 40.0:
            start_pos = k
            break
    ts = ts[start_pos:]
    tm = tm[start_pos:]

    # Collect clean 1-second tick-down transitions (k+1 -> k)
    t0_estimates: list[float] = []
    for k in range(1, tm.size):
        drop = float(tm[k - 1] - tm[k])
        dt = float(ts[k] - ts[k - 1])
        # Integer timer tick-down edge: 1s drop across a short frame step (or 2s drop if 1 frame missed)
        if 0.8 <= drop <= 1.2 and 0.0 < dt <= 0.6 and tm[k] >= 1.0:
            # Transition occurred halfway between ts[k-1] and ts[k]
            t_edge = 0.5 * (float(ts[k - 1]) + float(ts[k]))
            t0_est = t_edge - (round_time_s - float(tm[k]))
            t0_estimates.append(t0_est)

    if len(t0_estimates) < 3:
        # Fallback to all valid live timer readings if few crisp edges
        if tm.size >= 3:
            raw_ests = ts - (round_time_s - tm)
            center, ratio, rmse = _ransac_1d_median(raw_ests, tol_s=0.6)
            return center, int(tm.size), ratio, rmse
        return None, len(t0_estimates), 0.0, 9999.0

    est_arr = np.asarray(t0_estimates, dtype=np.float64)
    center, ratio, rmse = _ransac_1d_median(est_arr, tol_s=0.25)
    return center, int(est_arr.size), ratio, rmse


def _fit_death_step_correlation(
    timestamps: np.ndarray,
    alive_slots: np.ndarray,      # (M, 10) bool
    death_ticks: np.ndarray,      # (10,) int64 (-1 if survived)
    freeze_end_tick: int,
    tick_rate: float,
    t0_center: float,
    search_half_window_s: float = 2.0,
    grid_step_s: float = 0.025,
) -> tuple[float | None, float]:
    """Cross-correlate 10-player VOD alive matrix against demo kill ticks around `t0_center`.

    Returns `(t0_death_best, agreement_score)`.
    """
    dead_players = np.where(death_ticks >= freeze_end_tick)[0]
    if dead_players.size == 0 or timestamps.size < 8 or alive_slots.shape[0] != timestamps.size:
        return None, 0.0

    # Relative death times (seconds after freeze_end) from demo
    demo_death_rel = np.where(
        death_ticks >= freeze_end_tick,
        (death_ticks - freeze_end_tick) / tick_rate,
        1e9,
    )

    # Check that VOD alive_slots actually shows deaths (at least 1 player transitions alive -> dead)
    vod_has_transitions = False
    for p in dead_players:
        col = alive_slots[:, p]
        if col.any() and (~col).any():
            vod_has_transitions = True
            break
    if not vod_has_transitions:
        return None, 0.0

    deltas = np.arange(
        -search_half_window_s,
        search_half_window_s + 0.5 * grid_step_s,
        grid_step_s,
        dtype=np.float64,
    )
    best_score = -1e9
    best_t0 = t0_center

    vod_alive_count = alive_slots.sum(axis=1).astype(np.float32)

    for d in deltas:
        t0_cand = t0_center + float(d)
        rel_t = timestamps - t0_cand  # (M,)
        # Demo expected alive matrix (M, 10): alive while rel_t < demo_death_rel[p]
        demo_alive = rel_t[:, None] < demo_death_rel[None, :]
        # Per-slot binary agreement on players who died in this round
        slot_acc = float((alive_slots[:, dead_players] == demo_alive[:, dead_players]).mean())
        # Total alive-count agreement
        demo_cnt = demo_alive.sum(axis=1).astype(np.float32)
        cnt_err = float(np.abs(vod_alive_count - demo_cnt).mean()) / 10.0
        score = slot_acc - 0.5 * cnt_err
        if score > best_score:
            best_score = score
            best_t0 = t0_cand

    return best_t0, float(best_score)


def _collapse_to_intervals(
    round_num: int,
    aligned_ticks: np.ndarray,
    observed_player: np.ndarray,
    camera_states: list[str],
    confidences: np.ndarray,
    player_steamids: list[int],
) -> list[TickInterval]:
    """Run-length encode frame-level labels into resolution-independent demo-tick intervals."""
    n = aligned_ticks.shape[0]
    if n == 0:
        return []

    intervals: list[TickInterval] = []
    run_start = 0
    for i in range(1, n + 1):
        is_end = i == n
        changed = (
            is_end
            or int(observed_player[i]) != int(observed_player[run_start])
            or camera_states[i] != camera_states[run_start]
        )
        if changed:
            p_idx = int(observed_player[run_start])
            sid = int(player_steamids[p_idx]) if (0 <= p_idx < len(player_steamids)) else 0
            st_tick = int(aligned_ticks[run_start])
            en_tick = int(aligned_ticks[i - 1])
            # Extend end_tick halfway to next sample so adjacent intervals tile smoothly
            if not is_end:
                en_tick = max(en_tick, int(aligned_ticks[i]) - 1)
            intervals.append(
                TickInterval(
                    round_num=round_num,
                    start_tick=st_tick,
                    end_tick=en_tick,
                    observed_player_idx=p_idx,
                    observed_steamid=sid,
                    camera_state=camera_states[run_start],
                    confidence=float(np.mean(confidences[run_start:i])),
                )
            )
            run_start = i

    return intervals


def sync_round_observations(
    obs: RoundVodObservations,
    *,
    freeze_end_tick: int,
    end_tick: int,
    death_ticks: np.ndarray,      # (10,) int64 (-1 if survived)
    player_steamids: list[int],
    t0_coarse: float,
    tick_rate: float = 64.0,
    round_time_s: float = 115.0,
    bomb_plant_tick: int = -1,
) -> AlignedRound:
    """Synchronize 8 fps VOD observations to exact demo ticks using Timer RANSAC + Death Sync."""
    t0_timer, n_trans, inlier_ratio, timer_rmse_ms = _fit_timer_transitions(
        obs.timestamps, obs.timer_s, round_time_s
    )
    t0_base = t0_timer if t0_timer is not None else t0_coarse

    t0_death, death_score = _fit_death_step_correlation(
        obs.timestamps,
        obs.alive_slots,
        death_ticks,
        freeze_end_tick,
        tick_rate,
        t0_center=t0_base,
        search_half_window_s=2.0,
    )

    lag_ms: float | None = None
    if t0_timer is not None and t0_death is not None:
        # Resolve exact integer-second HUD display rounding (Math.ceil vs Math.floor)
        # using clock-locked death-step cross-correlation:
        #   ceil(115 - rel) drops 115->114 at rel=1s (shift=0s)
        #   floor(115 - rel) drops 114->113 at rel=1s (shift=-1s)
        if death_score >= 0.70:
            best_shift = min(
                (0.0, -1.0, 1.0),
                key=lambda sh: abs(t0_death - (t0_timer + sh)),
            )
            if abs(t0_death - (t0_timer + best_shift)) * 1000.0 <= 350.0:
                t0_timer = t0_timer + best_shift

        lag_ms = (t0_death - t0_timer) * 1000.0
        if abs(lag_ms) <= 350.0 and death_score >= 0.70:
            # Blend timer anchor + death-step edge anchor
            t0_final = 0.65 * t0_timer + 0.35 * t0_death
        elif n_trans < 5 and death_score >= 0.80:
            t0_final = t0_death
        else:
            t0_final = t0_timer
    elif t0_timer is not None:
        t0_final = t0_timer
    elif t0_death is not None:
        t0_final = t0_death
    else:
        t0_final = t0_coarse

    # Optional bomb-plant transition sanity check (ignore early freeze/transition flashes)
    bomb_lag_ms: float | None = None
    if bomb_plant_tick >= freeze_end_tick and obs.bomb_icon.size >= 3:
        expected_bomb_t = t0_final + (bomb_plant_tick - freeze_end_tick) / tick_rate
        clean_bomb = obs.bomb_icon & (obs.timestamps >= t0_final + 5.0)
        # Rising edges of sustained (2+ consecutive frames) bomb-icon runs
        prev_off = np.concatenate([[True], ~clean_bomb[:-1]])
        rising = prev_off[:-1] & clean_bomb[:-1] & clean_bomb[1:]
        if rising.any():
            cand_idxs = np.where(rising)[0]
            best_idx = int(cand_idxs[np.argmin(np.abs(obs.timestamps[cand_idxs] - expected_bomb_t))])
            t_bomb_vod = float(obs.timestamps[best_idx])
            bomb_lag_ms = (t_bomb_vod - expected_bomb_t) * 1000.0

    aligned_ticks = np.round(
        freeze_end_tick + tick_rate * (obs.timestamps - t0_final)
    ).astype(np.int32)

    intervals = _collapse_to_intervals(
        round_num=obs.round_num,
        aligned_ticks=aligned_ticks,
        observed_player=obs.observed_player,
        camera_states=obs.camera_states,
        confidences=obs.confidences,
        player_steamids=player_steamids,
    )

    return AlignedRound(
        round_num=obs.round_num,
        freeze_end_tick=freeze_end_tick,
        end_tick=end_tick,
        t0_vod_final=t0_final,
        t0_vod_timer=t0_timer,
        t0_vod_death=t0_death,
        timer_n_transitions=n_trans,
        timer_inlier_ratio=inlier_ratio,
        timer_rmse_ms=timer_rmse_ms,
        timer_vs_death_lag_ms=lag_ms,
        bomb_lag_ms=bomb_lag_ms,
        aligned_ticks=aligned_ticks,
        intervals=intervals,
    )
