"""Pass 2: Coarse per-round VOD anchoring using unique (score_L, score_R) + 1:55 freeze-end."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from auto_observer.vod.extract import CoarseScanResult


@dataclass(frozen=True)
class RoundAnchor:
    """Coarse VOD time window locating one demo round."""

    round_num: int
    t_freeze_end_est: float
    vod_window_start: float
    vod_window_end: float
    expected_duration_s: float
    n_matching_samples: int
    anchor_confidence: float


def _split_clusters(indices: np.ndarray, timestamps: np.ndarray, max_gap_s: float = 20.0) -> list[np.ndarray]:
    if indices.size == 0:
        return []
    clusters: list[list[int]] = [[int(indices[0])]]
    for idx in indices[1:]:
        i = int(idx)
        if timestamps[i] - timestamps[clusters[-1][-1]] > max_gap_s:
            clusters.append([i])
        else:
            clusters[-1].append(i)
    return [np.asarray(c, dtype=np.int64) for c in clusters]


def _score_cluster(
    cluster_idx: np.ndarray,
    scan: CoarseScanResult,
    round_time_s: float,
    expected_dur_s: float,
) -> tuple[float, float, float]:
    """Evaluate a candidate VOD cluster for a round.

    Returns `(score, t_freeze_end_est, confidence)`.
    Rejects frozen timers, replays (wrong speed), and freeze-time-only fragments.
    """
    ts = scan.timestamps[cluster_idx]
    tm = scan.timer_s[cluster_idx]
    valid_tm = ~np.isnan(tm)

    # Identify live-phase timer samples (after any freeze-time jump up to ~1:55)
    t_vals = ts[valid_tm]
    m_vals = tm[valid_tm]

    if t_vals.size < 3:
        # Fallback if bomb was planted immediately or timer occluded, use cluster start
        return 0.0, float(ts[0]), 0.1

    # Separate leading freeze-time (<=35s before jump up to ~1:55) from trailing next-round leaks.
    live_start_pos = 0
    live_end_pos = m_vals.size
    for k in range(1, m_vals.size):
        if m_vals[k] - m_vals[k - 1] > 40.0:
            if float(np.max(m_vals[:k])) < 35.0:
                # Leading freeze-time -> live jump
                live_start_pos = k
            else:
                # We already saw live countdown (>=35s); jump up means next round started -> truncate!
                live_end_pos = k
                break

    t_live = t_vals[live_start_pos:live_end_pos]
    m_live = m_vals[live_start_pos:live_end_pos]

    # Filter out spurious freeze-time readings if no jump was caught (e.g., all < 20s at start)
    if live_start_pos == 0 and np.any(m_live >= 40.0):
        first_high = int(np.argmax(m_live >= 40.0))
        t_live = t_live[first_high:]
        m_live = m_live[first_high:]

    if t_live.size < 2:
        return 0.0, float(ts[0]), 0.15

    # Check real-time countdown rate: d(timer)/dt ≈ -1.0 (rejects slow-mo replays or frozen HUDs)
    dt = np.diff(t_live)
    dm = np.diff(m_live)
    valid_step = dt > 0.25
    if not np.any(valid_step):
        return 0.0, float(t_live[0]), 0.1
    rates = dm[valid_step] / dt[valid_step]
    realtime_inliers = np.abs(rates + 1.0) <= 0.35
    inlier_frac = float(realtime_inliers.mean())

    # Estimate freeze_end timestamp via robust median of t_vod - (round_time_s - timer_s)
    t0_ests = t_live - (round_time_s - m_live)
    t0_med = float(np.median(t0_ests))
    residuals = np.abs(t0_ests - t0_med)
    t0_inlier_frac = float((residuals <= 2.0).mean())

    cluster_dur = float(ts[-1] - ts[0])
    dur_ratio = min(cluster_dur, expected_dur_s) / max(cluster_dur, expected_dur_s, 1.0)

    # Composite ranking score: favors long, monotonic, real-time live clusters
    score = (
        2.0 * inlier_frac
        + 2.0 * t0_inlier_frac
        + 1.0 * dur_ratio
        + 0.02 * min(t_live.size, 80)
    )
    if inlier_frac < 0.35:
        score *= 0.25  # strongly penalize slow-mo replays / paused screens

    conf = float(np.clip(0.5 * inlier_frac + 0.5 * t0_inlier_frac, 0.0, 1.0))
    return score, t0_med, conf


def anchor_rounds(
    scan: CoarseScanResult,
    rounds_df: pl.DataFrame,
    *,
    tick_rate: float = 64.0,
    round_time_s: float = 115.0,
    side_swap_mode: str = "fixed_teams",
    team0_on_left: bool | None = None,
    pad_before_s: float = 4.0,
    pad_after_s: float = 5.0,
) -> list[RoundAnchor]:
    """Locate each demo round's coarse VOD window monotonically, rejecting replays & pauses."""
    if scan.timestamps.size == 0 or rounds_df.height == 0:
        return []

    t0_left = scan.team0_on_left if team0_on_left is None else team0_on_left
    live_mask = scan.hud_present & (~scan.is_replay)

    anchors: list[RoundAnchor] = []
    min_next_t = float(scan.timestamps[0]) - 10.0

    for row in rounds_df.sort("round_num").iter_rows(named=True):
        rnum = int(row["round_num"])
        s0 = int(row["score_team0"])
        s1 = int(row["score_team1"])
        t0_ct = bool(row.get("team0_is_ct", True))
        freeze_end = int(row["freeze_end_tick"])
        end_tick = int(row["end_tick"])
        official_end = int(row.get("official_end_tick") or end_tick)
        expected_dur_s = max(5.0, (official_end - freeze_end) / tick_rate)

        if side_swap_mode == "fixed_sides":
            exp_l, exp_r = (s0, s1) if t0_ct else (s1, s0)
        else:
            exp_l, exp_r = (s0, s1) if t0_left else (s1, s0)

        score_match = (scan.score_left == exp_l) & (scan.score_right == exp_r)
        if scan.round_num_ocr is not None:
            rn_ocr = scan.round_num_ocr
            exact_rn = live_mask & (rn_ocr == rnum) & (scan.timestamps >= min_next_t)
            if int(exact_rn.sum()) >= 3:
                # Direct "ROUND N" label match — never bleed into neighboring rounds via score fallback
                match_mask = exact_rn
            else:
                match_mask = live_mask & score_match & (scan.timestamps >= min_next_t)
        else:
            match_mask = live_mask & score_match & (scan.timestamps >= min_next_t)

        match_indices = np.where(match_mask)[0]
        if match_indices.size < 3:
            continue

        clusters = _split_clusters(match_indices, scan.timestamps, max_gap_s=20.0)
        best_choice: tuple[float, float, float, int] | None = None
        for cl in clusters:
            if cl.size < 3:
                continue
            sc, t0_est, conf = _score_cluster(cl, scan, round_time_s, expected_dur_s)
            if t0_est < min_next_t - 5.0:
                continue
            if best_choice is None:
                best_choice = (sc, t0_est, conf, int(cl.size))
            else:
                # Prefer the earliest high-confidence live cluster unless a later one is much stronger
                # (prevents stealing a later round's cluster when a brief gap/replay occurs).
                prev_sc, _, prev_conf, _ = best_choice
                if prev_conf >= 0.65 and prev_sc >= 3.5:
                    if sc > prev_sc + 1.5:
                        best_choice = (sc, t0_est, conf, int(cl.size))
                elif sc > prev_sc:
                    best_choice = (sc, t0_est, conf, int(cl.size))

        if best_choice is None or best_choice[2] < 0.25:
            continue

        _, t0_est, conf, n_pts = best_choice
        win_start = max(float(scan.timestamps[0]), t0_est - pad_before_s)
        win_end = min(float(scan.timestamps[-1]) + 1.0, t0_est + expected_dur_s + pad_after_s)

        anchors.append(
            RoundAnchor(
                round_num=rnum,
                t_freeze_end_est=t0_est,
                vod_window_start=win_start,
                vod_window_end=win_end,
                expected_duration_s=expected_dur_s,
                n_matching_samples=n_pts,
                anchor_confidence=conf,
            )
        )
        # Advance monotonic lower bound past the start of this round
        min_next_t = t0_est + max(10.0, 0.5 * expected_dur_s)

    return anchors
