"""Synthetic end-to-end tests for per-round VOD anchoring, Timer+Death sync, and QA gating."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from auto_observer.align.anchor import anchor_rounds
from auto_observer.align.qa import evaluate_round_qa
from auto_observer.align.sync import sync_round_observations
from auto_observer.vod.extract import CoarseScanResult, RoundVodObservations


def test_coarse_anchor_rejects_pause_and_replays() -> None:
    """3-round synthetic VOD with a 90s timeout and two instant replays (slow-mo + banner)."""
    tick_rate = 64.0
    round_time_s = 115.0

    rounds_df = pl.DataFrame(
        {
            "round_num": [1, 2, 3],
            "score_team0": [0, 1, 1],
            "score_team1": [0, 0, 1],
            "team0_is_ct": [True, True, True],
            "freeze_end_tick": [1000, 8000, 15000],
            "end_tick": [4200, 11200, 18200],         # 50s live each
            "official_end_tick": [4520, 11520, 18520],
        }
    )

    # Construct 1 fps VOD timeline from t=0..380s
    # Round 1 live: t0 = 20.0s (freeze 5..20, live 20..70)
    # Slow-mo replay of Round 1 (score 0-0, 0.4x speed): 75..95
    # Tactical pause (HUD hidden / replay banner): 95..185 (90s pause!)
    # Round 2 live: t0 = 200.0s (freeze 185..200, live 200..250)
    # Banner replay of Round 2 (score 1-0, is_replay=True): 255..270
    # Round 3 live: t0 = 290.0s (freeze 275..290, live 290..340)
    ts = np.arange(0.0, 360.0, 1.0, dtype=np.float64)
    M = ts.shape[0]
    hud = np.zeros(M, dtype=np.bool_)
    rep = np.zeros(M, dtype=np.bool_)
    sl = np.full(M, -1, dtype=np.int32)
    sr = np.full(M, -1, dtype=np.int32)
    tm = np.full(M, np.nan, dtype=np.float32)
    bm = np.zeros(M, dtype=np.bool_)

    def _fill_round(t0: float, s0: int, s1: int, dur: float = 50.0) -> None:
        # Freeze time [t0-15, t0)
        for i in range(M):
            if t0 - 15.0 <= ts[i] < t0:
                hud[i] = True
                sl[i], sr[i] = s0, s1
                tm[i] = float(np.floor(t0 - ts[i]))
            elif t0 <= ts[i] <= t0 + dur:
                hud[i] = True
                sl[i], sr[i] = s0, s1
                tm[i] = float(np.floor(round_time_s - (ts[i] - t0)))

    _fill_round(20.0, 0, 0, 50.0)
    _fill_round(200.0, 1, 0, 50.0)
    _fill_round(290.0, 1, 1, 50.0)

    # Inject slow-mo replay of Round 1 at 75..95 (score 0-0, timer moves at -0.4 s/s)
    for i in range(75, 95):
        hud[i] = True
        sl[i], sr[i] = 0, 0
        tm[i] = float(np.floor(80.0 - 0.4 * (i - 75)))

    # Inject banner replay of Round 2 at 255..270
    for i in range(255, 270):
        hud[i] = True
        rep[i] = True
        sl[i], sr[i] = 1, 0
        tm[i] = float(np.floor(90.0 - (i - 255)))

    scan = CoarseScanResult(
        timestamps=ts,
        hud_present=hud,
        is_replay=rep,
        score_left=sl,
        score_right=sr,
        timer_s=tm,
        bomb_icon=bm,
        slot_to_player={i: i for i in range(10)},
        team0_on_left=True,
        roster_lock_score=95.0,
    )

    anchors = anchor_rounds(scan, rounds_df, tick_rate=tick_rate, round_time_s=round_time_s)
    assert len(anchors) == 3
    expected_t0 = [20.0, 200.0, 290.0]
    for anc, gt in zip(anchors, expected_t0):
        assert abs(anc.t_freeze_end_est - gt) < 1.5, f"Round {anc.round_num}: {anc.t_freeze_end_est} vs {gt}"


@pytest.mark.parametrize("rounding", ["ceil", "floor"])
def test_subsecond_sync_and_qa_gating(rounding: str) -> None:
    """Verify Timer RANSAC + Death-Step sync recovers t0 within <50ms under ceil & floor HUD clocks."""
    rng = np.random.default_rng(7)
    tick_rate = 64.0
    round_time_s = 115.0
    freeze_end_tick = 10000
    end_tick = freeze_end_tick + int(55.0 * tick_rate)
    true_t0 = 123.37  # non-integer true VOD offset!

    # 8 fps VOD samples from true_t0 - 3s to true_t0 + 57s
    ts = np.arange(120.0, 181.0, 0.125, dtype=np.float64)
    M = ts.shape[0]
    rel = ts - true_t0

    # Round timer: freeze countdown for rel < 0, live countdown ceil/floor(115 - rel) for rel >= 0
    fn = np.ceil if rounding == "ceil" else np.floor
    tm = np.where(rel < 0.0, fn(-rel), fn(round_time_s - rel)).astype(np.float32)
    # Bomb planted at rel = 35.0s -> timer disappears, bomb_icon activates
    bomb_plant_tick = freeze_end_tick + int(35.0 * tick_rate)
    bomb_icon = rel >= 35.0
    tm[bomb_icon] = np.nan

    # Inject 10% random OCR timer glitches
    glitch_mask = rng.random(M) < 0.10
    tm[glitch_mask] = rng.uniform(5.0, 110.0, size=int(glitch_mask.sum())).astype(np.float32)

    # 4 player deaths at exact demo ticks
    death_rel_s = {0: 12.2, 5: 18.6, 2: 31.4, 7: 44.1}
    death_ticks = np.full(10, -1, dtype=np.int64)
    for p, ds in death_rel_s.items():
        death_ticks[p] = freeze_end_tick + int(round(ds * tick_rate))

    alive_slots = np.ones((M, 10), dtype=np.bool_)
    for p, ds in death_rel_s.items():
        alive_slots[rel >= ds, p] = False

    # Realistic observed player sequence (always watches alive players, switches 0.3s after death)
    obs_player = np.zeros(M, dtype=np.int8)
    for i in range(M):
        r = rel[i]
        if r < 12.5:
            obs_player[i] = 0
        elif r < 18.9:
            obs_player[i] = 5
        elif r < 31.7:
            obs_player[i] = 2
        elif r < 44.4:
            obs_player[i] = 7
        else:
            obs_player[i] = 1

    obs = RoundVodObservations(
        round_num=1,
        timestamps=ts,
        timer_s=tm,
        bomb_icon=bomb_icon,
        alive_slots=alive_slots,
        observed_player=obs_player,
        camera_states=["in_eye"] * M,
        confidences=np.full(M, 0.95, dtype=np.float32),
        cues_agreed=np.ones(M, dtype=np.bool_),
    )

    aligned = sync_round_observations(
        obs,
        freeze_end_tick=freeze_end_tick,
        end_tick=end_tick,
        death_ticks=death_ticks,
        player_steamids=list(range(100, 110)),
        t0_coarse=true_t0 + 0.9,  # coarse error ~0.9s
        tick_rate=tick_rate,
        round_time_s=round_time_s,
        bomb_plant_tick=bomb_plant_tick,
    )

    err_ms = abs(aligned.t0_vod_final - true_t0) * 1000.0
    assert err_ms < 50.0, f"Expected <50ms sync error, got {err_ms:.1f}ms"
    assert aligned.bomb_lag_ms is not None and abs(aligned.bomb_lag_ms) < 200.0

    qa = evaluate_round_qa(aligned, obs, death_ticks, tick_rate=tick_rate)
    assert qa.qa_status == "passed", f"Expected QA passed, got {qa}"
    assert qa.alive_consistency_rate >= 0.98

    # Intentionally misalign by +5.0s -> QA must reject!
    aligned_bad = sync_round_observations(
        obs,
        freeze_end_tick=freeze_end_tick,
        end_tick=end_tick,
        death_ticks=death_ticks,
        player_steamids=list(range(100, 110)),
        t0_coarse=true_t0,
        tick_rate=tick_rate,
        round_time_s=round_time_s,
        bomb_plant_tick=bomb_plant_tick,
    )
    aligned_bad.aligned_ticks = aligned_bad.aligned_ticks + int(5.0 * tick_rate)
    qa_bad = evaluate_round_qa(aligned_bad, obs, death_ticks, tick_rate=tick_rate)
    assert qa_bad.qa_status != "passed"
