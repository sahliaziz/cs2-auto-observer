"""Tests for CS2 demo parsing, awpy map assets, smoke occlusion, and causal 4 Hz features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from auto_observer.demo.geometry import ray_blocked_by_smokes, segment_intersects_sphere
from auto_observer.demo.parser import parse_demo
from auto_observer.features.builder import build_demo_features
from auto_observer.features.schema import EDGE_FEATURES, EDGE_IDX, GLOBAL_FEATURES, PLAYER_FEATURES

CANDIDATE_DEMOS = (
    Path("data/raw/iem_part/part.dem"),
    Path("iem-cologne-major-2026-furia-vs-falcons-bo5/furia-vs-falcons-m1-mirage.dem"),
)
DEMO_PATH = next((p for p in CANDIDATE_DEMOS if p.exists()), None)


def test_smoke_ray_occlusion() -> None:
    p0 = np.array([0.0, 0.0, 64.0], dtype=np.float32)
    p1 = np.array([1000.0, 0.0, 64.0], dtype=np.float32)
    smoke_blocking = np.array([[500.0, 50.0, 64.0]], dtype=np.float32)
    smoke_clear = np.array([[500.0, 400.0, 64.0]], dtype=np.float32)

    assert segment_intersects_sphere(p0, p1, smoke_blocking[0], 144.0)
    assert not segment_intersects_sphere(p0, p1, smoke_clear[0], 144.0)
    assert ray_blocked_by_smokes(p0, p1, smoke_blocking)
    assert not ray_blocked_by_smokes(p0, p1, smoke_clear)
    assert not ray_blocked_by_smokes(p0, p1, np.empty((0, 3), dtype=np.float32))


@pytest.mark.skipif(DEMO_PATH is None, reason="No local .dem sample present on disk")
def test_parse_and_build_features_strict_causality() -> None:
    assert DEMO_PATH is not None
    parsed = parse_demo(DEMO_PATH, sample_every_ticks=16)
    assert parsed.map_name == "de_mirage"
    assert parsed.rounds.height >= 1

    # Limit to first 2 rounds so test stays fast even on full match demos
    parsed.rounds = parsed.rounds.head(2)
    rounds_full = build_demo_features(parsed, use_map_assets=False)
    assert len(rounds_full) >= 1

    rf = rounds_full[0]
    T = rf.ticks.shape[0]
    assert T > 20
    assert rf.X_player.shape == (T, 10, len(PLAYER_FEATURES))
    assert rf.X_edge.shape == (T, 10, 10, len(EDGE_FEATURES))
    assert rf.X_global.shape == (T, len(GLOBAL_FEATURES))
    assert np.isfinite(rf.X_player).all()
    assert np.isfinite(rf.X_edge).all()
    assert np.isfinite(rf.X_global).all()

    # Check pairwise symmetry of is_same_team and log_dist_3d
    st = rf.X_edge[:, :, :, EDGE_IDX["is_same_team"]]
    d3 = rf.X_edge[:, :, :, EDGE_IDX["log_dist_3d"]]
    assert np.allclose(st, np.swapaxes(st, 1, 2))
    assert np.allclose(d3, np.swapaxes(d3, 1, 2), atol=1e-5)

    # Strict causality test: drop all events after mid-round tick `cutoff` and ensure
    # features at all ticks <= cutoff remain bit-for-bit identical.
    mid_idx = T // 2
    cutoff_tick = int(rf.ticks[mid_idx])

    parsed_trunc = parse_demo(DEMO_PATH, sample_every_ticks=16)
    parsed_trunc.rounds = parsed_trunc.rounds.head(2)
    parsed_trunc.kills = parsed_trunc.kills.filter(parsed_trunc.kills["tick"] <= cutoff_tick)
    parsed_trunc.damages = parsed_trunc.damages.filter(parsed_trunc.damages["tick"] <= cutoff_tick)
    parsed_trunc.shots = parsed_trunc.shots.filter(parsed_trunc.shots["tick"] <= cutoff_tick)
    parsed_trunc.blinds = parsed_trunc.blinds.filter(parsed_trunc.blinds["tick"] <= cutoff_tick)
    parsed_trunc.grenades = parsed_trunc.grenades.filter(parsed_trunc.grenades["tick"] <= cutoff_tick)
    parsed_trunc.bomb = parsed_trunc.bomb.filter(parsed_trunc.bomb["tick"] <= cutoff_tick)

    rounds_trunc = build_demo_features(parsed_trunc, use_map_assets=False)
    rf_t = rounds_trunc[0]

    assert np.allclose(rf.X_player[: mid_idx + 1], rf_t.X_player[: mid_idx + 1], atol=1e-6)
    assert np.allclose(rf.X_edge[: mid_idx + 1], rf_t.X_edge[: mid_idx + 1], atol=1e-6)
    assert np.allclose(rf.X_global[: mid_idx + 1], rf_t.X_global[: mid_idx + 1], atol=1e-6)
