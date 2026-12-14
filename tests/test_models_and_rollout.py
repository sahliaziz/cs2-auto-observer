"""Tests for ST-ObsNet invariants (permutation equivariance, strict causality, dead masking)
plus end-to-end LightGBM, ST-ObsNet training, and closed-loop rollout evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from auto_observer.dataset.builder import NormStats, RoundSample
from auto_observer.eval.metrics import evaluate_predictions
from auto_observer.eval.visualize import plot_round_observer_comparison
from auto_observer.features.schema import EDGE_FEATURES, GLOBAL_FEATURES, PLAYER_FEATURES, PLAYER_IDX
from auto_observer.models.baselines import (
    predict_auto_director_baseline,
    predict_heuristic_observer,
)
from auto_observer.models.decode import rollout_st_obsnet
from auto_observer.models.lgbm_observer import train_lgbm_observer
from auto_observer.models.st_obsnet import (
    STObsNet,
    STObsNetConfig,
    build_torch_obs_state_step,
)
from auto_observer.train.trainer import TrainConfig, train_st_obsnet


def _make_synthetic_round(seed: int, round_num: int, T: int = 80) -> RoundSample:
    """Create a realistic synthetic 4 Hz CS2 round with clear duels, deaths, and observer labels."""
    rng = np.random.default_rng(seed)
    fp = len(PLAYER_FEATURES)
    fe = len(EDGE_FEATURES)
    fg = len(GLOBAL_FEATURES)

    ticks = np.arange(1000, 1000 + T * 16, 16, dtype=np.int32)
    is_alive = np.ones((T, 10), dtype=np.bool_)
    tsd = np.zeros((T, 10), dtype=np.float32)

    # 3 scripted deaths at t=25, 45, 65
    death_steps = {0: 25, 5: 45, 1: 65}
    kill_events = []
    for vic, ds in death_steps.items():
        att = (vic + 5) % 10
        is_alive[ds:, vic] = False
        tsd[ds:, vic] = (np.arange(T - ds, dtype=np.float32)) * 0.25
        kill_events.append((int(ticks[ds]), att, vic))

    xp = rng.normal(0.0, 0.3, size=(T, 10, fp)).astype(np.float32)
    xe = rng.normal(0.0, 0.3, size=(T, 10, 10, fe)).astype(np.float32)
    xg = rng.normal(0.0, 0.3, size=(T, fg)).astype(np.float32)

    xp[:, :, PLAYER_IDX["is_alive"]] = is_alive.astype(np.float32)
    xp[:, 5:, PLAYER_IDX["side_is_t"]] = 1.0
    xp[:, :5, PLAYER_IDX["side_is_t"]] = 0.0

    # Make the active observed player have high LOS + shots signal so models can learn cleanly
    y = np.zeros(T, dtype=np.int8)
    cam = np.full(T, 2, dtype=np.int8)  # in_eye
    active_schedule = [(0, 25, 0), (25, 45, 5), (45, 65, 1), (65, T, 6)]
    for a, b, p in active_schedule:
        y[a:b] = p
        xp[a:b, p, PLAYER_IDX["has_clear_los"]] = 1.0
        xp[a:b, p, PLAYER_IDX["shots_05s"]] = 1.5
        xp[a:b, p, PLAYER_IDX["dmg_dealt_20s"]] = 1.2

    # Inject a small free_cam gap at steps 10..12
    cam[10:12] = 1
    y[10:12] = -1

    loss_mask = np.array([cam[t] == 2 and y[t] >= 0 and is_alive[t, y[t]] for t in range(T)], dtype=bool)
    is_sw = np.zeros(T, dtype=bool)
    prev = -1
    for t in range(T):
        if loss_mask[t]:
            if prev >= 0 and y[t] != prev:
                is_sw[t] = True
            prev = int(y[t])

    return RoundSample(
        match_id=f"synth_m{seed % 3}",
        map_name="de_mirage",
        round_num=round_num,
        split="train",
        tick_rate=64.0,
        sample_every_ticks=16,
        freeze_end_tick=1000,
        end_tick=int(ticks[-1]),
        bomb_plant_tick=int(ticks[50]),
        ticks=ticks,
        player_steamids=np.arange(1000, 1010, dtype=np.uint64),
        player_names=[f"p{i}" for i in range(10)],
        X_player=xp,
        X_edge=xe,
        X_global=xg,
        is_alive=is_alive,
        time_since_death=tsd,
        positions=rng.uniform(-1000, 1000, size=(T, 10, 3)).astype(np.float32),
        kill_events=np.asarray(kill_events, dtype=np.int32),
        damage_events=np.asarray([[int(ticks[20]), 0, 5, 42]], dtype=np.int32),
        auto_director_target=np.full(T, 2, dtype=np.int8),
        y=y,
        camera_state=cam,
        label_confidence=np.ones(T, dtype=np.float32),
        loss_mask=loss_mask,
        is_switch=is_sw,
    )


def test_st_obsnet_permutation_equivariance() -> None:
    torch.manual_seed(0)
    model = STObsNet(STObsNetConfig(d_model=32, n_heads=4, n_blocks=2, dropout=0.0, lookahead_steps=0))
    model.eval()

    B, T = 2, 16
    xp = torch.randn(B, T, 10, len(PLAYER_FEATURES))
    xe = torch.randn(B, T, 10, 10, len(EDGE_FEATURES))
    xg = torch.randn(B, T, len(GLOBAL_FEATURES))
    alive = torch.ones(B, T, 10, dtype=torch.bool)
    alive[:, 8:, 3] = False
    tsd = torch.zeros(B, T, 10)
    prev_obs = torch.tensor([2, 7], dtype=torch.long)

    with torch.no_grad():
        h1, u1 = model.encode_backbone(xp, xe, xg, alive)
        obs1 = build_torch_obs_state_step(
            prev_obs, torch.tensor([1.5, 2.0]), torch.ones(B, 10), alive[:, 5], tsd[:, 5], xe[:, 5]
        )
        s1, _, _ = model.score_step(h1[:, 5], u1[:, 5], xe[:, 5], obs1, prev_obs, alive[:, 5])

        # Apply arbitrary permutation to all 10 player slots
        perm = torch.tensor([4, 9, 0, 7, 2, 8, 1, 5, 3, 6], dtype=torch.long)
        inv = torch.argsort(perm)
        xp_p = xp[:, :, perm, :]
        xe_p = xe[:, :, perm, :][:, :, :, perm, :]
        alive_p = alive[:, :, perm]
        tsd_p = tsd[:, :, perm]
        prev_p = inv[prev_obs]

        h2, u2 = model.encode_backbone(xp_p, xe_p, xg, alive_p)
        obs2 = build_torch_obs_state_step(
            prev_p, torch.tensor([1.5, 2.0]), torch.ones(B, 10), alive_p[:, 5], tsd_p[:, 5], xe_p[:, 5]
        )
        s2, _, _ = model.score_step(h2[:, 5], u2[:, 5], xe_p[:, 5], obs2, prev_p, alive_p[:, 5])

    assert torch.allclose(u1[:, :, perm], u2, atol=1e-4)
    assert torch.allclose(s1[:, perm], s2, atol=1e-4)


def test_st_obsnet_strict_causality_and_lookahead_ablation() -> None:
    torch.manual_seed(1)
    B, T = 1, 20
    t0 = 9
    xp = torch.randn(B, T, 10, len(PLAYER_FEATURES))
    xe = torch.randn(B, T, 10, 10, len(EDGE_FEATURES))
    xg = torch.randn(B, T, len(GLOBAL_FEATURES))
    alive = torch.ones(B, T, 10, dtype=torch.bool)

    xp_fut = xp.clone()
    xe_fut = xe.clone()
    xg_fut = xg.clone()
    xp_fut[:, t0 + 1 :] += 5.0
    xe_fut[:, t0 + 1 :] -= 5.0
    xg_fut[:, t0 + 1 :] += 5.0

    # Strictly causal (lookahead_steps=0): zero change at t <= t0
    causal_m = STObsNet(STObsNetConfig(d_model=32, n_heads=4, n_blocks=2, dropout=0.0, lookahead_steps=0))
    causal_m.eval()
    with torch.no_grad():
        h_a, u_a = causal_m.encode_backbone(xp, xe, xg, alive)
        h_b, u_b = causal_m.encode_backbone(xp_fut, xe_fut, xg_fut, alive)
    assert torch.allclose(h_a[:, : t0 + 1], h_b[:, : t0 + 1], atol=0.0)
    assert torch.allclose(u_a[:, : t0 + 1], u_b[:, : t0 + 1], atol=0.0)

    # Lookahead ablation (lookahead_steps=4): outputs at t0 DO react to future t0+1..t0+4
    la_m = STObsNet(STObsNetConfig(d_model=32, n_heads=4, n_blocks=2, dropout=0.0, lookahead_steps=4))
    la_m.eval()
    with torch.no_grad():
        _, u_la_a = la_m.encode_backbone(xp, xe, xg, alive)
        _, u_la_b = la_m.encode_backbone(xp_fut, xe_fut, xg_fut, alive)
    assert not torch.allclose(u_la_a[:, t0], u_la_b[:, t0], atol=1e-5)


def test_st_obsnet_map_spatial_invariants() -> None:
    """Verify permutation equivariance, strict causality, and zero-shot fallback of MapSpatialEncoder."""
    torch.manual_seed(7)
    model = STObsNet(
        STObsNetConfig(
            d_model=32,
            n_heads=4,
            n_blocks=2,
            dropout=0.0,
            lookahead_steps=0,
            use_map_spatial=True,
            map_spatial_dropout=0.0,
        )
    )
    assert model.map_spatial is not None
    # Simulate a model whose spatial branch was trained ONLY on map_id=1 (de_mirage)
    model.map_spatial.trained_map_mask[1] = True
    model.eval()

    B, T = 2, 16
    xp = torch.randn(B, T, 10, len(PLAYER_FEATURES))
    xe = torch.randn(B, T, 10, 10, len(EDGE_FEATURES))
    xg = torch.randn(B, T, len(GLOBAL_FEATURES))
    alive = torch.ones(B, T, 10, dtype=torch.bool)
    alive[:, 10:, 4] = False
    map_pos = torch.randn(B, T, 10, 3).clamp(-1.0, 1.0)
    map_id_seen = torch.tensor([1, 1], dtype=torch.long)

    # 1. Permutation equivariance with map_pos enabled
    perm = torch.tensor([3, 8, 1, 9, 0, 6, 2, 7, 4, 5], dtype=torch.long)
    with torch.no_grad():
        _, u1 = model.encode_backbone(xp, xe, xg, alive, map_pos=map_pos, map_id=map_id_seen)
        _, u2 = model.encode_backbone(
            xp[:, :, perm, :],
            xe[:, :, perm, :][:, :, :, perm, :],
            xg,
            alive[:, :, perm],
            map_pos=map_pos[:, :, perm, :],
            map_id=map_id_seen,
        )
    assert torch.allclose(u1[:, :, perm], u2, atol=1e-4)

    # 2. Strict causality when map_pos changes only in the future (t > t0)
    t0 = 7
    map_pos_fut = map_pos.clone()
    map_pos_fut[:, t0 + 1 :] += 0.9
    with torch.no_grad():
        h_a, u_a = model.encode_backbone(xp, xe, xg, alive, map_pos=map_pos, map_id=map_id_seen)
        h_b, u_b = model.encode_backbone(xp, xe, xg, alive, map_pos=map_pos_fut, map_id=map_id_seen)
    assert torch.allclose(h_a[:, : t0 + 1], h_b[:, : t0 + 1], atol=0.0)
    assert torch.allclose(u_a[:, : t0 + 1], u_b[:, : t0 + 1], atol=0.0)
    # Seen map DOES respond to spatial coordinates
    assert not torch.allclose(u_a[:, t0 + 1 :], u_b[:, t0 + 1 :], atol=1e-5)

    # 3. Zero-shot fallback: unknown map_id=0 AND unseen vocab map_id=2 both zero out spatial residual
    with torch.no_grad():
        _, u_no_spatial = model.encode_backbone(xp, xe, xg, alive, map_pos=None, map_id=None)
        _, u_unk = model.encode_backbone(
            xp, xe, xg, alive, map_pos=map_pos, map_id=torch.tensor([0, 0], dtype=torch.long)
        )
        _, u_unseen = model.encode_backbone(
            xp, xe, xg, alive, map_pos=map_pos_fut, map_id=torch.tensor([2, 2], dtype=torch.long)
        )
    assert torch.allclose(u_no_spatial, u_unk, atol=1e-6)
    assert torch.allclose(u_no_spatial, u_unseen, atol=1e-6)


def test_end_to_end_baselines_lgbm_and_st_obsnet(tmp_path: Path) -> None:
    train_rounds = [_make_synthetic_round(i, i + 1, T=80) for i in range(6)]
    val_rounds = [_make_synthetic_round(100 + i, i + 1, T=80) for i in range(2)]

    norm = NormStats(
        player_mean=np.zeros(len(PLAYER_FEATURES), dtype=np.float32),
        player_std=np.ones(len(PLAYER_FEATURES), dtype=np.float32),
        edge_mean=np.zeros(len(EDGE_FEATURES), dtype=np.float32),
        edge_std=np.ones(len(EDGE_FEATURES), dtype=np.float32),
        global_mean=np.zeros(len(GLOBAL_FEATURES), dtype=np.float32),
        global_std=np.ones(len(GLOBAL_FEATURES), dtype=np.float32),
    )

    # 1. Baselines
    ad_preds = [predict_auto_director_baseline(s) for s in val_rounds]
    h_preds = [predict_heuristic_observer(s)[0] for s in val_rounds]
    rep_ad = evaluate_predictions("auto_dir", val_rounds, ad_preds)
    rep_h = evaluate_predictions("heuristic", val_rounds, h_preds)
    assert rep_ad.dead_frame_rate == 0.0
    assert rep_h.dead_frame_rate == 0.0

    # 2. Factorized LightGBM
    lgbm_m = train_lgbm_observer(train_rounds, val_rounds, n_estimators=40, min_child_samples=5)
    lgbm_preds, lgbm_u, lgbm_s = [], [], []
    for s in val_rounds:
        p, u, sl = lgbm_m.predict_round_closed_loop(s)
        lgbm_preds.append(p)
        lgbm_u.append(u)
        lgbm_s.append(sl)
    rep_lgbm = evaluate_predictions("lgbm", val_rounds, lgbm_preds, intrinsic_logits_by_round=lgbm_u, policy_logits_by_round=lgbm_s)
    assert rep_lgbm.dead_frame_rate == 0.0
    assert rep_lgbm.exact_match_acc >= 0.70

    # 3. ST-ObsNet (runs on CUDA automatically if available, else CPU)
    cfg = TrainConfig(
        d_model=32,
        n_heads=4,
        n_blocks=1,
        epochs=6,
        batch_size=3,
        lr=3e-3,
        scheduled_sampling_start_epoch=3,
        early_stop_patience=6,
    )
    model, summary = train_st_obsnet(train_rounds, val_rounds, norm, tmp_path / "nn_run", cfg=cfg)
    assert (tmp_path / "nn_run" / "st_obsnet.pt").exists()

    nn_preds, nn_u, nn_s = [], [], []
    for s in val_rounds:
        p, u, sl = rollout_st_obsnet(
            model, s, norm, device=summary["device"], stay_scale=summary["best_stay_scale"]
        )
        nn_preds.append(p)
        nn_u.append(u)
        nn_s.append(sl)
    rep_nn = evaluate_predictions("st_obsnet", val_rounds, nn_preds, intrinsic_logits_by_round=nn_u, policy_logits_by_round=nn_s)
    assert rep_nn.dead_frame_rate == 0.0
    assert rep_nn.exact_match_acc >= 0.60

    # 4. Visualization smoke test
    out_png = plot_round_observer_comparison(
        val_rounds[0],
        {"Heuristic": h_preds[0], "LightGBM": lgbm_preds[0], "ST-ObsNet": nn_preds[0]},
        tmp_path / "timeline.png",
    )
    assert out_png.exists() and out_png.stat().st_size > 1000
