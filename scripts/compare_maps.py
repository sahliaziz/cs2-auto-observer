#!/usr/bin/env python3
"""Controlled 3-map benchmark: Per-Map Specialist vs. Multi-Map Shared vs. Map-Conditioned Spatial.

Runs two strictly leakage-free closed-loop evaluation protocols across aligned CS2 matches:
  - Protocol A (Within-Map 3-Fold OOF CV): Every round of every map is evaluated strictly
    out-of-fold, comparing Per-Map models vs. Multi-Map Shared (agnostic & +map_spatial)
    vs. Factorized LightGBM vs. Heuristic & Valve hltv_chase.
  - Protocol B (Leave-One-Map-Out Zero-Shot): Trains on 2 maps (and 1 map) and evaluates
    zero-shot on all rounds of the completely unseen 3rd map.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from auto_observer.dataset.builder import (
    NormStats,
    RoundSample,
    _fit_norm_stats,
    compute_switch_flags,
    rasterize_intervals_to_ticks,
)
from auto_observer.eval.metrics import EvaluationReport, evaluate_predictions
from auto_observer.models.baselines import (
    predict_auto_director_baseline,
    predict_heuristic_observer,
)
from auto_observer.models.decode import rollout_st_obsnet
from auto_observer.models.lgbm_observer import train_lgbm_observer
from auto_observer.train.trainer import TrainConfig, train_st_obsnet


def load_aligned_match_samples(
    match_id: str,
    features_dir: Path,
    labels_parquet: Path,
    allowed_qa_statuses: tuple[str, ...] = ("passed",),
) -> list[RoundSample]:
    """Load all QA-approved rounds from one aligned match into RoundSample objects."""
    labels_df = pl.read_parquet(labels_parquet)
    if "qa_status" in labels_df.columns and allowed_qa_statuses:
        labels_df = labels_df.filter(pl.col("qa_status").is_in(list(allowed_qa_statuses)))

    samples: list[RoundSample] = []
    for npz_p in sorted(features_dir.glob("round_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        rnum = int(d["round_num"])
        r_iv = labels_df.filter(pl.col("round_num") == rnum)
        if r_iv.height == 0:
            continue

        ticks = d["ticks"].astype(np.int32)
        steamids = d["player_steamids"].astype(np.uint64)
        is_alive = d["is_alive"].astype(np.bool_)

        y, cam, conf = rasterize_intervals_to_ticks(r_iv, ticks, steamids)
        T = ticks.shape[0]
        loss_mask = np.zeros(T, dtype=np.bool_)
        for t in range(T):
            if cam[t] == 2 and 0 <= y[t] < 10 and is_alive[t, y[t]]:
                loss_mask[t] = True
        if int(loss_mask.sum()) < 8:
            continue

        sw = compute_switch_flags(y, loss_mask)
        samples.append(
            RoundSample(
                match_id=match_id,
                map_name=str(d["map_name"].item()),
                round_num=rnum,
                split="all",
                tick_rate=float(d["tick_rate"].item()),
                sample_every_ticks=int(d["sample_every_ticks"].item()),
                freeze_end_tick=int(d["freeze_end_tick"].item()),
                end_tick=int(d["end_tick"].item()),
                bomb_plant_tick=int(d["bomb_plant_tick"].item()),
                ticks=ticks,
                player_steamids=steamids,
                player_names=[str(x) for x in d["player_names"].tolist()],
                X_player=d["X_player"].astype(np.float32),
                X_edge=d["X_edge"].astype(np.float32),
                X_global=d["X_global"].astype(np.float32),
                is_alive=is_alive,
                time_since_death=d["time_since_death"].astype(np.float32),
                positions=d["positions"].astype(np.float32),
                kill_events=d["kill_events"].astype(np.int32),
                damage_events=d["damage_events"].astype(np.int32),
                auto_director_target=d["auto_director_target"].astype(np.int8),
                y=y,
                camera_state=cam,
                label_confidence=conf,
                loss_mask=loss_mask,
                is_switch=sw,
            )
        )
    samples.sort(key=lambda s: s.round_num)
    return samples


def _eval_st_obsnet(
    train_s: list[RoundSample],
    val_s: list[RoundSample],
    test_s: list[RoundSample],
    run_dir: Path,
    *,
    use_map_spatial: bool,
    map_spatial_dropout: float,
    epochs: int,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict]:
    norm: NormStats = _fit_norm_stats(train_s)
    cfg = TrainConfig(
        d_model=128,
        n_heads=4,
        n_blocks=2,
        dropout=0.15,
        lookahead_steps=0,
        use_map_spatial=use_map_spatial,
        map_spatial_dropout=map_spatial_dropout,
        seed=seed,
        epochs=epochs,
        batch_size=8,
        lr=1e-3,
        weight_decay=1e-2,
        early_stop_patience=max(8, epochs // 3),
    )
    model, summary = train_st_obsnet(train_s, val_s, norm, run_dir, cfg=cfg)
    preds, u_list, s_list = [], [], []
    for sample in test_s:
        p, u, sl = rollout_st_obsnet(
            model,
            sample,
            norm,
            device=summary["device"],
            stay_scale=float(summary["best_stay_scale"]),
        )
        preds.append(p)
        u_list.append(u)
        s_list.append(sl)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, u_list, s_list, summary


def _eval_lgbm(
    train_s: list[RoundSample],
    val_s: list[RoundSample],
    test_s: list[RoundSample],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    model = train_lgbm_observer(train_s, val_s)
    preds, u_list, s_list = [], [], []
    for sample in test_s:
        p, u, sl = model.predict_round_closed_loop(sample)
        preds.append(p)
        u_list.append(u)
        s_list.append(sl)
    return preds, u_list, s_list


def _split_train_val_interleaved(samples: list[RoundSample], val_every: int = 5) -> tuple[list[RoundSample], list[RoundSample]]:
    """Deterministic half-balanced train/val split (~80/20)."""
    val_s, train_s = [], []
    for i, s in enumerate(samples):
        if i % val_every == 2:
            val_s.append(s)
        else:
            train_s.append(s)
    if not val_s and len(train_s) >= 2:
        val_s.append(train_s.pop())
    return train_s, val_s


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val * 100:5.1f}%" if val is not None else "   —  "


def _format_report_row(label: str, rep: EvaluationReport) -> str:
    return (
        f"| {label:<34} | {rep.exact_match_acc*100:5.1f}% | {_fmt_opt_pct(rep.intrinsic_top3_acc)} "
        f"| {_fmt_opt_pct(rep.switch_moment_top3_acc)} | {rep.kcr_killer_pov*100:5.1f}% "
        f"| {rep.kcr_duel_pov*100:5.1f}% | {rep.dcr_any_pov*100:5.1f}% "
        f"| {rep.switches_per_min:5.1f} | {rep.median_dwell_s:4.2f}s | {rep.dead_frame_rate*100:4.1f}% |"
    )


def _format_human_row(rep: EvaluationReport) -> str:
    return (
        f"| {'Human Broadcast Observer (ref)':<34} | 100.0% |    —   "
        f"|    —   | {rep.human_kcr_killer_pov*100:5.1f}% "
        f"| {rep.human_kcr_duel_pov*100:5.1f}% |    —   "
        f"| {rep.human_switches_per_min:5.1f} | {rep.human_median_dwell_s:4.2f}s |  0.0% |"
    )


def _table_header() -> list[str]:
    return [
        "| Model | Acc | Top-3 | Sw-Top3 | KCR-Kill | KCR-Duel | DCR | Sw/m | Dwell | Dead |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]


def run_protocol_a(
    by_map: dict[str, list[RoundSample]],
    out_dir: Path,
    *,
    n_folds: int = 3,
    epochs: int = 30,
    seed: int = 42,
) -> dict:
    """Protocol A: Within-Map K-fold OOF CV comparing Per-Map vs. Multi-Map models."""
    model_names = [
        "Valve Auto-Director",
        "Heuristic Observer",
        "Per-Map LightGBM",
        "Multi-Map LightGBM",
        "Per-Map ST-ObsNet (agnostic)",
        "Per-Map ST-ObsNet (+spatial)",
        "Multi-Map ST-ObsNet (agnostic)",
        "Multi-Map ST-ObsNet (+spatial)",
    ]
    oof_samples: dict[str, list[RoundSample]] = {m: [] for m in model_names}
    oof_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    oof_u: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    oof_s: dict[str, list[np.ndarray]] = {m: [] for m in model_names}

    maps = sorted(by_map.keys())
    for fold in range(n_folds):
        t0 = time.time()
        print(f"\n[Protocol A] Fold {fold + 1}/{n_folds} ...", flush=True)
        train_all: list[RoundSample] = []
        val_all: list[RoundSample] = []
        test_all: list[RoundSample] = []
        per_map_splits: dict[str, tuple[list[RoundSample], list[RoundSample], list[RoundSample]]] = {}

        for m in maps:
            rounds = by_map[m]
            test_m = [s for i, s in enumerate(rounds) if i % n_folds == fold]
            rem_m = [s for i, s in enumerate(rounds) if i % n_folds != fold]
            train_m, val_m = _split_train_val_interleaved(rem_m, val_every=5)
            per_map_splits[m] = (train_m, val_m, test_m)
            train_all.extend(train_m)
            val_all.extend(val_m)
            test_all.extend(test_m)

        # Baselines (no training)
        for s in test_all:
            oof_samples["Valve Auto-Director"].append(s)
            oof_preds["Valve Auto-Director"].append(predict_auto_director_baseline(s))
            hp, hu, hs = predict_heuristic_observer(s)
            oof_samples["Heuristic Observer"].append(s)
            oof_preds["Heuristic Observer"].append(hp)
            oof_u["Heuristic Observer"].append(hu)
            oof_s["Heuristic Observer"].append(hs)

        # Per-Map models
        for m in maps:
            tr_m, va_m, te_m = per_map_splits[m]
            p, u, sl = _eval_lgbm(tr_m, va_m, te_m)
            oof_samples["Per-Map LightGBM"].extend(te_m)
            oof_preds["Per-Map LightGBM"].extend(p)
            oof_u["Per-Map LightGBM"].extend(u)
            oof_s["Per-Map LightGBM"].extend(sl)

            p, u, sl, _ = _eval_st_obsnet(
                tr_m,
                va_m,
                te_m,
                out_dir / "proto_a" / f"fold{fold}_permap_agn_{m}",
                use_map_spatial=False,
                map_spatial_dropout=0.0,
                epochs=epochs,
                seed=seed + fold,
            )
            oof_samples["Per-Map ST-ObsNet (agnostic)"].extend(te_m)
            oof_preds["Per-Map ST-ObsNet (agnostic)"].extend(p)
            oof_u["Per-Map ST-ObsNet (agnostic)"].extend(u)
            oof_s["Per-Map ST-ObsNet (agnostic)"].extend(sl)

            p, u, sl, _ = _eval_st_obsnet(
                tr_m,
                va_m,
                te_m,
                out_dir / "proto_a" / f"fold{fold}_permap_spa_{m}",
                use_map_spatial=True,
                map_spatial_dropout=0.15,
                epochs=epochs,
                seed=seed + fold,
            )
            oof_samples["Per-Map ST-ObsNet (+spatial)"].extend(te_m)
            oof_preds["Per-Map ST-ObsNet (+spatial)"].extend(p)
            oof_u["Per-Map ST-ObsNet (+spatial)"].extend(u)
            oof_s["Per-Map ST-ObsNet (+spatial)"].extend(sl)

        # Multi-Map shared models
        p, u, sl = _eval_lgbm(train_all, val_all, test_all)
        oof_samples["Multi-Map LightGBM"].extend(test_all)
        oof_preds["Multi-Map LightGBM"].extend(p)
        oof_u["Multi-Map LightGBM"].extend(u)
        oof_s["Multi-Map LightGBM"].extend(sl)

        p, u, sl, _ = _eval_st_obsnet(
            train_all,
            val_all,
            test_all,
            out_dir / "proto_a" / f"fold{fold}_multimap_agn",
            use_map_spatial=False,
            map_spatial_dropout=0.0,
            epochs=epochs,
            seed=seed + fold,
        )
        oof_samples["Multi-Map ST-ObsNet (agnostic)"].extend(test_all)
        oof_preds["Multi-Map ST-ObsNet (agnostic)"].extend(p)
        oof_u["Multi-Map ST-ObsNet (agnostic)"].extend(u)
        oof_s["Multi-Map ST-ObsNet (agnostic)"].extend(sl)

        p, u, sl, _ = _eval_st_obsnet(
            train_all,
            val_all,
            test_all,
            out_dir / "proto_a" / f"fold{fold}_multimap_spa",
            use_map_spatial=True,
            map_spatial_dropout=0.35,
            epochs=epochs,
            seed=seed + fold,
        )
        oof_samples["Multi-Map ST-ObsNet (+spatial)"].extend(test_all)
        oof_preds["Multi-Map ST-ObsNet (+spatial)"].extend(p)
        oof_u["Multi-Map ST-ObsNet (+spatial)"].extend(u)
        oof_s["Multi-Map ST-ObsNet (+spatial)"].extend(sl)

        print(f"  Fold {fold + 1} finished in {time.time() - t0:.1f}s", flush=True)

    # Aggregate overall & per-map OOF metrics
    overall: dict[str, dict] = {}
    per_map_metrics: dict[str, dict[str, dict]] = {m: {} for m in maps}
    for name in model_names:
        has_logits = len(oof_u[name]) == len(oof_samples[name])
        rep = evaluate_predictions(
            name,
            oof_samples[name],
            oof_preds[name],
            intrinsic_logits_by_round=oof_u[name] if has_logits else None,
            policy_logits_by_round=oof_s[name] if has_logits else None,
        )
        overall[name] = asdict(rep)
        for m in maps:
            idxs = [i for i, s in enumerate(oof_samples[name]) if s.map_name == m]
            rep_m = evaluate_predictions(
                f"{name} [{m}]",
                [oof_samples[name][i] for i in idxs],
                [oof_preds[name][i] for i in idxs],
                intrinsic_logits_by_round=[oof_u[name][i] for i in idxs] if has_logits else None,
                policy_logits_by_round=[oof_s[name][i] for i in idxs] if has_logits else None,
            )
            per_map_metrics[m][name] = asdict(rep_m)

    return {"overall": overall, "per_map": per_map_metrics}


def run_protocol_b(
    by_map: dict[str, list[RoundSample]],
    out_dir: Path,
    *,
    epochs: int = 30,
    seed: int = 42,
) -> dict:
    """Protocol B: Leave-One-Map-Out zero-shot transfer to a completely unseen map."""
    maps = sorted(by_map.keys())
    model_names = [
        "Valve Auto-Director",
        "Heuristic Observer",
        "Single-Map (1->1) ST-ObsNet",
        "Multi-Map (2->1) LightGBM",
        "Multi-Map (2->1) ST-ObsNet (agn)",
        "Multi-Map (2->1) ST-ObsNet (+spa)",
    ]
    all_samples: dict[str, list[RoundSample]] = {m: [] for m in model_names}
    all_preds: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    all_u: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    all_s: dict[str, list[np.ndarray]] = {m: [] for m in model_names}

    # Pre-train 1-map models once per source map to test 1->1 transfer cleanly
    single_map_models: dict[str, tuple] = {}
    for src_m in maps:
        tr_s, va_s = _split_train_val_interleaved(by_map[src_m], val_every=5)
        norm_s = _fit_norm_stats(tr_s)
        cfg = TrainConfig(
            d_model=128,
            n_heads=4,
            n_blocks=2,
            dropout=0.15,
            lookahead_steps=0,
            use_map_spatial=False,
            seed=seed,
            epochs=epochs,
            batch_size=8,
            lr=1e-3,
            weight_decay=1e-2,
            early_stop_patience=max(8, epochs // 3),
        )
        m_net, m_sum = train_st_obsnet(tr_s, va_s, norm_s, out_dir / "proto_b" / f"src1_{src_m}", cfg=cfg)
        single_map_models[src_m] = (m_net, norm_s, m_sum)

    for target_m in maps:
        t0 = time.time()
        print(f"\n[Protocol B] Zero-shot target map: {target_m} ...", flush=True)
        test_s = by_map[target_m]
        src_maps = [m for m in maps if m != target_m]
        train_2, val_2 = [], []
        for sm in src_maps:
            tr_m, va_m = _split_train_val_interleaved(by_map[sm], val_every=5)
            train_2.extend(tr_m)
            val_2.extend(va_m)

        # Baselines
        for s in test_s:
            all_samples["Valve Auto-Director"].append(s)
            all_preds["Valve Auto-Director"].append(predict_auto_director_baseline(s))
            hp, hu, hs = predict_heuristic_observer(s)
            all_samples["Heuristic Observer"].append(s)
            all_preds["Heuristic Observer"].append(hp)
            all_u["Heuristic Observer"].append(hu)
            all_s["Heuristic Observer"].append(hs)

        # Single-Map (1->1) pooled over both single-map source models
        for sm in src_maps:
            m_net, norm_s, m_sum = single_map_models[sm]
            for s in test_s:
                p, u, sl = rollout_st_obsnet(
                    m_net, s, norm_s, device=m_sum["device"], stay_scale=float(m_sum["best_stay_scale"])
                )
                all_samples["Single-Map (1->1) ST-ObsNet"].append(s)
                all_preds["Single-Map (1->1) ST-ObsNet"].append(p)
                all_u["Single-Map (1->1) ST-ObsNet"].append(u)
                all_s["Single-Map (1->1) ST-ObsNet"].append(sl)

        # Multi-Map (2->1) LightGBM
        p, u, sl = _eval_lgbm(train_2, val_2, test_s)
        all_samples["Multi-Map (2->1) LightGBM"].extend(test_s)
        all_preds["Multi-Map (2->1) LightGBM"].extend(p)
        all_u["Multi-Map (2->1) LightGBM"].extend(u)
        all_s["Multi-Map (2->1) LightGBM"].extend(sl)

        # Multi-Map (2->1) ST-ObsNet (map-agnostic)
        p, u, sl, _ = _eval_st_obsnet(
            train_2,
            val_2,
            test_s,
            out_dir / "proto_b" / f"lomo_agn_{target_m}",
            use_map_spatial=False,
            map_spatial_dropout=0.0,
            epochs=epochs,
            seed=seed,
        )
        all_samples["Multi-Map (2->1) ST-ObsNet (agn)"].extend(test_s)
        all_preds["Multi-Map (2->1) ST-ObsNet (agn)"].extend(p)
        all_u["Multi-Map (2->1) ST-ObsNet (agn)"].extend(u)
        all_s["Multi-Map (2->1) ST-ObsNet (agn)"].extend(sl)

        # Multi-Map (2->1) ST-ObsNet (+spatial with automatic unseen-map zero-out fallback)
        p, u, sl, _ = _eval_st_obsnet(
            train_2,
            val_2,
            test_s,
            out_dir / "proto_b" / f"lomo_spa_{target_m}",
            use_map_spatial=True,
            map_spatial_dropout=0.35,
            epochs=epochs,
            seed=seed,
        )
        all_samples["Multi-Map (2->1) ST-ObsNet (+spa)"].extend(test_s)
        all_preds["Multi-Map (2->1) ST-ObsNet (+spa)"].extend(p)
        all_u["Multi-Map (2->1) ST-ObsNet (+spa)"].extend(u)
        all_s["Multi-Map (2->1) ST-ObsNet (+spa)"].extend(sl)

        print(f"  Target {target_m} finished in {time.time() - t0:.1f}s", flush=True)

    overall: dict[str, dict] = {}
    per_target: dict[str, dict[str, dict]] = {m: {} for m in maps}
    for name in model_names:
        has_logits = len(all_u[name]) == len(all_samples[name])
        rep = evaluate_predictions(
            name,
            all_samples[name],
            all_preds[name],
            intrinsic_logits_by_round=all_u[name] if has_logits else None,
            policy_logits_by_round=all_s[name] if has_logits else None,
        )
        overall[name] = asdict(rep)
        for m in maps:
            idxs = [i for i, s in enumerate(all_samples[name]) if s.map_name == m]
            rep_m = evaluate_predictions(
                f"{name} -> {m}",
                [all_samples[name][i] for i in idxs],
                [all_preds[name][i] for i in idxs],
                intrinsic_logits_by_round=[all_u[name][i] for i in idxs] if has_logits else None,
                policy_logits_by_round=[all_s[name][i] for i in idxs] if has_logits else None,
            )
            per_target[m][name] = asdict(rep_m)

    return {"overall": overall, "per_target": per_target}


def _append_table(lines: list[str], metrics_dict: dict[str, dict]) -> None:
    lines.extend(_table_header())
    first_rep = None
    for name, d in metrics_dict.items():
        rep = EvaluationReport(**d)
        if first_rep is None:
            first_rep = rep
        lines.append(_format_report_row(name, rep))
    if first_rep is not None:
        lines.append(_format_human_row(first_rep))
    lines.append("")


def _build_markdown_report(by_map: dict[str, list[RoundSample]], proto_a: dict, proto_b: dict) -> str:
    lines: list[str] = ["# 3-Map Comparison: Per-Map vs. Multi-Map Observer AI", ""]
    lines.append("## Dataset Coverage")
    for m, rs in sorted(by_map.items()):
        kills = sum(int(s.kill_events.shape[0]) for s in rs)
        valid_steps = sum(int(s.loss_mask.sum()) for s in rs)
        lines.append(
            f"- **`{m}`**: {len(rs)} QA-approved rounds, {kills} kills, {valid_steps} valid 4 Hz frames ({valid_steps*0.25/60:.1f} min)"
        )
    lines.append("")

    # Protocol A Overall
    lines.append("## Protocol A — Within-Map 3-Fold Out-of-Fold CV (All 3 Maps Pooled)")
    lines.append("")
    _append_table(lines, proto_a["overall"])

    for m, m_dict in sorted(proto_a["per_map"].items()):
        lines.append(f"### Protocol A Breakdown — `{m}`")
        lines.append("")
        _append_table(lines, m_dict)

    # Protocol B Overall
    lines.append("## Protocol B — Zero-Shot Leave-One-Map-Out (Unseen Map Generalization)")
    lines.append("")
    _append_table(lines, proto_b["overall"])

    for m, m_dict in sorted(proto_b["per_target"].items()):
        lines.append(f"### Protocol B Zero-Shot Target — `{m}`")
        lines.append("")
        _append_table(lines, m_dict)

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare per-map vs multi-map CS2 observer models.")
    ap.add_argument(
        "--matches",
        nargs="+",
        default=[
            "furia_vs_falcons_m1_mirage",
            "furia_vs_falcons_m2_anubis",
            "furia_vs_falcons_m3_inferno",
        ],
    )
    ap.add_argument("--features-root", type=Path, default=Path("data/features"))
    ap.add_argument("--aligned-root", type=Path, default=Path("data/aligned"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/map_comparison"))
    ap.add_argument("--qa", type=str, default="passed", help="Comma-separated allowed QA statuses.")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    qa_statuses = tuple(s.strip() for s in args.qa.split(",") if s.strip())
    by_map: dict[str, list[RoundSample]] = {}
    for mid in args.matches:
        samples = load_aligned_match_samples(
            mid,
            args.features_root / mid,
            args.aligned_root / mid / "labels.parquet",
            allowed_qa_statuses=qa_statuses,
        )
        if not samples:
            raise SystemExit(f"No QA-approved rounds found for {mid}")
        mname = samples[0].map_name
        by_map.setdefault(mname, []).extend(samples)
        print(f"Loaded {mid} ({mname}): {len(samples)} rounds", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    proto_a = run_protocol_a(by_map, args.out_dir, n_folds=args.folds, epochs=args.epochs, seed=args.seed)
    proto_b = run_protocol_b(by_map, args.out_dir, epochs=args.epochs, seed=args.seed)

    results = {"protocol_a": proto_a, "protocol_b": proto_b}
    (args.out_dir / "comparison_results.json").write_text(json.dumps(results, indent=2))
    md = _build_markdown_report(by_map, proto_a, proto_b)
    (args.out_dir / "comparison_report.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
