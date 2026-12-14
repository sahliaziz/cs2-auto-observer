"""Typer CLI for the CS2 Auto-Observer VOD alignment, dataset, and model pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import typer
import yaml
from rich import print as rprint
from rich.table import Table

from auto_observer.align.qa import align_match_vod_to_demo
from auto_observer.dataset.builder import (
    build_dataset,
    load_dataset_split,
    load_norm_stats,
)
from auto_observer.demo.assets import load_map_assets
from auto_observer.eval.metrics import evaluate_predictions
from auto_observer.eval.visualize import plot_radar_snapshot, plot_round_observer_comparison
from auto_observer.features.builder import extract_and_save_demo_features
from auto_observer.models.baselines import (
    predict_auto_director_baseline,
    predict_heuristic_observer,
)
from auto_observer.models.decode import calibrate_stay_scale, rollout_st_obsnet
from auto_observer.models.lgbm_observer import FactorizedLGBMObserver, train_lgbm_observer
from auto_observer.models.st_obsnet import STObsNet, STObsNetConfig
from auto_observer.train.trainer import TrainConfig, train_st_obsnet
from auto_observer.vod.calibrate import calibrate_hud_on_vod
from auto_observer.vod.hud_profile import load_hud_profile
from auto_observer.vod.ingest import download_vod_slice, load_manifest

app = typer.Typer(help="CS2 Auto-Observer: VOD-to-demo alignment, dataset, and observer AI training.")


@app.command("fetch-vod")
def cmd_fetch_vod(
    manifest: Path = typer.Argument(..., help="Match manifest YAML."),
    out_dir: Path = typer.Option(Path("data/raw/vods"), help="Destination VOD directory."),
    force: bool = typer.Option(False, help="Re-download even if file exists."),
) -> None:
    """Download a match VOD slice via yt-dlp."""
    m = load_manifest(manifest)
    path = download_vod_slice(m, out_dir, force=force)
    rprint(f"[green]VOD ready:[/green] {path}")


@app.command("calibrate-hud")
def cmd_calibrate_hud(
    vod: Path = typer.Argument(..., help="Local VOD video path."),
    hud_yaml: Path = typer.Argument(..., help="HUD profile YAML."),
    time_sec: float = typer.Option(..., "--time-sec", help="Live round timestamp in seconds."),
    out: Path = typer.Option(Path("data/calibration"), "--out", help="Output directory."),
    width: int = typer.Option(1280, help="Decode width."),
) -> None:
    """Render HUD ROI overlays and OCR diagnostics on a single live VOD frame."""
    profile = load_hud_profile(hud_yaml)
    report = calibrate_hud_on_vod(vod, profile, time_sec, out, target_width=width)
    rprint(json.dumps(report, indent=2))


@app.command("extract-features")
def cmd_extract_features(
    demo: Path = typer.Argument(..., help="CS2 .dem file path."),
    out: Path = typer.Option(..., "--out", help="Output feature directory."),
    match_id: str | None = typer.Option(None, help="Match identifier (defaults to demo stem)."),
    every: int = typer.Option(16, help="Snapshot stride in ticks (16 = 4 Hz on 64-tick demos)."),
    no_map_assets: bool = typer.Option(False, help="Skip awpy NavMesh/VisibilityChecker."),
) -> None:
    """Extract strictly causal map-agnostic 4 Hz node/edge/global tensors from a `.dem`."""
    meta = extract_and_save_demo_features(
        demo,
        out,
        match_id=match_id,
        sample_every_ticks=every,
        use_map_assets=not no_map_assets,
    )
    rprint(f"[green]Saved features metadata:[/green] {meta}")


@app.command("align-match")
def cmd_align_match(
    manifest: Path = typer.Argument(..., help="Match manifest YAML."),
    out: Path = typer.Option(..., "--out", help="Output directory for aligned labels & QA."),
    vod_dir: Path = typer.Option(Path("data/raw/vods"), help="Directory for downloaded VOD slices."),
    fine_fps: float = typer.Option(8.0, help="Extraction FPS inside anchored rounds."),
    save_all_plots: bool = typer.Option(False, help="Save QA plots for every round."),
) -> None:
    """Run full 4-pass VOD extraction, per-round sync, and automated QA for a match."""
    summary = align_match_vod_to_demo(
        manifest,
        out,
        vod_download_dir=vod_dir,
        fine_fps=fine_fps,
        save_all_qa_plots=save_all_plots,
    )
    rprint(json.dumps(summary["qa_counts"], indent=2))
    rprint(f"[green]Alignment complete:[/green] {out / 'labels.parquet'}")


@app.command("build-dataset")
def cmd_build_dataset(
    pairs_json: Path = typer.Argument(
        ..., help="JSON list of {match_id, features_dir, labels_parquet} entries."
    ),
    out: Path = typer.Option(Path("data/dataset"), "--out", help="Output dataset directory."),
    include_review: bool = typer.Option(False, help="Include QA 'review' rounds in addition to 'passed'."),
    seed: int = typer.Option(42, help="Split RNG seed."),
) -> None:
    """Join QA-passed aligned labels with 4 Hz features into a match-split dataset."""
    raw = json.loads(pairs_json.read_text())
    pairs = [(r["match_id"], Path(r["features_dir"]), Path(r["labels_parquet"])) for r in raw]
    qa_allowed = ("passed", "review") if include_review else ("passed",)
    meta_path = build_dataset(pairs, out, allowed_qa_statuses=qa_allowed, seed=seed)
    rprint(f"[green]Dataset built:[/green] {meta_path}")


@app.command("train-lgbm")
def cmd_train_lgbm(
    dataset_dir: Path = typer.Argument(..., help="Built dataset directory."),
    out: Path = typer.Option(Path("runs/lgbm"), "--out", help="Output run directory."),
    config: Path = typer.Option(Path("configs/train_default.yaml"), help="Training config YAML."),
) -> None:
    """Train and evaluate the two-stage Factorized LightGBM observer."""
    cfg = yaml.safe_load(config.read_text()) if config.exists() else {}
    lcfg = cfg.get("lgbm", {})
    tr = load_dataset_split(dataset_dir, "train")
    va = load_dataset_split(dataset_dir, "val")
    te = load_dataset_split(dataset_dir, "test") or va

    model = train_lgbm_observer(
        tr,
        va or None,
        n_estimators=int(lcfg.get("n_estimators", 400)),
        learning_rate=float(lcfg.get("learning_rate", 0.04)),
        num_leaves=int(lcfg.get("num_leaves", 31)),
        min_child_samples=int(lcfg.get("min_child_samples", 30)),
        switch_loss_weight=float(lcfg.get("switch_loss_weight", 8.0)),
        corrupt_prev_prob=float(lcfg.get("corrupt_prev_prob", 0.20)),
    )
    if va:
        best_scale, _ = calibrate_stay_scale(
            lambda s, stay_scale: model.predict_round_closed_loop(s, stay_scale=stay_scale),
            va,
        )
        model.stay_scale = best_scale

    model.save(out)
    preds, u_l, s_l = [], [], []
    for s in te:
        p, u, sl = model.predict_round_closed_loop(s)
        preds.append(p)
        u_l.append(u)
        s_l.append(sl)
    rep = evaluate_predictions("lgbm_test", te, preds, intrinsic_logits_by_round=u_l, policy_logits_by_round=s_l)
    (out / "test_report.json").write_text(json.dumps(rep.to_dict(), indent=2))
    rprint(json.dumps(rep.to_dict(), indent=2))


@app.command("train-nn")
def cmd_train_nn(
    dataset_dir: Path = typer.Argument(..., help="Built dataset directory."),
    out: Path = typer.Option(Path("runs/st_obsnet"), "--out", help="Output run directory."),
    config: Path = typer.Option(Path("configs/train_default.yaml"), help="Training config YAML."),
    lookahead_steps: int | None = typer.Option(None, help="Override lookahead_steps (0 = strictly causal)."),
    epochs: int | None = typer.Option(None, help="Override training epochs."),
    use_map_spatial: bool = typer.Option(False, "--use-map-spatial", help="Enable map-conditioned Fourier radar positional branch."),
) -> None:
    """Train ST-ObsNet with mixed precision + scheduled sampling on RTX 3050 / CPU."""
    raw = yaml.safe_load(config.read_text()) if config.exists() else {}
    mcfg = raw.get("model", {})
    tcfg = raw.get("training", {})
    dcfg = raw.get("decoding", {})

    train_cfg = TrainConfig(
        d_model=int(mcfg.get("d_model", 128)),
        n_heads=int(mcfg.get("n_heads", 4)),
        n_blocks=int(mcfg.get("n_blocks", 2)),
        dropout=float(mcfg.get("dropout", 0.15)),
        lookahead_steps=int(lookahead_steps if lookahead_steps is not None else mcfg.get("lookahead_steps", 0)),
        use_map_spatial=bool(use_map_spatial or mcfg.get("use_map_spatial", False)),
        map_spatial_dropout=float(mcfg.get("map_spatial_dropout", 0.35)),
        seed=int(tcfg.get("seed", 42)),
        epochs=int(epochs if epochs is not None else tcfg.get("epochs", 30)),
        batch_size=int(tcfg.get("batch_size", 8)),
        lr=float(tcfg.get("lr", 1e-3)),
        weight_decay=float(tcfg.get("weight_decay", 1e-2)),
        grad_clip=float(tcfg.get("grad_clip", 1.0)),
        use_amp=bool(tcfg.get("use_amp", True)),
        intrinsic_loss_weight=float(tcfg.get("intrinsic_loss_weight", 0.5)),
        switch_loss_weight=float(tcfg.get("switch_loss_weight", 8.0)),
        corrupt_prev_prob=float(tcfg.get("corrupt_prev_prob", 0.15)),
        scheduled_sampling_start_epoch=int(tcfg.get("scheduled_sampling_start_epoch", 5)),
        scheduled_sampling_max_prob=float(tcfg.get("scheduled_sampling_max_prob", 0.50)),
        permute_slots=bool(tcfg.get("permute_slots", True)),
        early_stop_patience=int(tcfg.get("early_stop_patience", 8)),
        min_dwell_steps=int(dcfg.get("min_dwell_steps", 3)),
    )

    tr = load_dataset_split(dataset_dir, "train")
    va = load_dataset_split(dataset_dir, "val")
    te = load_dataset_split(dataset_dir, "test") or va
    norm = load_norm_stats(dataset_dir)

    model, summary = train_st_obsnet(tr, va, norm, out, cfg=train_cfg)
    device = summary["device"]
    best_scale = float(summary["best_stay_scale"])

    preds, u_l, s_l = [], [], []
    for s in te:
        p, u, sl = rollout_st_obsnet(
            model, s, norm, device=device, stay_scale=best_scale, min_dwell_steps=train_cfg.min_dwell_steps
        )
        preds.append(p)
        u_l.append(u)
        s_l.append(sl)
    rep = evaluate_predictions("st_obsnet_test", te, preds, intrinsic_logits_by_round=u_l, policy_logits_by_round=s_l)
    (out / "test_report.json").write_text(json.dumps(rep.to_dict(), indent=2))
    rprint(json.dumps(rep.to_dict(), indent=2))


@app.command("evaluate")
def cmd_evaluate(
    dataset_dir: Path = typer.Argument(..., help="Built dataset directory."),
    out: Path = typer.Option(Path("runs/eval"), "--out", help="Output report & plots directory."),
    split: str = typer.Option("test", help="Split to evaluate (test | val)."),
    lgbm_run: Path | None = typer.Option(None, help="Trained LightGBM run directory."),
    nn_run: Path | None = typer.Option(None, help="Trained ST-ObsNet run directory."),
    plot_rounds: int = typer.Option(3, help="Number of rounds to render timeline/radar plots for."),
) -> None:
    """Compare Auto-Director, Heuristic, LightGBM, and ST-ObsNet in closed-loop mode."""
    samples = load_dataset_split(dataset_dir, split)
    if not samples:
        raise typer.BadParameter(f"No samples found in split '{split}' of {dataset_dir}")
    norm = load_norm_stats(dataset_dir)
    out.mkdir(parents=True, exist_ok=True)

    reports = []
    per_round_tracks: list[dict[str, list]] = [{} for _ in samples]

    # 1. Valve hltv_chase Auto-Director
    ad_preds = [predict_auto_director_baseline(s) for s in samples]
    reports.append(evaluate_predictions("valve_auto_director", samples, ad_preds))
    for i, p in enumerate(ad_preds):
        per_round_tracks[i]["Valve Auto-Director"] = p

    # 2. Domain Heuristic Observer
    h_preds, h_u = [], []
    for i, s in enumerate(samples):
        p, u = predict_heuristic_observer(s)
        h_preds.append(p)
        h_u.append(u)
        per_round_tracks[i]["Heuristic"] = p
    reports.append(evaluate_predictions("heuristic", samples, h_preds, intrinsic_logits_by_round=h_u))

    # 3. LightGBM (optional)
    if lgbm_run is not None and (lgbm_run / "lgbm_observer.pkl").exists():
        lgbm_m = FactorizedLGBMObserver.load(lgbm_run / "lgbm_observer.pkl")
        lp, lu, ls = [], [], []
        for i, s in enumerate(samples):
            p, u, sl = lgbm_m.predict_round_closed_loop(s)
            lp.append(p)
            lu.append(u)
            ls.append(sl)
            per_round_tracks[i]["LightGBM"] = p
        reports.append(evaluate_predictions("lgbm", samples, lp, intrinsic_logits_by_round=lu, policy_logits_by_round=ls))

    # 4. ST-ObsNet (optional)
    if nn_run is not None and (nn_run / "st_obsnet.pt").exists():
        ckpt = torch.load(nn_run / "st_obsnet.pt", map_location="cpu", weights_only=False)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        nn_m = STObsNet(STObsNetConfig(**ckpt["model_cfg"])).to(device)
        nn_m.load_state_dict(ckpt["state_dict"])
        stay_s = float(ckpt.get("best_stay_scale", 1.0))
        min_dw = int(ckpt.get("min_dwell_steps", 3))
        np_l, nu_l, ns_l = [], [], []
        for i, s in enumerate(samples):
            p, u, sl = rollout_st_obsnet(nn_m, s, norm, device=device, stay_scale=stay_s, min_dwell_steps=min_dw)
            np_l.append(p)
            nu_l.append(u)
            ns_l.append(sl)
            per_round_tracks[i]["ST-ObsNet"] = p
        reports.append(evaluate_predictions("st_obsnet", samples, np_l, intrinsic_logits_by_round=nu_l, policy_logits_by_round=ns_l))

    table = Table(title=f"Closed-Loop Observer Evaluation ({split})")
    for col in ("Model", "Acc", "Top-3(u)", "KCR-Killer", "KCR-Duel", "Human KCR-Duel", "Sw/min", "Med Dwell"):
        table.add_column(col)
    for r in reports:
        table.add_row(
            r.model_name,
            f"{r.exact_match_acc:.3f}",
            f"{r.intrinsic_top3_acc:.3f}" if r.intrinsic_top3_acc is not None else "-",
            f"{r.kcr_killer_pov:.3f}",
            f"{r.kcr_duel_pov:.3f}",
            f"{r.human_kcr_duel_pov:.3f}",
            f"{r.switches_per_min:.1f}",
            f"{r.median_dwell_s:.2f}s",
        )
    rprint(table)
    (out / "comparison.json").write_text(json.dumps([r.to_dict() for r in reports], indent=2))

    # Render diagnostic timeline & radar plots for sample rounds
    for idx in range(min(plot_rounds, len(samples))):
        s = samples[idx]
        plot_round_observer_comparison(
            s, per_round_tracks[idx], out / f"timeline_{s.match_id}_r{s.round_num:02d}.png"
        )
        if s.kill_events.shape[0] > 0:
            first_kt = int(s.kill_events[0, 0])
            step_i = int(np.clip(np.searchsorted(s.ticks, first_kt, side="right") - 1, 0, s.ticks.shape[0] - 1))
            primary_track = per_round_tracks[idx].get("ST-ObsNet")
            if primary_track is None:
                primary_track = per_round_tracks[idx]["Heuristic"]
            assets = load_map_assets(s.map_name, allow_download=False)
            plot_radar_snapshot(
                s,
                step_i,
                int(primary_track[step_i]),
                out / f"radar_{s.match_id}_r{s.round_num:02d}.png",
                radar_png=assets.radar_path,
                map_meta=assets.map_meta,
            )


if __name__ == "__main__":
    app()
