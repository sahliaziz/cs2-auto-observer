"""Automated alignment quality gating, visual QA sheets, and full match alignment runner."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Callable

import matplotlib
import numpy as np
import polars as pl

from auto_observer.align.anchor import anchor_rounds
from auto_observer.align.sync import AlignedRound, sync_round_observations
from auto_observer.demo.parser import ParsedDemo, parse_demo
from auto_observer.vod.extract import (
    NameplateTemplateCache,
    RoundVodObservations,
    coarse_scan_vod,
    extract_round_observations,
)
from auto_observer.vod.hud_profile import load_hud_profile
from auto_observer.vod.ingest import MatchManifest, download_vod_slice, load_manifest
from auto_observer.vod.ocr import OcrEngine

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class RoundQAReport:
    round_num: int
    qa_status: str                    # "passed" | "review" | "rejected"
    reasons: list[str]
    n_live_frames: int
    in_eye_fraction: float
    free_cam_fraction: float
    alive_consistency_rate: float
    cue_agreement_rate: float
    switches_per_min: float
    timer_n_transitions: int
    timer_inlier_ratio: float
    timer_rmse_ms: float
    timer_vs_death_lag_ms: float | None
    bomb_lag_ms: float | None
    t0_vod_final: float


def evaluate_round_qa(
    aligned: AlignedRound,
    obs: RoundVodObservations,
    death_ticks: np.ndarray,
    *,
    tick_rate: float = 64.0,
    death_grace_s: float = 1.5,
) -> RoundQAReport:
    """Evaluate self-verifying alignment quality metrics and assign passed/review/rejected."""
    live_mask = (aligned.aligned_ticks >= aligned.freeze_end_tick) & (
        aligned.aligned_ticks <= aligned.end_tick
    )
    n_live = int(live_mask.sum())
    if n_live == 0:
        return RoundQAReport(
            round_num=aligned.round_num,
            qa_status="rejected",
            reasons=["no_live_frames"],
            n_live_frames=0,
            in_eye_fraction=0.0,
            free_cam_fraction=0.0,
            alive_consistency_rate=0.0,
            cue_agreement_rate=0.0,
            switches_per_min=0.0,
            timer_n_transitions=aligned.timer_n_transitions,
            timer_inlier_ratio=aligned.timer_inlier_ratio,
            timer_rmse_ms=aligned.timer_rmse_ms,
            timer_vs_death_lag_ms=aligned.timer_vs_death_lag_ms,
            bomb_lag_ms=aligned.bomb_lag_ms,
            t0_vod_final=aligned.t0_vod_final,
        )

    idxs = np.where(live_mask)[0]
    states = [obs.camera_states[i] for i in idxs]
    players = obs.observed_player[idxs]
    ticks = aligned.aligned_ticks[idxs]
    agreed = obs.cues_agreed[idxs]

    in_eye_mask = np.array([s == "in_eye" and p >= 0 for s, p in zip(states, players)], dtype=bool)
    free_cam_mask = np.array([s == "free_cam" for s in states], dtype=bool)
    in_eye_frac = float(in_eye_mask.mean())
    free_cam_frac = float(free_cam_mask.mean())

    # Alive consistency with post-death linger grace period
    grace_ticks = int(round(death_grace_s * tick_rate))
    in_eye_indices = np.where(in_eye_mask)[0]
    if in_eye_indices.size > 0:
        consistent = 0
        for k in in_eye_indices:
            p = int(players[k])
            tk = int(ticks[k])
            dtk = int(death_ticks[p])
            if dtk < 0 or tk <= dtk + grace_ticks:
                consistent += 1
        alive_consistency = consistent / float(in_eye_indices.size)
        cue_agree_rate = float(agreed[in_eye_indices].mean())
        # Count switches among in_eye frames
        in_eye_p = players[in_eye_indices]
        switches = int((in_eye_p[1:] != in_eye_p[:-1]).sum()) if in_eye_p.size > 1 else 0
    else:
        alive_consistency = 0.0
        cue_agree_rate = 0.0
        switches = 0

    dur_min = max((aligned.end_tick - aligned.freeze_end_tick) / (tick_rate * 60.0), 1e-4)
    spm = switches / dur_min

    reasons: list[str] = []
    if alive_consistency < 0.85:
        reasons.append(f"low_alive_consistency:{alive_consistency:.3f}")
    elif alive_consistency < 0.92:
        reasons.append(f"borderline_alive_consistency:{alive_consistency:.3f}")

    if aligned.timer_rmse_ms > 250.0:
        reasons.append(f"high_timer_rmse:{aligned.timer_rmse_ms:.1f}ms")
    elif aligned.timer_rmse_ms > 150.0:
        reasons.append(f"borderline_timer_rmse:{aligned.timer_rmse_ms:.1f}ms")

    if aligned.timer_vs_death_lag_ms is not None:
        if abs(aligned.timer_vs_death_lag_ms) > 550.0:
            reasons.append(f"large_timer_death_lag:{aligned.timer_vs_death_lag_ms:.1f}ms")
        elif abs(aligned.timer_vs_death_lag_ms) > 350.0:
            reasons.append(f"borderline_timer_death_lag:{aligned.timer_vs_death_lag_ms:.1f}ms")

    if in_eye_frac < 0.50:
        reasons.append(f"low_in_eye_fraction:{in_eye_frac:.3f}")

    has_hard_fail = any(
        r.startswith(("low_alive", "high_timer", "large_timer", "low_in_eye"))
        for r in reasons
    )
    if has_hard_fail:
        status = "rejected"
    elif reasons:
        status = "review"
    else:
        status = "passed"

    return RoundQAReport(
        round_num=aligned.round_num,
        qa_status=status,
        reasons=reasons,
        n_live_frames=n_live,
        in_eye_fraction=round(in_eye_frac, 4),
        free_cam_fraction=round(free_cam_frac, 4),
        alive_consistency_rate=round(alive_consistency, 4),
        cue_agreement_rate=round(cue_agree_rate, 4),
        switches_per_min=round(spm, 2),
        timer_n_transitions=aligned.timer_n_transitions,
        timer_inlier_ratio=round(aligned.timer_inlier_ratio, 4),
        timer_rmse_ms=round(aligned.timer_rmse_ms, 1),
        timer_vs_death_lag_ms=(
            round(aligned.timer_vs_death_lag_ms, 1)
            if aligned.timer_vs_death_lag_ms is not None
            else None
        ),
        bomb_lag_ms=(round(aligned.bomb_lag_ms, 1) if aligned.bomb_lag_ms is not None else None),
        t0_vod_final=round(aligned.t0_vod_final, 3),
    )


def save_round_qa_plot(
    aligned: AlignedRound,
    obs: RoundVodObservations,
    qa: RoundQAReport,
    player_names: list[str],
    death_ticks: np.ndarray,
    out_path: Path,
    *,
    tick_rate: float = 64.0,
    bomb_plant_tick: int = -1,
) -> None:
    """Render a compact visual QA sheet for rapid human inspection of an aligned round."""
    rel_s = (aligned.aligned_ticks - aligned.freeze_end_tick) / tick_rate
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    in_eye = np.array([s == "in_eye" for s in obs.camera_states])
    free_cam = np.array([s == "free_cam" for s in obs.camera_states])

    if in_eye.any():
        axes[0].scatter(
            rel_s[in_eye],
            obs.observed_player[in_eye],
            c=obs.confidences[in_eye],
            cmap="viridis",
            vmin=0.4,
            vmax=1.0,
            s=10,
            label="in_eye",
        )
    if free_cam.any():
        axes[0].scatter(rel_s[free_cam], np.full(free_cam.sum(), -0.6), c="orange", s=10, label="free_cam")

    for p, dtk in enumerate(death_ticks):
        if dtk >= aligned.freeze_end_tick:
            ds = (dtk - aligned.freeze_end_tick) / tick_rate
            axes[0].scatter([ds], [p], marker="x", c="red", s=55, linewidths=1.8, zorder=5)

    if bomb_plant_tick >= aligned.freeze_end_tick:
        bs = (bomb_plant_tick - aligned.freeze_end_tick) / tick_rate
        axes[0].axvline(bs, color="crimson", linestyle="--", linewidth=1.2, label="bomb_plant")

    axes[0].set_yticks(range(10))
    axes[0].set_yticklabels(player_names, fontsize=8)
    axes[0].set_ylim(-1.2, 9.8)
    axes[0].set_title(
        f"Round {aligned.round_num} [{qa.qa_status.upper()}] | "
        f"alive_ok={qa.alive_consistency_rate:.2%} | timer_rmse={qa.timer_rmse_ms:.0f}ms | "
        f"lag={qa.timer_vs_death_lag_ms}ms | spm={qa.switches_per_min:.1f}"
    )
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.25)

    # Bottom subplot: VOD timer vs demo expected countdown
    valid_tm = ~np.isnan(obs.timer_s)
    if valid_tm.any():
        axes[1].plot(rel_s[valid_tm], obs.timer_s[valid_tm], "o", markersize=2, label="VOD OCR timer")
    axes[1].set_ylabel("timer (s)")
    axes[1].set_xlabel("seconds since freeze_end")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def align_match_vod_to_demo(
    manifest_or_path: MatchManifest | Path | str,
    out_dir: Path | str,
    *,
    vod_download_dir: Path | str = Path("data/raw/vods"),
    coarse_fps: float = 0.5,
    fine_fps: float = 8.0,
    target_width: int = 854,
    num_workers: int | None = None,
    save_all_qa_plots: bool = False,
    parsed_demo: ParsedDemo | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Run full 4-pass VOD extraction + per-round sync + QA for one match manifest."""
    manifest = (
        manifest_or_path
        if isinstance(manifest_or_path, MatchManifest)
        else load_manifest(manifest_or_path)
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    qa_plots_dir = out / "qa_plots"

    vod_path = download_vod_slice(manifest, vod_download_dir)
    profile = load_hud_profile(manifest.hud_profile)
    parsed = parsed_demo or parse_demo(manifest.demo_path)
    ocr = OcrEngine()

    team0_idx = [i for i in range(10) if parsed.roster.initial_sides[i] == "counter-terrorist"]
    team1_idx = [i for i in range(10) if parsed.roster.initial_sides[i] == "terrorist"]

    # Pass 1: 1 fps coarse scan + half-level bipartite roster lock
    scan = coarse_scan_vod(
        vod_path,
        profile,
        parsed.roster.names,
        team0_idx,
        team1_idx,
        ocr=ocr,
        fps=coarse_fps,
        target_width=target_width,
    )

    # Pass 2: Coarse round anchoring
    anchors = anchor_rounds(
        scan,
        parsed.rounds,
        tick_rate=parsed.tick_rate,
        round_time_s=parsed.round_time_s,
        side_swap_mode=profile.side_swap_mode,
        team0_on_left=scan.team0_on_left,
    )

    if progress:
        progress(f"Anchored {len(anchors)}/{parsed.rounds.height} rounds, roster score {scan.roster_lock_score:.1f}")
    sid_to_idx = parsed.roster.steamid_to_idx
    rounds_by_num = {int(r["round_num"]): r for r in parsed.rounds.iter_rows(named=True)}

    interval_rows: list[dict] = []
    qa_reports: list[RoundQAReport] = []

    # Pass 3 & 4: 8 fps extraction (parallel FFmpeg + shared locked OCR + nameplate template cache)
    workers = num_workers if num_workers is not None else min(4, max(1, os.cpu_count() or 2))
    ocr_lock = threading.Lock()
    np_cache = NameplateTemplateCache(max_per_player=4)

    def _extract_one(anc):
        result = extract_round_observations(
            vod_path,
            round_num=anc.round_num,
            start_sec=anc.vod_window_start,
            end_sec=anc.vod_window_end,
            profile=profile,
            roster_names=parsed.roster.names,
            slot_to_player=scan.slot_to_player,
            ocr=ocr,
            ocr_lock=ocr_lock if workers > 1 else None,
            nameplate_cache=np_cache,
            fps=fine_fps,
            target_width=target_width,
        )

        if progress:
            progress(f"Read HUD for round {anc.round_num}")
        return result

    if workers > 1 and len(anchors) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            obs_list = list(ex.map(_extract_one, anchors))
    else:
        obs_list = [_extract_one(anc) for anc in anchors]

    for anc, obs in zip(anchors, obs_list):
        r_row = rounds_by_num[anc.round_num]
        freeze_end = int(r_row["freeze_end_tick"])
        end_tick = int(r_row["end_tick"])
        official_end = int(r_row.get("official_end_tick") or end_tick)

        # Round death ticks per canonical player index
        r_kills = parsed.kills.filter(
            (pl.col("tick") >= freeze_end) & (pl.col("tick") <= official_end)
        )
        death_ticks = np.full(10, -1, dtype=np.int64)
        for kt, vic in r_kills.select("tick", "victim_steamid").iter_rows():
            vi = sid_to_idx.get(int(vic)) if vic is not None else None
            if vi is not None and death_ticks[vi] < 0:
                death_ticks[vi] = int(kt)

        r_bomb = parsed.bomb.filter(
            (pl.col("tick") >= freeze_end)
            & (pl.col("tick") <= official_end)
            & pl.col("event").str.contains("plant")
            & (~pl.col("event").str.contains("begin|abort"))
        )
        bomb_plant_tick = int(r_bomb["tick"][0]) if r_bomb.height > 0 else -1

        aligned = sync_round_observations(
            obs,
            freeze_end_tick=freeze_end,
            end_tick=end_tick,
            death_ticks=death_ticks,
            player_steamids=parsed.roster.steamids,
            t0_coarse=anc.t_freeze_end_est,
            tick_rate=parsed.tick_rate,
            round_time_s=parsed.round_time_s,
            bomb_plant_tick=bomb_plant_tick,
        )

        qa = evaluate_round_qa(aligned, obs, death_ticks, tick_rate=parsed.tick_rate)
        qa_reports.append(qa)

        if save_all_qa_plots or qa.qa_status != "passed":
            save_round_qa_plot(
                aligned,
                obs,
                qa,
                parsed.roster.names,
                death_ticks,
                qa_plots_dir / f"qa_round_{anc.round_num:02d}.png",
                tick_rate=parsed.tick_rate,
                bomb_plant_tick=bomb_plant_tick,
            )

        for iv in aligned.intervals:
            interval_rows.append(
                {
                    "match_id": manifest.match_id,
                    "round_num": iv.round_num,
                    "start_tick": iv.start_tick,
                    "end_tick": iv.end_tick,
                    "observed_player_idx": iv.observed_player_idx,
                    "observed_steamid": iv.observed_steamid,
                    "camera_state": iv.camera_state,
                    "confidence": iv.confidence,
                    "qa_status": qa.qa_status,
                }
            )

    if interval_rows:
        labels_df = pl.DataFrame(interval_rows)
    else:
        labels_df = pl.DataFrame(
            schema={
                "match_id": pl.String,
                "round_num": pl.Int32,
                "start_tick": pl.Int32,
                "end_tick": pl.Int32,
                "observed_player_idx": pl.Int32,
                "observed_steamid": pl.UInt64,
                "camera_state": pl.String,
                "confidence": pl.Float32,
                "qa_status": pl.String,
            }
        )

    labels_df.write_parquet(out / "labels.parquet")

    passed = sum(1 for q in qa_reports if q.qa_status == "passed")
    review = sum(1 for q in qa_reports if q.qa_status == "review")
    rejected = sum(1 for q in qa_reports if q.qa_status == "rejected")

    summary = {
        "match_id": manifest.match_id,
        "demo_path": str(manifest.demo_path),
        "vod_path": str(vod_path),
        "hud_profile": profile.name,
        "map_name": parsed.map_name,
        "roster_lock_score": round(scan.roster_lock_score, 2),
        "team0_on_left": scan.team0_on_left,
        "slot_to_player": {
            str(s): {"idx": p, "name": parsed.roster.names[p], "steamid": parsed.roster.steamids[p]}
            for s, p in sorted(scan.slot_to_player.items())
        },
        "total_demo_rounds": parsed.rounds.height,
        "anchored_rounds": len(anchors),
        "qa_counts": {"passed": passed, "review": review, "rejected": rejected},
        "rounds": [asdict(q) for q in qa_reports],
    }
    (out / "alignment_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
