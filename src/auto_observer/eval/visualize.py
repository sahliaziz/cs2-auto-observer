"""Visual evaluation tools: multi-model round timelines and 2D radar highlight snapshots."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from auto_observer.dataset.builder import RoundSample

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_round_observer_comparison(
    sample: RoundSample,
    tracks: dict[str, np.ndarray],
    out_path: Path | str,
) -> Path:
    """Plot Human VOD POV vs. predicted model timelines annotated with kills & bomb plant."""
    rel_s = (sample.ticks - sample.freeze_end_tick) / sample.tick_rate
    all_tracks: list[tuple[str, np.ndarray]] = [("Human Pro (VOD)", sample.y)]
    for name, arr in tracks.items():
        all_tracks.append((name, arr))

    n_rows = len(all_tracks)
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 2.8 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

    for idx, (label, seq) in enumerate(all_tracks):
        ax = axes[idx]
        valid = seq >= 0
        if valid.any():
            ax.step(
                rel_s[valid],
                seq[valid],
                where="post",
                color=colors[idx % len(colors)],
                linewidth=1.8,
                label=label,
            )
        for k_row in sample.kill_events:
            ks = (int(k_row[0]) - sample.freeze_end_tick) / sample.tick_rate
            att, vic = int(k_row[1]), int(k_row[2])
            ax.axvline(ks, color="gray", alpha=0.35, linewidth=0.9)
            if 0 <= att < 10:
                ax.scatter([ks], [att], marker="*", c="gold", edgecolors="black", s=70, zorder=6)
            if 0 <= vic < 10:
                ax.scatter([ks], [vic], marker="x", c="crimson", s=45, zorder=6)

        if sample.bomb_plant_tick >= sample.freeze_end_tick:
            bs = (sample.bomb_plant_tick - sample.freeze_end_tick) / sample.tick_rate
            ax.axvline(bs, color="crimson", linestyle="--", linewidth=1.2)

        ax.set_yticks(range(10))
        ax.set_yticklabels(sample.player_names, fontsize=7.5)
        ax.set_ylim(-0.6, 9.6)
        ax.set_ylabel(label, fontsize=9, fontweight="bold")
        ax.grid(alpha=0.22)

    axes[0].set_title(
        f"{sample.match_id} ({sample.map_name}) — Round {sample.round_num} | "
        f"★ = Killer, × = Victim, -- = Bomb Plant"
    )
    axes[-1].set_xlabel("Seconds since freeze_end")
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=140)
    plt.close(fig)
    return out_p


def plot_radar_snapshot(
    sample: RoundSample,
    step_idx: int,
    pred_player: int,
    out_path: Path | str,
    *,
    radar_png: Path | None = None,
    map_meta: dict | None = None,
) -> Path:
    """Plot a 2D map radar snapshot at `step_idx` highlighting Human POV vs. Model POV."""
    fig, ax = plt.subplots(figsize=(7, 7))
    pos = sample.positions[step_idx]
    alive = sample.is_alive[step_idx]
    human_p = int(sample.y[step_idx])

    if radar_png is not None and radar_png.exists() and map_meta is not None:
        img = plt.imread(str(radar_png))
        ax.imshow(img)
        pos_x = float(map_meta["pos_x"])
        pos_y = float(map_meta["pos_y"])
        scale = float(map_meta["scale"])
        px = (pos[:, 0] - pos_x) / scale
        py = (pos_y - pos[:, 1]) / scale
    else:
        px = pos[:, 0]
        py = pos[:, 1]
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)

    for i in range(10):
        if not alive[i]:
            continue
        is_t = sample.X_player[step_idx, i, 6] > 0.5  # side_is_t
        c = "#f2a900" if is_t else "#2e86de"
        ax.scatter([px[i]], [py[i]], c=c, s=90, edgecolors="black", zorder=4)
        ax.text(px[i] + 8, py[i] + 8, sample.player_names[i], fontsize=7.5, color="white",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.2})

    if 0 <= human_p < 10 and alive[human_p]:
        ax.scatter([px[human_p]], [py[human_p]], s=260, facecolors="none", edgecolors="lime",
                   linewidths=2.6, label=f"Human: {sample.player_names[human_p]}", zorder=6)
    if 0 <= pred_player < 10 and alive[pred_player]:
        ax.scatter([px[pred_player]], [py[pred_player]], s=360, facecolors="none", edgecolors="magenta",
                   linewidths=2.2, linestyle="--", label=f"Model: {sample.player_names[pred_player]}", zorder=7)

    rel_s = (int(sample.ticks[step_idx]) - sample.freeze_end_tick) / sample.tick_rate
    ax.set_title(f"{sample.map_name} R{sample.round_num} @ t={rel_s:.1f}s")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p
