"""Export a trained ST-ObsNet checkpoint (`st_obsnet.pt` + `norm_stats.npz`) into a single `.obsbin` bundle for the Rust GUI."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

MAGIC = b"OBSBN01\x00"


def export_obsbin(
    checkpoint_path: Path | str,
    norm_stats_path: Path | str | None = None,
    out_path: Path | str | None = None,
) -> Path:
    ckpt_p = Path(checkpoint_path).resolve()
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Invalid ST-ObsNet checkpoint: {ckpt_p}")

    # Resolve norm_stats (embedded in .pt, explicit arg, or sibling/workspace discovery)
    norm_dict: dict[str, np.ndarray] = {}
    if isinstance(ckpt.get("norm_stats"), dict):
        for k in ("player_mean", "player_std", "edge_mean", "edge_std", "global_mean", "global_std"):
            norm_dict[k] = np.asarray(ckpt["norm_stats"][k], dtype=np.float32)
    else:
        ns_p: Path | None = Path(norm_stats_path).resolve() if norm_stats_path else None
        if ns_p is None:
            for cand in (
                ckpt_p.parent / "norm_stats.npz",
                ckpt_p.parent.parent / "norm_stats.npz",
                Path("data/dataset/norm_stats.npz"),
                Path("auto_observer_work/dataset/norm_stats.npz"),
            ):
                if cand.is_file():
                    ns_p = cand.resolve()
                    break
        if ns_p is None or not ns_p.is_file():
            raise FileNotFoundError("Could not find norm_stats.npz — pass --norm-stats explicitly.")
        ns = np.load(ns_p, allow_pickle=False)
        for k in ("player_mean", "player_std", "edge_mean", "edge_std", "global_mean", "global_std"):
            norm_dict[k] = ns[k].astype(np.float32)

    tensors_meta: list[dict] = []
    chunks: list[np.ndarray] = []
    offset = 0

    def _add(name: str, arr: np.ndarray) -> None:
        nonlocal offset
        flat = np.ascontiguousarray(arr, dtype="<f4")
        length = int(flat.size)
        tensors_meta.append(
            {
                "name": name,
                "shape": [int(s) for s in flat.shape],
                "offset": offset,
                "len": length,
            }
        )
        chunks.append(flat.ravel())
        offset += length

    for k, v in norm_dict.items():
        _add(f"norm.{k}", v)

    for k, v in ckpt["state_dict"].items():
        _add(k, v.detach().cpu().float().numpy())

    model_cfg = dict(ckpt.get("model_cfg") or {})
    header = {
        "version": 1,
        "model_cfg": {
            "player_dim": int(model_cfg.get("player_dim", 63)),
            "edge_dim": int(model_cfg.get("edge_dim", 13)),
            "global_dim": int(model_cfg.get("global_dim", 17)),
            "obs_dim": int(model_cfg.get("obs_dim", 9)),
            "d_model": int(model_cfg.get("d_model", 128)),
            "n_heads": int(model_cfg.get("n_heads", 4)),
            "n_blocks": int(model_cfg.get("n_blocks", 2)),
            "use_map_spatial": bool(model_cfg.get("use_map_spatial", False)),
            "num_maps": int(model_cfg.get("num_maps", 10)),
        },
        "best_stay_scale": float(ckpt.get("best_stay_scale", 1.0)),
        "min_dwell_steps": int(ckpt.get("min_dwell_steps", 3)),
        "needs_line_of_sight": ckpt.get("input_mode") == "live_los",
        "source_checkpoint": ckpt_p.name,
        "tensors": tensors_meta,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data_bytes = np.concatenate(chunks).astype("<f4", copy=False).tobytes()

    dst = Path(out_path).resolve() if out_path else ckpt_p.with_suffix(".obsbin")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(data_bytes)

    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"Exported {dst} ({size_mb:.2f} MB, {len(tensors_meta)} tensors, {offset:,} floats)")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ST-ObsNet .pt + norm_stats.npz -> single .obsbin for Rust GUI")
    parser.add_argument("checkpoint", type=Path, help="Path to st_obsnet.pt")
    parser.add_argument("--norm-stats", type=Path, default=None, help="Path to norm_stats.npz")
    parser.add_argument("--out", type=Path, default=None, help="Output .obsbin path (defaults next to .pt)")
    args = parser.parse_args()
    export_obsbin(args.checkpoint, norm_stats_path=args.norm_stats, out_path=args.out)


if __name__ == "__main__":
    main()
