"""Match manifest schema and optional yt-dlp VOD slice downloader."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class MatchManifest:
    """Pairs a CS2 `.dem` file with its matching broadcast VOD and HUD profile."""

    match_id: str
    demo_path: Path
    hud_profile: Path
    vod_path: Path | None = None
    vod_url: str | None = None
    vod_start_sec: float | None = None
    vod_end_sec: float | None = None
    left_team_clan: str | None = None
    max_height: int = 720


def load_manifest(path: Path | str) -> MatchManifest:
    p = Path(path)
    data = yaml.safe_load(p.read_text())
    return MatchManifest(
        match_id=str(data["match_id"]),
        demo_path=Path(data["demo_path"]),
        hud_profile=Path(data["hud_profile"]),
        vod_path=Path(data["vod_path"]) if data.get("vod_path") else None,
        vod_url=str(data["vod_url"]) if data.get("vod_url") else None,
        vod_start_sec=float(data["vod_start_sec"]) if data.get("vod_start_sec") is not None else None,
        vod_end_sec=float(data["vod_end_sec"]) if data.get("vod_end_sec") is not None else None,
        left_team_clan=str(data["left_team_clan"]) if data.get("left_team_clan") else None,
        max_height=int(data.get("max_height", 720)),
    )


def _fmt_hhmmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def download_vod_slice(
    manifest: MatchManifest,
    out_dir: Path | str,
    *,
    force: bool = False,
) -> Path:
    """Download a video-only (or MP4) slice from `manifest.vod_url` using yt-dlp."""
    if manifest.vod_path is not None and manifest.vod_path.exists() and not force:
        return manifest.vod_path
    if not manifest.vod_url:
        raise ValueError(f"Manifest {manifest.match_id} has neither existing vod_path nor vod_url")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dest = out_root / f"{manifest.match_id}.mp4"
    if dest.exists() and not force:
        return dest

    fmt = (
        f"bestvideo[height<={manifest.max_height}][ext=mp4]"
        f"/best[height<={manifest.max_height}][ext=mp4]"
        f"/bestvideo[height<={manifest.max_height}]/best"
    )
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-f",
        fmt,
        "--no-playlist",
        "-o",
        str(dest),
    ]
    for rt in ("deno", "node", "bun"):
        if shutil.which(rt):
            cmd.extend(["--js-runtimes", rt])
            break
    if manifest.vod_start_sec is not None or manifest.vod_end_sec is not None:
        start_s = _fmt_hhmmss(manifest.vod_start_sec or 0.0)
        end_s = _fmt_hhmmss(manifest.vod_end_sec) if manifest.vod_end_sec is not None else "inf"
        cmd.extend(["--download-sections", f"*{start_s}-{end_s}"])

    cmd.append(manifest.vod_url)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"yt-dlp failed (exit {proc.returncode}) for {manifest.vod_url}:\n{proc.stderr[-1000:]}"
        )
    if not dest.exists():
        # yt-dlp occasionally appends format suffix if container differed
        matches = sorted(out_root.glob(f"{manifest.match_id}.*"))
        if matches:
            dest = matches[0]
        else:
            raise FileNotFoundError(f"yt-dlp finished but expected output not found at {dest}")

    # Verify container integrity (catches truncated ffmpeg --download-sections files missing moov atom)
    from auto_observer.vod.frames import probe_video

    try:
        info = probe_video(dest)
        if info.duration_sec <= 1.0:
            raise RuntimeError(f"Downloaded VOD duration too short ({info.duration_sec:.2f}s)")
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded VOD {dest} failed ffprobe integrity check: {exc}") from exc

    return dest
