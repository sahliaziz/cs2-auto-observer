"""Fast FFmpeg-based video probing and uniform-PTS BGR frame streaming."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration_s: float


def probe_video(vod_path: Path | str) -> VideoInfo:
    """Inspect video resolution, frame rate, and duration via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate:format=duration",
        "-of",
        "json",
        str(vod_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    payload = json.loads(out)
    stream = payload["streams"][0]
    w = int(stream["width"])
    h = int(stream["height"])
    rate_str = str(stream.get("r_frame_rate", "60/1"))
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(rate_str)
    dur = float(payload.get("format", {}).get("duration") or 0.0)
    return VideoInfo(width=w, height=h, fps=fps, duration_s=dur)


def _scaled_dims(src_w: int, src_h: int, target_width: int | None) -> tuple[int, int]:
    if target_width is None or src_w <= target_width:
        return src_w, src_h
    scale = target_width / float(src_w)
    out_h = max(2, int(round(src_h * scale)) // 2 * 2)
    out_w = max(2, int(target_width) // 2 * 2)
    return out_w, out_h


def iter_video_frames(
    vod_path: Path | str,
    *,
    fps: float,
    start_sec: float | None = None,
    end_sec: float | None = None,
    target_width: int | None = 1280,
    skip_non_ref: bool = False,
) -> Iterator[tuple[float, np.ndarray]]:
    """Stream `(t_vod_sec, frame_bgr)` at constant `fps` using FFmpeg rawvideo piping."""
    info = probe_video(vod_path)
    out_w, out_h = _scaled_dims(info.width, info.height, target_width)
    frame_bytes = out_w * out_h * 3

    t0 = max(0.0, float(start_sec or 0.0))
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "2"]
    if t0 > 0.0:
        cmd.extend(["-ss", f"{t0:.3f}"])
    if skip_non_ref:
        cmd.extend(["-skip_frame", "noref"])
    cmd.extend(["-i", str(vod_path)])
    if end_sec is not None and end_sec > t0:
        cmd.extend(["-t", f"{end_sec - t0:.3f}"])

    vf_parts = [f"fps={fps:.6f}"]
    if (out_w, out_h) != (info.width, info.height):
        vf_parts.append(f"scale={out_w}:{out_h}:flags=bilinear")
    cmd.extend(
        [
            "-threads", "2",
            "-vf",
            ",".join(vf_parts),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
    )

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    idx = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                result = proc.wait(timeout=10)
                if buf or result:
                    raise RuntimeError(f"Failed decoding {vod_path} at frame {idx} (exit {result})")
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            t_vod = t0 + (idx / fps)
            idx += 1
            yield t_vod, frame
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def extract_single_frame(
    vod_path: Path | str,
    time_sec: float,
    *,
    target_width: int | None = 1280,
) -> np.ndarray:
    """Decode one BGR frame at `time_sec` for HUD calibration or spot-checking."""
    for _, frame in iter_video_frames(
        vod_path,
        fps=1.0,
        start_sec=max(0.0, time_sec),
        end_sec=max(0.0, time_sec) + 1.5,
        target_width=target_width,
    ):
        return frame
    raise RuntimeError(f"Could not decode frame at t={time_sec}s from {vod_path}")
