"""Resumable series catalog -> silent map clips -> verified supervised rounds."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import polars as pl

from auto_observer.align.qa import align_match_vod_to_demo
from auto_observer.dataset.builder import build_dataset, load_dataset_split, load_norm_stats
from auto_observer.features.builder import extract_and_save_demo_features
from auto_observer.vod.frames import probe_video
from auto_observer.vod.ingest import MatchManifest

PILOT = Path("configs/rio_pilot.json")
DEFAULT_ROOT = Path("auto_observer_work/rio-pilot")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(*inputs) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]


def jobs_from_catalog(data: dict) -> list[dict]:
    """Flatten notebook-style series. Never guess a missing chapter or reuse an ID."""
    jobs = []
    seen = set()
    for series in data["series"]:
        group = str(series.get("series_id") or series["archive_name"])
        for item in series["maps"]:
            key = item.get("match_id") or f"{group}__{item['name']}"
            if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", key) or key in seen:
                raise ValueError(f"Unsafe or duplicate match_id {key!r}")
            seen.add(key)
            start, end = item.get("vod_start_sec"), item.get("vod_end_sec")
            if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end)) or not 0 <= start < end:
                raise ValueError(f"{key}: missing or invalid map boundaries")
            vod = item.get("vod_url") or series.get("vod_url") or ""
            demo = item.get("demo_url") or ""
            local = item.get("demo_path") or item.get("archive")
            if any(urlparse(url).scheme != "https" for url in ((vod,) if local and not demo else (vod, demo))):
                raise ValueError(f"{key}: expected HTTPS demo and broadcast URLs")
            jobs.append(dict(item, match_id=key, series_id=group, vod_url=vod))
    if not jobs:
        raise ValueError("No maps in catalog")
    return jobs


def acquire_demo(job: dict, dest: Path, offline: bool) -> str:
    def check(path: Path) -> str:
        with path.open("rb") as stream:
            if stream.read(8) != b"PBDEMS2\0":
                raise ValueError(f"{path}: expected a raw CS2 demo")
        if job.get("demo_bytes") and path.stat().st_size != job["demo_bytes"]:
            raise ValueError(f"{path}: wrong demo size")
        sha = digest(path)
        if job.get("sha256") and sha != job["sha256"]:
            raise ValueError(f"{path}: checksum mismatch")
        return sha

    if dest.exists():
        return check(dest)
    if offline:
        raise FileNotFoundError(dest)
    part = dest.with_suffix(".dem.part")
    print(f"Downloading {dest.name}", flush=True)
    with urllib.request.urlopen(job["demo_url"], timeout=90) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out, 1024 * 1024)
    sha = check(part)
    part.replace(dest)
    return sha


def check_duration(path: Path, duration: float, *, full: bool = False) -> None:
    info = probe_video(path)
    if not math.isfinite(info.duration_s) or info.duration_s < duration - 1 or (
        not full and abs(info.duration_s - duration) > 1
    ):
        raise ValueError(f"{path}: duration {info.duration_s}s does not cover expected {duration}s")


class Hooks:
    """Called around every new file. The collector uses this for disk limits and its download record."""

    def before(self, path: Path, size) -> None:
        pass

    def after(self, path: Path, url: str, sha256: str | None = None) -> None:
        pass

    def download_turn(self):
        """Held during a broadcast download."""
        return nullcontext()


VIDEO_FORMAT = "bv[height<=480][ext=mp4]"
CLIP_BYTES_PER_SECOND = 450_000  # Measured 370 to 403 kB/s on the pilot clips


def broadcast_bytes(url: str) -> int:
    """Expected download size from metadata, or a generous guess from the duration."""
    out = subprocess.check_output([sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
                                   "--skip-download", "-f", VIDEO_FORMAT, "--print",
                                   "%(filesize,filesize_approx)s %(duration)s", "--", url], text=True, timeout=300)
    size, duration = out.split()
    return int(float(size)) if size != "NA" else int(float(duration) * 120_000)


def broadcast_name(url: str) -> str:
    return f"broadcast-{fingerprint(url)}.mp4"


def clip_name(job: dict) -> str:
    return f"{job['match_id']}-{fingerprint(job['vod_url'], job['vod_start_sec'], job['vod_end_sec'])}.mp4"


def acquire_clip(job: dict, raw: Path, offline: bool, hooks: Hooks | None = None) -> Path:
    """Cache one resumable video-only stream per URL and cut precise, cheap-to-decode clips."""
    hooks = hooks or Hooks()
    url = job["vod_url"]
    start, end = job["vod_start_sec"], job["vod_end_sec"]
    source = raw / broadcast_name(url)
    clip = raw / clip_name(job)
    if clip.is_file():
        check_duration(clip, end - start)
        return clip
    if not source.is_file():
        if offline:
            raise FileNotFoundError(f"Missing {clip} and {source}")
        hooks.before(source, lambda: broadcast_bytes(url))
        cmd = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
               "--continue", "--newline", "--progress-delta", "20", "-f",
               VIDEO_FORMAT, "-o", str(source)]
        for runtime in ("deno", "node", "bun"):
            if shutil.which(runtime):
                cmd.extend(["--js-runtimes", runtime])
                break
        with hooks.download_turn():
            subprocess.run([*cmd, "--", url], check=True)
        hooks.after(source, url)
    check_duration(source, end, full=True)
    hooks.before(clip, int((end - start) * CLIP_BYTES_PER_SECOND))
    tmp = clip.with_suffix(".part.mp4")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-ss", str(start),
        "-i", str(source), "-t", str(end - start), "-an", "-vf", "fps=8",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-g", "32", str(tmp),
    ], check=True)
    check_duration(tmp, end - start)
    tmp.replace(clip)
    hooks.after(clip, url)
    return clip


def validate_dataset(path: Path, expected: set[str]) -> dict:
    idx = pl.read_parquet(path / "dataset_index.parquet")
    if set(idx["match_id"]) != expected:
        raise ValueError("Every selected map must have usable QA-passed labels")
    if idx.group_by("series_id").agg(pl.col("split").n_unique())["split"].max() != 1:
        raise ValueError("Series crosses dataset splits")
    if "train" not in idx["split"]:
        raise ValueError("Empty training set")
    norm = load_norm_stats(path)
    counts = {key: 0 for key in sorted(expected)}
    for sample in load_dataset_split(path):
        mask = sample.loss_mask
        t = np.flatnonzero(mask)
        y = sample.y[t]
        if not len(t) or np.any((y < 0) | (y >= 10)) or not sample.is_alive[t, y].all():
            raise ValueError(f"{sample.match_id}: invalid supervised POV")
        if not (sample.camera_state[t] == 2).all() or not np.all(np.diff(sample.ticks) > 0):
            raise ValueError("Invalid camera state or tick order")
        if sample.tick_rate / sample.sample_every_ticks != 4:
            raise ValueError("Expected 4 Hz training data")
        arrays = norm.normalize(sample.X_player, sample.X_edge, sample.X_global)
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("Nonfinite normalized features")
        counts[sample.match_id] += len(t)
    return {"rounds": idx.height, "valid_steps": counts, "valid_seconds": sum(counts.values()) / 4,
            "splits": idx["split"].value_counts().sort("split").to_dicts()}


def stage_is_intact(dest: Path) -> bool:
    manifest = dest / "checksums.json"
    if not manifest.is_file():
        return False
    checks = json.loads(manifest.read_text())
    return bool(checks) and all((dest / name).is_file() and digest(dest / name) == sha
                                for name, sha in checks.items())


def cached_stage(parent: Path, signature: str, produce) -> Path:
    """Publish complete stage outputs only. A code/input change gets a new directory."""
    dest = parent / signature
    if (dest / "checksums.json").is_file():
        if stage_is_intact(dest):
            return dest
        raise ValueError(f"Damaged cached stage. Move {dest} aside and retry.")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)
        produce(stage)
        checks = {p.name: digest(p) for p in stage.iterdir() if p.is_file()}
        if not checks:
            raise ValueError(f"No outputs for {parent}")
        write_json(stage / "checksums.json", checks)
        stage.rename(dest)
    return dest


def code_version(*packages: str) -> str:
    root = Path(__file__).parent
    return fingerprint([digest(p) for name in packages for p in sorted((root / name).glob("*.py"))])


def versions(hud: Path, geometry: bool) -> dict:
    """Everything besides the source files that decides a cached result."""
    return {"features": code_version("demo", "features"), "align": code_version("demo", "align", "vod"),
            "hud": digest(hud), "assets": "assets_16" if geometry else "no_assets_16"}


def acquire_local(job: dict, dest: Path, hooks: Hooks) -> None:
    """Use a replay that a person downloaded. The original is linked or unpacked, never changed."""
    if job.get("demo_path"):
        dest.symlink_to(Path(job["demo_path"]).resolve(strict=True))
        return
    from auto_observer.discover import extract_member

    hooks.before(dest, job.get("demo_bytes") or 1_000_000_000)
    part = dest.with_suffix(".dem.part")
    extract_member(Path(job["archive"]), job["member"], part)
    part.replace(dest)


def process_map(job: dict, row: dict, save, root: Path, hud: Path, version: dict, hashes: set, *,
                offline: bool, workers: int, hooks: Hooks | None = None) -> tuple[str, Path, Path]:
    """Acquire, extract, align and check one map. `row` always names the current stage."""
    hooks = hooks or Hooks()
    raw = root / "raw"
    key = job["match_id"]
    demo = raw / f"{key}.dem"
    local = not job.get("demo_url") and (job.get("demo_path") or job.get("archive"))
    if local:
        job = dict(job, demo_bytes=None)
        if not demo.exists():
            demo.unlink(missing_ok=True)  # A link whose original was moved
            acquire_local(job, demo, hooks)
    fresh = not demo.exists()
    if fresh and not offline:
        hooks.before(demo, job.get("demo_bytes") or 1_000_000_000)
    sha = row["demo_sha256"] = acquire_demo(job, demo, offline)
    if fresh:
        hooks.after(demo, job["demo_url"], sha)
    if sha in hashes:
        raise ValueError("Duplicate demo content")
    hashes.add(sha)
    row["status"] = "features"
    save()
    print(f"{key}: building or verifying features", flush=True)
    features = cached_stage(
        root / "features" / key, fingerprint(sha, version["features"], version["assets"]),
        lambda stage: extract_and_save_demo_features(
            demo, stage, match_id=key, use_map_assets=version["assets"] == "assets_16"),
    )
    meta = json.loads((features / "features_meta.json").read_text())
    row.update(map_name=meta["map_name"], rounds=meta["num_rounds"], features=str(features))
    if not row["rounds"] or (job.get("map_name") and job["map_name"] != row["map_name"]):
        raise ValueError(f"Unexpected map or empty replay: {meta['map_name']}")
    row["status"] = "video"
    save()
    clip = acquire_clip(job, raw, offline, hooks)
    clip_sha = digest(clip)
    row.update(status="aligning", clip=str(clip), clip_sha256=clip_sha)
    save()
    print(f"{key}: verifying or extracting broadcast labels", flush=True)
    manifest = MatchManifest(key, demo, hud, vod_path=clip)
    aligned = cached_stage(
        root / "aligned" / key, fingerprint(sha, clip_sha, version["hud"], version["align"], 8),
        lambda stage: align_match_vod_to_demo(
            manifest, stage, fine_fps=8, num_workers=workers, save_all_qa_plots=True,
            progress=lambda msg: print(f"{key}: {msg}", flush=True),
        ),
    )
    summary = json.loads((aligned / "alignment_summary.json").read_text())
    row.update(aligned=str(aligned), anchored=summary["anchored_rounds"],
               qa=summary["qa_counts"], roster_lock=summary["roster_lock_score"])
    if not row["qa"]["passed"] or row["roster_lock"] < 70:
        raise ValueError("No passed rounds or weak roster match. Inspect HUD profile and timing.")
    return key, features, aligned / "labels.parquet"


def run(catalog: Path, root: Path, hud: Path, *, offline: bool = False,
        max_maps: int = 2, workers: int = 2) -> dict:
    jobs = jobs_from_catalog(json.loads(catalog.read_text(encoding="utf-8")))
    if len(jobs) > max_maps:
        raise ValueError(f"{len(jobs)} maps exceed --max-maps {max_maps}. No downloads started.")
    (root / "raw").mkdir(parents=True, exist_ok=True)
    report_path = root / "report.json"
    report = {"status": "running", "catalog": str(catalog), "maps": {},
              "feature_mode": "4 Hz, no map assets", "fine_fps": 8}
    pairs, groups, hashes = [], {}, set()
    version = versions(hud, geometry=False)
    for job in jobs:
        key = job["match_id"]
        row = report["maps"][key] = {"series": job["series_id"], "status": "demo"}
        write_json(report_path, report)
        try:
            pairs.append(process_map(job, row, lambda: write_json(report_path, report), root, hud, version,
                                     hashes, offline=offline, workers=workers))
            groups[key] = job["series_id"]
            row["status"] = "ready"
        except Exception as exc:
            row["error"] = str(exc)
            print(f"{key} failed at {row['status']}: {exc}", file=sys.stderr)
        write_json(report_path, report)

    if len(pairs) != len(jobs):
        report["status"] = "blocked"
        write_json(report_path, report)
        raise RuntimeError(f"Some maps failed. See {report_path}")
    report["status"] = "building"
    write_json(report_path, report)
    try:
        dataset = root / "dataset"
        build_dataset(pairs, dataset, series_ids=groups)
        report["dataset"] = validate_dataset(dataset, set(groups))
        report["status"] = "verified"
    except Exception as exc:
        report.update(status="blocked", error=str(exc))
        raise
    finally:
        write_json(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=PILOT)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--hud", type=Path, default=Path("configs/huds/esl_2026.yaml"))
    parser.add_argument("--offline", action="store_true", help="Require cached source files")
    parser.add_argument("--max-maps", type=int, default=2, help="Refuse larger catalogs before fetching")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    result = run(**vars(args))
    print(json.dumps(result["dataset"], indent=2))


if __name__ == "__main__":
    main()
