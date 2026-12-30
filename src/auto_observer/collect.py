"""Find an event's broadcasts, match them to public replays and build a dataset from the maps that pass."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import shutil
import sys
import time
from pathlib import Path

import polars as pl

from auto_observer import discover
from auto_observer import pipeline as pipe

GB = 1_000_000_000
EXIT_OK, EXIT_NOTHING, EXIT_PARTIAL, EXIT_DISK = 0, 1, 2, 3
# Failures before this point can be a network problem, so the next run tries again.
RETRY_STAGES = {"demo", "video"}
MAX_DOWNLOAD_FAILURES = 3  # In a row. Then the network or a site is the problem, not the map


def lock_file(stream) -> None:
    """Fail when another process holds this file. The system releases it when the process ends."""
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


class DiskLimit(RuntimeError):
    pass


def folder_bytes(path: Path) -> int:
    return sum(p.lstat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


class Ledger(pipe.Hooks):
    """Disk limits before each new file, and a record of the files this collection created."""

    def __init__(self, root: Path, workspace: Path, cap: int, reserve: int):
        self.root, self.workspace, self.cap, self.reserve = root.resolve(), workspace.resolve(), cap, reserve
        self.path = root / "downloads.json"
        self.files = json.loads(self.path.read_text()) if self.path.is_file() else {}

    def before(self, path: Path, size) -> None:
        need = size() if callable(size) else size
        used, free = folder_bytes(self.workspace), shutil.disk_usage(self.workspace).free
        if used + need > self.cap:
            raise DiskLimit(f"{path.name} needs {need / GB:.1f} GB, but {self.workspace.name} already holds "
                            f"{used / GB:.1f} of {self.cap / GB:.0f} GB")
        if free - need < self.reserve:
            raise DiskLimit(f"{path.name} needs {need / GB:.1f} GB, but only {free / GB:.1f} GB is free and "
                            f"{self.reserve / GB:.0f} GB is reserved")

    def after(self, path: Path, url: str, sha256: str | None = None) -> None:
        stat = path.stat()
        self.files[path.resolve().relative_to(self.root).as_posix()] = {
            "url": url, "sha256": sha256, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        pipe.write_json(self.path, self.files)

    @contextmanager
    def download_turn(self):
        """One broadcast download at a time, also when several collections share this workspace."""
        with (self.workspace / ".video-download.lock").open("w") as lock:
            while True:
                try:
                    lock_file(lock)
                    break
                except OSError:
                    time.sleep(2)
            yield

    def remove(self, path: Path) -> bool:
        """Delete one file, only if this collection recorded it and it has not changed since."""
        if path.is_symlink() or not path.is_file():
            return False
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root / "raw"):
            return False
        entry = self.files.get(resolved.relative_to(self.root).as_posix())
        stat = resolved.stat()
        if not entry or entry.get("removed") or (entry["bytes"], entry["mtime_ns"]) != (stat.st_size, stat.st_mtime_ns):
            return False
        resolved.unlink()
        entry["removed"] = True
        pipe.write_json(self.path, self.files)
        print(f"Removed {path.name} ({stat.st_size / GB:.2f} GB)", flush=True)
        return True


def merge_catalog(old: dict, new: dict) -> dict:
    """Append new maps. Known maps keep their place and their window, so a resumed run is stable."""
    series = {s["series_id"]: s for s in old["series"]}
    known = {m["match_id"] for s in old["series"] for m in s["maps"]}
    for entry in new["series"]:
        target = series.setdefault(entry["series_id"], dict(entry, maps=[]))
        target["maps"].extend(m for m in entry["maps"] if m["match_id"] not in known)
    return {"series": list(series.values())}


def find(events: list[str], vods: list[str], series_ids: list[str], root: Path,
         replays: Path | None = None) -> tuple[dict, list[dict]]:
    """Metadata only. Replays come from both public sets and optionally a local folder, one per match and map."""
    rows = discover.drop_duplicate_rows(
        discover.opencs2_rows(discover.fetch_index(root / "opencs2-index")) + discover.fetch_archive())
    review = []
    if replays:
        local, review = discover.local_rows(replays, events, [r["event"] for r in rows])
        rows = discover.add_local(rows, local)
        events = events or list(dict.fromkeys(r["event"] for r in local))
    if series_ids:
        rows = [r for r in rows if str(r["match_id"]) in series_ids]

    def metadata(urls: list[str]) -> list[dict]:
        def one(url):
            try:
                return discover.video_metadata(url, root / "video-metadata")
            except Exception as exc:
                review.append({"vod_url": url, "reason": f"no video metadata: {type(exc).__name__}"})
        with ThreadPoolExecutor(max_workers=3) as pool:
            return [video for video in pool.map(one, dict.fromkeys(urls)) if video]

    listed = []
    for event in events:
        if not any(discover.words(r["event"]) == discover.words(event) for r in rows):
            print(f"No public replays for {event!r}", file=sys.stderr)
            continue
        listed += discover.find_broadcasts(event)
    # Full shows cover many maps. Look at one-series videos only for matches that are still missing.
    videos = metadata(vods + [url for url, title in listed if not discover.title_teams(title)])
    catalog, _ = discover.match_videos(rows, videos)
    found = {(s["series_id"], discover.map_key(m["map_name"])) for s in catalog["series"] for m in s["maps"]}
    names = {discover.words(e) for e in events}
    missing = [{discover.normalized(r["team1"]), discover.normalized(r["team2"])} for r in rows
               if discover.words(r["event"]) in names and not r["partial"]
               and (str(r["match_id"]), discover.replay_map(r)) not in found]
    videos += metadata([url for url, title in listed if discover.title_teams(title) in missing])
    catalog, skipped = discover.match_videos(rows, videos)
    discover.add_checksums([m for s in catalog["series"] for m in s["maps"]])
    matched = {(s["series_id"], discover.map_key(m["map_name"])) for s in catalog["series"] for m in s["maps"]}
    for row in rows:
        if discover.words(row["event"]) in names and (str(row["match_id"]), discover.replay_map(row)) not in matched:
            review.append({"replay": row["file_name"], "reason": "split replay" if row["partial"] else
                           "no broadcast chapter matched"})
    if series_ids:  # Every other match in the show is out of scope, not uncertain
        skipped = [r for r in skipped if not r["reason"].startswith("0 matching")]
    return catalog, review + skipped


def job_key(job: dict, version: dict) -> str:
    return pipe.fingerprint([job.get(k) for k in ("demo_url", "sha256", "vod_url", "vod_start_sec", "vod_end_sec")
                             + (("demo_path", "archive", "member") if not job.get("demo_url") else ())],
                            version)


def import_results(other: Path, catalog: dict, root: Path, hud: Path, geometry: bool) -> tuple[int, list[str]]:
    """Copy finished maps from another collection, for example one made on a second PC. The source is only read."""
    path = root / "queue.json"
    state = json.loads(path.read_text()) if path.is_file() else {"maps": {}}
    theirs = json.loads((other / "queue.json").read_text())["maps"]
    version, added, refused = pipe.versions(hud, geometry), 0, []
    for job in pipe.jobs_from_catalog(catalog):
        name = job["match_id"]
        row, key = theirs.get(name, {}), job_key(job, version)
        mine = state["maps"].get(name, {})
        if row.get("status") != "passed" or (mine.get("status") == "passed" and mine.get("job") == key):
            continue
        if row.get("job") != key:
            refused.append(f"{name}: made with other settings, code or source files")
            continue
        row = {k: v for k, v in row.items() if k not in ("clip", "reason")}
        try:
            for stage in ("features", "aligned"):
                folder = row[stage].replace("\\", "/").rsplit("/", 1)[-1]  # Paths may come from Windows
                source, dest = other / stage / name / folder, root / stage / name / folder
                if not pipe.stage_is_intact(source):
                    raise ValueError(f"{stage} missing or damaged")
                if not dest.exists():
                    part = dest.with_name(f".{folder}.part")
                    shutil.rmtree(part, ignore_errors=True)
                    shutil.copytree(source, part)
                    part.rename(dest)
                if not pipe.stage_is_intact(dest):
                    raise ValueError(f"{stage} damaged after copying")
                row[stage] = str(dest)
        except (ValueError, OSError) as exc:
            refused.append(f"{name}: {exc}")
            continue
        state["maps"][name] = row
        added += 1
        pipe.write_json(path, state)
    return added, refused


def clean_up(jobs: list[dict], maps: dict, ledger: Ledger, *, video: bool, replays: bool) -> None:
    """Remove raw files whose maps have all passed. Failed and waiting maps keep theirs."""
    raw = ledger.root / "raw"
    passed = {j["match_id"] for j in jobs if maps.get(j["match_id"], {}).get("status") == "passed"}
    for job in jobs:
        key, url = job["match_id"], job["vod_url"]
        if key not in passed:
            continue
        if video:
            ledger.remove(raw / pipe.clip_name(job))
            if all(j["match_id"] in passed for j in jobs if j["vod_url"] == url):
                ledger.remove(raw / pipe.broadcast_name(url))
        if replays:
            entry = ledger.files.get(f"raw/{key}.dem")
            if entry and entry["url"].startswith("https://") and entry["sha256"] \
                    and pipe.stage_is_intact(Path(maps[key]["features"])):
                ledger.remove(raw / f"{key}.dem")


def publish_dataset(root: Path, jobs: list[dict], maps: dict) -> dict:
    """Build beside the current dataset and swap only after validation."""
    groups = {j["match_id"]: j["series_id"] for j in jobs if maps.get(j["match_id"], {}).get("status") == "passed"}
    new, final, old = root / "dataset.new", root / "dataset", root / "dataset.old"
    while groups:
        for path in (new, old):
            if path.exists():
                shutil.rmtree(path)
        pairs = [(k, Path(maps[k]["features"]), Path(maps[k]["aligned"]) / "labels.parquet") for k in groups]
        pipe.build_dataset(pairs, new, series_ids=groups)
        empty = set(groups) - set(pl.read_parquet(new / "dataset_index.parquet")["match_id"])
        if not empty:
            break
        for key in empty:
            maps[key].update(status="failed", stage="dataset", reason="No round with enough usable labels")
            del groups[key]
    if not groups:
        return {}
    result = pipe.validate_dataset(new, set(groups))
    if final.exists():
        final.rename(old)
    new.rename(final)
    if old.exists():
        shutil.rmtree(old)
    return result


def collect(catalog: dict, root: Path, hud: Path, *, max_maps: int, cap: int, reserve: int, workspace: Path,
            workers: int = 2, geometry: bool = False, remove_video: bool = False, remove_replays: bool = False,
            retry_failed: bool = False, only: list[str] = ()) -> tuple[int, dict]:
    """Process the first `max_maps` maps of the queue. Finished maps are reused, one bad map never blocks others."""
    all_jobs = pipe.jobs_from_catalog(catalog)
    wanted = [j for j in all_jobs if not only or j["series_id"] in only]
    jobs = wanted[:max_maps]
    (root / "raw").mkdir(parents=True, exist_ok=True)
    path = root / "queue.json"
    state = json.loads(path.read_text()) if path.is_file() else {"maps": {}}
    maps = state["maps"]
    ledger = Ledger(root, workspace, cap, reserve)
    version = pipe.versions(hud, geometry)
    hashes, stopped, disk, failures = set(), None, False, 0

    def save():
        pipe.write_json(path, state)

    for job in jobs:
        row, key = maps.get(job["match_id"], {}), job_key(job, version)
        if row.get("status") == "passed" and row.get("job") == key and all(
                pipe.stage_is_intact(Path(row[k])) for k in ("features", "aligned")):
            hashes.add(row["demo_sha256"])
            continue
        final = row.get("status") == "failed" and row.get("job") == key and row.get("stage") not in RETRY_STAGES
        if final and not retry_failed:
            continue
        maps[job["match_id"]] = {"status": "queued", "series": job["series_id"], "job": key,
                                 "attempts": row.get("attempts", 0)}
    save()
    for job in jobs:
        name = job["match_id"]
        if maps[name]["status"] in ("passed", "failed"):
            print(f"{name}: already {maps[name]['status']}", flush=True)
            continue
        started = time.time()
        row = maps[name]
        row.update(status="demo", attempts=row["attempts"] + 1)
        save()
        try:
            pipe.process_map(job, row, save, root, hud, version, hashes, offline=False, workers=workers, hooks=ledger)
            row["status"] = "passed"
            failures = 0
        except DiskLimit as exc:
            row.update(status="queued", reason=str(exc))
            stopped, disk = str(exc), True
        except Exception as exc:
            row.update(status="failed", stage=row["status"], reason=f"{type(exc).__name__}: {exc}")
            print(f"{name} failed at {row['stage']}: {exc}", file=sys.stderr, flush=True)
            failures = failures + 1 if row["stage"] in RETRY_STAGES else 0
            if failures == MAX_DOWNLOAD_FAILURES:
                stopped = f"{failures} downloads failed in a row"
        row["seconds"] = round(time.time() - started, 1)
        save()
        clean_up(all_jobs, maps, ledger, video=remove_video, replays=remove_replays)
        if stopped:
            break
    # Also covers maps that passed in an earlier run without the removal flags
    clean_up(all_jobs, maps, ledger, video=remove_video, replays=remove_replays)
    # Maps from earlier runs stay in the dataset, also when this run was limited to other series
    current = [j for j in all_jobs if j in jobs or maps.get(j["match_id"], {}).get("job") == job_key(j, version)]
    dataset = publish_dataset(root, current, maps)
    counts = {s: sum(maps[j["match_id"]]["status"] == s for j in jobs) for s in ("passed", "failed", "queued")}
    result = {"status": "stopped" if stopped else "complete" if counts["passed"] == len(jobs)
              else "partial" if counts["passed"] else "no usable maps",
              **counts, "beyond_max_maps": len(wanted) - len(jobs), "stopped": stopped,
              "not_passed": {j["match_id"]: maps[j["match_id"]].get("reason", "waiting") for j in jobs
                             if maps[j["match_id"]]["status"] != "passed"},
              "workspace_gb": round(folder_bytes(workspace) / GB, 2), "dataset": dataset}
    state["summary"] = result
    save()
    code = EXIT_DISK if disk else EXIT_OK if counts["passed"] == len(jobs) else \
        EXIT_PARTIAL if counts["passed"] else EXIT_NOTHING
    return code, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", action="append", default=[], help='For example "IEM Rio 2026". Repeatable')
    parser.add_argument("--vod", action="append", default=[], help="Official broadcast link. Repeatable")
    parser.add_argument("--replays", type=Path, help="Folder with .dem, .rar or .zip files you downloaded. Only read")
    parser.add_argument("--series-id", action="append", default=[], help="Only this HLTV match id. Repeatable")
    parser.add_argument("--root", type=Path, default=Path("auto_observer_work/collect"))
    parser.add_argument("--workspace", type=Path, default=Path("auto_observer_work"),
                        help="Everything in this folder counts towards --max-disk-gb")
    parser.add_argument("--hud", type=Path, default=Path("configs/huds/esl_2026.yaml"))
    parser.add_argument("--max-maps", type=int, default=3, help="Total maps in this root. Raise it to go on")
    parser.add_argument("--max-disk-gb", type=float, default=200)
    parser.add_argument("--reserve-gb", type=float, default=50, help="Free disk space that must remain")
    parser.add_argument("--import-from", type=Path, action="append", default=[],
                        help="Copy finished maps from another collection folder. Repeatable")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--find-only", action="store_true", help="Write matches.json and review.json, then stop")
    parser.add_argument("--refresh", action="store_true", help="Look for new broadcasts and replays again")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--map-geometry", action="store_true", help="Add line of sight and walking distance")
    parser.add_argument("--remove-video", action="store_true", help="Delete video once every map using it has passed")
    parser.add_argument("--remove-replays", action="store_true", help="Delete a replay once its map has passed")
    args = parser.parse_args()
    root = args.root
    if root.resolve() == pipe.DEFAULT_ROOT.resolve():
        parser.error("Choose another --root. The pilot folder is kept as it is")
    if not root.resolve().is_relative_to(args.workspace.resolve()):
        parser.error("--root must be inside --workspace, or the disk limit would not count it")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as lock:
        try:
            lock_file(lock)
        except OSError:
            parser.error(f"Another collection is using {root}")
        matches, asked = root / "matches.json", root / "requests.json"
        request = {"event": args.event, "vod": args.vod, "series_id": args.series_id[0] if len(args.series_id) == 1 else args.series_id or None}
        if args.replays:
            request["replays"] = {str(p): p.stat().st_size for p in sorted(args.replays.rglob("*")) if p.is_file()}
        done = json.loads(asked.read_text()) if asked.is_file() else []
        catalog = json.loads(matches.read_text()) if matches.is_file() else {"series": []}
        if (args.event or args.vod or args.replays) and (args.refresh or request not in done):
            found, review = find(args.event, args.vod, args.series_id, root, args.replays)
            catalog = merge_catalog(catalog, found)
            pipe.write_json(matches, catalog)
            pipe.write_json(root / "review.json", {"needs_a_person": review})
            pipe.write_json(asked, [*done, request] if request not in done else done)
            print(f"{sum(len(s['maps']) for s in found['series'])} maps matched, {len(review)} for review. "
                  f"See {matches} and {root / 'review.json'}", flush=True)
        if not catalog["series"]:
            print("No maps to process", file=sys.stderr)
            return EXIT_NOTHING
        if args.find_only:
            return EXIT_OK
        for other in args.import_from:
            added, refused = import_results(other, catalog, root, args.hud, args.map_geometry)
            print(f"{added} maps imported from {other}", *refused, sep="\n", flush=True)
        code, result = collect(
            catalog, root, args.hud, max_maps=args.max_maps, cap=int(args.max_disk_gb * GB),
            reserve=int(args.reserve_gb * GB), workspace=args.workspace, workers=args.workers,
            geometry=args.map_geometry, remove_video=args.remove_video, remove_replays=args.remove_replays,
            retry_failed=args.retry_failed, only=args.series_id)
        print(json.dumps(result, indent=2), flush=True)
        return code


if __name__ == "__main__":
    sys.exit(main())
