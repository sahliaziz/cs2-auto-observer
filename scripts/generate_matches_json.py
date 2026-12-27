"""Auto-generate or update `configs/matches.json` without manual YouTube VOD scrubbing.

How it works:
  1. Discovers map `.dem` filenames automatically from `demos/[archive_name]/*.dem`
     (or keeps existing `maps` entries if demos aren't extracted locally yet).
  2. Fetches YouTube metadata (description timestamps, manual & auto-generated chapters,
     and total video duration) — zero video download required!
  3. Chronologically matches each map (`mirage`, `inferno`, `dust2`, `anubis`, `nuke`,
     `ancient`, `overpass`, `train`, `vertigo`) to its chapter/timestamp start, pads
     boundaries safely (`-pad_before` / `+pad_after`), and writes `matches.json`.

Usage examples:
  # Add one or more new series (auto-discovers .dem files & YouTube timestamps):
  python scripts/generate_matches_json.py \\
      --add "iem-katowice-2026-vitality-vs-spirit-bo3=https://www.youtube.com/watch?v=XXXX" \\
      --demos-dir auto_observer_work/demos

  # Add from a simple text file (one `archive_name  vod_url` per line):
  python scripts/generate_matches_json.py --from-list new_series.txt --demos-dir auto_observer_work/demos

  # Fill any missing/null timestamps in configs/matches.json:
  python scripts/generate_matches_json.py --matches configs/matches.json

  # Preview auto-detected timestamps vs existing configs/matches.json without writing:
  python scripts/generate_matches_json.py --matches configs/matches.json --force --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MAP_ALIASES: dict[str, tuple[str, ...]] = {
    "mirage": ("mirage",),
    "inferno": ("inferno",),
    "anubis": ("anubis",),
    "ancient": ("ancient",),
    "dust2": ("dust", "dust2", "dust 2", "dust ii", "de_dust2"),
    "nuke": ("nuke",),
    "overpass": ("overpass",),
    "train": ("train",),
    "vertigo": ("vertigo",),
    "cache": ("cache",)
}


@dataclass(frozen=True)
class ChapterMark:
    title: str
    start_sec: int
    source: str  # "desc" | "chapter"


@dataclass(frozen=True)
class YouTubeMeta:
    url: str
    title: str
    duration_sec: int
    marks: list[ChapterMark]


def _parse_hms(ts: str) -> int:
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def extract_map_key(text: str) -> str | None:
    low = text.lower().replace("-", " ").replace("_", " ")
    for canonical, aliases in MAP_ALIASES.items():
        for alias in aliases:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low):
                return canonical
    return None


def _natural_map_sort_key(stem: str) -> tuple[int, str]:
    m = re.search(r"(?:^|[-_])m(\d+)(?:[-_]|$)", stem.lower())
    if m:
        return (int(m.group(1)), stem.lower())
    m2 = re.search(r"map[-_ ]?(\d+)", stem.lower())
    if m2:
        return (int(m2.group(1)), stem.lower())
    return (99, stem.lower())


def fetch_youtube_meta(url: str, timeout: float = 15.0) -> YouTubeMeta:
    """Fetch video title, duration, description timestamps, and YouTube chapters (no video download)."""
    last_meta: YouTubeMeta | None = None
    for _attempt in range(2):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
                ),
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        html = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", errors="ignore")

        title = url
        duration_sec = 0
        desc = ""

        m_pr = re.search(r"var ytInitialPlayerResponse\s*=\s*(\{.*?\});", html)
        if m_pr:
            try:
                pr = json.loads(m_pr.group(1))
                vd = pr.get("videoDetails") or {}
                title = str(vd.get("title") or title)
                duration_sec = int(vd.get("lengthSeconds") or 0)
                desc = str(vd.get("shortDescription") or "")
            except Exception:
                pass

        marks: list[ChapterMark] = []

        # 1. Explicit timestamps in video description (highest reliability when present)
        for line in desc.splitlines():
            m_ts = re.search(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b", line)
            if m_ts:
                sec = _parse_hms(m_ts.group(1))
                clean_title = line.replace(m_ts.group(1), "").strip(" -|:•\t")
                marks.append(ChapterMark(title=clean_title or line.strip(), start_sec=sec, source="desc"))

        # 2. YouTube manual / auto-generated chapters from ytInitialData
        seen_chap: set[tuple[str, int]] = set()
        for ch_title, ms_str in re.findall(
            r'"chapterRenderer":\{"title":\{"simpleText":"([^"]+)"\},"timeRangeStartMillis":(\d+)',
            html,
        ):
            try:
                decoded_title = json.loads(f'"{ch_title}"')
            except Exception:
                decoded_title = ch_title
            sec = int(ms_str) // 1000
            key = (decoded_title, sec)
            if key not in seen_chap:
                seen_chap.add(key)
                marks.append(ChapterMark(title=decoded_title, start_sec=sec, source="chapter"))

        # Sort chronologically, preferring description timestamps over chapters at identical times
        marks.sort(key=lambda m: (m.start_sec, 0 if m.source == "desc" else 1))
        last_meta = YouTubeMeta(url=url, title=title, duration_sec=duration_sec, marks=marks)
        if marks:
            return last_meta
    assert last_meta is not None
    return last_meta


def infer_map_windows(
    map_names: list[str],
    meta: YouTubeMeta,
    *,
    pad_before_s: int = 90,
    pad_after_s: int = 60,
    min_map_gap_s: int = 600,
) -> list[tuple[int | None, int | None, str]]:
    """Infer `(vod_start_sec, vod_end_sec, source_note)` for each map in chronological order."""
    n = len(map_names)
    if n == 0:
        return []

    # Single-map VOD: entire video is the map!
    if n == 1 and meta.duration_sec > 0 and not meta.marks:
        return [(0, meta.duration_sec, "full_single_map")]

    # Collect ordered candidate marks per map token
    raw_starts: list[int | None] = [None] * n
    sources: list[str] = ["missing"] * n

    # Pass 1: Match map names (mirage/inferno/dust2/...) monotonically in time
    cursor_s = -1
    for i, mname in enumerate(map_names):
        mkey = extract_map_key(mname)
        best: ChapterMark | None = None

        # Prefer explicit description marks first, then chapter marks
        for prefer_src in ("desc", "chapter"):
            for mk in meta.marks:
                if mk.source != prefer_src:
                    continue
                if i > 0 and cursor_s >= 0 and mk.start_sec < cursor_s + min_map_gap_s:
                    continue
                mk_map = extract_map_key(mk.title)
                if mkey is not None and mk_map == mkey:
                    best = mk
                    break
                # Also match "Map 1" / "Map 2" / "Map 3" chapter headings if map name wasn't written
                m_idx = re.search(r"\bmap\s*(\d+)\b", mk.title.lower())
                if m_idx and int(m_idx.group(1)) == (i + 1) and "conclusion" not in mk.title.lower():
                    best = mk
                    break
            if best is not None:
                break

        if best is not None:
            raw_starts[i] = best.start_sec
            sources[i] = f"{best.source}:{best.title[:32]}"
            cursor_s = best.start_sec

    # If Map 1 wasn't matched directly but Map 2 was matched and video starts with Map 1 (very common on ESL VODs)
    if raw_starts[0] is None and n >= 2 and any(s is not None and s >= min_map_gap_s for s in raw_starts[1:]):
        raw_starts[0] = 0
        sources[0] = "inferred_start_0"

    # Track whether each matched mark was a human description timestamp ("desc") or YouTube auto-chapter ("chapter")
    is_exact_desc: list[bool] = [s.startswith("desc:") for s in sources]

    # Convert starts into padded [start, end] windows
    results: list[tuple[int | None, int | None, str]] = []
    dur = meta.duration_sec
    for i in range(n):
        s_raw = raw_starts[i]
        if s_raw is None:
            results.append((None, None, "missing_chapters"))
            continue

        start_pad = pad_before_s if is_exact_desc[i] else max(pad_before_s, 120)
        start_s = max(0, s_raw - start_pad) if s_raw > 0 else 0

        # End is next known map's start (+ slack) or video duration.
        # Auto-generated YouTube chapters can occasionally start early during analyst desks,
        # so give them generous +600s overlap (the aligner ignores extra desk/next-map footage).
        next_idx = next((j for j in range(i + 1, n) if raw_starts[j] is not None), None)
        if next_idx is not None:
            next_start = raw_starts[next_idx]
            assert next_start is not None
            end_pad = pad_after_s if is_exact_desc[next_idx] else max(pad_after_s, 600)
            end_s = min(dur, next_start + end_pad) if dur > 0 else (next_start + end_pad)
        elif dur > 0:
            end_s = dur
        else:
            end_s = None

        results.append((start_s, end_s, sources[i]))
    return results


def infer_maps_from_youtube(archive_name: str, meta: YouTubeMeta, min_map_gap_s: int = 600) -> list[str]:
    """Fallback: infer ordered map names (`<slug>-m1-<map>`, ...) from YouTube description/chapters when demos aren't local."""
    # Derive team-match slug from archive_name (strip tournament/year prefix & trailing -bo3/-bo5)
    slug = re.sub(r"-bo[135]$", "", archive_name.strip().lower())
    slug = re.sub(r"^.*?\b20\d{2}-", "", slug)

    ordered_maps: list[str] = []
    last_sec = -min_map_gap_s
    for prefer_src in ("desc", "chapter"):
        for mk in meta.marks:
            if mk.source != prefer_src:
                continue
            mkey = extract_map_key(mk.title)
            if mkey is None:
                continue
            if mk.start_sec < last_sec + min_map_gap_s and ordered_maps and ordered_maps[-1] == mkey:
                continue
            if mkey not in ordered_maps:
                ordered_maps.append(mkey)
                last_sec = mk.start_sec
        if ordered_maps:
            break

    return [f"{slug}-m{i + 1}-{m}" for i, m in enumerate(ordered_maps)]


def discover_maps_for_archive(archive_name: str, demos_dirs: list[Path]) -> list[str]:
    """Scan `demos_dir/[archive_name]/*.dem` and return sorted map stems."""
    for root in demos_dirs:
        cand_dir = root / archive_name
        if not cand_dir.is_dir():
            continue
        dems = [p.stem for p in cand_dir.glob("*.dem") if p.is_file()]
        if dems:
            dems.sort(key=_natural_map_sort_key)
            return dems
    return []


def _parse_add_pairs(add_args: list[str], from_list: Path | None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in add_args:
        if "=" not in item:
            raise ValueError(f"--add expects `archive_name=vod_url`, got: {item}")
        arch, url = item.split("=", 1)
        pairs.append((arch.strip(), url.strip()))

    if from_list is not None:
        for raw_line in from_list.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line and "http" in line.split("=", 1)[1]:
                arch, url = line.split("=", 1)
            else:
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"Expected `archive_name vod_url` on line: {line}")
                arch, url = parts[0], parts[1]
            pairs.append((arch.strip(), url.strip()))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-generate or populate vod_start_sec/vod_end_sec in configs/matches.json from YouTube chapters."
    )
    parser.add_argument(
        "--matches",
        type=Path,
        default=Path("configs/matches.json"),
        help="Path to matches.json (default: configs/matches.json)",
    )
    parser.add_argument(
        "--demos-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing `[archive_name]/*.dem` folders (can be passed multiple times)",
    )
    parser.add_argument(
        "--add",
        action="append",
        default=[],
        help="Add a series as `archive_name=https://www.youtube.com/watch?v=...` (repeatable)",
    )
    parser.add_argument(
        "--from-list",
        type=Path,
        default=None,
        help="Text file with one `archive_name vod_url` pair per line",
    )
    parser.add_argument("--max-height", type=int, default=480, help="Default VOD max_height (default: 480)")
    parser.add_argument("--pad-before", type=int, default=90, help="Seconds of padding before detected map start")
    parser.add_argument("--pad-after", type=int, default=60, help="Seconds of padding after next map start")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-detect timestamps even for maps that already have vod_start_sec/vod_end_sec",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print detected timestamps without modifying matches.json")
    args = parser.parse_args()

    demos_dirs = list(args.demos_dir) + [Path("auto_observer_work/demos"), Path("data/demos"), Path(".")]

    if args.matches.is_file():
        data = json.loads(args.matches.read_text(encoding="utf-8"))
        series_list: list[dict] = list(data.get("series", []))
    else:
        series_list = []

    by_archive = {str(s.get("archive_name")): s for s in series_list}

    # Add any newly requested series
    for arch, url in _parse_add_pairs(args.add, args.from_list):
        if arch in by_archive:
            if url:
                by_archive[arch]["vod_url"] = url
        else:
            entry = {
                "archive_name": arch,
                "demo_url": None,
                "vod_url": url,
                "max_height": args.max_height,
                "maps": [],
            }
            series_list.append(entry)
            by_archive[arch] = entry

    updated_count = 0
    missing_count = 0

    for entry in series_list:
        arch = str(entry.get("archive_name") or "")
        vod_url = entry.get("vod_url")
        maps: list[dict] = list(entry.get("maps") or [])

        # Populate maps from local demos folder if empty
        if not maps:
            discovered = discover_maps_for_archive(arch, demos_dirs)
            if discovered:
                maps = [{"name": m, "vod_start_sec": None, "vod_end_sec": None} for m in discovered]
                entry["maps"] = maps

        if not vod_url:
            continue

        needs_work = args.force or (not maps) or any(
            mp.get("vod_start_sec") is None or mp.get("vod_end_sec") is None for mp in maps
        )
        if not needs_work:
            continue

        print(f"\n[{arch}] Fetching YouTube metadata: {vod_url}")
        try:
            meta = fetch_youtube_meta(str(vod_url))
        except Exception as exc:
            print(f"  ERROR fetching metadata: {exc}")
            continue

        if not maps:
            inferred = infer_maps_from_youtube(arch, meta)
            if not inferred:
                print("  WARNING: No local .dem files and no map names found in YouTube chapters.")
                continue
            maps = [{"name": m, "vod_start_sec": None, "vod_end_sec": None} for m in inferred]
            entry["maps"] = maps

        map_names = [str(mp.get("name") or "") for mp in maps]
        windows = infer_map_windows(
            map_names,
            meta,
            pad_before_s=args.pad_before,
            pad_after_s=args.pad_after,
        )
        print(f"  Title: {meta.title} ({meta.duration_sec}s, {len(meta.marks)} marks)")

        for mp, (st, en, src) in zip(maps, windows):
            old_st, old_en = mp.get("vod_start_sec"), mp.get("vod_end_sec")
            status = "OK" if (st is not None and en is not None) else "NEEDS_AUTO_SCAN"
            if status == "NEEDS_AUTO_SCAN":
                missing_count += 1
            diff_note = ""
            if old_st is not None and st is not None:
                diff_note = f" (existing: {old_st}..{old_en})"
            print(f"  - {mp['name']:42s} -> {str(st):>5s} .. {str(en):>5s}  [{src}]{diff_note}")

            if args.force or old_st is None or old_en is None:
                mp["vod_start_sec"] = st
                mp["vod_end_sec"] = en
                updated_count += 1

    if args.dry_run:
        print(f"\n[DRY RUN] Would update {updated_count} map(s) ({missing_count} without chapters).")
        return

    args.matches.parent.mkdir(parents=True, exist_ok=True)
    args.matches.write_text(json.dumps({"series": series_list}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.matches} ({len(series_list)} series, {updated_count} map windows updated, {missing_count} left null for auto-scan).")


if __name__ == "__main__":
    main()
