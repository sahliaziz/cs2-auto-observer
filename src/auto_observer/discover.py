"""Match official broadcasts to public replay sets without downloading any match media."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata
import urllib.request
from urllib.parse import quote, unquote
import zipfile

import polars as pl

from auto_observer.pipeline import digest, fingerprint, jobs_from_catalog, write_json

REPO = "blanchon/opencs2_dataset_demo"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
COLUMNS = ["event", "match_id", "team1", "team2", "match_date", "file_name", "map_name", "demo_bytes"]
CHAPTER = re.compile(r"(.+?)\s+vs\.?\s+(.+?)\s+[-\u2013\u2014]\s+map\s*(\d+)\s*\(([^)]+)\)", re.I)
# Best-of-one shows omit the map number: "A vs B (Mirage)" or "A vs B - Mirage"
CHAPTER_BO1 = re.compile(r"(.+?)\s+vs\.?\s+(.+?)\s*(?:\(([\w ]+)\)|\s[-\u2013\u2014]\s+([\w ]+))", re.I)
SERIES_TITLE = re.compile(r"(.+?)\s+vs\.?\s+(.+?)\s+[-\u2013\u2014]\s+(.+)", re.I | re.S)
MAPS = {"mirage", "inferno", "anubis", "ancient", "dust2", "nuke", "overpass", "train", "vertigo", "cache"}

# Second public replay set. It has no index file: event, HLTV match id, teams, map number and map
# come from the path, and size and checksum come from the file listing.
ARCHIVE = "cs2povarchive/cs2-demos"
ARCHIVE_BASE = f"https://huggingface.co/datasets/{ARCHIVE}/resolve/main/"
ARCHIVE_EVENTS = {"iem_cologne_major_2026": "IEM Cologne Major 2026"}
ARCHIVE_NAME = re.compile(r"(.+?)-vs-(.+?)(?:-m(\d+))?-([a-z0-9]+)(-p\d+)?(?:\(\d+\))?")

# Official English ESL channels: full shows first, then one-series videos.
CHANNELS = ["https://www.youtube.com/@ESLCS/streams", "https://www.youtube.com/@ESLArchives/videos"]
# Spellings that differ between broadcasts and replay names. Keys and values are normalized names.
ALIASES = {"navi": "natusvincere", "bb": "betboom", "pvision": "parivision", "parivison": "parivision",
           "fazeclan": "faze", "lynnvisiongaming": "lynnvision"}


def fetch_index(cache: Path) -> pl.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data"
    with urllib.request.urlopen(url, timeout=30) as response:
        if 'rel="next"' in response.headers.get("Link", ""):
            raise ValueError("Index is paginated. Supply a complete --index CSV.")
        files = json.load(response)

    def fetch(item):
        name = item["path"]
        if not re.fullmatch(r"data/metadata-[\w.-]+\.parquet", name):
            raise ValueError(f"Unexpected metadata path {name}")
        path = cache / Path(name).name
        sha = item["lfs"]["oid"]
        if not path.exists() or digest(path) != sha:
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                tmp.write_bytes(response.read(item["size"] + 1))
            if tmp.stat().st_size != item["size"] or digest(tmp) != sha:
                raise ValueError(f"Metadata checksum mismatch for {name}")
            tmp.replace(path)
        return path

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(fetch, [f for f in files if f["path"].endswith(".parquet")]))
    return pl.read_parquet(paths, columns=COLUMNS)


def fetch_archive() -> list[dict]:
    """List the second replay set. Metadata only."""
    url = f"https://huggingface.co/api/datasets/{ARCHIVE}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as response:
        return archive_rows(json.load(response)["siblings"])


def archive_rows(files: list[dict]) -> list[dict]:
    rows = []
    for item in files:
        parts = item["rfilename"].split("/")
        if len(parts) != 3 or not parts[2].endswith(".dem"):
            continue
        match = ARCHIVE_NAME.fullmatch(parts[2][:-4])
        series = re.match(r"(\d+)-", parts[1])
        if not match or not series:
            continue
        a, b, number, name, part = match.groups()
        rows.append(dict(source="cs2pov", event=ARCHIVE_EVENTS.get(parts[0], parts[0].replace("_", " ")),
                         match_id=series[1], team1=a.replace("-", " "), team2=b.replace("-", " "),
                         match_date=None, file_name=item["rfilename"], map_name=f"de_{name}",
                         ordinal=int(number) if number else None, partial=bool(part),
                         demo_bytes=item["size"], sha256=item["lfs"]["sha256"],
                         demo_url=ARCHIVE_BASE + quote(item["rfilename"])))
    return rows


def opencs2_rows(df: pl.DataFrame) -> list[dict]:
    rows = []
    for row in df.to_dicts():
        stem = Path(row["file_name"]).stem
        rows.append(dict(row, source="opencs2", partial=bool(re.search(r"-p\d+$", stem))))
    return rows


def add_checksums(maps: list[dict]) -> None:
    """Fill in missing OpenCS2 checksums from the file listing, so that downloads are verified."""
    todo = {unquote(m["demo_url"]).removeprefix(BASE): m for m in maps
            if not m.get("sha256") and (m["demo_url"] or "").startswith(BASE)}
    paths = list(todo)
    for i in range(0, len(paths), 100):
        request = urllib.request.Request(
            f"https://huggingface.co/api/datasets/{REPO}/paths-info/main",
            data=json.dumps({"paths": paths[i:i + 100]}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            for item in json.load(response):
                if item["path"] in todo and item.get("lfs"):
                    todo[item["path"]].update(sha256=item["lfs"]["oid"], demo_bytes=item["size"])


def normalized(team: str) -> str:
    name = re.sub(r"^team\s+|\s+(gaming|esports|team)$", "", team.lower().strip())
    name = re.sub(r"\W+", "", name)
    return ALIASES.get(name, name)


def replay_ordinal(row: dict) -> int | None:
    """Map number from the file name. None for a best-of-one replay."""
    if "ordinal" in row:
        return row["ordinal"]
    match = re.search(r"(?:^|-)m(\d+)-(\w+)$", Path(row["file_name"]).stem)
    return int(match[1]) if match else None


def replay_map(row: dict) -> str:
    if row.get("source") == "local":
        return map_key(row["map_name"])
    match = re.search(r"-([a-z0-9]+)$", re.sub(r"(-p\d+)?(\(\d+\))?$", "", Path(row["file_name"]).stem))
    return map_key(match[1]) if match else ""


def parse_chapter(title: str) -> tuple[str, str, int | None, str] | None:
    title = title.strip()
    if match := CHAPTER.fullmatch(title):
        return match[1], match[2], int(match[3]), match[4]
    if match := CHAPTER_BO1.fullmatch(title):
        name = match[3] or match[4]
        if map_key(name) in MAPS:
            return match[1], match[2], None, name
    return None


def map_key(name: str) -> str:
    return name.lower().removeprefix("de_").replace(" ", "").replace("dustii", "dust2")


def add_map(series: dict, row: dict, number: int | None, url: str, start: int, end: int) -> None:
    path = row["file_name"]
    sid = str(row["match_id"])
    source = row.get("source", "opencs2")
    if source != "local" and (path.startswith("/") or ".." in path.split("/") or not path.endswith(".dem")
                              or source == "opencs2" and not path.startswith("demos/")):
        raise ValueError(f"Unexpected replay path {path}")
    entry = series.setdefault(sid, dict(archive_name=f"{source}-{sid}", series_id=sid, event=row.get("event"),
                                         demo_url=None, vod_url=url, max_height=480, maps=[]))
    item = dict(name=re.sub(r"\(\d+\)$", "", Path(path).stem), match_id=f"{source}_{sid}_m{number or 1}",
                map_name=row["map_name"], demo_url=None if source == "local" else row.get("demo_url") or BASE + quote(path),
                demo_bytes=int(row["demo_bytes"]), vod_url=url, vod_start_sec=start, vod_end_sec=end)
    item.update({k: row[k] for k in ("sha256", "demo_path", "archive", "member") if row.get(k)})
    entry["maps"].append(item)


def make_catalog(rows: list[dict], video: dict) -> tuple[dict, list[dict]]:
    """Require exact normalized teams, map and filename ordinal. Fail closed on rematches."""
    by_chapter = {}
    by_replay = {}
    review = []
    for chapter in video.get("chapters") or []:
        title = chapter["title"]
        parsed = parse_chapter(title)
        if not parsed:
            if re.search(r"\bmap\s*\d|\bvs\b", title, re.I):
                review.append({"chapter": title, "reason": "unsupported title"})
            continue
        a, b, number, name = parsed
        start, end = int(chapter["start_time"]), int(chapter["end_time"])
        if not 0 <= start < end <= video["duration"]:
            raise ValueError(f"Invalid chapter boundaries for {title}")
        if end >= video["duration"] - 5:
            # Shows end in the studio. YouTube cuts streams at about 12 hours, sometimes mid-map
            review.append({"chapter": title, "reason": "video ends during this map"})
            continue
        hits = []
        for row in rows:
            if {normalized(row["team1"]), normalized(row["team2"])} != {normalized(a), normalized(b)}:
                continue
            # An unnumbered chapter only matches an unnumbered (best-of-one) replay
            # A replay identified from its content has no map number. Teams and map must then be unique
            ordinal = replay_ordinal(row)
            if not row.get("no_number") and ordinal != number and not (ordinal is None and number == 1):
                continue
            if replay_map(row) == map_key(name) == map_key(row["map_name"]):
                hits.append(row)
        if len(hits) > 1 and video.get("upload_date"):
            hits_on_day = [r for r in hits if str(r["match_date"])[:10].replace("-", "") == video["upload_date"]]
            if len(hits_on_day) == 1:
                hits = hits_on_day
        if any(row.get("partial") for row in hits):
            review.append({"chapter": title, "reason": "replay is split into parts"})
            continue
        if len(hits) != 1:
            review.append({"chapter": title, "reason": f"{len(hits)} matching demos"})
            continue
        row = hits[0]
        by_chapter[start, end, title] = (row, number)
        by_replay.setdefault(row["file_name"], set()).add((start, end, title))

    series = {}
    for (start, end, title), (row, number) in sorted(by_chapter.items(), key=lambda item: item[0]):
        if len(by_replay[row["file_name"]]) != 1:
            review.append({"chapter": title, "reason": "demo matched multiple chapters"})
            continue
        add_map(series, row, number, video["webpage_url"], max(0, start - 90), min(int(video["duration"]), end + 60))
    return {"series": list(series.values())}, review


def chapter_windows(names: list[str], video: dict) -> list[tuple[int | None, int | None, str]]:
    """Map windows for a video of one series, from the existing chapter script."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "generate_matches_json.py"
    spec = importlib.util.spec_from_file_location("generate_matches_json", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    marks = [module.ChapterMark(c["title"], int(c["start_time"]), "chapter") for c in video.get("chapters") or []]
    meta = module.YouTubeMeta(video["webpage_url"], video["title"], int(video["duration"]), marks)
    windows = module.infer_map_windows(names, meta)
    # The script also accepts "Map 2" and a guessed start. Only trust a chapter that names the map.
    return [w if module.extract_map_key(w[2].partition(":")[2]) == module.extract_map_key(n) else (None, None, w[2])
            for n, w in zip(names, windows)]


def match_series_video(rows: list[dict], video: dict) -> tuple[dict, list[dict]]:
    """Match a one-series video ("A vs. B - EVENT ...") whose chapters start with map names."""
    title = video["title"]
    parsed = SERIES_TITLE.fullmatch(title.strip())
    if not parsed:
        return {"series": []}, [{"chapter": title, "reason": "unsupported title"}]
    teams = {normalized(parsed[1]), normalized(parsed[2])}
    rows = [r for r in rows if {normalized(r["team1"]), normalized(r["team2"])} == teams]
    ids = {str(r["match_id"]) for r in rows}
    if len(ids) != 1:
        return {"series": []}, [{"chapter": title, "reason": f"{len(ids)} matching series"}]
    by_map = {}
    for row in rows:
        by_map.setdefault((replay_ordinal(row) or 1, replay_map(row)), row)
    ordered = sorted(by_map.items())
    if [number for (number, _), _ in ordered] != list(range(1, len(ordered) + 1)):
        return {"series": []}, [{"chapter": title, "reason": "replay set is incomplete"}]
    if len(ordered) == 1 and not video.get("chapters"):
        windows = [(0, int(video["duration"]), "single map")]
    else:
        windows = chapter_windows([name for (_, name), _ in ordered], video)
    if any(start is None or end is None for start, end, _ in windows):
        return {"series": []}, [{"chapter": title, "reason": "chapters do not name every map"}]
    series, review = {}, []
    for ((number, name), row), (start, end, _) in zip(ordered, windows):
        if row.get("partial"):
            review.append({"chapter": f"{title} ({name})", "reason": "replay is split into parts"})
        else:
            add_map(series, row, number, video["webpage_url"], start, end)
    return {"series": list(series.values())}, review


def words(text: str) -> str:
    """Lowercase words without punctuation. Accented letters count as plain ones, so "Krak\u00f3w" is "krakow"."""
    text = text.lower().translate(str.maketrans("\u0142\u00f8\u0111\u0131", "lodi"))  # These have no separate accent
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def yt_metadata(url: str, *extra: str) -> str:
    cmd = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-warnings", "--skip-download", *extra, "--", url]
    return subprocess.check_output(cmd, text=True, timeout=300)


def video_metadata(url: str, cache: Path | None = None) -> dict:
    """Title, date and chapters of one video. Cached, because an event can have a hundred videos."""
    path = cache / f"{re.sub(r'[^A-Za-z0-9_-]', '_', url)[-40:]}.json" if cache else None
    if path and path.is_file():
        return json.loads(path.read_text())
    for _ in range(3):
        data = json.loads(yt_metadata(url, "--no-playlist", "-J"))
        # YouTube sometimes returns its automatic chapters instead of the official ones for a full show
        if title_teams(data["title"]) or any(parse_chapter(c["title"]) for c in data.get("chapters") or []):
            break
    data = {k: data.get(k) for k in ("title", "webpage_url", "duration", "upload_date", "channel", "chapters")}
    if path:
        write_json(path, data)
    return data


def find_broadcasts(event: str) -> list[tuple[str, str]]:
    """Link and title of official videos that name the event. Qualifiers are separate events."""
    def listing(channel: str) -> list[str]:
        return yt_metadata(channel, "--flat-playlist", "--playlist-end", "1500",
                           "--print", "%(id)s|%(title)s").splitlines()

    found = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        lines = [line for part in pool.map(listing, CHANNELS) for line in part]
    for line in lines:
        video, _, title = line.partition("|")
        text = f" {words(title)} "
        if f" {words(event)} " not in text or " vs " not in text and " day " not in text:
            continue
        if re.search(r"\b(qualifier|cq|highlights)\b", text) and "qualifier" not in event.lower():
            continue
        found.append((f"https://www.youtube.com/watch?v={video}", title))
    return found


def title_teams(title: str) -> set[str] | None:
    parsed = SERIES_TITLE.fullmatch(title.strip())
    return {normalized(parsed[1]), normalized(parsed[2])} if parsed else None


def supported_date(row: dict, video: dict) -> bool:
    """A full show must be uploaded within two days of the match, where the match date is known."""
    if not row.get("match_date") or not video.get("upload_date"):
        return True
    day = datetime.strptime(video["upload_date"], "%Y%m%d").date()
    return abs((day - datetime.fromisoformat(str(row["match_date"])[:10]).date()).days) <= 2


def same_event(row: dict, video: dict) -> bool:
    """The same teams often meet at several events, so the title must name the replay's event."""
    return f" {words(row['event'])} " in f" {words(video['title'])} "


def match_videos(rows: list[dict], videos: list[dict]) -> tuple[dict, list[dict]]:
    """Combine every video of an event. The first full show wins, then one-series videos."""
    series, review, taken = {}, [], set()
    shows = [v for v in videos if not SERIES_TITLE.fullmatch(v["title"].strip())
             or any(parse_chapter(c["title"]) for c in v.get("chapters") or [])]
    for video in shows + [v for v in videos if v not in shows]:
        if video in shows:
            catalog, skipped = make_catalog([r for r in rows if same_event(r, video) and supported_date(r, video)],
                                            video)
            if not any(parse_chapter(c["title"]) for c in video.get("chapters") or []):
                skipped = [{"chapter": video["title"], "reason": "no usable map chapters"}]
        else:
            catalog, skipped = match_series_video([r for r in rows if same_event(r, video)], video)
        review.extend(dict(item, vod_url=video["webpage_url"]) for item in skipped)
        for entry in catalog["series"]:
            for item in entry["maps"]:
                # Both replay sets use HLTV match ids, so one map is queued once
                key = entry["series_id"], map_key(item["map_name"])
                if key in taken:
                    continue
                taken.add(key)
                series.setdefault(entry["series_id"], dict(entry, maps=[]))["maps"].append(item)
    for entry in series.values():
        entry["maps"].sort(key=lambda item: item["match_id"])
    return {"series": list(series.values())}, review


def slug(text: str) -> str:
    return words(text).replace(" ", "-")


def parse_local_name(stem: str, folder: str) -> dict | None:
    """Read HLTV-style names: `<event>-<a>-vs-<b>-bo3/<a>-vs-<b>-m1-mirage`, with or without the event in both."""
    folder = re.sub(r"-bo\d.*$", "", slug(folder))
    match = ARCHIVE_NAME.fullmatch(re.sub(r"\s*(\(\d+\))$", r"\1", stem.lower().replace("_", "-").replace(" ", "-")))
    if not match or map_key(match[4]) not in MAPS:
        return None
    a, b, number, name, part = match.groups()
    event = ""
    if f"-{a}-vs-" in f"-{folder}":
        event = f"-{folder}".split(f"-{a}-vs-")[0].strip("-")
    elif "-vs-" in folder:
        # The file name repeats the event, so its first part ends with the team
        event = next((e for e in (folder[:i] for i in range(len(folder), 0, -1) if folder[i:i + 1] == "-")
                      if a.startswith(f"{e}-") and f"{a}-vs-" in f"{folder}-"), "")
    if year := re.match(r"(.+-(?:20\d\d|season-\d+))-(.+)", a):
        event, a = event or year[1], year[2]
    event = re.sub(r"-(stage-\d+|playoffs)$", "", event)
    return dict(event=event, team1=a.replace("-", " "), team2=b.replace("-", " "), map_name=f"de_{map_key(name)}",
                ordinal=int(number) if number else None, partial=bool(part))


def archive_tool(path: Path) -> str:
    """The reader for a .rar. unrar goes first on real RAR files, since bsdtar cannot read all of them."""
    with path.open("rb") as source:
        names = ("unrar", "bsdtar", "7z") if source.read(4) == b"Rar!" else ("bsdtar", "7z")
    tool = next((t for t in names if shutil.which(t)), None)
    if not tool:
        raise RuntimeError("Install unrar, bsdtar or 7z to read .rar files")
    return tool


def archive_members(path: Path) -> list[tuple[str, int]]:
    """Replay names and sizes inside a .zip or .rar."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            return [(i.filename, i.file_size) for i in archive.infolist() if i.filename.lower().endswith(".dem")]
    tool = archive_tool(path)
    cmd = {"bsdtar": ["bsdtar", "-tf", str(path)], "unrar": ["unrar", "lb", str(path)],
           "7z": ["7z", "l", "-ba", "-slt", str(path)]}[tool]
    lines = subprocess.check_output(cmd, text=True).splitlines()
    return [(n, 1_000_000_000) for n in (line.removeprefix("Path = ") for line in lines) if n.lower().endswith(".dem")]


def extract_member(path: Path, member: str, dest: Path) -> None:
    """Write one replay to `dest`. The archive is only read."""
    with dest.open("wb") as out:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive, archive.open(member) as source:
                shutil.copyfileobj(source, out, 1 << 20)
            return
        tool = archive_tool(path)
        cmd = {"bsdtar": ["bsdtar", "-xOf", str(path), member], "unrar": ["unrar", "p", "-inul", str(path), member],
               "7z": ["7z", "e", "-so", str(path), member]}[tool]
        subprocess.run(cmd, check=True, stdout=out)


def same_event_name(event: str, local: str) -> bool:
    """HLTV drops accented letters from file names: "IEM Krak\u00f3w 2026" becomes "iem-krakw-2026".

    One word of five or more letters may lack one letter. Numbers and all other words must be equal."""
    a, b = words(event).split(), words(local).split()
    if a == b:
        return True
    differ = [(x, y) for x, y in zip(a, b) if x != y]
    return len(a) == len(b) and len(differ) == 1 and all(
        len(x) >= 5 and x.isalpha() and y in {x[:i] + x[i + 1:] for i, c in enumerate(x) if c in "aceilnosuyz"}
        for x, y in differ)


def public_spelling(local: str, public: dict[str, str]) -> str:
    """The public event name for a file name with a dropped letter. Empty when none fits, or more than one."""
    if words(local) in public:
        return ""  # Already spelled correctly
    fits = [name for name in public.values() if same_event_name(name, local)]
    return fits[0] if len(fits) == 1 else ""


def identify_replay(path: Path) -> dict | None:
    """Teams and map from the replay itself, for files that were renamed."""
    from auto_observer.demo.parser import parse_demo

    parsed = parse_demo(path)
    clans = list(dict.fromkeys(c for c in parsed.roster.team_clans if c))
    if len(clans) != 2:
        return None
    return dict(event="", team1=clans[0], team2=clans[1], map_name=parsed.map_name, ordinal=None, partial=False,
                no_number=True)


def local_rows(folder: Path, events: list[str], public: list[str] = ()) -> tuple[list[dict], list[dict]]:
    """Replays that a person downloaded. Files are only read, never moved or changed.

    `events` are the names the person asked for. `public` are the names in the public replay sets. They only correct
    the spelling in a file name, and only when exactly one of them fits."""
    rows, review = [], []
    public = {words(e): e for e in public if e}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        kind = path.suffix.lower()
        try:
            if kind == ".dem":
                found = [(path.stem, path.parent.name if path.parent != folder else "", None, path.stat().st_size)]
            elif kind in (".rar", ".zip", ".tgz", ".7z"):  # Downloads are sometimes RAR files named .tgz
                found = [(Path(m).stem, path.stem, m, size) for m, size in archive_members(path)]
            else:
                continue
        except Exception as exc:
            review.append({"replay": str(path), "reason": f"cannot open: {exc}"})
            continue
        for stem, parent, member, size in found:
            label = f"{path}:{member}" if member else str(path)
            info = parse_local_name(stem, parent)
            if not info and not member:
                try:
                    info = identify_replay(path)
                except Exception as exc:
                    review.append({"replay": label, "reason": f"cannot read replay: {exc}"})
                    continue
            if not info:
                review.append({"replay": label, "reason": "teams and map not recognized"})
                continue
            event = next((e for e in events if words(e) == words(info["event"])), "") or \
                next((e for e in events if same_event_name(e, info["event"])), "") or \
                public_spelling(info["event"], public) or \
                info["event"].replace("-", " ") or (events[0] if len(events) == 1 else "")
            if not event:
                review.append({"replay": label, "reason": "event not recognized. Name it with --event"})
                continue
            teams = sorted((normalized(info["team1"]), normalized(info["team2"])))
            rows.append(dict(info, source="local", event=event, match_date=None, file_name=label, demo_bytes=size,
                             match_id=fingerprint(words(event), teams, slug(parent)),
                             **({"archive": str(path.resolve()), "member": member} if member
                                else {"demo_path": str(path.resolve())})))
    return rows, review


def add_local(public: list[dict], local: list[dict]) -> list[dict]:
    """Prefer a file that is already here. Two public candidates mean a rematch, which stays ambiguous."""
    def key(row):
        return (words(row["event"]), frozenset((normalized(row["team1"]), normalized(row["team2"]))),
                map_key(row["map_name"]))

    drop = set()
    for row in local:
        same = [i for i, r in enumerate(public) if key(r) == key(row) and not r.get("partial")
                and (row.get("no_number") or replay_ordinal(r) == replay_ordinal(row))]
        if len(same) == 1 and not row["partial"]:
            drop.add(same[0])
            row["match_id"] = public[same[0]]["match_id"]
            row["ordinal"] = replay_ordinal(public[same[0]])
            row.pop("no_number", None)
    return local + [r for i, r in enumerate(public) if i not in drop]


def drop_duplicate_rows(rows: list[dict]) -> list[dict]:
    """Keep one replay per HLTV match and map. Earlier sources win, whole replays before split ones."""
    seen = {}
    for row in sorted(rows, key=lambda r: bool(r.get("partial"))):
        key = str(row["match_id"]), replay_ordinal(row), replay_map(row)
        if row.get("partial") and key in seen and seen[key].get("partial"):
            continue
        seen.setdefault(key, row)
    return list(seen.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vod", required=True, help="Official broadcast URL")
    parser.add_argument("--event", required=True, help="Exact source event name")
    parser.add_argument("--series-id", help="Restrict to one source series")
    parser.add_argument("--index", type=Path, help="Existing OpenCS2 CSV instead of Hub metadata")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review_path = args.out.with_suffix(".review.json")
    if args.out.exists() or review_path.exists():
        parser.error("Choose a new output name to preserve existing matches and review notes")
    cmd = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
           "--skip-download", "-J", "--", args.vod]
    video = json.loads(subprocess.check_output(cmd))
    if not video.get("chapters"):
        parser.error("No chapter metadata. Check the source before adding windows.")
    if args.index:
        df = pl.read_csv(args.index, columns=COLUMNS, schema_overrides={"match_id": pl.String})
    else:
        df = fetch_index(args.out.parent / "opencs2-index")
    df = df.filter(pl.col("event") == args.event)
    if args.series_id:
        df = df.filter(pl.col("match_id").cast(pl.String) == args.series_id)
    catalog, review = make_catalog(df.to_dicts(), video)
    write_json(review_path, {"unmatched_or_out_of_scope": review})
    if not catalog["series"]:
        parser.error(f"No unambiguous matches. See {review_path}")
    jobs = jobs_from_catalog(catalog)
    write_json(args.out, catalog)
    print(f"{len(jobs)} maps, {sum(j['demo_bytes'] for j in jobs)/1e9:.2f} GB of demos. "
          f"{len(review)} chapters omitted. See {review_path}")


if __name__ == "__main__":
    main()
