"""Offline tests for broadcast matching, the queue, disk limits and cleanup."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from auto_observer import collect as col
from auto_observer import discover as disc
from auto_observer import pipeline as pipe

HUD = Path("configs/huds/esl_2026.yaml")


def replay(name, sid="1", event="IEM Test 2026", **extra):
    sha = "ab" * 32
    row, = disc.archive_rows([dict(rfilename=f"iem_test_2026/{sid}-x/{name}.dem", size=12, lfs=dict(sha256=sha))])
    return dict(row, event=event, **extra)


def show(chapters, title="IEM Test 2026 - Day 1", url="https://example.com/show", **extra):
    marks = [dict(title=t, start_time=1000 * i, end_time=1000 * (i + 1)) for i, t in enumerate(chapters)]
    return dict(title=title, webpage_url=url, duration=1000 * len(chapters) + 60, chapters=marks, **extra)


def names(catalog):
    return [m["name"] for s in catalog["series"] for m in s["maps"]]


def test_archive_names():
    assert replay("the-mongolz-vs-betboom-m2-mirage")["ordinal"] == 2
    bo1 = replay("g2-vs-m80-dust2")
    assert (bo1["team1"], bo1["team2"], bo1["ordinal"], bo1["map_name"]) == ("g2", "m80", None, "de_dust2")
    assert replay("a-vs-b-m1-nuke-p2")["partial"]
    copy = replay("g2-vs-spirit-m1-overpass(1)")
    assert not copy["partial"] and disc.replay_map(copy) == "overpass"
    assert disc.archive_rows([dict(rfilename="README.md", size=1, lfs=None)]) == []


def test_numbered_and_best_of_one_chapters():
    rows = [replay("natus-vincere-vs-betboom-m1-nuke"), replay("g2-vs-m80-dust2", "2"), replay("a-vs-b-m1-train", "3")]
    video = show(["Natus Vincere vs BetBoom Team - Map 1 (Nuke)", "G2 Esports vs M80 - Dust2", "A vs B (Train)", "Studio"])
    catalog, review = disc.match_videos(rows, [video])
    # The last chapter has no number, so it must not match a numbered replay
    assert names(catalog) == ["natus-vincere-vs-betboom-m1-nuke", "g2-vs-m80-dust2"]
    assert [r["reason"] for r in review] == ["0 matching demos"]


def test_uncertain_matches_go_to_review():
    chapter = "A vs B - Map 1 (Nuke)"
    twice = [replay("a-vs-b-m1-nuke", "1"), replay("b-vs-a-m1-nuke", "2")]
    for rows, videos, reason in [
        (twice, [show([chapter])], "2 matching demos"),
        ([replay("a-vs-b-m1-nuke-p1")], [show([chapter])], "replay is split into parts"),
        (twice[:1], [show([chapter, chapter])], "demo matched multiple chapters"),
        (twice[:1], [show([chapter], title="IEM Other 2026 - Day 1")], "0 matching demos"),
        (twice[:1], [show(["Great plays"])], "no usable map chapters"),
    ]:
        catalog, review = disc.match_videos(rows, videos)
        assert catalog["series"] == [] and {r["reason"] for r in review} == {reason}
    late = [replay("a-vs-b-m1-nuke", match_date="2026-04-10 10:00:00")]
    assert not disc.match_videos(late, [show([chapter], upload_date="20260415")])[0]["series"]
    assert disc.match_videos(late, [show([chapter], upload_date="20260411")])[0]["series"]


def test_cut_off_broadcast_goes_to_review():
    video = dict(show(["A vs B - Map 1 (Nuke)"]), duration=1000)
    catalog, review = disc.match_videos([replay("a-vs-b-m1-nuke")], [video])
    assert not catalog["series"] and review[0]["reason"] == "video ends during this map"


def test_metadata_retries_until_official_chapters(tmp_path, monkeypatch):
    answers = [show(["Great plays"]), show(["A vs B - Map 1 (Nuke)"])]
    monkeypatch.setattr(disc, "yt_metadata", lambda *a: json.dumps(answers.pop(0)))
    for _ in range(2):  # The second call uses the cache
        assert disc.video_metadata("https://example.com/show", tmp_path)["chapters"][0]["title"][:1] == "A"
    assert answers == []


def test_one_series_video_needs_every_map_named():
    rows = [replay("a-vs-b-m1-nuke"), replay("a-vs-b-m2-mirage")]
    title = "A vs. B - IEM Test 2026 - Group A"
    good, _ = disc.match_videos(rows, [show(["Nuke Round 1", "x", "Mirage Round 1 | 3k"], title)])
    assert names(good) == ["a-vs-b-m1-nuke", "a-vs-b-m2-mirage"]
    assert good["series"][0]["maps"][1]["vod_start_sec"] < 2000
    # YouTube sometimes names the wrong map
    bad, review = disc.match_videos(rows, [show(["Round 1", "x", "Nuke Round 1"], title)])
    assert not bad["series"] and review[0]["reason"] == "chapters do not name every map"
    # A full show wins over a one-series video, and a map is queued once
    both, _ = disc.match_videos(rows, [show(["Nuke Round 1", "x", "Mirage Round 1"], title, "https://example.com/one"),
                                       show(["A vs B - Map 1 (Nuke)"])])
    assert [m["vod_url"][-4:] for m in both["series"][0]["maps"]] == ["show", "/one"]


def test_sources_are_not_duplicated():
    first = dict(replay("a-vs-b-m1-nuke"), source="opencs2")
    assert disc.drop_duplicate_rows([first, replay("a-vs-b-m1-nuke")]) == [first]


def test_notebook_loader_reads_the_catalog(tmp_path):
    """Run the loader from notebook 01 itself on a catalog written by the finder."""
    catalog, _ = disc.match_videos([replay("a-vs-b-m1-nuke")], [show(["A vs B - Map 1 (Nuke)"])])
    path = tmp_path / "matches.json"
    pipe.write_json(path, catalog)
    cells = json.loads(Path("01_dataset_creation_colab.ipynb").read_text())["cells"]
    source = next("".join(c["source"]) for c in cells if "def load_matches_config" in "".join(c["source"]))
    scope = {"json": json, "Path": Path}
    exec(source[source.index("def load_matches_config"):source.index("MATCHES = load_matches_config")], scope)
    job, = scope["load_matches_config"](path, tmp_path / "demos", tmp_path / "vods")
    ours = catalog["series"][0]["maps"][0]
    for key in ("demo_url", "vod_url", "vod_start_sec", "vod_end_sec", "match_id"):
        assert job[key] == ours[key]
    assert job["demo_path"].endswith("a-vs-b-m1-nuke.dem")


def write_features(demo, stage, match_id, use_map_assets):
    t = 12
    np.savez(stage / "round_01.npz", ticks=np.arange(t) * 16, player_steamids=np.arange(1, 11), round_num=1,
             map_name="de_nuke", tick_rate=64, sample_every_ticks=16, freeze_end_tick=0, end_tick=t * 16,
             bomb_plant_tick=-1, player_names=np.arange(10), X_player=np.zeros((t, 10, 63)),
             X_edge=np.zeros((t, 10, 10, 13)), X_global=np.zeros((t, 17)), positions=np.zeros((t, 10, 3)),
             time_since_death=np.zeros((t, 10)), is_alive=np.ones((t, 10)), kill_events=np.empty((0, 3)),
             damage_events=np.empty((0, 4)), auto_director_target=np.zeros(t))
    (stage / "features_meta.json").write_text(json.dumps(dict(map_name="de_nuke", num_rounds=1)))


class World:
    """Fake network, FFmpeg and label reader. The queue, stages and cleanup are the real code."""

    def __init__(self, tmp_path, monkeypatch):
        self.root, self.work = tmp_path / "work" / "collect", tmp_path / "work"
        self.downloads, self.bad, self.crash, self.empty, self.broken = [], set(), None, set(), set()
        monkeypatch.setattr(pipe.urllib.request, "urlopen", self.demo)
        self.real_run = pipe.subprocess.run
        monkeypatch.setattr(pipe.subprocess, "run", self.command)
        monkeypatch.setattr(pipe, "broadcast_bytes", lambda url: 20_000)
        monkeypatch.setattr(pipe, "check_duration", lambda *a, **kw: None)
        monkeypatch.setattr(pipe, "CLIP_BYTES_PER_SECOND", 1)
        monkeypatch.setattr(pipe, "extract_and_save_demo_features", write_features)
        monkeypatch.setattr(pipe, "align_match_vod_to_demo", self.align)
        self.catalog = {"series": [dict(series_id=str(i), archive_name=str(i), maps=[
            dict(match_id=f"s{i}_m1", name="m", demo_url=f"https://example.com/{i}.dem", demo_bytes=33, vod_start_sec=0,
                 vod_end_sec=20, vod_url=f"https://example.com/{'shared' if i < 2 else i}")]) for i in range(3)]}

    def demo(self, url, timeout):
        import io
        self.downloads.append(url)
        return io.BytesIO(b"PBDEMS2\0" + url.encode())

    def command(self, cmd, check=False, **kw):
        if cmd[0] == "bsdtar":  # Reading a local archive is not faked
            return self.real_run(cmd, check=check, **kw)
        out = Path(cmd[cmd.index("-o") + 1] if "-o" in cmd else cmd[-1])
        if "-o" in cmd:
            self.downloads.append(cmd[-1])
        out.write_bytes(b"v" * 100)

    def align(self, manifest, stage, **kw):
        if manifest.match_id == self.crash:
            raise KeyboardInterrupt
        if manifest.match_id in self.broken:
            raise RuntimeError("decoder stopped")
        passed = 0 if manifest.match_id in self.bad else 1
        end = 15 if manifest.match_id in self.empty else 191
        (stage / "alignment_summary.json").write_text(json.dumps(dict(
            anchored_rounds=1, qa_counts=dict(passed=passed), roster_lock_score=99)))
        pl.DataFrame(dict(start_tick=[0], end_tick=[end], observed_steamid=[1], camera_state=["in_eye"],
                          confidence=[1.0], round_num=[1], qa_status=["passed"])).write_parquet(stage / "labels.parquet")

    def go(self, **kw):
        self.downloads.clear()
        args = dict(max_maps=3, cap=10**12, reserve=0, workspace=self.work)
        return col.collect(self.catalog, self.root, HUD, **{**args, **kw})

    def raw(self):
        return {p.name for p in (self.root / "raw").iterdir()}


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_failed_map_does_not_block_others(world):
    world.broken = {"s1_m1"}
    code, result = world.go()
    assert code == col.EXIT_PARTIAL and result["status"] == "partial"
    assert (result["passed"], result["failed"]) == (2, 1) and "s1_m1" in result["not_passed"]
    assert set(result["dataset"]["valid_steps"]) == {"s0_m1", "s2_m1"}
    # The failure is final until asked, and nothing is fetched again
    assert world.go()[0] == col.EXIT_PARTIAL and world.downloads == []
    world.broken = set()
    assert world.go(retry_failed=True)[0] == col.EXIT_OK


def test_map_without_usable_labels_is_dropped(world):
    world.empty = {"s0_m1"}
    code, result = world.go()
    assert code == col.EXIT_PARTIAL and set(result["dataset"]["valid_steps"]) == {"s1_m1", "s2_m1"}


def test_resume_after_interruption(world):
    world.crash = "s1_m1"
    with pytest.raises(KeyboardInterrupt):
        world.go()
    state = json.loads((world.root / "queue.json").read_text())["maps"]
    assert [state[f"s{i}_m1"]["status"] for i in range(3)] == ["passed", "aligning", "queued"]
    world.crash = None
    code, first = world.go()
    assert code == col.EXIT_OK and world.downloads == ["https://example.com/2.dem", "https://example.com/2"]
    code, second = world.go()
    assert code == col.EXIT_OK and world.downloads == [] and second["dataset"] == first["dataset"]


def test_repeated_download_failures_stop_the_run(world, monkeypatch):
    def offline(*args, **kw):
        world.downloads.append("try")
        raise OSError("no network")

    monkeypatch.setattr(pipe.urllib.request, "urlopen", offline)
    monkeypatch.setattr(col, "MAX_DOWNLOAD_FAILURES", 2)
    code, result = world.go()
    assert code == col.EXIT_NOTHING and result["queued"] == 1 and len(world.downloads) == 2
    monkeypatch.setattr(pipe.urllib.request, "urlopen", world.demo)
    assert world.go()[0] == col.EXIT_OK


def test_disk_cap_and_reserve_stop_cleanly(world, monkeypatch):
    code, result = world.go(cap=10_000)
    assert code == col.EXIT_DISK and result["queued"] == 3 and world.raw() == {"s0_m1.dem"}
    free = type("Usage", (), {"free": 60 * col.GB})
    monkeypatch.setattr(col.shutil, "disk_usage", lambda path: free)
    assert world.go(reserve=60 * col.GB)[0] == col.EXIT_DISK
    assert world.go(reserve=50 * col.GB)[0] == col.EXIT_OK


def test_cleanup_only_touches_recorded_files_of_passed_maps(world):
    world.bad = {"s1_m1"}
    raw = world.root / "raw"
    raw.mkdir(parents=True)
    (raw / "mine.mp4").write_text("keep")
    outside = world.work / "friend-drive" / "video.mp4"
    outside.parent.mkdir()
    outside.write_text("keep")
    jobs = pipe.jobs_from_catalog(world.catalog)
    # A replay that was already there was not downloaded by this collection
    (raw / "s2_m1.dem").write_bytes(b"PBDEMS2\0" + b"o" * 25)
    world.go(remove_video=True, remove_replays=True)
    left = world.raw()
    assert {"mine.mp4", "s2_m1.dem", "s1_m1.dem", pipe.clip_name(jobs[1])} <= left
    # Shared by s0 and the failed s1, so it stays
    assert pipe.broadcast_name(jobs[0]["vod_url"]) in left and pipe.broadcast_name(jobs[2]["vod_url"]) not in left
    assert not {"s0_m1.dem", pipe.clip_name(jobs[0]), pipe.clip_name(jobs[2])} & left
    assert outside.read_text() == "keep"
    # Finished maps need no raw files
    assert world.go(remove_video=True)[1]["passed"] == 2 and world.downloads == []


def test_ledger_refuses_changed_linked_and_outside_files(world, tmp_path):
    raw = world.root / "raw"
    raw.mkdir(parents=True)
    ledger = col.Ledger(world.root, world.work, 10**12, 0)
    changed, target = raw / "changed.mp4", tmp_path / "target.mp4"
    changed.write_text("a")
    ledger.after(changed, "https://example.com")
    changed.write_text("edited")
    target.write_text("keep")
    (raw / "link.mp4").symlink_to(target)
    assert not ledger.remove(changed) and not ledger.remove(raw / "link.mp4") and not ledger.remove(target)
    assert changed.exists() and target.exists()


def test_new_maps_are_appended(world):
    more = {"series": [dict(series_id="0", archive_name="0", maps=[
        dict(world.catalog["series"][0]["maps"][0], vod_start_sec=5), dict(match_id="s0_m2")])]}
    merged = col.merge_catalog(world.catalog, more)
    assert [m["match_id"] for m in merged["series"][0]["maps"]] == ["s0_m1", "s0_m2"]
    assert merged["series"][0]["maps"][0]["vod_start_sec"] == 0


def snapshot(folder):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def downloads(tmp_path):
    """Hand-made downloads: a loose replay, a .zip, a .rar and files that need a person."""
    import tarfile
    import zipfile
    folder = tmp_path / "downloads"
    series = folder / "iem-test-2026-a-vs-b-bo3"
    series.mkdir(parents=True)
    (series / "a-vs-b-m1-nuke.dem").write_bytes(b"PBDEMS2\0one")
    with zipfile.ZipFile(folder / "IEM-Test-2026-Stage-1-c-vs-d-bo1-x1Yz.zip", "w") as archive:
        archive.writestr("c-vs-d-mirage.dem", b"PBDEMS2\0two")
    inner = tmp_path / "e-vs-f-m2-inferno.dem"
    inner.write_bytes(b"PBDEMS2\0three")
    # bsdtar detects the format from the content, so this follows the same path as a real .rar
    with tarfile.open(folder / "iem-test-2026-e-vs-f-bo3.rar", "w") as archive:
        archive.add(inner, inner.name)
    (folder / "holiday.dem").write_bytes(b"not a replay")
    (folder / "broken.zip").write_bytes(b"not an archive")
    (folder / "notes.txt").write_text("ignored")
    return folder


def test_local_names():
    for stem, folder, expected in [
        ("furia-vs-falcons-m1-mirage", "iem-cologne-major-2026-furia-vs-falcons-bo5",
         ("iem-cologne-major-2026", "furia", "falcons", 1)),
        ("esl-pro-league-season-24-aurora-vs-9z-m1-dust2", "", ("esl-pro-league-season-24", "aurora", "9z", 1)),
        ("g2-vs-m80-dust2", "IEM-Cologne-Major-2026-Stage-1-g2-vs-m80-bo1-AbC", ("iem-cologne-major-2026", "g2", "m80", None)),
    ]:
        info = disc.parse_local_name(stem, folder)
        assert (info["event"], info["team1"], info["team2"], info["ordinal"]) == expected
    assert disc.parse_local_name("match1", "") is None


@pytest.mark.skipif(not disc.shutil.which("bsdtar"), reason="needs bsdtar")
def test_local_folder_end_to_end(world, downloads):
    before = snapshot(downloads)
    rows, review = disc.local_rows(downloads, [])
    assert {r["event"] for r in rows} == {"iem test 2026"} and len(rows) == 3
    assert {Path(r["replay"]).name for r in review} == {"holiday.dem", "broken.zip"}
    video = show(["A vs B - Map 1 (Nuke)", "C vs D (Mirage)", "E vs F - Map 2 (Inferno)"])
    world.catalog, _ = disc.match_videos(rows, [video])
    jobs = pipe.jobs_from_catalog(world.catalog)
    for item in (m for s in world.catalog["series"] for m in s["maps"]):
        item["map_name"] = "de_nuke"  # What the fake reader reports
    code, result = world.go(remove_replays=True, remove_video=True)
    assert code == col.EXIT_OK and result["passed"] == 3 and world.downloads == ["https://example.com/show"]
    assert {(world.root / "raw" / f"{j['match_id']}.dem").read_bytes()[8:] for j in jobs} == {b"one", b"two", b"three"}
    assert snapshot(downloads) == before


def test_event_name_without_its_accented_letter(tmp_path):
    """HLTV writes Krakow with an accent, and drops that letter from its file names."""
    assert disc.same_event_name("IEM Krakow 2026", "iem-krakw-2026")
    for other in ("iem-krakw-2025", "iem-krak-2026", "iem-krakaw-2026", "iem-krakw", "em-krakw-2026", "iem-rio-2026"):
        assert not disc.same_event_name("IEM Krakow 2026", other)
    assert not disc.same_event_name("ESL Pro League Season 24", "esl-pro-league-season-2")
    folder = tmp_path / "iem-krakw-2026-a-vs-b-bo3-xYz_1"
    folder.mkdir()
    (folder / "a-vs-b-m1-nuke.dem").write_bytes(b"x")
    assert [r["event"] for r in disc.local_rows(tmp_path, ["IEM Krakow 2026"])[0]] == ["IEM Krakow 2026"]


def test_accented_and_plain_event_names_are_the_same(tmp_path):
    """The person, the public sets and the video titles can each write the accent or leave it out."""
    accented, plain = "IEM Krak\u00f3w 2026", "IEM Krakow 2026"
    assert disc.words(accented) == disc.words("IEM Krako\u0301w 2026") == disc.words(plain) == "iem krakow 2026"
    assert disc.words("\u0141\u00f3d\u017a Malm\u00f6") == "lodz malmo"
    assert disc.parse_local_name("a-vs-b-m1-nuke", "iem-krak\u00f3w-2026-a-vs-b-bo3")["event"] == "iem-krakow-2026"
    (tmp_path / "iem-krakw-2026-a-vs-b-m1-nuke.dem").write_bytes(b"x")
    for asked in (accented, plain):
        for public in (accented, plain):
            local, _ = disc.local_rows(tmp_path, [asked])
            rows = disc.add_local([replay("a-vs-b-m1-nuke", "77", event=public)], local)
            assert [(r["source"], r["match_id"], r["event"]) for r in rows] == [("local", "77", asked)]
            assert names(disc.match_videos(rows, [show(["A vs B - Map 1 (Nuke)"], title=f"{public} - Day 1")])[0])


def test_public_names_correct_the_spelling_without_event(tmp_path):
    (tmp_path / "iem-krakw-2026-a-vs-b-m1-nuke.dem").write_bytes(b"x")

    def event(public):
        return disc.local_rows(tmp_path, [], public)[0][0]["event"]
    assert event(["IEM Rio 2026", "IEM Krak\u00f3w 2026", "IEM Krak\u00f3w 2026", None]) == "IEM Krak\u00f3w 2026"
    assert event(["IEM Krakow 2025", "IEM Rio 2026"]) == "iem krakw 2026"
    assert event(["IEM Krakow 2026", "IEM Krakew 2026"]) == "iem krakw 2026"  # Two fit, so neither is chosen
    assert event(["IEM Krakow 2026", "IEM Krakw 2026"]) == "iem krakw 2026"  # A correct spelling is left alone


def test_replay_folder_alone_finds_the_event(tmp_path, monkeypatch):
    folder = tmp_path / "replays"
    folder.mkdir()
    (folder / "iem-krakw-2026-a-vs-b-m1-nuke.dem").write_bytes(b"x")
    asked = []
    monkeypatch.setattr(disc, "fetch_index", lambda cache: None)
    monkeypatch.setattr(disc, "opencs2_rows", lambda df: [])
    monkeypatch.setattr(disc, "fetch_archive", lambda: [replay("a-vs-b-m1-nuke", "77", event="IEM Krak\u00f3w 2026")])
    monkeypatch.setattr(disc, "find_broadcasts", lambda event: asked.append(event) or [("https://example.com/show", "Day 1")])
    monkeypatch.setattr(disc, "video_metadata", lambda url, cache: show(["A vs B - Map 1 (Nuke)"], title="IEM Krakow 2026 - Day 1"))
    catalog, review = col.find([], [], [], tmp_path, folder)
    assert asked == ["IEM Krak\u00f3w 2026"] and review == []
    assert [s["series_id"] for s in catalog["series"]] == ["77"] and catalog["series"][0]["maps"][0]["demo_path"]


def test_replay_identified_from_its_content(tmp_path, monkeypatch):
    path = tmp_path / "renamed.dem"
    path.write_bytes(b"x")
    monkeypatch.setattr(disc, "identify_replay", lambda p: dict(
        event="", team1="Team A", team2="B", map_name="de_nuke", ordinal=None, partial=False, no_number=True))
    assert disc.local_rows(tmp_path, [])[1][0]["reason"].startswith("event not recognized")
    rows, _ = disc.local_rows(tmp_path, ["IEM Test 2026"])
    assert len(disc.match_videos(rows, [show(["A vs B - Map 2 (Nuke)"])])[0]["series"]) == 1
    # Two meetings on the same map cannot be told apart
    twice = show(["A vs B - Map 2 (Nuke)", "Studio", "A vs B - Map 1 (Nuke)"])
    assert not disc.match_videos(rows, [twice])[0]["series"]


def test_local_replay_replaces_one_public_match_only(tmp_path):
    (tmp_path / "iem-test-2026-a-vs-b-m1-nuke.dem").write_bytes(b"x")
    local, _ = disc.local_rows(tmp_path, [])
    merged = disc.add_local([replay("a-vs-b-m1-nuke", "77")], local)
    assert [r["source"] for r in merged] == ["local"] and merged[0]["match_id"] == "77"
    local, _ = disc.local_rows(tmp_path, [])
    assert len(disc.add_local([replay("a-vs-b-m1-nuke", "77"), replay("b-vs-a-m1-nuke", "78")], local)) == 3


def test_chosen_series_only(world):
    """Broadcasts that unselected maps still need are kept, and earlier maps stay in the dataset."""
    assert world.go(only=["0"], remove_video=True)[1]["passed"] == 1
    assert any(n.startswith("broadcast") for n in world.raw())  # Series 1 is in the same video
    code, result = world.go(only=["2"])
    assert code == col.EXIT_OK and result["passed"] == 1 and result["dataset"]["rounds"] == 2


@pytest.mark.skipif(not disc.shutil.which("bsdtar"), reason="needs bsdtar")
def test_rar_named_tgz(tmp_path):
    import tarfile
    (tmp_path / "a-vs-b-m1-nuke.dem").write_bytes(b"PBDEMS2")
    folder = tmp_path / "in"
    folder.mkdir()
    with tarfile.open(folder / "iem-test-2026-a-vs-b-bo3.tgz", "w") as archive:
        archive.add(tmp_path / "a-vs-b-m1-nuke.dem", "a-vs-b-m1-nuke.dem")
    assert [r["map_name"] for r in disc.local_rows(folder, [])[0]] == ["de_nuke"]


def test_import_from_another_collection(world, tmp_path):
    world.bad = {"s2_m1"}
    assert world.go()[1]["passed"] == 2
    other, root, hud = world.root, world.work / "main", HUD
    queue = json.loads((other / "queue.json").read_text())
    for row in queue["maps"].values():  # As written on Windows
        row.update({k: row[k].replace("/", "\\") for k in ("features", "aligned") if k in row})
    (other / "queue.json").write_text(json.dumps(queue))
    damaged = next((other / "features" / "s1_m1").glob("*/*.npz"))
    good = damaged.read_bytes()
    damaged.write_bytes(b"x")
    before = snapshot(other)
    added, refused = col.import_results(other, world.catalog, root, hud, False)
    assert added == 1 and len(refused) == 1 and "s1_m1" in refused[0] and snapshot(other) == before
    damaged.write_bytes(good)
    assert col.import_results(other, world.catalog, root, hud, False) == (1, [])
    assert col.import_results(other, world.catalog, root, hud, False) == (0, [])
    world.root, world.bad = root, set()
    code, result = world.go()
    assert code == col.EXIT_OK and result["passed"] == 3 and result["dataset"]["rounds"] == 3
    assert len(world.downloads) == 2  # Only the map that had not passed


def test_one_video_download_at_a_time(tmp_path):
    import threading
    import time
    ledgers = [col.Ledger(tmp_path / n, tmp_path, 1, 0) for n in "ab"]
    active, most = [], []

    def work(ledger):
        with ledger.download_turn():
            active.append(1)
            most.append(len(active))
            time.sleep(0.2)
            active.pop()
    threads = [threading.Thread(target=work, args=(x,)) for x in ledgers]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert most == [1, 1]
