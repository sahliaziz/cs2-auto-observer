"""Offline regressions for catalog discovery, acquisition and series grouping."""

import io
import json

import numpy as np
import polars as pl
import pytest

from auto_observer import pipeline as pipe
from auto_observer.dataset.builder import compute_switch_flags
from auto_observer.demo.parser import _parse_float_convar
from auto_observer.discover import make_catalog


def pilot():
    return json.loads(pipe.PILOT.read_text())


def test_chapters_match_actual_map_number_and_teams():
    replay = dict(team1="Red Canids", team2="Vitality", match_id="123",
                  file_name="demos/123/vitality-vs-red-canids-m2-overpass.dem",
                  map_name="de_overpass", demo_bytes=20, match_date="2026-04-13")
    video = dict(webpage_url="https://example.com/vod", duration=5100, upload_date="20260413",
                 chapters=[dict(title="Other vs Team - Map 2 (Overpass)", start_time=20, end_time=600),
                           dict(title="Team Vitality vs RED Canids - Map 1 (Overpass)",
                                start_time=700, end_time=1400),
                           dict(title="Team Vitality vs RED Canids - Map 2 (Overpass)",
                                start_time=1600, end_time=5080)])
    catalog, skipped = make_catalog([replay], video)
    job, = pipe.jobs_from_catalog(catalog)
    assert (job["vod_start_sec"], job["vod_end_sec"]) == (1510, 5100)
    assert job["series_id"] == "123" and len(skipped) == 2
    ambiguous, _ = make_catalog([replay, dict(replay, match_id="124")], video)
    assert ambiguous["series"] == []
    video["chapters"].append(dict(video["chapters"][-1], start_time=1700))
    assert not make_catalog([replay], video)[0]["series"]


def test_fail_before_fetch(tmp_path):
    data = pilot()
    first, second = data["series"][0]["maps"]
    assert len(pipe.jobs_from_catalog(data)) == 2
    with pytest.raises(ValueError, match="exceed"):
        pipe.run(pipe.PILOT, tmp_path, tmp_path / "unused", max_maps=1)
    assert not (tmp_path / "raw").exists()
    for bad in ["../unsafe", first["match_id"]]:
        second["match_id"] = bad
        with pytest.raises(ValueError, match="match_id"):
            pipe.jobs_from_catalog(data)
    second.update(match_id="ok", vod_start_sec=None)
    with pytest.raises(ValueError, match="boundaries"):
        pipe.jobs_from_catalog(data)


def test_partial_and_invalid_downloads_never_become_demos(tmp_path, monkeypatch):
    path = tmp_path / "map.dem"
    job = {"demo_url": "https://example.com/map.dem", "demo_bytes": 12}
    for payload in [b"invalid HTML", b"PBDEMS2\0"]:
        monkeypatch.setattr(pipe.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(payload))
        with pytest.raises(ValueError):
            pipe.acquire_demo(job, path, False)
        assert not path.exists()
    payload = b"PBDEMS2\0abcd"
    sha = pipe.acquire_demo(job, path, False)
    assert pipe.acquire_demo(job, path, True) == sha
    with pytest.raises(ValueError, match="checksum"):
        pipe.acquire_demo(dict(job, sha256="bad"), path, True)


def test_stage_resume_and_corrupt_cache(tmp_path):
    def fail(folder):
        (folder / "partial").touch()
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        pipe.cached_stage(tmp_path, "key", fail)
    assert not (tmp_path / "key").exists()
    out = pipe.cached_stage(tmp_path, "key", lambda d: (d / "done").touch())
    assert pipe.cached_stage(tmp_path, "key", fail) == out
    (out / "done").write_text("changed")
    with pytest.raises(ValueError, match="Damaged"):
        pipe.cached_stage(tmp_path, "key", fail)


def test_pilot_retains_series_and_masks_gaps(tmp_path):
    pairs = []
    groups = {}
    targets = np.array([1, 2, -1, 3, 3])
    assert compute_switch_flags(targets, targets >= 0).tolist() == [False, True, False, False, False]
    for job in pipe.jobs_from_catalog(pilot()):
        key = job["match_id"]
        folder = tmp_path / key
        folder.mkdir()
        groups[key] = job["series_id"]
        t = 12
        np.savez(folder / "round_01.npz", ticks=np.arange(t)*16, player_steamids=np.arange(1,11),
                 round_num=1, map_name=job["map_name"], tick_rate=64, sample_every_ticks=16,
                 freeze_end_tick=0, end_tick=t*16, bomb_plant_tick=-1, player_names=np.arange(10),
                 X_player=np.zeros((t,10,63)), X_edge=np.zeros((t,10,10,13)), X_global=np.zeros((t,17)),
                 positions=np.zeros((t,10,3)), time_since_death=np.zeros((t,10)), is_alive=np.ones((t,10)),
                 kill_events=np.empty((0,3)), damage_events=np.empty((0,4)), auto_director_target=np.zeros(t))
        labels = folder / "labels.parquet"
        pl.DataFrame(dict(start_tick=[0,160], end_tick=[159,191], observed_steamid=[1,2],
                          camera_state=["in_eye"]*2, confidence=[1.,1.], round_num=[1,1],
                          qa_status=["passed","review"])).write_parquet(labels)
        pairs.append((key, folder, labels))
    out = tmp_path / "dataset"
    meta = json.loads(pipe.build_dataset(pairs, out, series_ids=groups).read_text())
    assert meta["splits"] == {"train": 2, "val": 0, "test": 0}
    assert pipe.validate_dataset(out, set(groups))["valid_seconds"] == 5


def test_round_time_fallback_in_seconds():
    for value in [None, "0", "bad", "inf"]:
        assert _parse_float_convar({"timer": value}, "timer", 115.0, scale=60) == 115
    assert _parse_float_convar({"timer": "2"}, "timer", 115.0, scale=60) == 120
