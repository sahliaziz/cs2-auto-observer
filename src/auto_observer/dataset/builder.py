"""Join QA-passed aligned tick intervals with 4 Hz demo features into match-split datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from auto_observer.features.schema import EDGE_FEATURES, GLOBAL_FEATURES, PLAYER_FEATURES

CAMERA_STATE_TO_CODE = {
    "non_live": 0,
    "free_cam": 1,
    "in_eye": 2,
}


@dataclass
class RoundSample:
    """Complete aligned round ready for baseline, LightGBM, or ST-ObsNet training/eval."""

    match_id: str
    map_name: str
    round_num: int
    split: str
    tick_rate: float
    sample_every_ticks: int
    freeze_end_tick: int
    end_tick: int
    bomb_plant_tick: int
    ticks: np.ndarray                 # (T,) int32
    player_steamids: np.ndarray       # (10,) uint64
    player_names: list[str]
    X_player: np.ndarray              # (T, 10, F_p) float32
    X_edge: np.ndarray                # (T, 10, 10, F_e) float32
    X_global: np.ndarray              # (T, F_g) float32
    is_alive: np.ndarray              # (T, 10) bool
    time_since_death: np.ndarray      # (T, 10) float32
    positions: np.ndarray             # (T, 10, 3) float32
    kill_events: np.ndarray           # (K, 3) int32
    damage_events: np.ndarray         # (D, 4) int32
    auto_director_target: np.ndarray  # (T,) int8
    y: np.ndarray                     # (T,) int8 (0..9 or -1)
    camera_state: np.ndarray          # (T,) int8 (0=non_live, 1=free_cam, 2=in_eye)
    label_confidence: np.ndarray      # (T,) float32
    loss_mask: np.ndarray             # (T,) bool: in_eye & y>=0 & is_alive[t, y]
    is_switch: np.ndarray             # (T,) bool: human switch frame


@dataclass
class NormStats:
    player_mean: np.ndarray  # (F_p,)
    player_std: np.ndarray   # (F_p,)
    edge_mean: np.ndarray    # (F_e,)
    edge_std: np.ndarray     # (F_e,)
    global_mean: np.ndarray  # (F_g,)
    global_std: np.ndarray   # (F_g,)

    def normalize(
        self, X_player: np.ndarray, X_edge: np.ndarray, X_global: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xp = np.clip((X_player - self.player_mean) / self.player_std, -6.0, 6.0).astype(np.float32)
        xe = np.clip((X_edge - self.edge_mean) / self.edge_std, -6.0, 6.0).astype(np.float32)
        xg = np.clip((X_global - self.global_mean) / self.global_std, -6.0, 6.0).astype(np.float32)
        return xp, xe, xg


def rasterize_intervals_to_ticks(
    intervals_df: pl.DataFrame,
    ticks: np.ndarray,
    player_steamids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map resolution-independent tick intervals onto any target tick array `ticks` (e.g. 4 Hz)."""
    T = ticks.shape[0]
    y = np.full(T, -1, dtype=np.int8)
    cam = np.zeros(T, dtype=np.int8)
    conf = np.zeros(T, dtype=np.float32)
    if intervals_df.height == 0 or T == 0:
        return y, cam, conf

    sid_to_slot = {int(s): i for i, s in enumerate(player_steamids) if int(s) != 0}
    sorted_iv = intervals_df.sort("start_tick")
    starts = sorted_iv["start_tick"].to_numpy().astype(np.int64)
    ends = sorted_iv["end_tick"].to_numpy().astype(np.int64)
    sids = sorted_iv["observed_steamid"].to_numpy()
    p_idxs = (
        sorted_iv["observed_player_idx"].to_numpy()
        if "observed_player_idx" in sorted_iv.columns
        else np.full(sorted_iv.height, -1)
    )
    states = sorted_iv["camera_state"].to_list()
    confs = sorted_iv["confidence"].to_numpy().astype(np.float32)

    for k in range(sorted_iv.height):
        lo = int(np.searchsorted(ticks, starts[k], side="left"))
        hi = int(np.searchsorted(ticks, ends[k], side="right"))
        if hi <= lo:
            continue
        code = CAMERA_STATE_TO_CODE.get(str(states[k]), 0)
        cam[lo:hi] = code
        conf[lo:hi] = confs[k]
        if code == 2:  # in_eye
            sid_val = int(sids[k]) if sids[k] is not None else 0
            slot = sid_to_slot.get(sid_val, -1)
            if slot < 0 and 0 <= int(p_idxs[k]) < 10:
                slot = int(p_idxs[k])
            y[lo:hi] = slot

    return y, cam, conf


def compute_switch_flags(y: np.ndarray, loss_mask: np.ndarray) -> np.ndarray:
    """Identify human POV switch frames among valid `in_eye` steps."""
    T = y.shape[0]
    sw = np.zeros(T, dtype=np.bool_)
    prev_valid = -1
    for t in range(T):
        if not loss_mask[t] or y[t] < 0:
            prev_valid = -1
            continue
        if prev_valid >= 0 and int(y[t]) != prev_valid:
            sw[t] = True
        prev_valid = int(y[t])
    return sw


def _assign_splits(
    match_ids: list[str],
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """Assign matches strictly to train/val/test without cross-match leakage."""
    unique_m = sorted(set(match_ids))
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(unique_m))
    n = len(perm)
    if n <= 1:
        return {m: "train" for m in perm}
    if n == 2:
        return {perm[0]: "train", perm[1]: "val"}
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    while n_test + n_val >= n:
        if n_test > 1:
            n_test -= 1
        else:
            n_val = max(1, n_val - 1)
    splits: dict[str, str] = {}
    for m in perm[:n_test]:
        splits[m] = "test"
    for m in perm[n_test : n_test + n_val]:
        splits[m] = "val"
    for m in perm[n_test + n_val :]:
        splits[m] = "train"
    return splits


def _fit_norm_stats(train_samples: list[RoundSample]) -> NormStats:
    """Compute feature mean/std strictly on train split."""
    fp = len(PLAYER_FEATURES)
    fe = len(EDGE_FEATURES)
    fg = len(GLOBAL_FEATURES)
    if not train_samples:
        return NormStats(
            np.zeros(fp, dtype=np.float32),
            np.ones(fp, dtype=np.float32),
            np.zeros(fe, dtype=np.float32),
            np.ones(fe, dtype=np.float32),
            np.zeros(fg, dtype=np.float32),
            np.ones(fg, dtype=np.float32),
        )

    p_rows = np.concatenate([s.X_player[s.is_alive] for s in train_samples if s.is_alive.any()], axis=0)
    e_rows = np.concatenate(
        [s.X_edge.reshape(-1, fe) for s in train_samples], axis=0
    )
    g_rows = np.concatenate([s.X_global for s in train_samples], axis=0)

    def _ms(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = arr.mean(axis=0).astype(np.float32)
        std = arr.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-4, 1.0, std).astype(np.float32)
        return mean, std

    pm, ps = _ms(p_rows)
    em, es = _ms(e_rows)
    gm, gs = _ms(g_rows)
    return NormStats(pm, ps, em, es, gm, gs)


def build_dataset(
    match_pairs: list[tuple[str, Path, Path]],
    out_dir: Path | str,
    *,
    allowed_qa_statuses: tuple[str, ...] = ("passed",),
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    fallback_round_split_if_single_match: bool = True,
    series_ids: dict[str, str] | None = None,
) -> Path:
    """Build a match-split training dataset from `(match_id, features_dir, labels_parquet)` pairs."""
    out = Path(out_dir)
    rounds_out = out / "rounds"
    rounds_out.mkdir(parents=True, exist_ok=True)

    groups = {m: series_ids[m] if series_ids is not None else m for m, _, _ in match_pairs}
    split_by_group = _assign_splits(
        list(groups.values()), val_frac=val_frac, test_frac=test_frac, seed=seed
    )
    match_splits = {m: split_by_group[g] for m, g in groups.items()}
    single_match_mode = series_ids is None and len(groups) == 1 and fallback_round_split_if_single_match

    all_samples: list[RoundSample] = []

    for match_id, feat_dir, labels_path in match_pairs:
        labels_df = pl.read_parquet(labels_path)
        if "qa_status" in labels_df.columns and allowed_qa_statuses:
            labels_df = labels_df.filter(pl.col("qa_status").is_in(list(allowed_qa_statuses)))

        npz_files = sorted(Path(feat_dir).glob("round_*.npz"))
        for npz_p in npz_files:
            d = np.load(npz_p, allow_pickle=False)
            rnum = int(d["round_num"])
            r_iv = labels_df.filter(pl.col("round_num") == rnum)
            if r_iv.height == 0:
                continue

            ticks = d["ticks"].astype(np.int32)
            steamids = d["player_steamids"].astype(np.uint64)
            is_alive = d["is_alive"].astype(np.bool_)

            y, cam, conf = rasterize_intervals_to_ticks(r_iv, ticks, steamids)
            T = ticks.shape[0]
            loss_mask = np.zeros(T, dtype=np.bool_)
            for t in range(T):
                if cam[t] == 2 and 0 <= y[t] < 10 and is_alive[t, y[t]]:
                    loss_mask[t] = True

            if int(loss_mask.sum()) < 8:
                continue

            sw = compute_switch_flags(y, loss_mask)
            all_samples.append(
                RoundSample(
                    match_id=match_id,
                    map_name=str(d["map_name"].item()),
                    round_num=rnum,
                    split=match_splits[match_id],
                    tick_rate=float(d["tick_rate"].item()),
                    sample_every_ticks=int(d["sample_every_ticks"].item()),
                    freeze_end_tick=int(d["freeze_end_tick"].item()),
                    end_tick=int(d["end_tick"].item()),
                    bomb_plant_tick=int(d["bomb_plant_tick"].item()),
                    ticks=ticks,
                    player_steamids=steamids,
                    player_names=[str(x) for x in d["player_names"].tolist()],
                    X_player=d["X_player"].astype(np.float32),
                    X_edge=d["X_edge"].astype(np.float32),
                    X_global=d["X_global"].astype(np.float32),
                    is_alive=is_alive,
                    time_since_death=d["time_since_death"].astype(np.float32),
                    positions=d["positions"].astype(np.float32),
                    kill_events=d["kill_events"].astype(np.int32),
                    damage_events=d["damage_events"].astype(np.int32),
                    auto_director_target=d["auto_director_target"].astype(np.int8),
                    y=y,
                    camera_state=cam,
                    label_confidence=conf,
                    loss_mask=loss_mask,
                    is_switch=sw,
                )
            )

    # Seed-stage fallback when validating pipeline on 1 single map: deterministic round split
    if single_match_mode and len(all_samples) >= 3:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(all_samples))
        n_test = max(1, int(round(len(all_samples) * test_frac)))
        n_val = max(1, int(round(len(all_samples) * val_frac)))
        for idx in order[:n_test]:
            all_samples[idx].split = "test"
        for idx in order[n_test : n_test + n_val]:
            all_samples[idx].split = "val"
        for idx in order[n_test + n_val :]:
            all_samples[idx].split = "train"

    train_samples = [s for s in all_samples if s.split == "train"]
    norm = _fit_norm_stats(train_samples)
    np.savez(
        out / "norm_stats.npz",
        player_mean=norm.player_mean,
        player_std=norm.player_std,
        edge_mean=norm.edge_mean,
        edge_std=norm.edge_std,
        global_mean=norm.global_mean,
        global_std=norm.global_std,
    )

    index_rows: list[dict] = []
    for s in all_samples:
        rel_name = f"rounds/{s.match_id}_r{s.round_num:02d}.npz"
        np.savez_compressed(
            out / rel_name,
            match_id=np.array(s.match_id),
            map_name=np.array(s.map_name),
            round_num=np.array(s.round_num, dtype=np.int32),
            split=np.array(s.split),
            tick_rate=np.array(s.tick_rate, dtype=np.float32),
            sample_every_ticks=np.array(s.sample_every_ticks, dtype=np.int32),
            freeze_end_tick=np.array(s.freeze_end_tick, dtype=np.int32),
            end_tick=np.array(s.end_tick, dtype=np.int32),
            bomb_plant_tick=np.array(s.bomb_plant_tick, dtype=np.int32),
            ticks=s.ticks,
            player_steamids=s.player_steamids,
            player_names=np.array(s.player_names),
            X_player=s.X_player,
            X_edge=s.X_edge,
            X_global=s.X_global,
            is_alive=s.is_alive,
            time_since_death=s.time_since_death,
            positions=s.positions,
            kill_events=s.kill_events,
            damage_events=s.damage_events,
            auto_director_target=s.auto_director_target,
            y=s.y,
            camera_state=s.camera_state,
            label_confidence=s.label_confidence,
            loss_mask=s.loss_mask,
            is_switch=s.is_switch,
        )
        index_rows.append(
            {
                "match_id": s.match_id,
                "series_id": groups[s.match_id],
                "map_name": s.map_name,
                "round_num": s.round_num,
                "split": s.split,
                "file": rel_name,
                "n_steps": int(s.ticks.shape[0]),
                "n_valid_steps": int(s.loss_mask.sum()),
                "n_switches": int(s.is_switch.sum()),
                "n_kills": int(s.kill_events.shape[0]),
            }
        )

    if index_rows:
        pl.DataFrame(index_rows).write_parquet(out / "dataset_index.parquet")
    else:
        pl.DataFrame(
            schema={
                "match_id": pl.String,
                "series_id": pl.String,
                "map_name": pl.String,
                "round_num": pl.Int32,
                "split": pl.String,
                "file": pl.String,
                "n_steps": pl.Int32,
                "n_valid_steps": pl.Int32,
                "n_switches": pl.Int32,
                "n_kills": pl.Int32,
            }
        ).write_parquet(out / "dataset_index.parquet")

    meta = {
        "n_matches": len(set(s.match_id for s in all_samples)),
        "n_rounds": len(all_samples),
        "split_mode": ("series_level" if series_ids is not None else
                       "round_fallback_single_match" if single_match_mode else "match_level"),
        "n_series": len({groups[s.match_id] for s in all_samples}),
        "splits": {
            sp: sum(1 for s in all_samples if s.split == sp) for sp in ("train", "val", "test")
        },
        "feature_names": {
            "player": list(PLAYER_FEATURES),
            "edge": list(EDGE_FEATURES),
            "global": list(GLOBAL_FEATURES),
        },
    }
    meta_path = out / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta_path


def load_norm_stats(dataset_dir: Path | str) -> NormStats:
    d = np.load(Path(dataset_dir) / "norm_stats.npz")
    return NormStats(
        player_mean=d["player_mean"].astype(np.float32),
        player_std=d["player_std"].astype(np.float32),
        edge_mean=d["edge_mean"].astype(np.float32),
        edge_std=d["edge_std"].astype(np.float32),
        global_mean=d["global_mean"].astype(np.float32),
        global_std=d["global_std"].astype(np.float32),
    )


def load_dataset_split(dataset_dir: Path | str, split: str | None = None) -> list[RoundSample]:
    """Load RoundSample objects for one split ('train'|'val'|'test') or all splits if None."""
    root = Path(dataset_dir)
    idx_df = pl.read_parquet(root / "dataset_index.parquet")
    if split is not None:
        idx_df = idx_df.filter(pl.col("split") == split)

    samples: list[RoundSample] = []
    for row in idx_df.iter_rows(named=True):
        d = np.load(root / row["file"], allow_pickle=False)
        samples.append(
            RoundSample(
                match_id=str(d["match_id"].item()),
                map_name=str(d["map_name"].item()),
                round_num=int(d["round_num"].item()),
                split=str(d["split"].item()),
                tick_rate=float(d["tick_rate"].item()),
                sample_every_ticks=int(d["sample_every_ticks"].item()),
                freeze_end_tick=int(d["freeze_end_tick"].item()),
                end_tick=int(d["end_tick"].item()),
                bomb_plant_tick=int(d["bomb_plant_tick"].item()),
                ticks=d["ticks"].astype(np.int32),
                player_steamids=d["player_steamids"].astype(np.uint64),
                player_names=[str(x) for x in d["player_names"].tolist()],
                X_player=d["X_player"].astype(np.float32),
                X_edge=d["X_edge"].astype(np.float32),
                X_global=d["X_global"].astype(np.float32),
                is_alive=d["is_alive"].astype(np.bool_),
                time_since_death=d["time_since_death"].astype(np.float32),
                positions=d["positions"].astype(np.float32),
                kill_events=d["kill_events"].astype(np.int32),
                damage_events=d["damage_events"].astype(np.int32),
                auto_director_target=d["auto_director_target"].astype(np.int8),
                y=d["y"].astype(np.int8),
                camera_state=d["camera_state"].astype(np.int8),
                label_confidence=d["label_confidence"].astype(np.float32),
                loss_mask=d["loss_mask"].astype(np.bool_),
                is_switch=d["is_switch"].astype(np.bool_),
            )
        )
    return samples
