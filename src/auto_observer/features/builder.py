"""Build map-agnostic 4 Hz round tensors (X_player, X_edge, X_global) from a ParsedDemo.

Guarantees strict causality: features at tick `t` use ONLY snapshots and 64-tick events
with `event_tick <= t`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from auto_observer.demo.assets import MapAssets, load_map_assets
from auto_observer.demo.geometry import (
    SMOKE_CENTER_Z_OFFSET,
    compute_pairwise_step_geometry,
)
from auto_observer.demo.parser import ParsedDemo, parse_demo
from auto_observer.features.schema import (
    EDGE_FEATURES,
    EDGE_IDX,
    GLOBAL_FEATURES,
    GLOBAL_IDX,
    PLAYER_FEATURES,
    PLAYER_IDX,
    weapon_to_category_index,
)

MAX_EVENT_AGE_S = 30.0
DEFAULT_DIST_HU = 4000.0


@dataclass
class RoundFeatures:
    """Feature tensors and evaluation metadata for a single live round."""

    match_id: str
    map_name: str
    round_num: int
    tick_rate: float
    sample_every_ticks: int
    freeze_end_tick: int
    end_tick: int
    bomb_plant_tick: int              # -1 if never planted
    ticks: np.ndarray                 # (T,) int32
    player_steamids: np.ndarray       # (10,) uint64
    player_names: list[str]           # len 10
    X_player: np.ndarray              # (T, 10, F_p) float32
    X_edge: np.ndarray                # (T, 10, 10, F_e) float32
    X_global: np.ndarray              # (T, F_g) float32
    is_alive: np.ndarray              # (T, 10) bool
    time_since_death: np.ndarray      # (T, 10) float32
    positions: np.ndarray             # (T, 10, 3) float32 (for radar viz only)
    kill_events: np.ndarray           # (K, 3) int32: [tick, attacker_idx, victim_idx]
    damage_events: np.ndarray         # (D, 4) int32: [tick, attacker_idx, victim_idx, dmg_hp]
    auto_director_target: np.ndarray  # (T,) int8: 0..9 or -1

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {
            "match_id": np.array(self.match_id),
            "map_name": np.array(self.map_name),
            "round_num": np.array(self.round_num, dtype=np.int32),
            "tick_rate": np.array(self.tick_rate, dtype=np.float32),
            "sample_every_ticks": np.array(self.sample_every_ticks, dtype=np.int32),
            "freeze_end_tick": np.array(self.freeze_end_tick, dtype=np.int32),
            "end_tick": np.array(self.end_tick, dtype=np.int32),
            "bomb_plant_tick": np.array(self.bomb_plant_tick, dtype=np.int32),
            "ticks": self.ticks,
            "player_steamids": self.player_steamids,
            "player_names": np.array(self.player_names),
            "X_player": self.X_player,
            "X_edge": self.X_edge,
            "X_global": self.X_global,
            "is_alive": self.is_alive,
            "time_since_death": self.time_since_death,
            "positions": self.positions,
            "kill_events": self.kill_events,
            "damage_events": self.damage_events,
            "auto_director_target": self.auto_director_target,
        }


def _angle_delta_deg(cur: float, prev: float) -> float:
    d = (cur - prev + 180.0) % 360.0 - 180.0
    return abs(d)


def _last_event_age(sorted_ticks: np.ndarray, cur_tick: int, tick_rate: float) -> float:
    if sorted_ticks.size == 0:
        return MAX_EVENT_AGE_S
    idx = int(np.searchsorted(sorted_ticks, cur_tick, side="right")) - 1
    if idx < 0:
        return MAX_EVENT_AGE_S
    return min(MAX_EVENT_AGE_S, max(0.0, (cur_tick - int(sorted_ticks[idx])) / tick_rate))


def _window_count(sorted_ticks: np.ndarray, cur_tick: int, win_ticks: int) -> int:
    if sorted_ticks.size == 0:
        return 0
    hi = int(np.searchsorted(sorted_ticks, cur_tick, side="right"))
    lo = int(np.searchsorted(sorted_ticks, cur_tick - win_ticks, side="right"))
    return max(0, hi - lo)


def _window_sum(sorted_ticks: np.ndarray, values: np.ndarray, cur_tick: int, win_ticks: int) -> float:
    if sorted_ticks.size == 0:
        return 0.0
    hi = int(np.searchsorted(sorted_ticks, cur_tick, side="right"))
    lo = int(np.searchsorted(sorted_ticks, cur_tick - win_ticks, side="right"))
    if hi <= lo:
        return 0.0
    return float(values[lo:hi].sum())


def _resolve_auto_director_targets(
    parsed: ParsedDemo,
    ticks: np.ndarray,
    round_snaps: pl.DataFrame,
) -> np.ndarray:
    """Resolve Valve's hltv_chase `target1` events onto canonical slots 0..9 (-1 if absent)."""
    out = np.full(ticks.shape[0], -1, dtype=np.int8)
    hc = parsed.hltv_chase
    if hc is None or hc.height == 0 or "target1" not in hc.columns:
        return out

    # Attempt to map hltv_chase target1 values (either steamid, player name, or 1-based slot)
    sid_to_idx = parsed.roster.steamid_to_idx
    name_to_idx = {n.lower(): i for i, n in enumerate(parsed.roster.names) if n}

    ev_ticks: list[int] = []
    ev_slots: list[int] = []
    for row in hc.select("tick", "target1").iter_rows():
        t_val, tgt = row
        if t_val is None or tgt is None:
            continue
        slot = -1
        if isinstance(tgt, int):
            if tgt in sid_to_idx:
                slot = sid_to_idx[tgt]
            elif 1 <= tgt <= 10:
                slot = tgt - 1
        elif isinstance(tgt, str):
            s = tgt.strip()
            if s.isdigit():
                iv = int(s)
                if iv in sid_to_idx:
                    slot = sid_to_idx[iv]
                elif 1 <= iv <= 10:
                    slot = iv - 1
            else:
                slot = name_to_idx.get(s.lower(), -1)
        if slot >= 0:
            ev_ticks.append(int(t_val))
            ev_slots.append(slot)

    if not ev_ticks:
        return out

    ev_ticks_arr = np.asarray(ev_ticks, dtype=np.int64)
    ev_slots_arr = np.asarray(ev_slots, dtype=np.int8)
    idxs = np.searchsorted(ev_ticks_arr, ticks, side="right") - 1
    valid = idxs >= 0
    out[valid] = ev_slots_arr[idxs[valid]]
    return out


def build_demo_features(
    parsed: ParsedDemo,
    *,
    match_id: str | None = None,
    assets: MapAssets | None = None,
    use_map_assets: bool = True,
    allow_asset_download: bool = True,
    include_post_round_s: float = 1.5,
) -> list[RoundFeatures]:
    """Build strictly causal 4 Hz feature tensors for every live round in `parsed`."""
    if match_id is None:
        match_id = parsed.demo_path.stem
    if assets is None and use_map_assets:
        assets = load_map_assets(parsed.map_name, allow_download=allow_asset_download)

    sid_to_idx = parsed.roster.steamid_to_idx
    tick_rate = parsed.tick_rate
    dt_step = parsed.sample_every_ticks / tick_rate

    # Pre-index match-wide events per player slot for fast O(log N) causal queries
    def _group_ticks(df: pl.DataFrame, sid_col: str) -> list[np.ndarray]:
        buckets: list[list[int]] = [[] for _ in range(10)]
        if df.height > 0 and sid_col in df.columns and "tick" in df.columns:
            for tick, sid in df.select("tick", sid_col).iter_rows():
                if tick is not None and sid is not None:
                    slot = sid_to_idx.get(int(sid))
                    if slot is not None:
                        buckets[slot].append(int(tick))
        return [np.sort(np.asarray(b, dtype=np.int64)) for b in buckets]

    shots_by_p = _group_ticks(parsed.shots, "steamid")
    kills_att_by_p = _group_ticks(parsed.kills, "attacker_steamid")
    kills_vic_by_p = _group_ticks(parsed.kills, "victim_steamid")

    # Grenade throw first-tick per entity_id (avoid counting every flight tick as a new throw)
    util_throw_by_p: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(10)]
    if parsed.grenades.height > 0 and "entity_id" in parsed.grenades.columns:
        g_first = (
            parsed.grenades.group_by("entity_id", "thrower_steamid")
            .agg(pl.col("tick").min().alias("tick"))
        )
        util_throw_by_p = _group_ticks(g_first, "thrower_steamid")

    # Enemy flash events (attacker blinded an enemy for >= 0.8s)
    flashed_enemy_by_p: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(10)]
    if parsed.blinds.height > 0:
        eb = parsed.blinds.filter(
            (pl.col("attacker_side") != pl.col("victim_side")) & (pl.col("duration") >= 0.8)
        )
        flashed_enemy_by_p = _group_ticks(eb, "attacker_steamid")

    # Damages per player (dealt & taken) and per directed pair (i -> j)
    dmg_dealt_t: list[list[int]] = [[] for _ in range(10)]
    dmg_dealt_v: list[list[float]] = [[] for _ in range(10)]
    dmg_taken_t: list[list[int]] = [[] for _ in range(10)]
    dmg_taken_v: list[list[float]] = [[] for _ in range(10)]
    pair_dmg_t: list[list[list[int]]] = [[[] for _ in range(10)] for _ in range(10)]
    pair_dmg_v: list[list[list[float]]] = [[[] for _ in range(10)] for _ in range(10)]

    if parsed.damages.height > 0:
        for tick, att, vic, hp in parsed.damages.select(
            "tick", "attacker_steamid", "victim_steamid", "dmg_health"
        ).iter_rows():
            if tick is None or hp is None:
                continue
            t_int = int(tick)
            val = float(hp)
            ai = sid_to_idx.get(int(att)) if att is not None else None
            vi = sid_to_idx.get(int(vic)) if vic is not None else None
            if ai is not None and ai != vi:
                dmg_dealt_t[ai].append(t_int)
                dmg_dealt_v[ai].append(val)
            if vi is not None:
                dmg_taken_t[vi].append(t_int)
                dmg_taken_v[vi].append(val)
            if ai is not None and vi is not None and ai != vi:
                pair_dmg_t[ai][vi].append(t_int)
                pair_dmg_v[ai][vi].append(val)

    def _sort_tv(ts: list[int], vs: list[float]) -> tuple[np.ndarray, np.ndarray]:
        if not ts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        order = np.argsort(ts)
        return np.asarray(ts, dtype=np.int64)[order], np.asarray(vs, dtype=np.float32)[order]

    dmg_dealt = [_sort_tv(dmg_dealt_t[i], dmg_dealt_v[i]) for i in range(10)]
    dmg_taken = [_sort_tv(dmg_taken_t[i], dmg_taken_v[i]) for i in range(10)]
    pair_dmg = [
        [_sort_tv(pair_dmg_t[i][j], pair_dmg_v[i][j]) for j in range(10)]
        for i in range(10)
    ]

    # Pair kills (i killed j)
    pair_kill_t: list[list[list[int]]] = [[[] for _ in range(10)] for _ in range(10)]
    if parsed.kills.height > 0:
        for tick, att, vic in parsed.kills.select(
            "tick", "attacker_steamid", "victim_steamid"
        ).iter_rows():
            if tick is None or att is None or vic is None:
                continue
            ai = sid_to_idx.get(int(att))
            vi = sid_to_idx.get(int(vic))
            if ai is not None and vi is not None and ai != vi:
                pair_kill_t[ai][vi].append(int(tick))
    pair_kills = [
        [np.sort(np.asarray(pair_kill_t[i][j], dtype=np.int64)) for j in range(10)]
        for i in range(10)
    ]

    # Pre-extract smokes table as numpy arrays for fast active lookup
    if parsed.smokes.height > 0:
        smk_start = parsed.smokes["start_tick"].to_numpy().astype(np.int64)
        smk_end = parsed.smokes["end_tick"].to_numpy().astype(np.int64)
        smk_xyz = np.stack(
            [
                parsed.smokes["x"].to_numpy().astype(np.float32),
                parsed.smokes["y"].to_numpy().astype(np.float32),
                parsed.smokes["z"].to_numpy().astype(np.float32) + SMOKE_CENTER_Z_OFFSET,
            ],
            axis=-1,
        )
    else:
        smk_start = np.empty(0, dtype=np.int64)
        smk_end = np.empty(0, dtype=np.int64)
        smk_xyz = np.empty((0, 3), dtype=np.float32)

    # Bomb begin-plant ticks per player slot
    begin_plant_by_p: list[list[int]] = [[] for _ in range(10)]
    for t_bp, sid in parsed.bomb_begin_plant_ticks:
        slot = sid_to_idx.get(sid)
        if slot is not None:
            begin_plant_by_p[slot].append(t_bp)
    begin_plant_arrs = [np.sort(np.asarray(b, dtype=np.int64)) for b in begin_plant_by_p]

    # Round economy lookup: (round_num, side) -> (equip_value, buy_type)
    econ_map: dict[tuple[int, str], tuple[float, str]] = {}
    if parsed.round_economy.height > 0:
        for rnum, side, eq, btype in parsed.round_economy.select(
            "round_num", "side", "equipment_value", "buy_type"
        ).iter_rows():
            econ_map[(int(rnum), str(side))] = (float(eq or 0.0), str(btype or ""))

    snaps = parsed.snapshots
    avail_cols = set(snaps.columns)
    win_05 = int(round(0.5 * tick_rate))
    win_15 = int(round(1.5 * tick_rate))
    win_20 = int(round(2.0 * tick_rate))
    win_30 = int(round(3.0 * tick_rate))
    plant_win = int(round(3.5 * tick_rate))

    results: list[RoundFeatures] = []

    for r_row in parsed.rounds.iter_rows(named=True):
        rnum = int(r_row["round_num"])
        freeze_end = int(r_row["freeze_end_tick"])
        end_tick = int(r_row["end_tick"])
        official_end = int(r_row.get("official_end_tick") or end_tick)
        window_end = min(official_end, end_tick + int(round(include_post_round_s * tick_rate)))
        if window_end <= freeze_end:
            continue

        r_snaps = snaps.filter(
            (pl.col("tick") >= freeze_end) & (pl.col("tick") <= window_end)
        ).sort("tick")
        if r_snaps.height == 0:
            continue

        unique_ticks = r_snaps["tick"].unique(maintain_order=True).to_numpy().astype(np.int32)
        T = unique_ticks.shape[0]
        if T < 4:
            continue

        # Round-specific bomb events
        r_bomb = parsed.bomb.filter(
            (pl.col("tick") >= freeze_end) & (pl.col("tick") <= window_end)
        ).sort("tick")
        plant_rows = r_bomb.filter(pl.col("event").str.contains("plant") & ~pl.col("event").str.contains("begin|abort"))
        if plant_rows.height > 0:
            bomb_plant_tick = int(plant_rows["tick"][0])
            bomb_site_str = str(plant_rows["bombsite"][0] or "").upper()
            planted_xyz = np.array(
                [
                    float(plant_rows["x"][0] or 0.0),
                    float(plant_rows["y"][0] or 0.0),
                    float(plant_rows["z"][0] or 0.0),
                ],
                dtype=np.float32,
            )
        else:
            bomb_plant_tick = -1
            bomb_site_str = ""
            planted_xyz = None

        # Round kills & damages for evaluation metadata and round-local death times
        r_kills = parsed.kills.filter(
            (pl.col("tick") >= freeze_end) & (pl.col("tick") <= window_end)
        ).sort("tick")
        death_tick_in_round = np.full(10, -1, dtype=np.int64)
        kill_ev_list: list[tuple[int, int, int]] = []
        for kt, att, vic in r_kills.select("tick", "attacker_steamid", "victim_steamid").iter_rows():
            ai = sid_to_idx.get(int(att), -1) if att is not None else -1
            vi = sid_to_idx.get(int(vic), -1) if vic is not None else -1
            kill_ev_list.append((int(kt), ai, vi))
            if vi >= 0 and death_tick_in_round[vi] < 0:
                death_tick_in_round[vi] = int(kt)

        r_damages = parsed.damages.filter(
            (pl.col("tick") >= freeze_end) & (pl.col("tick") <= window_end)
        ).sort("tick")
        dmg_ev_list: list[tuple[int, int, int, int]] = []
        for dt_k, att, vic, hp in r_damages.select(
            "tick", "attacker_steamid", "victim_steamid", "dmg_health"
        ).iter_rows():
            ai = sid_to_idx.get(int(att), -1) if att is not None else -1
            vi = sid_to_idx.get(int(vic), -1) if vic is not None else -1
            dmg_ev_list.append((int(dt_k), ai, vi, int(hp or 0)))

        # Economy context for the round
        t_eq, t_buy = econ_map.get((rnum, "terrorist"), (20000.0, "full"))
        ct_eq, ct_buy = econ_map.get((rnum, "counter-terrorist"), (20000.0, "full"))
        t_equip_ratio = float(t_eq / max(t_eq + ct_eq, 1.0))
        is_pistol = 1.0 if (t_buy == "pistol" or ct_buy == "pistol" or rnum in (1, 13)) else 0.0
        score_diff = float(int(r_row.get("score_team0") or 0) - int(r_row.get("score_team1") or 0))

        # Partition snapshots by tick into Python dict for fast per-step assembly
        tick_to_t = {int(tk): idx for idx, tk in enumerate(unique_ticks)}
        pos_arr = np.zeros((T, 10, 3), dtype=np.float32)
        vel_arr = np.zeros((T, 10, 3), dtype=np.float32)
        yaw_arr = np.zeros((T, 10), dtype=np.float32)
        pitch_arr = np.zeros((T, 10), dtype=np.float32)
        hp_arr = np.zeros((T, 10), dtype=np.float32)
        armor_arr = np.zeros((T, 10), dtype=np.float32)
        side_t_arr = np.zeros((T, 10), dtype=np.bool_)
        crouch_arr = np.zeros((T, 10), dtype=np.bool_)
        walk_arr = np.zeros((T, 10), dtype=np.bool_)
        jump_arr = np.zeros((T, 10), dtype=np.bool_)
        helmet_arr = np.zeros((T, 10), dtype=np.bool_)
        defuser_arr = np.zeros((T, 10), dtype=np.bool_)
        has_bomb_arr = np.zeros((T, 10), dtype=np.bool_)
        in_bz_arr = np.zeros((T, 10), dtype=np.bool_)
        scoped_arr = np.zeros((T, 10), dtype=np.bool_)
        reload_arr = np.zeros((T, 10), dtype=np.bool_)
        defusing_arr = np.zeros((T, 10), dtype=np.bool_)
        blinded_arr = np.zeros((T, 10), dtype=np.bool_)
        flash_dur_arr = np.zeros((T, 10), dtype=np.float32)
        equip_arr = np.zeros((T, 10), dtype=np.float32)
        wep_cat_arr = np.full((T, 10), 4, dtype=np.int8)
        has_flash_arr = np.zeros((T, 10), dtype=np.bool_)
        has_smoke_arr = np.zeros((T, 10), dtype=np.bool_)
        has_hemolly_arr = np.zeros((T, 10), dtype=np.bool_)
        seen_arr = np.zeros((T, 10), dtype=np.bool_)

        select_cols = [
            "tick", "steamid", "side", "x", "y", "z",
            "velocity_x", "velocity_y", "velocity_z", "yaw", "pitch",
            "health", "armor", "has_helmet", "has_defuser", "has_bomb",
            "active_weapon", "equipment_value",
            "is_crouched", "is_walking", "is_jumping", "is_in_bomb_zone",
            "is_scoped", "is_reloading", "is_defusing", "is_blinded", "flash_duration",
            "flashbangs", "smoke_grenades", "he_grenades", "fire_grenades",
        ]
        present_cols = [c for c in select_cols if c in avail_cols]
        col_pos = {c: idx for idx, c in enumerate(present_cols)}

        for row in r_snaps.select(present_cols).iter_rows():
            tk = int(row[col_pos["tick"]])
            sid_raw = row[col_pos["steamid"]]
            if sid_raw is None:
                continue
            p = sid_to_idx.get(int(sid_raw))
            if p is None:
                continue
            t = tick_to_t[tk]
            seen_arr[t, p] = True
            side_t_arr[t, p] = (str(row[col_pos["side"]]) == "terrorist")
            pos_arr[t, p, 0] = float(row[col_pos["x"]] or 0.0)
            pos_arr[t, p, 1] = float(row[col_pos["y"]] or 0.0)
            pos_arr[t, p, 2] = float(row[col_pos["z"]] or 0.0)
            if "velocity_x" in col_pos:
                vel_arr[t, p, 0] = float(row[col_pos["velocity_x"]] or 0.0)
                vel_arr[t, p, 1] = float(row[col_pos["velocity_y"]] or 0.0)
                vel_arr[t, p, 2] = float(row[col_pos["velocity_z"]] or 0.0)
            if "yaw" in col_pos:
                yaw_arr[t, p] = float(row[col_pos["yaw"]] or 0.0)
            if "pitch" in col_pos:
                pitch_arr[t, p] = float(row[col_pos["pitch"]] or 0.0)
            hp_arr[t, p] = float(row[col_pos["health"]] or 0.0)
            if "armor" in col_pos:
                armor_arr[t, p] = float(row[col_pos["armor"]] or 0.0)
            if "has_helmet" in col_pos:
                helmet_arr[t, p] = bool(row[col_pos["has_helmet"]])
            if "has_defuser" in col_pos:
                defuser_arr[t, p] = bool(row[col_pos["has_defuser"]])
            if "has_bomb" in col_pos:
                has_bomb_arr[t, p] = bool(row[col_pos["has_bomb"]])
            if "active_weapon" in col_pos:
                wep_cat_arr[t, p] = weapon_to_category_index(row[col_pos["active_weapon"]])
            if "equipment_value" in col_pos:
                equip_arr[t, p] = float(row[col_pos["equipment_value"]] or 0.0)
            if "is_crouched" in col_pos:
                crouch_arr[t, p] = bool(row[col_pos["is_crouched"]])
            if "is_walking" in col_pos:
                walk_arr[t, p] = bool(row[col_pos["is_walking"]])
            if "is_jumping" in col_pos:
                jump_arr[t, p] = bool(row[col_pos["is_jumping"]])
            if "is_in_bomb_zone" in col_pos:
                in_bz_arr[t, p] = bool(row[col_pos["is_in_bomb_zone"]])
            if "is_scoped" in col_pos:
                scoped_arr[t, p] = bool(row[col_pos["is_scoped"]])
            if "is_reloading" in col_pos:
                reload_arr[t, p] = bool(row[col_pos["is_reloading"]])
            if "is_defusing" in col_pos:
                defusing_arr[t, p] = bool(row[col_pos["is_defusing"]])
            if "is_blinded" in col_pos:
                blinded_arr[t, p] = bool(row[col_pos["is_blinded"]])
            if "flash_duration" in col_pos:
                flash_dur_arr[t, p] = float(row[col_pos["flash_duration"]] or 0.0)
            if "flashbangs" in col_pos:
                has_flash_arr[t, p] = (int(row[col_pos["flashbangs"]] or 0) > 0)
            if "smoke_grenades" in col_pos:
                has_smoke_arr[t, p] = (int(row[col_pos["smoke_grenades"]] or 0) > 0)
            he_c = int(row[col_pos["he_grenades"]] or 0) if "he_grenades" in col_pos else 0
            fi_c = int(row[col_pos["fire_grenades"]] or 0) if "fire_grenades" in col_pos else 0
            has_hemolly_arr[t, p] = (he_c + fi_c) > 0

        # Propagate team side across timesteps even after a player dies and stops appearing in snapshots
        for p in range(10):
            valid_t = np.where(seen_arr[:, p])[0]
            if valid_t.size > 0:
                side_t_arr[:, p] = side_t_arr[valid_t[0], p]
            else:
                side_t_arr[:, p] = (parsed.roster.initial_sides[p] == "terrorist")

        is_alive_arr = seen_arr & (hp_arr > 0.0)
        # Ensure strict consistency with round kill events
        for p in range(10):
            dtk = death_tick_in_round[p]
            if dtk >= 0:
                is_alive_arr[unique_ticks >= dtk, p] = False

        time_since_death = np.zeros((T, 10), dtype=np.float32)
        for p in range(10):
            dtk = death_tick_in_round[p]
            if dtk >= 0:
                dead_mask = unique_ticks >= dtk
                time_since_death[dead_mask, p] = (unique_ticks[dead_mask] - dtk) / tick_rate

        X_player = np.zeros((T, 10, len(PLAYER_FEATURES)), dtype=np.float32)
        X_edge = np.zeros((T, 10, 10, len(EDGE_FEATURES)), dtype=np.float32)
        X_global = np.zeros((T, len(GLOBAL_FEATURES)), dtype=np.float32)

        last_known_bomb_xyz: np.ndarray | None = None
        bomb_drops = r_bomb.filter(pl.col("event") == "drop")

        for t in range(T):
            cur_tick = int(unique_ticks[t])
            alive_t_mask = is_alive_arr[t] & side_t_arr[t]
            alive_ct_mask = is_alive_arr[t] & (~side_t_arr[t])
            n_alive_t = int(alive_t_mask.sum())
            n_alive_ct = int(alive_ct_mask.sum())

            # Track bomb world location causally
            is_planted = (bomb_plant_tick >= 0) and (cur_tick >= bomb_plant_tick)
            if is_planted and planted_xyz is not None:
                cur_bomb_xyz = planted_xyz
            else:
                carriers = np.where(is_alive_arr[t] & has_bomb_arr[t])[0]
                if carriers.size > 0:
                    cur_bomb_xyz = pos_arr[t, carriers[0]]
                else:
                    past_drops = bomb_drops.filter(pl.col("tick") <= cur_tick)
                    if past_drops.height > 0:
                        last_d = past_drops.tail(1)
                        cur_bomb_xyz = np.array(
                            [float(last_d["x"][0]), float(last_d["y"][0]), float(last_d["z"][0])],
                            dtype=np.float32,
                        )
                    else:
                        cur_bomb_xyz = last_known_bomb_xyz
            if cur_bomb_xyz is not None:
                last_known_bomb_xyz = cur_bomb_xyz

            # Active smokes at cur_tick
            if smk_start.size > 0:
                smk_mask = (smk_start <= cur_tick) & (cur_tick <= smk_end)
                active_smokes = smk_xyz[smk_mask]
            else:
                active_smokes = np.empty((0, 3), dtype=np.float32)

            geom = compute_pairwise_step_geometry(
                positions=pos_arr[t],
                velocities=vel_arr[t],
                yaws=yaw_arr[t],
                pitches=pitch_arr[t],
                is_crouched=crouch_arr[t],
                is_alive=is_alive_arr[t],
                side_is_t=side_t_arr[t],
                active_smokes=active_smokes,
                assets=assets,
            )

            # Build pairwise edge tensor (10, 10, F_e)
            same_team = (side_t_arr[t, :, None] == side_t_arr[t, None, :]).astype(np.float32)
            both_alive = (is_alive_arr[t, :, None] & is_alive_arr[t, None, :]).astype(np.float32)

            X_edge[t, :, :, EDGE_IDX["is_same_team"]] = same_team
            X_edge[t, :, :, EDGE_IDX["both_alive"]] = both_alive
            X_edge[t, :, :, EDGE_IDX["log_dist_3d"]] = np.log1p(geom["dist_3d"]) / 8.5
            X_edge[t, :, :, EDGE_IDX["log_nav_dist"]] = np.log1p(geom["nav_dist"]) / 8.5
            X_edge[t, :, :, EDGE_IDX["has_geo_los"]] = geom["has_geo_los"]
            X_edge[t, :, :, EDGE_IDX["has_clear_los"]] = geom["has_clear_los"]
            X_edge[t, :, :, EDGE_IDX["has_future_los_05"]] = geom["has_future_los_05"]
            X_edge[t, :, :, EDGE_IDX["has_future_los_10"]] = geom["has_future_los_10"]
            X_edge[t, :, :, EDGE_IDX["aim_angle_i_to_j_norm"]] = geom["aim_angle_i_to_j"] / 180.0
            X_edge[t, :, :, EDGE_IDX["aim_angle_j_to_i_norm"]] = geom["aim_angle_j_to_i"] / 180.0
            X_edge[t, :, :, EDGE_IDX["closing_speed_norm"]] = np.clip(
                geom["closing_speed"] / 400.0, -2.0, 2.0
            )

            for i in range(10):
                for j in range(10):
                    if i == j:
                        continue
                    dt_arr, dv_arr = pair_dmg[i][j]
                    if dt_arr.size > 0:
                        X_edge[t, i, j, EDGE_IDX["recent_dmg_i_to_j_3s"]] = (
                            _window_sum(dt_arr, dv_arr, cur_tick, win_30) / 100.0
                        )
                    if pair_kills[i][j].size > 0:
                        if _window_count(pair_kills[i][j], cur_tick, win_30) > 0:
                            X_edge[t, i, j, EDGE_IDX["i_killed_j_3s"]] = 1.0

            bomb_area_id = (
                assets.find_area_id(
                    (float(cur_bomb_xyz[0]), float(cur_bomb_xyz[1]), float(cur_bomb_xyz[2]))
                )
                if (assets is not None and cur_bomb_xyz is not None)
                else None
            )

            anyone_planting = False
            anyone_defusing = False

            # Build per-player node features (10, F_p)
            for p in range(10):
                alive_p = bool(is_alive_arr[t, p])
                pf = X_player[t, p]
                pf[PLAYER_IDX["is_alive"]] = 1.0 if alive_p else 0.0
                pf[PLAYER_IDX["side_is_t"]] = 1.0 if side_t_arr[t, p] else 0.0

                # Match momentum (strictly causal up to cur_tick, computed even when dead for smoothness)
                mk = int(np.searchsorted(kills_att_by_p[p], cur_tick, side="right"))
                md = int(np.searchsorted(kills_vic_by_p[p], cur_tick, side="right"))
                mdmg_idx = int(np.searchsorted(dmg_dealt[p][0], cur_tick, side="right"))
                mdmg = float(dmg_dealt[p][1][:mdmg_idx].sum()) if mdmg_idx > 0 else 0.0
                pf[PLAYER_IDX["match_kills_norm"]] = mk / 30.0
                pf[PLAYER_IDX["match_kd_smooth"]] = (mk + 1.0) / (md + 1.0)
                pf[PLAYER_IDX["match_adr_norm"]] = (mdmg / max(rnum, 1)) / 100.0

                if not alive_p:
                    pf[PLAYER_IDX["log_time_since_shot"]] = np.log1p(MAX_EVENT_AGE_S)
                    pf[PLAYER_IDX["log_time_since_dmg_dealt"]] = np.log1p(MAX_EVENT_AGE_S)
                    pf[PLAYER_IDX["log_time_since_dmg_taken"]] = np.log1p(MAX_EVENT_AGE_S)
                    pf[PLAYER_IDX["log_time_since_kill"]] = np.log1p(MAX_EVENT_AGE_S)
                    pf[PLAYER_IDX["log_min_enemy_dist_3d"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["log_second_enemy_dist_3d"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["log_min_enemy_nav_dist"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["min_aim_angle_to_enemy"]] = 1.0
                    pf[PLAYER_IDX["min_enemy_aim_angle_to_me"]] = 1.0
                    pf[PLAYER_IDX["log_dist_to_bomb_3d"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["log_dist_to_bomb_nav"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    continue

                is_clutcher = (
                    (side_t_arr[t, p] and n_alive_t == 1 and n_alive_ct >= 1)
                    or ((not side_t_arr[t, p]) and n_alive_ct == 1 and n_alive_t >= 1)
                )
                is_planting = (
                    (not is_planted)
                    and bool(has_bomb_arr[t, p])
                    and bool(in_bz_arr[t, p])
                    and (
                        (_window_count(begin_plant_arrs[p], cur_tick, plant_win) > 0)
                        or (wep_cat_arr[t, p] == 6 and float(np.linalg.norm(vel_arr[t, p])) < 5.0)
                    )
                )
                is_defusing = bool(defusing_arr[t, p])
                anyone_planting = anyone_planting or is_planting
                anyone_defusing = anyone_defusing or is_defusing

                pf[PLAYER_IDX["health_norm"]] = hp_arr[t, p] / 100.0
                pf[PLAYER_IDX["armor_norm"]] = armor_arr[t, p] / 100.0
                pf[PLAYER_IDX["has_helmet"]] = 1.0 if helmet_arr[t, p] else 0.0
                pf[PLAYER_IDX["has_defuser"]] = 1.0 if defuser_arr[t, p] else 0.0
                pf[PLAYER_IDX["has_bomb"]] = 1.0 if has_bomb_arr[t, p] else 0.0
                pf[PLAYER_IDX["is_clutcher"]] = 1.0 if is_clutcher else 0.0
                pf[PLAYER_IDX["is_planting"]] = 1.0 if is_planting else 0.0
                pf[PLAYER_IDX["is_defusing"]] = 1.0 if is_defusing else 0.0
                pf[PLAYER_IDX["is_in_bomb_zone"]] = 1.0 if in_bz_arr[t, p] else 0.0

                vx, vy, vz = float(vel_arr[t, p, 0]), float(vel_arr[t, p, 1]), float(vel_arr[t, p, 2])
                spd_xy = (vx * vx + vy * vy) ** 0.5
                spd_3d = (vx * vx + vy * vy + vz * vz) ** 0.5
                yaw_rate = (
                    _angle_delta_deg(float(yaw_arr[t, p]), float(yaw_arr[t - 1, p])) / (dt_step * 180.0)
                    if (t > 0 and is_alive_arr[t - 1, p])
                    else 0.0
                )
                pf[PLAYER_IDX["speed_norm"]] = min(spd_3d / 250.0, 2.0)
                pf[PLAYER_IDX["speed_xy_norm"]] = min(spd_xy / 250.0, 2.0)
                pf[PLAYER_IDX["vel_z_norm"]] = np.clip(vz / 300.0, -2.0, 2.0)
                pf[PLAYER_IDX["is_crouched"]] = 1.0 if crouch_arr[t, p] else 0.0
                pf[PLAYER_IDX["is_walking"]] = 1.0 if walk_arr[t, p] else 0.0
                pf[PLAYER_IDX["is_jumping"]] = 1.0 if jump_arr[t, p] else 0.0
                pf[PLAYER_IDX["yaw_angular_speed"]] = min(yaw_rate, 3.0)

                wcat = int(wep_cat_arr[t, p])
                pf[PLAYER_IDX["wep_sniper"] + wcat] = 1.0
                pf[PLAYER_IDX["is_scoped"]] = 1.0 if scoped_arr[t, p] else 0.0
                pf[PLAYER_IDX["is_reloading"]] = 1.0 if reload_arr[t, p] else 0.0
                pf[PLAYER_IDX["equip_value_norm"]] = equip_arr[t, p] / 6000.0
                pf[PLAYER_IDX["has_flash"]] = 1.0 if has_flash_arr[t, p] else 0.0
                pf[PLAYER_IDX["has_smoke"]] = 1.0 if has_smoke_arr[t, p] else 0.0
                pf[PLAYER_IDX["has_he_or_molly"]] = 1.0 if has_hemolly_arr[t, p] else 0.0

                # 64-tick causal combat aggregations
                pf[PLAYER_IDX["log_time_since_shot"]] = np.log1p(
                    _last_event_age(shots_by_p[p], cur_tick, tick_rate)
                )
                pf[PLAYER_IDX["shots_05s"]] = min(_window_count(shots_by_p[p], cur_tick, win_05), 10) / 5.0
                pf[PLAYER_IDX["shots_20s"]] = min(_window_count(shots_by_p[p], cur_tick, win_20), 25) / 10.0

                pf[PLAYER_IDX["log_time_since_dmg_dealt"]] = np.log1p(
                    _last_event_age(dmg_dealt[p][0], cur_tick, tick_rate)
                )
                pf[PLAYER_IDX["dmg_dealt_20s"]] = (
                    _window_sum(dmg_dealt[p][0], dmg_dealt[p][1], cur_tick, win_20) / 100.0
                )
                pf[PLAYER_IDX["log_time_since_dmg_taken"]] = np.log1p(
                    _last_event_age(dmg_taken[p][0], cur_tick, tick_rate)
                )
                pf[PLAYER_IDX["dmg_taken_20s"]] = (
                    _window_sum(dmg_taken[p][0], dmg_taken[p][1], cur_tick, win_20) / 100.0
                )

                pf[PLAYER_IDX["log_time_since_kill"]] = np.log1p(
                    _last_event_age(kills_att_by_p[p], cur_tick, tick_rate)
                )
                r_kills_p = int(
                    np.searchsorted(kills_att_by_p[p], cur_tick, side="right")
                    - np.searchsorted(kills_att_by_p[p], freeze_end, side="left")
                )
                pf[PLAYER_IDX["kills_in_round"]] = float(r_kills_p) / 5.0
                pf[PLAYER_IDX["is_multikill_streak"]] = 1.0 if r_kills_p >= 2 else 0.0
                pf[PLAYER_IDX["is_blinded"]] = 1.0 if blinded_arr[t, p] else 0.0
                pf[PLAYER_IDX["flash_duration"]] = min(float(flash_dur_arr[t, p]) / 5.0, 1.5)
                pf[PLAYER_IDX["threw_util_15s"]] = (
                    1.0 if _window_count(util_throw_by_p[p], cur_tick, win_15) > 0 else 0.0
                )
                pf[PLAYER_IDX["flashed_enemy_20s"]] = (
                    1.0 if _window_count(flashed_enemy_by_p[p], cur_tick, win_20) > 0 else 0.0
                )

                # Aggregated spatial / threat features over alive enemies & teammates
                enemy_mask = is_alive_arr[t] & (side_t_arr[t] != side_t_arr[t, p])
                mate_mask = is_alive_arr[t] & (side_t_arr[t] == side_t_arr[t, p])
                mate_mask[p] = False

                if enemy_mask.any():
                    ed3 = np.sort(geom["dist_3d"][p, enemy_mask])
                    enav = geom["nav_dist"][p, enemy_mask]
                    pf[PLAYER_IDX["log_min_enemy_dist_3d"]] = np.log1p(ed3[0]) / 8.5
                    pf[PLAYER_IDX["log_second_enemy_dist_3d"]] = np.log1p(
                        ed3[1] if ed3.size > 1 else ed3[0]
                    ) / 8.5
                    pf[PLAYER_IDX["log_min_enemy_nav_dist"]] = np.log1p(float(enav.min())) / 8.5
                    pf[PLAYER_IDX["enemies_within_800"]] = float((ed3 < 800.0).sum()) / 5.0
                    pf[PLAYER_IDX["enemies_within_1600"]] = float((ed3 < 1600.0).sum()) / 5.0
                    pf[PLAYER_IDX["has_geo_los"]] = float(geom["has_geo_los"][p, enemy_mask].max())
                    pf[PLAYER_IDX["has_clear_los"]] = float(geom["has_clear_los"][p, enemy_mask].max())
                    pf[PLAYER_IDX["has_future_los_05"]] = float(
                        geom["has_future_los_05"][p, enemy_mask].max()
                    )
                    pf[PLAYER_IDX["has_future_los_10"]] = float(
                        geom["has_future_los_10"][p, enemy_mask].max()
                    )
                    pf[PLAYER_IDX["min_aim_angle_to_enemy"]] = (
                        float(geom["aim_angle_i_to_j"][p, enemy_mask].min()) / 180.0
                    )
                    pf[PLAYER_IDX["min_enemy_aim_angle_to_me"]] = (
                        float(geom["aim_angle_j_to_i"][p, enemy_mask].min()) / 180.0
                    )
                    pf[PLAYER_IDX["max_closing_speed"]] = float(
                        np.clip(geom["closing_speed"][p, enemy_mask].max() / 400.0, -2.0, 2.0)
                    )
                else:
                    pf[PLAYER_IDX["log_min_enemy_dist_3d"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["log_second_enemy_dist_3d"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["log_min_enemy_nav_dist"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["min_aim_angle_to_enemy"]] = 1.0
                    pf[PLAYER_IDX["min_enemy_aim_angle_to_me"]] = 1.0

                if mate_mask.any():
                    pf[PLAYER_IDX["teammates_within_600"]] = (
                        float((geom["dist_3d"][p, mate_mask] < 600.0).sum()) / 4.0
                    )

                if cur_bomb_xyz is not None:
                    db3 = float(np.linalg.norm(pos_arr[t, p] - cur_bomb_xyz))
                    if assets is not None and assets.nav is not None:
                        db_nav = assets.nav_distance(
                            (float(pos_arr[t, p, 0]), float(pos_arr[t, p, 1]), float(pos_arr[t, p, 2])),
                            (float(cur_bomb_xyz[0]), float(cur_bomb_xyz[1]), float(cur_bomb_xyz[2])),
                            area_b=bomb_area_id,
                            fallback_3d=db3,
                        )
                    else:
                        db_nav = db3
                    pf[PLAYER_IDX["log_dist_to_bomb_3d"]] = np.log1p(db3) / 8.5
                    pf[PLAYER_IDX["log_dist_to_bomb_nav"]] = np.log1p(db_nav) / 8.5
                else:
                    pf[PLAYER_IDX["log_dist_to_bomb_3d"]] = np.log1p(DEFAULT_DIST_HU) / 8.5
                    pf[PLAYER_IDX["log_dist_to_bomb_nav"]] = np.log1p(DEFAULT_DIST_HU) / 8.5

            # Build global round features (F_g,)
            gf = X_global[t]
            elapsed_s = max(0.0, (cur_tick - freeze_end) / tick_rate)
            rem_s = max(0.0, parsed.round_time_s - elapsed_s)
            gf[GLOBAL_IDX["time_since_freeze_end_norm"]] = min(elapsed_s / parsed.round_time_s, 1.5)
            gf[GLOBAL_IDX["round_time_remaining_norm"]] = rem_s / parsed.round_time_s
            gf[GLOBAL_IDX["is_bomb_planted"]] = 1.0 if is_planted else 0.0
            if is_planted:
                since_p = max(0.0, (cur_tick - bomb_plant_tick) / tick_rate)
                gf[GLOBAL_IDX["time_since_plant_norm"]] = min(since_p / parsed.c4_timer_s, 1.5)
                gf[GLOBAL_IDX["bomb_time_remaining_norm"]] = max(
                    0.0, parsed.c4_timer_s - since_p
                ) / parsed.c4_timer_s
                gf[GLOBAL_IDX["bomb_site_a"]] = 1.0 if "A" in bomb_site_str else 0.0
                gf[GLOBAL_IDX["bomb_site_b"]] = 1.0 if "B" in bomb_site_str else 0.0
            gf[GLOBAL_IDX["anyone_planting"]] = 1.0 if anyone_planting else 0.0
            gf[GLOBAL_IDX["anyone_defusing"]] = 1.0 if anyone_defusing else 0.0
            gf[GLOBAL_IDX["alive_t_norm"]] = n_alive_t / 5.0
            gf[GLOBAL_IDX["alive_ct_norm"]] = n_alive_ct / 5.0
            gf[GLOBAL_IDX["alive_diff_norm"]] = (n_alive_t - n_alive_ct) / 5.0
            gf[GLOBAL_IDX["is_clutch_round"]] = (
                1.0 if ((n_alive_t == 1 and n_alive_ct >= 1) or (n_alive_ct == 1 and n_alive_t >= 1)) else 0.0
            )
            gf[GLOBAL_IDX["round_num_norm"]] = rnum / 24.0
            gf[GLOBAL_IDX["score_diff_norm"]] = np.clip(score_diff / 13.0, -1.5, 1.5)
            gf[GLOBAL_IDX["is_pistol_round"]] = is_pistol
            gf[GLOBAL_IDX["t_equip_ratio"]] = t_equip_ratio

        # Replace any accidental non-finite values defensively
        np.nan_to_num(X_player, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.nan_to_num(X_edge, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.nan_to_num(X_global, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        auto_dir = _resolve_auto_director_targets(parsed, unique_ticks, r_snaps)
        kill_arr = (
            np.asarray(kill_ev_list, dtype=np.int32).reshape(-1, 3)
            if kill_ev_list
            else np.empty((0, 3), dtype=np.int32)
        )
        dmg_arr = (
            np.asarray(dmg_ev_list, dtype=np.int32).reshape(-1, 4)
            if dmg_ev_list
            else np.empty((0, 4), dtype=np.int32)
        )

        results.append(
            RoundFeatures(
                match_id=match_id,
                map_name=parsed.map_name,
                round_num=rnum,
                tick_rate=tick_rate,
                sample_every_ticks=parsed.sample_every_ticks,
                freeze_end_tick=freeze_end,
                end_tick=end_tick,
                bomb_plant_tick=bomb_plant_tick,
                ticks=unique_ticks,
                player_steamids=np.asarray(parsed.roster.steamids, dtype=np.uint64),
                player_names=list(parsed.roster.names),
                X_player=X_player,
                X_edge=X_edge,
                X_global=X_global,
                is_alive=is_alive_arr,
                time_since_death=time_since_death,
                positions=pos_arr,
                kill_events=kill_arr,
                damage_events=dmg_arr,
                auto_director_target=auto_dir,
            )
        )

    return results


def extract_and_save_demo_features(
    demo_path: Path | str,
    out_dir: Path | str,
    *,
    match_id: str | None = None,
    sample_every_ticks: int = 16,
    use_map_assets: bool = True,
) -> Path:
    """Parse a `.dem`, extract 4 Hz features for every round, and save compressed NPZ + meta JSON."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    parsed = parse_demo(demo_path, sample_every_ticks=sample_every_ticks)
    rounds = build_demo_features(
        parsed, match_id=match_id, use_map_assets=use_map_assets
    )

    round_files: list[str] = []
    for rf in rounds:
        fname = f"round_{rf.round_num:02d}.npz"
        np.savez_compressed(out_path / fname, **rf.to_npz_dict())
        round_files.append(fname)

    meta = {
        "match_id": match_id or Path(demo_path).stem,
        "demo_path": str(demo_path),
        "map_name": parsed.map_name,
        "tick_rate": parsed.tick_rate,
        "sample_every_ticks": sample_every_ticks,
        "player_steamids": [int(s) for s in parsed.roster.steamids],
        "player_names": parsed.roster.names,
        "player_clans": parsed.roster.team_clans,
        "num_rounds": len(rounds),
        "round_files": round_files,
        "feature_dims": {
            "player": len(PLAYER_FEATURES),
            "edge": len(EDGE_FEATURES),
            "global": len(GLOBAL_FEATURES),
        },
    }
    meta_path = out_path / "features_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta_path
