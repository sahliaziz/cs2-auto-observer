"""High-level CS2 demo parser wrapping awpy 3.1.1 for 4 Hz snapshots + 64-tick events."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from awpy import Demo

PLAYER_SIDES = ("terrorist", "counter-terrorist")


@dataclass
class MatchRoster:
    """Canonical 10-player roster mapping SteamID <-> slot index [0..9]."""

    steamids: list[int]          # length <= 10 (padded to 10 with 0 if fewer)
    names: list[str]
    team_clans: list[str]
    initial_sides: list[str]     # "terrorist" or "counter-terrorist" in round 1
    steamid_to_idx: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.steamid_to_idx = {
            sid: i for i, sid in enumerate(self.steamids) if sid != 0
        }


@dataclass
class ParsedDemo:
    """All demo tables required for alignment, feature building, and baseline evaluation."""

    demo_path: Path
    map_name: str
    tick_rate: float
    round_time_s: float
    c4_timer_s: float
    header: dict
    roster: MatchRoster
    rounds: pl.DataFrame
    snapshots: pl.DataFrame
    kills: pl.DataFrame
    damages: pl.DataFrame
    shots: pl.DataFrame
    bomb: pl.DataFrame
    smokes: pl.DataFrame
    fires: pl.DataFrame
    grenades: pl.DataFrame
    blinds: pl.DataFrame
    round_economy: pl.DataFrame
    bomb_begin_plant_ticks: list[tuple[int, int]]  # (tick, steamid)
    hltv_chase: pl.DataFrame | None = None
    sample_every_ticks: int = 16


def _parse_float_convar(convars: dict[str, str], key: str, default: float, scale: float = 1.0) -> float:
    raw = convars.get(key)
    if raw is None:
        return default
    try:
        val = float(raw) * scale
        return val if np.isfinite(val) and val > 0 else default
    except (TypeError, ValueError):
        return default


def _build_canonical_roster(demo: Demo, snapshots: pl.DataFrame, rounds: pl.DataFrame) -> MatchRoster:
    """Build a deterministic 10-slot roster grouped by initial side (5 T/team0, 5 CT/team1)."""
    roster_df = demo.players.filter(
        pl.col("side").is_in(PLAYER_SIDES)
        & pl.col("steamid").is_not_null()
        & (pl.col("steamid") != 0)
    ).unique(subset=["steamid"], keep="first")

    # Determine initial sides from the earliest live snapshot if available
    init_side_by_sid: dict[int, str] = {}
    if snapshots.height > 0 and rounds.height > 0:
        first_live_tick = int(rounds["freeze_end_tick"][0])
        near = snapshots.filter(
            (pl.col("tick") >= first_live_tick) & (pl.col("tick") <= first_live_tick + 128)
        )
        if near.height == 0:
            near = snapshots.head(200)
        for row in near.select("steamid", "side").unique(subset=["steamid"], keep="first").iter_rows():
            sid, side = row
            if sid is not None and int(sid) != 0 and side in PLAYER_SIDES:
                init_side_by_sid[int(sid)] = str(side)

    entries: list[tuple[str, str, int, str]] = []
    for row in roster_df.select("steamid", "name", "side", "team_clan_name").iter_rows():
        sid = int(row[0])
        name = str(row[1] or f"player_{sid}")
        side = init_side_by_sid.get(sid, str(row[2] or "terrorist"))
        clan = str(row[3] or "")
        entries.append((side, clan, sid, name))

    # Order: 5 counter-terrorist (or team A), then 5 terrorist (or team B), deterministic by steamid
    entries.sort(key=lambda e: (0 if e[0] == "counter-terrorist" else 1, e[1], e[2]))

    # Keep up to 10 active match players (preferring those who appear most in snapshots)
    if len(entries) > 10 and snapshots.height > 0:
        counts = (
            snapshots.group_by("steamid")
            .len()
            .to_dict(as_series=False)
        )
        cnt_map = {int(s): int(c) for s, c in zip(counts["steamid"], counts["len"]) if s is not None}
        entries.sort(key=lambda e: cnt_map.get(e[2], 0), reverse=True)
        entries = entries[:10]
        entries.sort(key=lambda e: (0 if e[0] == "counter-terrorist" else 1, e[1], e[2]))

    steamids = [e[2] for e in entries]
    names = [e[3] for e in entries]
    clans = [e[1] for e in entries]
    sides = [e[0] for e in entries]

    while len(steamids) < 10:
        steamids.append(0)
        names.append("")
        clans.append("")
        sides.append("terrorist")

    return MatchRoster(
        steamids=steamids,
        names=names,
        team_clans=clans,
        initial_sides=sides,
    )


def _extract_hltv_chase(demo: Demo, roster: MatchRoster) -> pl.DataFrame | None:
    """Extract Valve's auto-director `hltv_chase` target stream if present in demo events."""
    try:
        if "hltv_chase" not in demo.events:
            return None
        ev = demo.events["hltv_chase"]
        if ev.height == 0 or "tick" not in ev.columns:
            return None
        # `target1` in SourceTV hltv_chase is a 1-based player entity index or player name/userid
        cols = [c for c in ("tick", "target1", "target2", "ineye") if c in ev.columns]
        return ev.select(cols).sort("tick")
    except Exception:
        return None


def _extract_bomb_begin_plant(demo: Demo) -> list[tuple[int, int]]:
    """Extract (tick, steamid) pairs for bomb_beginplant events when available."""
    out: list[tuple[int, int]] = []
    try:
        if "bomb_beginplant" in demo.events:
            ev = demo.events["bomb_beginplant"]
            if ev.height > 0 and "tick" in ev.columns:
                # Some demos store user_steamid or userid; check available columns
                sid_col = next(
                    (c for c in ("user_steamid", "steamid", "player_steamid") if c in ev.columns),
                    None,
                )
                if sid_col is not None:
                    for tick, sid in ev.select("tick", sid_col).iter_rows():
                        if tick is not None and sid is not None:
                            try:
                                out.append((int(tick), int(sid)))
                            except (TypeError, ValueError):
                                pass
    except Exception:
        pass
    # Also check demo.bomb for begin_plant / start_plant
    try:
        bdf = demo.bomb
        if bdf.height > 0:
            sub = bdf.filter(pl.col("event").str.contains("begin|start"))
            for tick, sid in sub.select("tick", "steamid").iter_rows():
                if tick is not None and sid is not None:
                    out.append((int(tick), int(sid)))
    except Exception:
        pass
    return sorted(set(out))


def _enrich_rounds_with_scores(rounds: pl.DataFrame) -> pl.DataFrame:
    """Add pre-round scores (score_team0, score_team1) accounting for MR12 halftime & OT swaps.

    In CS2 MR12:
      - Half 1: rounds 1..12 (team0 = initial CT, team1 = initial T)
      - Half 2: rounds 13..24 (sides swap)
      - OT: 3-round halves starting at round 25 (25..27, 28..30, ...) swapping every 3 rounds.
    """
    if rounds.height == 0:
        return rounds

    # Filter out knife rounds if marked
    if "is_knife_round" in rounds.columns:
        non_knife = rounds.filter(~pl.col("is_knife_round").fill_null(False))
        if non_knife.height > 0:
            rounds = non_knife

    rounds = rounds.sort("round_num")
    score_t0 = 0
    score_t1 = 0
    s0_list: list[int] = []
    s1_list: list[int] = []
    team0_is_ct_list: list[bool] = []

    for idx, row in enumerate(rounds.iter_rows(named=True)):
        rnum = int(row["round_num"])
        # Determine whether team0 is CT during this round
        if rnum <= 12:
            t0_ct = True
        elif rnum <= 24:
            t0_ct = False
        else:
            # OT starts at round 25: 25-27 keep Half 2 sides (t0_ct=False), 28-30 swap, etc.
            ot_half = (rnum - 25) // 3
            t0_ct = (ot_half % 2) == 1

        s0_list.append(score_t0)
        s1_list.append(score_t1)
        team0_is_ct_list.append(t0_ct)

        winner_side = str(row.get("winner_side") or "")
        if winner_side == "counter-terrorist":
            if t0_ct:
                score_t0 += 1
            else:
                score_t1 += 1
        elif winner_side == "terrorist":
            if t0_ct:
                score_t1 += 1
            else:
                score_t0 += 1

    return rounds.with_columns(
        pl.Series("score_team0", s0_list, dtype=pl.Int32),
        pl.Series("score_team1", s1_list, dtype=pl.Int32),
        pl.Series("team0_is_ct", team0_is_ct_list, dtype=pl.Boolean),
    )


def parse_demo(
    demo_path: Path | str,
    *,
    sample_every_ticks: int = 16,
) -> ParsedDemo:
    """Parse a CS2 `.dem` file once into structured snapshots + 64-tick event tables."""
    path = Path(demo_path)
    demo = Demo(str(path))
    header = dict(demo.header)
    map_name = str(header.get("map_name") or "unknown")
    tick_rate = float(demo.tick_rate or 64.0)
    convars = dict(demo.convars) if demo.convars else {}

    # mp_roundtime_defuse is in minutes (e.g., "1.92" -> 115.2s; standard competitive = 115.0s)
    rt_raw = _parse_float_convar(convars, "mp_roundtime_defuse", 115.0, scale=60.0)
    round_time_s = 115.0 if abs(rt_raw - 115.2) < 1.0 else rt_raw
    c4_timer_s = _parse_float_convar(convars, "mp_c4timer", 40.0, scale=1.0)

    rounds = _enrich_rounds_with_scores(demo.rounds)
    snapshots = demo.snapshots(every=sample_every_ticks)
    roster = _build_canonical_roster(demo, snapshots, rounds)

    return ParsedDemo(
        demo_path=path,
        map_name=map_name,
        tick_rate=tick_rate,
        round_time_s=round_time_s,
        c4_timer_s=c4_timer_s,
        header=header,
        roster=roster,
        rounds=rounds,
        snapshots=snapshots,
        kills=demo.kills,
        damages=demo.damages,
        shots=demo.shots,
        bomb=demo.bomb,
        smokes=demo.smokes,
        fires=demo.fires,
        grenades=demo.grenades,
        blinds=demo.blinds,
        round_economy=demo.round_economy,
        bomb_begin_plant_ticks=_extract_bomb_begin_plant(demo),
        hltv_chase=_extract_hltv_chase(demo, roster),
        sample_every_ticks=sample_every_ticks,
    )
