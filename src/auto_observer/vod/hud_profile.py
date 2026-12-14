"""Declarative resolution-independent broadcast HUD profile schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class BBox:
    """Normalized bounding box [x1, y1, x2, y2] in [0, 1] relative to frame width/height."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.x1 < self.x2 <= 1.0 and 0.0 <= self.y1 < self.y2 <= 1.0):
            raise ValueError(f"Invalid normalized BBox: {(self.x1, self.y1, self.x2, self.y2)}")

    @classmethod
    def from_seq(cls, vals: list[float] | tuple[float, float, float, float]) -> BBox:
        if len(vals) != 4:
            raise ValueError(f"Expected 4 coordinates for BBox, got {len(vals)}")
        return cls(float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))

    def to_px(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = max(0, min(width - 1, int(round(self.x1 * width))))
        py1 = max(0, min(height - 1, int(round(self.y1 * height))))
        px2 = max(px1 + 1, min(width, int(round(self.x2 * width))))
        py2 = max(py1 + 1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2

    def crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.to_px(w, h)
        return frame[y1:y2, x1:x2]


@dataclass(frozen=True)
class TopBarROI:
    presence_roi: BBox
    team_name_left: BBox
    team_name_right: BBox
    score_left: BBox
    score_right: BBox
    round_timer: BBox
    bomb_icon: BBox
    round_label: BBox | None = None


@dataclass(frozen=True)
class ObservedCardROI:
    presence_roi: BBox
    player_name: BBox
    health: BBox


@dataclass(frozen=True)
class SidebarSlotROI:
    card_bbox: BBox
    highlight_roi: BBox
    name_roi: BBox
    hp_bar_roi: BBox


@dataclass(frozen=True)
class ReplayGuard:
    banner_rois: tuple[BBox, ...]
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class HudThresholds:
    top_bar_min_std: float = 18.0
    slot_highlight_margin: float = 18.0
    slot_highlight_min_val: float = 110.0
    alive_hp_min_val: float = 55.0
    alive_hp_min_sat: float = 35.0
    ocr_change_thresh: float = 4.5
    name_match_min_score: float = 68.0
    bomb_red_ratio: float = 0.18


@dataclass(frozen=True)
class HudProfile:
    name: str
    reference_aspect: float
    side_swap_mode: str  # "fixed_teams" or "fixed_sides"
    top_bar: TopBarROI
    observed_card: ObservedCardROI
    left_slots: tuple[SidebarSlotROI, ...]
    right_slots: tuple[SidebarSlotROI, ...]
    replay_guard: ReplayGuard
    thresholds: HudThresholds

    @property
    def all_slots(self) -> tuple[SidebarSlotROI, ...]:
        return self.left_slots + self.right_slots


def load_hud_profile(path: Path | str) -> HudProfile:
    """Load and validate a HUD profile YAML file."""
    data = yaml.safe_load(Path(path).read_text())
    tb = data["top_bar"]
    oc = data["observed_card"]
    sb = data["sidebars"]
    rg = data.get("replay_guard", {})
    th = data.get("thresholds", {})

    def _parse_slot(d: dict) -> SidebarSlotROI:
        return SidebarSlotROI(
            card_bbox=BBox.from_seq(d["card_bbox"]),
            highlight_roi=BBox.from_seq(d["highlight_roi"]),
            name_roi=BBox.from_seq(d["name_roi"]),
            hp_bar_roi=BBox.from_seq(d["hp_bar_roi"]),
        )

    left = tuple(_parse_slot(s) for s in sb["left_slots"])
    right = tuple(_parse_slot(s) for s in sb["right_slots"])
    if len(left) != 5 or len(right) != 5:
        raise ValueError(f"Expected 5 left and 5 right sidebar slots, got {len(left)} and {len(right)}")

    return HudProfile(
        name=str(data["name"]),
        reference_aspect=float(data.get("reference_aspect", 16.0 / 9.0)),
        side_swap_mode=str(data.get("side_swap_mode", "fixed_teams")),
        top_bar=TopBarROI(
            presence_roi=BBox.from_seq(tb["presence_roi"]),
            team_name_left=BBox.from_seq(tb["team_name_left"]),
            team_name_right=BBox.from_seq(tb["team_name_right"]),
            score_left=BBox.from_seq(tb["score_left"]),
            score_right=BBox.from_seq(tb["score_right"]),
            round_timer=BBox.from_seq(tb["round_timer"]),
            bomb_icon=BBox.from_seq(tb["bomb_icon"]),
            round_label=BBox.from_seq(tb["round_label"]) if tb.get("round_label") else None,
        ),
        observed_card=ObservedCardROI(
            presence_roi=BBox.from_seq(oc["presence_roi"]),
            player_name=BBox.from_seq(oc["player_name"]),
            health=BBox.from_seq(oc["health"]),
        ),
        left_slots=left,
        right_slots=right,
        replay_guard=ReplayGuard(
            banner_rois=tuple(BBox.from_seq(b) for b in rg.get("banner_rois", [])),
            keywords=tuple(str(k).upper() for k in rg.get("keywords", [])),
        ),
        thresholds=HudThresholds(
            top_bar_min_std=float(th.get("top_bar_min_std", 18.0)),
            slot_highlight_margin=float(th.get("slot_highlight_margin", 18.0)),
            slot_highlight_min_val=float(th.get("slot_highlight_min_val", 110.0)),
            alive_hp_min_val=float(th.get("alive_hp_min_val", 55.0)),
            alive_hp_min_sat=float(th.get("alive_hp_min_sat", 35.0)),
            ocr_change_thresh=float(th.get("ocr_change_thresh", 4.5)),
            name_match_min_score=float(th.get("name_match_min_score", 68.0)),
            bomb_red_ratio=float(th.get("bomb_red_ratio", 0.18)),
        ),
    )
