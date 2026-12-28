"""Tests for HUD profiles, OCR parsing, Hungarian roster lock, and dual-cue fusion."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from auto_observer.vod.extract import (
    detect_active_sidebar_slot,
    detect_sidebar_alive,
    fuse_observed_cues,
    is_bomb_icon_active,
    is_live_hud_present,
    temporal_median_denoise,
)
from auto_observer.vod.hud_profile import HudProfile, load_hud_profile
from auto_observer.vod.ocr import (
    match_player_name,
    parse_round_label,
    parse_score_int,
    parse_timer_seconds,
    solve_bipartite_roster_lock,
)

ESL_HUD = Path("configs/huds/esl_2026.yaml")


def test_load_esl_hud_profile() -> None:
    prof = load_hud_profile(ESL_HUD)
    assert prof.name == "esl_2026"
    assert len(prof.left_slots) == 5
    assert len(prof.right_slots) == 5
    assert prof.side_swap_mode == "fixed_teams"


def test_ocr_score_and_timer_parsers() -> None:
    assert parse_score_int("12") == 12
    assert parse_score_int("O") == 0
    assert parse_score_int("I3") == 13
    assert parse_score_int("S") == 5
    assert parse_score_int("99") is None

    assert parse_timer_seconds("1:55") == 115.0
    assert parse_timer_seconds("1:S4") == 114.0
    assert parse_timer_seconds("0:09") == 9.0
    assert parse_timer_seconds("O:12") == 12.0
    assert parse_timer_seconds("8.4") == 8.4
    assert parse_timer_seconds("154") == 114.0  # dropped colon
    assert parse_timer_seconds("REPLAY") is None

    assert parse_round_label("ROUND 14") == 14
    assert parse_round_label("ROUND8") == 8
    assert parse_round_label("ROUND 2O") == 20
    assert parse_round_label("MIRAGE") is None


def test_closed_vocab_fuzzy_match_and_bipartite_lock() -> None:
    roster = [
        "m0NESY", "NiKo", "kyousuke", "TeSeS", "kyxsan",
        "yuurih", "KSCERATO", "FalleN", "YEKINDAR", "molodoy",
    ]
    idx, score = match_player_name("mONESY", roster)
    assert idx == 0 and score >= 85.0
    idx2, score2 = match_player_name("YEK1NDAR", roster)
    assert idx2 == 8 and score2 >= 85.0
    idx3, _ = match_player_name("ky0usuke", roster)
    assert idx3 == 2

    # Simulate Team 1 (FURIA, indices 5..9) on Left HUD slots and Team 0 (Falcons, 0..4) on Right
    slot_samples = [
        ["yuurih", "yuurlh"],
        ["KSCERAT0", "KSCERATO"],
        ["FaIIeN", "FalleN"],
        ["YEK1NDAR", "YEKINDAR"],
        ["mo1odoy", "molodoy"],
        ["mONESY", "m0NESY"],
        ["N1Ko", "NiKo"],
        ["ky0usuke", "kyousuke"],
        ["TeSe5", "TeSeS"],
        ["kyxsan", "kyx5an"],
    ]
    mapping, team0_on_left, mean_score = solve_bipartite_roster_lock(
        slot_samples,
        team0_indices=[0, 1, 2, 3, 4],
        team1_indices=[5, 6, 7, 8, 9],
        roster_names=roster,
    )
    assert not team0_on_left
    assert mean_score >= 85.0
    assert mapping == {0: 5, 1: 6, 2: 7, 3: 8, 4: 9, 5: 0, 6: 1, 7: 2, 8: 3, 9: 4}


def _make_synthetic_hud_frame(
    profile: HudProfile,
    *,
    alive_slots: list[bool],
    highlighted_slot: int | None,
    bomb_planted: bool = False,
) -> np.ndarray:
    """Render a clean 1280x720 synthetic broadcast HUD frame matching `profile` ROIs."""
    w, h = 1280, 720
    frame = np.full((h, w, 3), 25, dtype=np.uint8)

    # Render high-contrast top scoreboard bar
    x1, y1, x2, y2 = profile.top_bar.presence_roi.to_px(w, h)
    frame[y1:y2, x1:x2] = (30, 30, 30)
    cv2.rectangle(frame, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (220, 220, 220), 2)

    if bomb_planted:
        bx1, by1, bx2, by2 = profile.top_bar.bomb_icon.to_px(w, h)
        # Bright red bomb icon in BGR
        frame[by1:by2, bx1:bx2] = (20, 20, 235)

    # Render 10 sidebar cards
    for i, slot in enumerate(profile.all_slots):
        cx1, cy1, cx2, cy2 = slot.card_bbox.to_px(w, h)
        hx1, hy1, hx2, hy2 = slot.hp_bar_roi.to_px(w, h)
        if alive_slots[i]:
            frame[cy1:cy2, cx1:cx2] = (55, 55, 55)
            # Bright opaque team-color HP / outer slot strip
            hp_col = (250, 220, 140) if i < 5 else (140, 220, 250)
            frame[hy1:hy2, hx1:hx2] = hp_col
        else:
            # Dead player: darkened desaturated card
            frame[cy1:cy2, cx1:cx2] = (20, 20, 20)
            frame[hy1:hy2, hx1:hx2] = (22, 22, 22)

    if highlighted_slot is not None:
        slot = profile.all_slots[highlighted_slot]
        if slot.highlight_roi == slot.card_bbox:
            cx1, cy1, cx2, cy2 = slot.card_bbox.to_px(w, h)
            cv2.rectangle(frame, (cx1 + 1, cy1 + 1), (cx2 - 2, cy2 - 2), (250, 250, 250), 2)
        else:
            lx1, ly1, lx2, ly2 = slot.highlight_roi.to_px(w, h)
            frame[ly1:ly2, lx1:lx2] = (250, 250, 250)

    return frame


def test_sidebar_cv_detectors_and_fusion() -> None:
    profile = load_hud_profile(ESL_HUD)
    alive_gt = [True, True, False, True, True, True, False, True, True, True]
    frame = _make_synthetic_hud_frame(
        profile, alive_slots=alive_gt, highlighted_slot=3, bomb_planted=True
    )

    assert is_live_hud_present(frame, profile)
    assert is_bomb_icon_active(frame, profile)

    alive_det, _ = detect_sidebar_alive(frame, profile)
    assert alive_det.tolist() == alive_gt

    slot_idx, margin, _ = detect_active_sidebar_slot(frame, profile, alive_mask=alive_det)
    assert slot_idx == 3 and margin > 100.0

    # Free-cam frame (no highlighted slot)
    fc_frame = _make_synthetic_hud_frame(
        profile, alive_slots=alive_gt, highlighted_slot=None, bomb_planted=False
    )
    assert not is_bomb_icon_active(fc_frame, profile)
    fc_slot, _, _ = detect_active_sidebar_slot(fc_frame, profile, alive_mask=alive_det)
    assert fc_slot is None

    slot_map = {i: i for i in range(10)}
    # Cue agreement -> in_eye high confidence
    p, st, conf, agreed = fuse_observed_cues(
        hud_present=True,
        is_replay=False,
        active_slot=3,
        slot_margin=margin,
        nameplate_player_idx=3,
        nameplate_score=95.0,
        obs_card_visible=True,
        slot_to_player=slot_map,
        profile=profile,
    )
    assert p == 3 and st == "in_eye" and agreed and conf >= 0.9

    # Free-cam detection
    p2, st2, _, _ = fuse_observed_cues(
        hud_present=True,
        is_replay=False,
        active_slot=None,
        slot_margin=0.0,
        nameplate_player_idx=None,
        nameplate_score=0.0,
        obs_card_visible=False,
        slot_to_player=slot_map,
        profile=profile,
    )
    assert p2 == -1 and st2 == "free_cam"

    # A strong sidebar highlight without a readable nameplate must not invent a player,
    # even when scenery passes the nameplate presence check
    p3, st3, _, agreed3 = fuse_observed_cues(
        hud_present=True,
        is_replay=False,
        active_slot=3,
        slot_margin=margin,
        nameplate_player_idx=None,
        nameplate_score=0.0,
        obs_card_visible=True,
        slot_to_player=slot_map,
        profile=profile,
    )
    assert p3 == -1 and st3 == "free_cam" and not agreed3

    # Temporal 1-frame spike denoising
    raw_ids = np.array([3, 3, 7, 3, 3, 5, 5, 5], dtype=np.int8)
    raw_st = ["in_eye"] * 8
    clean_ids, _ = temporal_median_denoise(raw_ids, raw_st)
    assert clean_ids.tolist() == [3, 3, 3, 3, 3, 5, 5, 5]
