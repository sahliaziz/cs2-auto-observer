"""Interactive HUD calibration & ROI visual inspection tool."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from auto_observer.vod.extract import (
    detect_active_sidebar_slot,
    detect_sidebar_alive,
    has_observed_card,
    is_bomb_icon_active,
    is_live_hud_present,
)
from auto_observer.vod.frames import extract_single_frame
from auto_observer.vod.hud_profile import BBox, HudProfile
from auto_observer.vod.ocr import OcrEngine, parse_score_int, parse_timer_seconds


def _draw_box(
    canvas: np.ndarray,
    bbox: BBox,
    color_bgr: tuple[int, int, int],
    label: str,
    thickness: int = 2,
) -> None:
    h, w = canvas.shape[:2]
    x1, y1, x2, y2 = bbox.to_px(w, h)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, thickness)
    cv2.putText(
        canvas,
        label,
        (x1 + 2, max(12, y1 - 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        color_bgr,
        1,
        cv2.LINE_AA,
    )


def calibrate_hud_on_frame(
    frame_bgr: np.ndarray,
    profile: HudProfile,
    out_dir: Path | str,
    *,
    ocr: OcrEngine | None = None,
) -> dict:
    """Render color-coded HUD ROIs + OCR readouts onto a frame and save diagnostic artifacts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    crops_dir = out / "crops"
    crops_dir.mkdir(exist_ok=True)
    ocr = ocr or OcrEngine()

    canvas = frame_bgr.copy()
    tb = profile.top_bar
    oc = profile.observed_card

    # Draw top bar (cyan)
    _draw_box(canvas, tb.presence_roi, (255, 255, 0), "top_bar", 1)
    _draw_box(canvas, tb.score_left, (0, 255, 255), "score_L", 2)
    _draw_box(canvas, tb.score_right, (0, 255, 255), "score_R", 2)
    _draw_box(canvas, tb.round_timer, (0, 220, 0), "timer", 2)

    # Draw observed card (magenta)
    _draw_box(canvas, oc.presence_roi, (255, 0, 255), "obs_card", 1)
    _draw_box(canvas, oc.player_name, (255, 80, 255), "obs_name", 2)

    # Draw sidebars (left=blue, right=orange)
    for i, slot in enumerate(profile.left_slots):
        _draw_box(canvas, slot.card_bbox, (255, 140, 0), f"L{i}", 1)
        _draw_box(canvas, slot.highlight_roi, (0, 255, 0), "", 1)
        _draw_box(canvas, slot.name_roi, (255, 200, 80), f"L{i}_name", 1)
        _draw_box(canvas, slot.hp_bar_roi, (255, 80, 80), "", 1)

    for i, slot in enumerate(profile.right_slots):
        _draw_box(canvas, slot.card_bbox, (0, 140, 255), f"R{i}", 1)
        _draw_box(canvas, slot.highlight_roi, (0, 255, 0), "", 1)
        _draw_box(canvas, slot.name_roi, (80, 200, 255), f"R{i}_name", 1)
        _draw_box(canvas, slot.hp_bar_roi, (80, 80, 255), "", 1)

    for j, roi in enumerate(profile.replay_guard.banner_rois):
        _draw_box(canvas, roi, (0, 0, 255), f"replay_{j}", 1)

    # Run detectors & OCR
    sl_crop = tb.score_left.crop(frame_bgr)
    sr_crop = tb.score_right.crop(frame_bgr)
    tm_crop = tb.round_timer.crop(frame_bgr)
    np_crop = oc.player_name.crop(frame_bgr)

    cv2.imwrite(str(crops_dir / "score_left.png"), sl_crop)
    cv2.imwrite(str(crops_dir / "score_right.png"), sr_crop)
    cv2.imwrite(str(crops_dir / "round_timer.png"), tm_crop)
    cv2.imwrite(str(crops_dir / "obs_name.png"), np_crop)

    sl_txt, sl_conf = ocr.read_text(sl_crop)
    sr_txt, sr_conf = ocr.read_text(sr_crop)
    tm_txt, tm_conf = ocr.read_text(tm_crop)
    np_txt, np_conf = ocr.read_text(np_crop)

    alive_mask, alive_scores = detect_sidebar_alive(frame_bgr, profile)
    active_slot, slot_margin, hl_scores = detect_active_sidebar_slot(
        frame_bgr, profile, alive_mask=alive_mask
    )

    slot_reads: list[dict] = []
    for i, slot in enumerate(profile.all_slots):
        scrop = slot.name_roi.crop(frame_bgr)
        cv2.imwrite(str(crops_dir / f"slot_{i:02d}_name.png"), scrop)
        stxt, sconf = ocr.read_text(scrop)
        slot_reads.append(
            {
                "slot": i,
                "side": "left" if i < 5 else "right",
                "name_ocr": stxt,
                "name_conf": round(sconf, 3),
                "alive": bool(alive_mask[i]),
                "alive_energy": round(float(alive_scores[i]), 2),
                "highlight_score": round(float(hl_scores[i]), 2),
            }
        )

    cv2.imwrite(str(out / "calibrated_overlay.png"), canvas)

    report = {
        "hud_profile": profile.name,
        "frame_shape": list(frame_bgr.shape),
        "live_hud_present": is_live_hud_present(frame_bgr, profile),
        "obs_card_visible": has_observed_card(frame_bgr, profile),
        "bomb_icon_active": is_bomb_icon_active(frame_bgr, profile),
        "score_left": {"raw": sl_txt, "parsed": parse_score_int(sl_txt), "conf": round(sl_conf, 3)},
        "score_right": {"raw": sr_txt, "parsed": parse_score_int(sr_txt), "conf": round(sr_conf, 3)},
        "round_timer": {
            "raw": tm_txt,
            "parsed_s": parse_timer_seconds(tm_txt),
            "conf": round(tm_conf, 3),
        },
        "observed_nameplate": {"raw": np_txt, "conf": round(np_conf, 3)},
        "active_sidebar_slot": active_slot,
        "active_slot_margin": round(float(slot_margin), 2),
        "slots": slot_reads,
    }
    (out / "calibration_report.json").write_text(json.dumps(report, indent=2))
    return report


def calibrate_hud_on_vod(
    vod_path: Path | str,
    profile: HudProfile,
    time_sec: float,
    out_dir: Path | str,
    *,
    target_width: int = 1280,
) -> dict:
    frame = extract_single_frame(vod_path, time_sec, target_width=target_width)
    return calibrate_hud_on_frame(frame, profile, out_dir)
