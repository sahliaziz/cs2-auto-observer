"""Multi-pass VOD HUD extraction: coarse 1 fps scan, bipartite roster lock, and 8 fps dual-cue fusion."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from auto_observer.vod.frames import iter_video_frames
from auto_observer.vod.hud_profile import HudProfile
from auto_observer.vod.ocr import (
    OcrEngine,
    match_player_name,
    parse_round_label,
    parse_score_int,
    parse_timer_seconds,
    solve_bipartite_roster_lock,
)


def is_live_hud_present(frame_bgr: np.ndarray, profile: HudProfile) -> bool:
    """Fast contrast check verifying the broadcast top scoreboard HUD is rendered."""
    crop = profile.top_bar.presence_roi.crop(frame_bgr)
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(gray.std()) >= profile.thresholds.top_bar_min_std


def is_bomb_icon_active(frame_bgr: np.ndarray, profile: HudProfile) -> bool:
    """Detect the red/amber bomb-planted indicator in the central timer slot."""
    crop = profile.top_bar.bomb_icon.crop(frame_bgr)
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Red wraps around 0/180 in OpenCV HSV (0..18 or 162..180)
    red_mask = ((h <= 18) | (h >= 162)) & (s >= 110) & (v >= 90)
    return float(red_mask.mean()) >= profile.thresholds.bomb_red_ratio


def detect_sidebar_alive(
    frame_bgr: np.ndarray, profile: HudProfile
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(alive_bool[10], hp_energy[10])` from the 10 sidebar HP bars / cards."""
    alive = np.zeros(10, dtype=np.bool_)
    energy = np.zeros(10, dtype=np.float32)
    th_v = profile.thresholds.alive_hp_min_val
    th_s = profile.thresholds.alive_hp_min_sat

    for i, slot in enumerate(profile.all_slots):
        hp_crop = slot.hp_bar_roi.crop(frame_bgr)
        if hp_crop.size == 0:
            continue
        hsv = cv2.cvtColor(hp_crop, cv2.COLOR_BGR2HSV)
        mean_s = float(hsv[:, :, 1].mean())
        mean_v = float(hsv[:, :, 2].mean())
        p90_v = float(np.percentile(hsv[:, :, 2], 90))
        if th_v >= 120.0:
            # Bright opaque outer slot-number strip (ESL 2026: alive meanV ~200+, dead ~80-124)
            energy[i] = mean_v
            alive[i] = (mean_v >= th_v) and (p90_v >= min(220.0, th_v + 40.0))
        else:
            # Generic team-color HP bar HUDs
            energy[i] = 0.5 * p90_v + 0.5 * mean_s
            alive[i] = (p90_v >= th_v) and (mean_s >= th_s)
    return alive, energy


def detect_active_sidebar_slot(
    frame_bgr: np.ndarray,
    profile: HudProfile,
    alive_mask: np.ndarray | None = None,
) -> tuple[int | None, float, np.ndarray]:
    """Identify which of the 10 sidebar slots has the active-POV highlight border or strip.

    Supports both:
      - Full-card perimeter white-outline HUDs (e.g. ESL 2026, where `highlight_roi == card_bbox`):
        measures white-border excess along the 2 px perimeter ring relative to each team's median
        so bright sky behind one sidebar does not drown out the other sidebar.
      - Dedicated narrow highlight-strip HUDs (e.g. BLAST / template):
        measures bright luminance + saturation inside the strip.

    Returns `(slot_idx_or_None, margin_over_second, raw_scores[10])`.
    """
    scores = np.zeros(10, dtype=np.float32)
    is_perimeter_mode = False
    for i, slot in enumerate(profile.all_slots):
        hl = slot.highlight_roi.crop(frame_bgr)
        if hl.size == 0:
            continue
        hsv = cv2.cvtColor(hl, cv2.COLOR_BGR2HSV).astype(np.float32)
        if slot.highlight_roi == slot.card_bbox and hl.shape[0] >= 10 and hl.shape[1] >= 16:
            is_perimeter_mode = True
            # Compare exact 2px perimeter ring vs inner 2px inset ring (cancels local background!)
            top = hsv[1:3, 2:-2, :]
            bot = hsv[-3:-1, 2:-2, :]
            top_in = hsv[3:5, 2:-2, :]
            bot_in = hsv[-5:-3, 2:-2, :]
            ring_w = np.concatenate([(top[:, :, 2] - 0.5 * top[:, :, 1]).ravel(), (bot[:, :, 2] - 0.5 * bot[:, :, 1]).ravel()])
            in_w = np.concatenate([(top_in[:, :, 2] - 0.5 * top_in[:, :, 1]).ravel(), (bot_in[:, :, 2] - 0.5 * bot_in[:, :, 1]).ravel()])
            # White outline produces sharp positive edge contrast over card interior
            scores[i] = float(np.percentile(ring_w, 75) - np.percentile(in_w, 50))
        else:
            v_p85 = float(np.percentile(hsv[:, :, 2], 85))
            s_mean = float(hsv[:, :, 1].mean())
            scores[i] = v_p85 + 0.25 * s_mean

    if is_perimeter_mode:
        # Subtract per-side baseline median (only among alive slots) to cancel sky/wall lighting asymmetry
        rel = np.full(10, -1e6, dtype=np.float32)
        for sl in (slice(0, 5), slice(5, 10)):
            sub = scores[sl]
            am = alive_mask[sl] if alive_mask is not None else np.ones(5, dtype=bool)
            if am.any():
                med = float(np.median(sub[am]))
                rel[sl] = np.where(am, sub - med, -1e6)
        order = np.argsort(rel)[::-1]
        top1, top2 = int(order[0]), int(order[1])
        best_rel = float(rel[top1])
        second_rel = float(max(rel[top2], 0.0))
        margin = best_rel - second_rel
        if best_rel >= profile.thresholds.slot_highlight_margin and margin >= profile.thresholds.slot_highlight_margin * 0.7:
            return top1, margin, rel
        return None, margin, rel

    masked = scores.copy()
    if alive_mask is not None:
        masked[~alive_mask] = -1e6

    order = np.argsort(masked)[::-1]
    top1 = int(order[0])
    top2 = int(order[1])
    best_val = float(masked[top1])
    second_val = float(max(masked[top2], 0.0))
    margin = best_val - second_val

    if (
        best_val >= profile.thresholds.slot_highlight_min_val
        and margin >= profile.thresholds.slot_highlight_margin
    ):
        return top1, margin, scores
    return None, margin, scores


def has_observed_card(frame_bgr: np.ndarray, profile: HudProfile) -> bool:
    """Presence check for the opaque team-colored bottom-center observed player bar."""
    crop = profile.observed_card.presence_roi.crop(frame_bgr)
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Opaque HUD nameplate bar combines saturated team background (blue or amber/olive)
    # with crisp white text pixels (V >= 210, S <= 55).
    b = crop[:, :, 0].astype(np.float32)
    r = crop[:, :, 2].astype(np.float32)
    ct_blue = float(((b - r) > 22.0).mean())
    t_gold = float(((r - b) > 18.0).mean())
    white_txt = float(((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 60)).mean())
    if (ct_blue >= 0.35 or t_gold >= 0.35) and white_txt >= 0.03:
        return True
    # Fallback for generic monochrome/non-team-colored HUDs
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    return float(gray.std()) >= 35.0 and float((edges > 0).mean()) >= 0.06


def fuse_observed_cues(
    *,
    hud_present: bool,
    is_replay: bool,
    active_slot: int | None,
    slot_margin: float,
    nameplate_player_idx: int | None,
    nameplate_score: float,
    obs_card_visible: bool,
    slot_to_player: dict[int, int],
    profile: HudProfile,
) -> tuple[int, str, float, bool]:
    """Fuse Cue A (sidebar highlight) + Cue B (opaque bottom nameplate OCR) into a single label.

    Returns:
      (player_idx [-1 if none], camera_state ['in_eye'|'free_cam'|'non_live'], confidence, agreed)
    """
    if (not hud_present) or is_replay:
        return -1, "non_live", 0.0, False

    slot_player = slot_to_player.get(active_slot) if active_slot is not None else None
    slot_conf = (
        min(1.0, slot_margin / max(profile.thresholds.slot_highlight_margin * 2.0, 1.0))
        if slot_player is not None
        else 0.0
    )
    name_conf = nameplate_score / 100.0 if nameplate_player_idx is not None else 0.0

    # Both cues resolved
    if slot_player is not None and nameplate_player_idx is not None:
        if slot_player == nameplate_player_idx:
            return slot_player, "in_eye", float(min(1.0, 0.5 + 0.5 * max(slot_conf, name_conf))), True
        # Disagreement: opaque bottom nameplate OCR dominates semi-transparent sidebar border
        if nameplate_score >= 75.0:
            return nameplate_player_idx, "in_eye", float(name_conf * 0.9), False
        return slot_player, "in_eye", float(slot_conf * 0.75), False

    if nameplate_player_idx is not None and nameplate_score >= profile.thresholds.name_match_min_score:
        return nameplate_player_idx, "in_eye", float(name_conf * 0.92), False

    # Live HUD present, no readable bottom nameplate -> free-cam / overhead / cinematic.
    # A sidebar highlight alone never names a player: bright scenery can trigger both the
    # highlight and `obs_card_visible` while the camera is free.
    if not obs_card_visible:
        return -1, "free_cam", 0.90, True
    return -1, "free_cam", 0.65, False


def temporal_median_denoise(
    player_ids: np.ndarray,
    camera_states: list[str],
    *,
    window: int = 3,
) -> tuple[np.ndarray, list[str]]:
    """Eliminate isolated 1-frame HUD fade/OCR glitches without shifting real switch edges."""
    n = player_ids.shape[0]
    if n < 3 or window < 3:
        return player_ids.copy(), list(camera_states)

    out_ids = player_ids.copy()
    out_states = list(camera_states)
    # Isolated 1-frame spike repair: if frame t differs from both t-1 and t+1 while t-1 == t+1
    for t in range(1, n - 1):
        if out_states[t - 1] == out_states[t + 1] and out_ids[t - 1] == out_ids[t + 1]:
            if out_states[t] != out_states[t - 1] or out_ids[t] != out_ids[t - 1]:
                out_ids[t] = out_ids[t - 1]
                out_states[t] = out_states[t - 1]
    return out_ids, out_states


def _crop_l1_diff(a: np.ndarray | None, b: np.ndarray) -> float:
    if a is None or a.shape != b.shape:
        return 255.0
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


class NameplateTemplateCache:
    """Per-match thread-safe normalized-correlation cache for the 10 opaque player nameplates.

    Eliminates ~95%+ of redundant Pass-3 RapidOCR calls once each player's nameplate has been
    read at high confidence (stores up to 2 templates per player to handle CT/T side swaps).
    """

    def __init__(self, max_per_player: int = 4) -> None:
        self._max_per_player = max_per_player
        self._lock = threading.Lock()
        self._templates: dict[int, list[np.ndarray]] = {}

    @staticmethod
    def _prep(crop_bgr: np.ndarray) -> np.ndarray | None:
        if crop_bgr.size == 0:
            return None
        g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Isolate bright white nameplate letters (>150), suppressing bar color & background shimmer
        m = np.clip((g - 150.0) / 105.0, 0.0, 1.0)
        norm = float(np.linalg.norm(m))
        if norm < 0.5:
            return None
        return (m / norm).ravel()

    def match(self, crop_bgr: np.ndarray) -> tuple[int, float] | None:
        vec = self._prep(crop_bgr)
        if vec is None:
            return None
        with self._lock:
            if not self._templates:
                return None
            best_p, best_sim, second_sim = -1, -1.0, -1.0
            for p_idx, tmpls in self._templates.items():
                p_sim = -1.0
                for t in tmpls:
                    if t.shape == vec.shape:
                        s = float(np.dot(vec, t))
                        if s > p_sim:
                            p_sim = s
                if p_sim > best_sim:
                    second_sim = best_sim
                    best_sim = p_sim
                    best_p = p_idx
                elif p_sim > second_sim:
                    second_sim = p_sim
            n_players = len(self._templates)
        if best_p < 0:
            return None
        if n_players == 1:
            return (best_p, 95.0) if best_sim >= 0.94 else None
        if best_sim >= 0.86 and (best_sim - second_sim) >= 0.08:
            return best_p, 95.0
        return None

    def add(self, player_idx: int, crop_bgr: np.ndarray) -> None:
        vec = self._prep(crop_bgr)
        if vec is None:
            return
        with self._lock:
            tmpls = self._templates.setdefault(player_idx, [])
            for t in tmpls:
                if t.shape == vec.shape and float(np.dot(vec, t)) >= 0.92:
                    return
            if len(tmpls) < self._max_per_player:
                tmpls.append(vec)


def check_replay_banner(frame_bgr: np.ndarray, profile: HudProfile, ocr: OcrEngine) -> bool:
    """Check replay guard ROIs for broadcast REPLAY / TIMEOUT / PAUSE banners."""
    if not profile.replay_guard.banner_rois or not profile.replay_guard.keywords:
        return False
    for roi in profile.replay_guard.banner_rois:
        crop = roi.crop(frame_bgr)
        if crop.size == 0 or float(crop.std()) < 22.0:
            continue
        txt, conf = ocr.read_text(crop)
        if conf < 0.65 or not txt:
            continue
        up = txt.upper()
        if any(kw in up for kw in profile.replay_guard.keywords):
            return True
    return False


@dataclass
class CoarseScanResult:
    timestamps: np.ndarray            # (M,) float64 seconds in VOD
    hud_present: np.ndarray           # (M,) bool
    is_replay: np.ndarray             # (M,) bool
    score_left: np.ndarray            # (M,) int32 (-1 if unreadable)
    score_right: np.ndarray           # (M,) int32 (-1 if unreadable)
    timer_s: np.ndarray               # (M,) float32 (NaN if unreadable/bomb)
    bomb_icon: np.ndarray             # (M,) bool
    slot_to_player: dict[int, int]
    team0_on_left: bool
    roster_lock_score: float
    round_num_ocr: np.ndarray | None = None  # (M,) int32 (-1 if unreadable / HUD has no label)


def coarse_scan_vod(
    vod_path: Path | str,
    profile: HudProfile,
    roster_names: list[str],
    team0_indices: list[int],
    team1_indices: list[int],
    *,
    ocr: OcrEngine | None = None,
    fps: float = 0.5,
    start_sec: float | None = None,
    end_sec: float | None = None,
    target_width: int = 854,
    max_roster_sample_frames: int = 12,
) -> CoarseScanResult:
    """Pass 1: 0.5 fps coarse scan extracting scores, round labels, timers, replays, and roster lock."""
    ocr = ocr or OcrEngine()
    ts_list: list[float] = []
    hud_list: list[bool] = []
    rep_list: list[bool] = []
    sl_list: list[int] = []
    sr_list: list[int] = []
    rn_list: list[int] = []
    tm_list: list[float] = []
    bm_list: list[bool] = []

    slot_ocr_samples: list[list[str]] = [[] for _ in range(10)]
    roster_frames_collected = 0
    last_roster_sample_t = -1e9

    prev_sl_crop: np.ndarray | None = None
    prev_sr_crop: np.ndarray | None = None
    prev_rn_crop: np.ndarray | None = None
    last_sl = -1
    last_sr = -1
    last_rn = -1
    last_replay = False
    prev_live_tm = float("nan")
    prev_bomb_on = False
    # Check replay banner roughly every 6s (only when observed nameplate absent), periodic score/round refresh every 20s
    replay_every = max(1, int(round(fps * 6.0)))
    score_every = max(1, int(round(fps * 20.0)))
    step_s = 1.0 / max(fps, 1e-3)

    for frame_i, (t_vod, frame) in enumerate(
        iter_video_frames(
            vod_path,
            fps=fps,
            start_sec=start_sec,
            end_sec=end_sec,
            target_width=target_width,
            skip_non_ref=True,
        )
    ):
        hud_ok = is_live_hud_present(frame, profile)
        replay_flag = False
        sl = -1
        sr = -1
        rn = -1
        tm = float("nan")
        bomb_on = False

        if hud_ok:
            obs_bar = has_observed_card(frame, profile)
            if obs_bar:
                last_replay = False
            elif frame_i % replay_every == 0:
                last_replay = check_replay_banner(frame, profile, ocr)
            replay_flag = last_replay
            if not replay_flag:
                bomb_on = is_bomb_icon_active(frame, profile)
                if not bomb_on:
                    tm_crop = profile.top_bar.round_timer.crop(frame)
                    tm_txt, tconf = ocr.read_text(tm_crop)
                    parsed_tm = parse_timer_seconds(tm_txt) if tconf >= 0.55 else None
                    if parsed_tm is not None:
                        tm = parsed_tm

                # Scores and "ROUND N" cannot change while the round clock is ticking down smoothly
                mid_round_ticking = (
                    (not bomb_on)
                    and (not prev_bomb_on)
                    and (not np.isnan(tm))
                    and (not np.isnan(prev_live_tm))
                    and (0.25 * step_s <= (prev_live_tm - tm) <= 2.5 * step_s)
                )
                periodic_sc = (frame_i % score_every == 0)

                sl_crop = profile.top_bar.score_left.crop(frame)
                sr_crop = profile.top_bar.score_right.crop(frame)
                if last_sl < 0 or periodic_sc or (not mid_round_ticking and _crop_l1_diff(prev_sl_crop, sl_crop) >= 2.2):
                    txt_l, cl = ocr.read_text(sl_crop)
                    parsed_l = parse_score_int(txt_l) if cl >= 0.60 else None
                    last_sl = parsed_l if parsed_l is not None else -1
                    prev_sl_crop = sl_crop
                if last_sr < 0 or periodic_sc or (not mid_round_ticking and _crop_l1_diff(prev_sr_crop, sr_crop) >= 2.2):
                    txt_r, cr = ocr.read_text(sr_crop)
                    parsed_r = parse_score_int(txt_r) if cr >= 0.60 else None
                    last_sr = parsed_r if parsed_r is not None else -1
                    prev_sr_crop = sr_crop
                sl, sr = last_sl, last_sr

                if profile.top_bar.round_label is not None:
                    rn_crop = profile.top_bar.round_label.crop(frame)
                    if last_rn < 0 or periodic_sc or (not mid_round_ticking and _crop_l1_diff(prev_rn_crop, rn_crop) >= 2.0):
                        txt_rn, crn = ocr.read_text(rn_crop)
                        parsed_rn = parse_round_label(txt_rn) if crn >= 0.65 else None
                        last_rn = parsed_rn if parsed_rn is not None else -1
                        prev_rn_crop = rn_crop
                    rn = last_rn

                prev_live_tm = tm
                prev_bomb_on = bomb_on

                # Collect clean live frames spaced across the match for bipartite roster lock
                if (
                    roster_frames_collected < max_roster_sample_frames
                    and not np.isnan(tm)
                    and tm >= 70.0
                    and (t_vod - last_roster_sample_t) >= 45.0
                ):
                    for s_i, slot in enumerate(profile.all_slots):
                        name_crop = slot.name_roi.crop(frame)
                        ntxt, nconf = ocr.read_text(name_crop)
                        if ntxt and nconf >= 0.45:
                            slot_ocr_samples[s_i].append(ntxt)
                    roster_frames_collected += 1
                    last_roster_sample_t = t_vod
        else:
            prev_sl_crop = None
            prev_sr_crop = None
            prev_rn_crop = None
            last_sl = -1
            last_sr = -1
            last_rn = -1
            last_replay = False
            prev_live_tm = float("nan")
            prev_bomb_on = False

        ts_list.append(t_vod)
        hud_list.append(hud_ok)
        rep_list.append(replay_flag)
        sl_list.append(sl)
        sr_list.append(sr)
        rn_list.append(rn)
        tm_list.append(tm)
        bm_list.append(bomb_on)

    slot_to_player, team0_on_left, lock_score = solve_bipartite_roster_lock(
        slot_ocr_samples, team0_indices, team1_indices, roster_names
    )

    return CoarseScanResult(
        timestamps=np.asarray(ts_list, dtype=np.float64),
        hud_present=np.asarray(hud_list, dtype=np.bool_),
        is_replay=np.asarray(rep_list, dtype=np.bool_),
        score_left=np.asarray(sl_list, dtype=np.int32),
        score_right=np.asarray(sr_list, dtype=np.int32),
        timer_s=np.asarray(tm_list, dtype=np.float32),
        bomb_icon=np.asarray(bm_list, dtype=np.bool_),
        slot_to_player=slot_to_player,
        team0_on_left=team0_on_left,
        roster_lock_score=lock_score,
        round_num_ocr=(
            np.asarray(rn_list, dtype=np.int32)
            if profile.top_bar.round_label is not None
            else None
        ),
    )


@dataclass
class RoundVodObservations:
    """Fine-rate (8 fps) extracted VOD observations for a single anchored round window."""

    round_num: int
    timestamps: np.ndarray        # (M,) float64
    timer_s: np.ndarray           # (M,) float32 (NaN if bomb/unreadable)
    bomb_icon: np.ndarray         # (M,) bool
    alive_slots: np.ndarray       # (M, 10) bool (in canonical player index order!)
    observed_player: np.ndarray   # (M,) int8 (0..9 or -1)
    camera_states: list[str]      # len M: "in_eye" | "free_cam" | "non_live"
    confidences: np.ndarray       # (M,) float32
    cues_agreed: np.ndarray       # (M,) bool


def extract_round_observations(
    vod_path: Path | str,
    round_num: int,
    start_sec: float,
    end_sec: float,
    profile: HudProfile,
    roster_names: list[str],
    slot_to_player: dict[int, int],
    *,
    ocr: OcrEngine | None = None,
    ocr_lock: threading.Lock | None = None,
    nameplate_cache: NameplateTemplateCache | None = None,
    fps: float = 8.0,
    target_width: int = 854,
    timer_stride_s: float = 2.65,
) -> RoundVodObservations:
    """Pass 3: 8 fps extraction inside an anchored round window with template-cached & gated OCR."""
    ocr = ocr or OcrEngine()

    def _ocr_read(crop: np.ndarray) -> tuple[str, float]:
        if ocr_lock is not None:
            with ocr_lock:
                return ocr.read_text(crop)
        return ocr.read_text(crop)

    ts_list: list[float] = []
    tm_list: list[float] = []
    bm_list: list[bool] = []
    alive_list: list[np.ndarray] = []
    obs_list: list[int] = []
    state_list: list[str] = []
    conf_list: list[float] = []
    agree_list: list[bool] = []

    prev_tm_crop: np.ndarray | None = None
    last_tm = float("nan")
    prev_valid_tm = float("nan")
    next_tm_ocr_t = -1e9
    prev_np_crop: np.ndarray | None = None
    last_np_idx: int | None = None
    last_np_score = 0.0
    chg_th = profile.thresholds.ocr_change_thresh
    replay_every = max(1, int(round(fps * 2.0)))

    for frame_i, (t_vod, frame) in enumerate(
        iter_video_frames(
            vod_path,
            fps=fps,
            start_sec=max(0.0, start_sec),
            end_sec=end_sec,
            target_width=target_width,
            skip_non_ref=False,
        )
    ):
        hud_ok = is_live_hud_present(frame, profile)
        bomb_on = False
        cur_tm = float("nan")
        alive_canonical = np.zeros(10, dtype=np.bool_)
        active_slot: int | None = None
        slot_margin = 0.0
        obs_card_vis = has_observed_card(frame, profile) if hud_ok else False
        np_idx: int | None = None
        np_score = 0.0

        # Only check replay banner when observed nameplate is absent (~every 2s)
        if hud_ok and (not obs_card_vis) and (frame_i % replay_every == 0):
            if ocr_lock is not None:
                with ocr_lock:
                    replay_flag = check_replay_banner(frame, profile, ocr)
            else:
                replay_flag = check_replay_banner(frame, profile, ocr)
        else:
            replay_flag = False

        if hud_ok and not replay_flag:
            bomb_on = is_bomb_icon_active(frame, profile)
            if not bomb_on:
                if t_vod >= next_tm_ocr_t:
                    tm_crop = profile.top_bar.round_timer.crop(frame)
                    if _crop_l1_diff(prev_tm_crop, tm_crop) >= chg_th:
                        tm_txt, _ = _ocr_read(tm_crop)
                        parsed = parse_timer_seconds(tm_txt)
                        if parsed is not None:
                            if not np.isnan(prev_valid_tm) and 0.5 <= (prev_valid_tm - parsed) <= 1.5:
                                # Evenly subsample exact 1-second transitions across the whole round (0 drift, 3x fewer OCR calls)
                                next_tm_ocr_t = t_vod + timer_stride_s
                            prev_valid_tm = parsed
                        last_tm = parsed if parsed is not None else float("nan")
                        prev_tm_crop = tm_crop
                cur_tm = last_tm

            alive_by_slot, _ = detect_sidebar_alive(frame, profile)
            for s_idx, p_idx in slot_to_player.items():
                if 0 <= p_idx < 10:
                    alive_canonical[p_idx] = alive_by_slot[s_idx]

            active_slot, slot_margin, _ = detect_active_sidebar_slot(
                frame, profile, alive_mask=alive_by_slot
            )

            # Nameplate recognition: try 0.01 ms template cache first, fall back to RapidOCR on miss
            if obs_card_vis:
                np_crop = profile.observed_card.player_name.crop(frame)
                if prev_np_crop is None or _crop_l1_diff(prev_np_crop, np_crop) >= chg_th:
                    cached = nameplate_cache.match(np_crop) if nameplate_cache is not None else None
                    if cached is not None:
                        last_np_idx, last_np_score = cached
                    else:
                        ntxt, nconf = _ocr_read(np_crop)
                        if nconf >= 0.65:
                            last_np_idx, last_np_score = match_player_name(
                                ntxt, roster_names, min_score=profile.thresholds.name_match_min_score
                            )
                            if (
                                nameplate_cache is not None
                                and last_np_idx is not None
                                and nconf >= 0.85
                                and last_np_score >= 85.0
                            ):
                                nameplate_cache.add(last_np_idx, np_crop)
                        else:
                            last_np_idx, last_np_score = None, 0.0
                    prev_np_crop = np_crop
                np_idx, np_score = last_np_idx, last_np_score
            else:
                prev_np_crop = None
                last_np_idx, last_np_score = None, 0.0

        p_idx, cam_state, conf, agreed = fuse_observed_cues(
            hud_present=hud_ok,
            is_replay=replay_flag,
            active_slot=active_slot,
            slot_margin=slot_margin,
            nameplate_player_idx=np_idx,
            nameplate_score=np_score,
            obs_card_visible=obs_card_vis,
            slot_to_player=slot_to_player,
            profile=profile,
        )

        ts_list.append(t_vod)
        tm_list.append(cur_tm)
        bm_list.append(bomb_on)
        alive_list.append(alive_canonical)
        obs_list.append(p_idx)
        state_list.append(cam_state)
        conf_list.append(conf)
        agree_list.append(agreed)

    obs_arr = np.asarray(obs_list, dtype=np.int8)
    obs_clean, states_clean = temporal_median_denoise(obs_arr, state_list, window=3)

    return RoundVodObservations(
        round_num=round_num,
        timestamps=np.asarray(ts_list, dtype=np.float64),
        timer_s=np.asarray(tm_list, dtype=np.float32),
        bomb_icon=np.asarray(bm_list, dtype=np.bool_),
        alive_slots=(
            np.stack(alive_list, axis=0)
            if alive_list
            else np.zeros((0, 10), dtype=np.bool_)
        ),
        observed_player=obs_clean,
        camera_states=states_clean,
        confidences=np.asarray(conf_list, dtype=np.float32),
        cues_agreed=np.asarray(agree_list, dtype=np.bool_),
    )
