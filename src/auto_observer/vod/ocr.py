"""Closed-vocabulary RapidOCR wrapper, timer/score parsers, and Hungarian roster lock."""

from __future__ import annotations

import re
from collections import Counter

import cv2
import numpy as np
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

_DIGIT_FIX = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "D": "0",
        "Q": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "Z": "2",
        "S": "5",
        "s": "5",
        "B": "8",
        "g": "9",
    }
)

_NAME_CONFUSION = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "l": "i",
        "5": "s",
        "3": "e",
        "4": "a",
        "7": "t",
    }
)


def normalize_player_name(raw: str) -> str:
    """Normalize stylized gamer tags and common OCR confusions for closed-vocab matching."""
    s = raw.strip().lower()
    # Drop common bracketed clan tags e.g. "[FURIA] yuurih"
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s.translate(_NAME_CONFUSION)


def parse_score_int(raw: str) -> int | None:
    """Parse a scoreboard integer (0..45) from noisy OCR text."""
    cleaned = raw.strip().translate(_DIGIT_FIX)
    m = re.search(r"\d{1,2}", cleaned)
    if not m:
        return None
    val = int(m.group(0))
    return val if 0 <= val <= 45 else None


def parse_round_label(raw: str) -> int | None:
    """Parse ESL/broadcast 'ROUND 14' / 'ROUND8' / 'R14' label into round number (1..60)."""
    cleaned = raw.strip().upper().replace(" ", "")
    m = re.search(r"R(?:OUND|ND|D)?([0-9OILSZB]{1,2})", cleaned)
    if not m:
        return None
    digits = m.group(1).translate(_DIGIT_FIX)
    if not digits.isdigit():
        return None
    val = int(digits)
    return val if 1 <= val <= 60 else None


def parse_timer_seconds(raw: str) -> float | None:
    """Parse CS2 round timer text ('1:54', '0:12', '8.4', or dropped-colon '154') -> seconds."""
    cleaned = raw.strip().replace(",", ".").replace(";", ":").translate(_DIGIT_FIX)
    # Pattern 1: MM:SS (e.g. "1:54", "0:09")
    m = re.search(r"(\d)\s*:\s*(\d{2})", cleaned)
    if m:
        mins = int(m.group(1))
        secs = int(m.group(2))
        if 0 <= mins <= 2 and 0 <= secs < 60:
            total = mins * 60.0 + secs
            if total <= 125.0:
                return total

    # Pattern 2: SS.d (sub-10s countdown, e.g. "9.4" or "04.2")
    m_dec = re.search(r"(\d{1,2})\.(\d)", cleaned)
    if m_dec:
        total = float(f"{m_dec.group(1)}.{m_dec.group(2)}")
        if 0.0 <= total <= 60.0:
            return total

    # Pattern 3: 3 digits with OCR-dropped colon (e.g., "154" -> 1:54 = 114s, "045" -> 45s)
    digits = re.sub(r"\D+", "", cleaned)
    if len(digits) == 3 and digits[0] in ("0", "1"):
        mins = int(digits[0])
        secs = int(digits[1:])
        if secs < 60:
            total = mins * 60.0 + secs
            if total <= 125.0:
                return total

    return None


def match_player_name(
    raw_text: str,
    roster_names: list[str],
    *,
    min_score: float = 68.0,
) -> tuple[int | None, float]:
    """Closed-vocabulary fuzzy match against the known 10-player demo roster."""
    norm_q = normalize_player_name(raw_text)
    if len(norm_q) < 2:
        return None, 0.0

    best_idx: int | None = None
    best_score = 0.0
    for idx, name in enumerate(roster_names):
        if not name:
            continue
        norm_c = normalize_player_name(name)
        if not norm_c:
            continue
        if norm_q == norm_c:
            return idx, 100.0
        # Blend full ratio and partial ratio (handles truncated HUD names or trailing badges)
        s_full = fuzz.ratio(norm_q, norm_c)
        s_part = fuzz.partial_ratio(norm_q, norm_c) if len(norm_q) >= 3 else s_full
        score = 0.65 * s_full + 0.35 * s_part
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx is not None and best_score >= min_score:
        return best_idx, float(best_score)
    return None, float(best_score)


def solve_bipartite_roster_lock(
    slot_ocr_samples: list[list[str]],
    team0_indices: list[int],
    team1_indices: list[int],
    roster_names: list[str],
) -> tuple[dict[int, int], bool, float]:
    """Map 10 HUD sidebar slots (0..4 left, 5..9 right) to canonical player indices via Hungarian matching.

    Tests both team-to-side orientations:
      - team0_on_left=True:  slots 0..4 <-> team0, slots 5..9 <-> team1
      - team0_on_left=False: slots 0..4 <-> team1, slots 5..9 <-> team0

    Returns:
      (slot_to_player_idx, team0_on_left, mean_match_score)
    """
    if len(slot_ocr_samples) != 10:
        raise ValueError(f"Expected 10 sidebar slot sample lists, got {len(slot_ocr_samples)}")

    # Compute consensus string(s) per slot
    slot_norm_counts: list[Counter[str]] = []
    for samples in slot_ocr_samples:
        c: Counter[str] = Counter()
        for raw in samples:
            norm = normalize_player_name(raw)
            if len(norm) >= 2:
                c[norm] += 1
        slot_norm_counts.append(c)

    def _score_matrix(slots: list[int], players: list[int]) -> np.ndarray:
        mat = np.zeros((len(slots), len(players)), dtype=np.float64)
        for r, s_idx in enumerate(slots):
            counts = slot_norm_counts[s_idx]
            if not counts:
                continue
            total_w = float(sum(counts.values()))
            for c_i, p_idx in enumerate(players):
                target = normalize_player_name(roster_names[p_idx])
                if not target:
                    continue
                weighted = 0.0
                for obs_str, freq in counts.items():
                    sim = 0.7 * fuzz.ratio(obs_str, target) + 0.3 * fuzz.partial_ratio(
                        obs_str, target
                    )
                    weighted += sim * freq
                mat[r, c_i] = weighted / total_w
        return mat

    def _solve_orientation(
        left_players: list[int], right_players: list[int]
    ) -> tuple[dict[int, int], float]:
        left_slots = list(range(5))
        right_slots = list(range(5, 10))
        m_left = _score_matrix(left_slots, left_players)
        m_right = _score_matrix(right_slots, right_players)

        r_l, c_l = linear_sum_assignment(-m_left)
        r_r, c_r = linear_sum_assignment(-m_right)

        mapping: dict[int, int] = {}
        scores: list[float] = []
        for rr, cc in zip(r_l, c_l):
            mapping[left_slots[rr]] = left_players[cc]
            scores.append(float(m_left[rr, cc]))
        for rr, cc in zip(r_r, c_r):
            mapping[right_slots[rr]] = right_players[cc]
            scores.append(float(m_right[rr, cc]))

        return mapping, float(np.mean(scores)) if scores else 0.0

    map_a, score_a = _solve_orientation(team0_indices, team1_indices)
    map_b, score_b = _solve_orientation(team1_indices, team0_indices)

    if score_a >= score_b:
        return map_a, True, score_a
    return map_b, False, score_b


class OcrEngine:
    """Fast RapidOCR (ONNX Runtime) wrapper using direct single-line recognition (`use_det=False`)."""

    def __init__(self, *, upscale: float = 1.0) -> None:
        self.upscale = upscale
        self._rec_engine = None
        self._full_engine = None

    def _ensure_rec_engine(self):
        if self._rec_engine is None:
            from rapidocr import RapidOCR

            self._rec_engine = RapidOCR(
                params={
                    "Global.use_det": False, "Global.use_cls": False, "Global.use_rec": True,
                    # Tiny HUD crops. Avoid competing with concurrent FFmpeg decoders.
                    "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                }
            )
        return self._rec_engine

    def _ensure_full_engine(self):
        if self._full_engine is None:
            from rapidocr import RapidOCR

            self._full_engine = RapidOCR()
        return self._full_engine

    def preprocess(self, crop_bgr: np.ndarray, *, high_contrast: bool = False) -> np.ndarray:
        if crop_bgr.size == 0:
            return crop_bgr
        h, w = crop_bgr.shape[:2]
        if self.upscale > 1.0 and min(h, w) < 60:
            crop_bgr = cv2.resize(
                crop_bgr,
                (max(4, int(round(w * self.upscale))), max(4, int(round(h * self.upscale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        if not high_contrast:
            return crop_bgr
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        enh = clahe.apply(gray)
        return cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)

    def read_text(
        self,
        crop_bgr: np.ndarray,
        *,
        high_contrast: bool = False,
        single_line: bool = True,
    ) -> tuple[str, float]:
        """Run OCR on a single HUD crop and return `(joined_text, mean_confidence)`.

        `single_line=True` bypasses text detection & rotation classification (~16 ms/call)
        for tight pre-cropped HUD ROIs (scores, timers, player names).
        """
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
            return "", 0.0
        img = self.preprocess(crop_bgr, high_contrast=high_contrast)
        if single_line:
            engine = self._ensure_rec_engine()
            res = engine(img, use_det=False, use_cls=False, use_rec=True)
        else:
            engine = self._ensure_full_engine()
            res = engine(img)

        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        if txts is not None:
            if not txts:
                return "", 0.0
            joined = " ".join(str(t) for t in txts if t).strip()
            conf = float(np.mean([float(s) for s in scores])) if scores else 0.5
            return joined, conf

        if isinstance(res, tuple) and res and res[0]:
            items = res[0]
            texts = [str(it[1]) for it in items if len(it) >= 2]
            confs = [float(it[2]) for it in items if len(it) >= 3]
            return " ".join(texts).strip(), float(np.mean(confs)) if confs else 0.5

        return "", 0.0
