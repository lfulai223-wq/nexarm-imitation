"""Conservative, non-learning wrist-camera edge detector.

The detector is intentionally local: it only considers the band around the
existing ruler between the fingers.  It reports no result rather than guessing
when the box-colour mask is fragmented or its two edges are unstable.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


ROW_HALF_HEIGHT = 20
# On the ruler row the medicine box consistently occupies 165--181 wrist
# pixels in the archived manual readings.  This fixed physical width is much
# more reliable than trying to segment the over-exposed white border.
BOX_WIDTHS = range(165, 182)
EXPECTED_WIDTH = 170
# The 2026-11-29 live run exposed a darker print orientation: its stable
# readings scored 0.028--0.043.  Replaying all 52 manually labelled images at
# 0.02 keeps the strict no-move false-safe count at zero while recovering those
# otherwise clean edges (50/52 accepted instead of 47/52).
MIN_BLUE_CONTRAST = 0.02


def _blue_likelihood(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]
    # The white border is indistinguishable from a sunlit desk, while the red
    # mark is too small to span the ruler.  The blue print is the only stable
    # cue in the 52 archived, manually labelled wrist readings.
    return ((h >= 80) & (h <= 130)).astype(np.float32)


def detect_edges(
    image: np.ndarray | None,
    *,
    ruler_y: int,
    finger_left: int,
    finger_right: int,
) -> dict[str, Any]:
    """Return box edges at the ruler row, or ``ok: false`` with a reason."""
    if image is None or image.ndim != 3:
        return {"ok": False, "reason": "missing_image"}
    h, w = image.shape[:2]
    y0, y1 = max(0, ruler_y - ROW_HALF_HEIGHT), min(h, ruler_y + ROW_HALF_HEIGHT + 1)
    x0, x1 = max(0, finger_left), min(w, finger_right + 1)
    if y1 - y0 < 2 * ROW_HALF_HEIGHT or x1 - x0 < min(BOX_WIDTHS):
        return {"ok": False, "reason": "invalid_ruler_geometry"}

    # Average a 41-pixel-high ruler band, then smooth only along x.  Searching
    # fixed-width intervals makes broken blue characters harmless and rejects
    # broad blue-looking arm shadows outside the fingers.
    score_by_x = _blue_likelihood(image)[y0:y1].mean(axis=0)
    score_by_x = cv2.GaussianBlur(score_by_x.reshape(1, -1), (0, 0), 4).ravel()
    prefix = np.concatenate(([0.0], np.cumsum(score_by_x)))

    def mean(a: int, b: int) -> float:
        return float((prefix[b] - prefix[a]) / max(1, b - a))

    best: tuple[float, int, int, float, float] | None = None
    for width in BOX_WIDTHS:
        for left in range(x0, x1 - width + 1):
            right = left + width
            inside = mean(left, right)
            left_bg = mean(max(x0, left - 35), max(x0, left - 5)) if left > x0 + 5 else 0.0
            right_bg = mean(min(x1, right + 5), min(x1, right + 35)) if right < x1 - 5 else 0.0
            outside = (left_bg + right_bg) / 2
            # A tiny width preference only resolves flat plateaus in favour of
            # the measured 170-pixel physical width; colour evidence dominates.
            contrast = inside - outside
            score = contrast - 0.0001 * abs(width - EXPECTED_WIDTH)
            candidate = (score, left, right, inside, outside)
            if best is None or candidate[0] > best[0]:
                best = candidate

    assert best is not None
    score, left, right, inside, outside = best
    contrast = inside - outside
    if contrast < MIN_BLUE_CONTRAST:
        return {
            "ok": False,
            "reason": "blue_contrast_too_low",
            "contrast": round(contrast, 3),
            "blue_density": round(inside, 3),
        }
    confidence = round(float(min(1.0, contrast / 0.7)), 3)
    return {
        "ok": True,
        "left": round(left, 1),
        "right": round(right, 1),
        "width": right - left,
        "contrast": round(contrast, 3),
        "blue_density": round(inside, 3),
        "outside_blue_density": round(outside, 3),
        "confidence": confidence,
    }


# 张开的两指内沿在手腕画面里的位置（随行变化），31 张照片的暗像素频率图量出（robot.py 的 FINGER_L / FINGER_R 是 y = 330 时的值）
def finger_edges(y: float) -> tuple[int, int]:
    return round(190 + 0.16 * (y - 240)), round(507 - 0.095 * (y - 240))


# 2026-11-30：手臂的影子会正好压在标尺那一行的药盒印刷上（斜放时更常见），这一行的蓝色对比度掉到 0.06，
# 固定宽度的窗口在暗区里乱找、顶到手指边界，读错 40 多像素，align 按错读挪了满一步。
# 所以先读标尺行；对比度不够或者窗口顶到手指，就在手指区的其他几行里找对比度最高的一行。
# 52 张人工标注上：能读出 49 张、边缘误差中位数 4.5 px、判"不用挪"38 张、其中没有真实余量 < 15 的；173 张存档照片里标尺行读不准的 38 张，换行救回 32 张。
ROBUST_ROWS = (290, 310, 350, 370, 390, 410)
ROBUST_MIN_CONTRAST = 0.15


def _row_reading(image: np.ndarray, y: int) -> dict[str, Any] | None:
    fl, fr = finger_edges(y)
    r = detect_edges(image, ruler_y=y, finger_left=fl, finger_right=fr)
    if not r.get("ok") or r["left"] <= fl + 1 or r["right"] >= fr - 1:
        return None  # 读不出，或者窗口顶到手指：药盒边缘其实没看见
    return dict(r, row=y, raw_left=r["left"], raw_right=r["right"], finger_left=fl, finger_right=fr)


def detect_edges_robust(image: np.ndarray | None, *, ruler_y: int = 330,
                        min_contrast: float = ROBUST_MIN_CONTRAST) -> dict[str, Any]:
    """返回换算到标尺行的左右边缘（保持到两指内沿的余量不变），附上实际用的行 row；读不准就 ok: false。"""
    if image is None or image.ndim != 3:
        return {"ok": False, "reason": "missing_image"}
    best = _row_reading(image, ruler_y)
    if best is None or best["contrast"] < min_contrast:
        cands = [c for c in (_row_reading(image, y) for y in ROBUST_ROWS) if c and c["contrast"] >= min_contrast]
        best = max(cands, key=lambda c: c["contrast"]) if cands else None
    if best is None:
        base = detect_edges(image, ruler_y=ruler_y, finger_left=finger_edges(ruler_y)[0], finger_right=finger_edges(ruler_y)[1])
        return {"ok": False, "reason": "no_confident_row", "contrast_at_ruler": base.get("contrast")}
    fl0, fr0 = finger_edges(ruler_y)
    out = dict(best)
    out["left"] = round(fl0 + (best["raw_left"] - best["finger_left"]), 1)
    out["right"] = round(fr0 - (best["finger_right"] - best["raw_right"]), 1)
    out["width"] = round(out["right"] - out["left"], 1)
    return out


def annotate(image: np.ndarray, result: dict[str, Any], *, ruler_y: int, finger_left: int, finger_right: int) -> np.ndarray:
    """Draw detector output for saved audit images; never changes the raw image."""
    out = image.copy()
    cv2.line(out, (finger_left, ruler_y), (finger_right, ruler_y), (0, 255, 255), 1)
    if result.get("ok"):
        y = int(result.get("row", ruler_y))  # 实际读的那一行（换行时画在那一行）
        if y != ruler_y:
            fl, fr = finger_edges(y)
            cv2.line(out, (fl, y), (fr, y), (255, 255, 0), 1)
        for x in (result.get("raw_left", result["left"]), result.get("raw_right", result["right"])):
            cv2.line(out, (round(x), y - 35), (round(x), y + 35), (0, 255, 0), 2)
        text = f"auto {result['left']:.0f}, {result['right']:.0f} c={result['contrast']:.2f} row {y}"
        colour = (0, 255, 0)
    else:
        text = f"auto rejected: {result.get('reason', 'unknown')}"
        colour = (0, 0, 255)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1)
    return out
