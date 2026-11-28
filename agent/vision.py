"""支架相机画面里找药盒（2026-11-25，agent 方案）。

坐标统一换到"基准画面"（data/reference/front.jpg 缩到 640×360）：每帧认出的 ArUco 码和基准里的码位置做仿射变换，
相机被碰过几个像素也能对齐。药盒顶面印着大片蓝色，用 HSV 里的蓝色区域找药盒，minAreaRect 给中心和朝向。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H = 640, 360
# 用 agent/calibration/ 里冻结的一份基准码位置（2026-11-17 存的 data/reference/aruco_front.json 原样复制）：手教表的坐标就在这个基准里，
# 以后 check_setup --save-reference 重存 data/reference 也不会让手教表对不上
_ref = json.loads((ROOT / "agent" / "calibration" / "aruco_front.json").read_text())
REF = {int(k): np.array(v).mean(0) * W / 1920 for k, v in _ref.items()}  # 码中心，基准画面像素
# ID 0 在起始姿势时被从臂挡住，基准里没有；从第三批示范中途手臂移开时的画面量出来（4 条，差 1–2 像素）
REF.setdefault(0, np.array([291.5, 132.4]))
AREA_SCALE = 1.6  # 起点区 = 四个码中心围成的四边形，从中心往外放大这么多
_DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
SAT_MAX, VAL_MIN = 60, 140  # 药盒发白（饱和度 10–25），桌面是饱和的橙色（100 以上），从臂是黑的
BOX_LEN, BOX_WID = (40, 115), (14, 48)  # 640×360 画面里药盒长、宽的合理范围（像素），按示范第一帧量的
PAPER_SCALE = 2.3  # 码外面那张白纸比黑色方块大这么多，算成药盒前要挖掉


def marker_corners(frame: np.ndarray, upscale: int = 3) -> dict[int, np.ndarray]:
    """码的四个角（输入画面像素）。远处的码在 640×360 下只有 20 多像素，放大再认。"""
    big = cv2.resize(frame, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    corners, ids, _ = _DET.detectMarkers(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) / upscale for i, c in zip(ids.ravel(), corners)}


def marker_corners_full(big: np.ndarray) -> dict[int, np.ndarray]:
    """在 1920×1080 原图上认码，角点换算到 640×360。
    2026-11-28：缩到 640×360 再放大 3 倍认，远处的 1 号码（收纳盒前）常认不出：第 15 次因此把药盒挖掉、第 20 次因此报码不够。"""
    corners, ids, _ = _DET.detectMarkers(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return {}
    k = W / big.shape[1]
    return {int(i): c.reshape(4, 2) * k for i, c in zip(ids.ravel(), corners) if int(i) in REF}


def markers(frame: np.ndarray, corners: dict | None = None) -> dict[int, np.ndarray]:
    return {i: c.mean(0) for i, c in (marker_corners(frame) if corners is None else corners).items()}


def to_ref(frame: np.ndarray, corners: dict | None = None) -> np.ndarray | None:
    """输入画面像素 → 基准画面像素的 2×3 仿射矩阵；认出的基准码少于 3 个时返回 None。"""
    m = markers(frame, corners)
    common = [i for i in REF if i in m]
    if len(common) < 3:
        return None
    src = np.array([m[i] for i in common], np.float32)
    dst = np.array([REF[i] for i in common], np.float32)
    return cv2.getAffineTransform(src[:3], dst[:3]) if len(common) == 3 else cv2.estimateAffine2D(src, dst)[0]


def area_polygon(A_inv: np.ndarray | None = None) -> np.ndarray:
    """起点区四边形（放大 AREA_SCALE），给了基准 → 输入画面的仿射就换到输入画面。"""
    pts = np.array([REF[i] for i in (0, 1, 2, 3)])
    c = pts.mean(0)
    pts = c + (pts - c) * AREA_SCALE
    return pts if A_inv is None else np.array([apply(A_inv, p) for p in pts])


def find_box(frame: np.ndarray, corners: dict | None = None) -> dict | None:
    """药盒在输入画面里的中心、长边方向（度，0 = 画面水平）、面积；找不到返回 None。
    corners：已经认好的码角点（640×360 像素），不给就在 frame 上认。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] < SAT_MAX) & (hsv[..., 2] > VAL_MIN)).astype(np.uint8) * 255
    A = to_ref(frame, corners)
    roi = np.zeros_like(mask)
    poly = area_polygon(None if A is None else cv2.invertAffineTransform(A))
    cv2.fillPoly(roi, [poly.astype(np.int32)], 255)
    mask &= roi
    found = marker_corners(frame) if corners is None else corners
    for c in found.values():
        m = c.mean(0)
        cv2.fillPoly(mask, [(m + (c - m) * PAPER_SCALE).astype(np.int32)], 0)
    if A is not None:  # 被挡住、没认出来的码，它的白纸也挖掉（按基准位置和已认出码的大小）
        # 2026-11-28：原来挖半径 0.75 × 2.3 × 边长的圆（约 50 像素），比白纸大一圈，第 15 次把挨着 1 号码的药盒整个挖掉了；
        # 改成和白纸一样大的正方形（方向取已认出码的平均）
        side = np.mean([np.linalg.norm(c[0] - c[1]) for c in found.values()]) if found else 30.0
        d = np.mean([c[1] - c[0] for c in found.values()], 0) if found else np.array([side, 0.0])
        u = d / np.linalg.norm(d)
        v = np.array([-u[1], u[0]])
        h = side * PAPER_SCALE / 2
        A_inv = cv2.invertAffineTransform(A)
        for i, r in REF.items():
            if i not in found:
                m = apply(A_inv, r)
                sq = np.array([m + h * (sx * u + sy * v) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                cv2.fillPoly(mask, [sq.astype(np.int32)], 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) > 80]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    if not (BOX_LEN[0] <= max(w, h) <= BOX_LEN[1] and BOX_WID[0] <= min(w, h) <= BOX_WID[1]):
        return None  # 大小不像药盒（白纸残片、反光、被挡掉一大半）
    if w < h:
        ang += 90
    return dict(center=np.array([cx, cy]), angle=((ang + 90) % 180) - 90, length=max(w, h), width=min(w, h),
                area=float(cv2.contourArea(c)), contour=c)


def apply(A: np.ndarray, p: np.ndarray) -> np.ndarray:
    return A[:, :2] @ p + A[:, 2]
