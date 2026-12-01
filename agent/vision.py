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
# 2026-11-28（v3）：药盒的蓝色印刷和红圈也算药盒。支架相机里蓝色饱和度只有 25–50，但色相 92–96、桌面 13–16，6 张空桌面照片里一个像素都不误检；
# 红圈色相 10–14，和桌面（15 上下）挨得很近，只取色相 ≤ 10 或 ≥ 170、饱和度 ≥ 130、亮度 ≥ 190 的那部分，空桌面上只有 14–34 个零散像素，开运算去掉。
BLUE_H, BLUE_S, BLUE_V = (85, 130), 25, 60
RED_H, RED_S, RED_V = (10, 170), 130, 190
# 长度上限原来 115：药盒靠近相机（画面下方）时看起来更长、整个顶面都算上时也更长，放宽到 150；宽度 14–60；另外长宽比要在 1.8–7 之间
BOX_LEN, BOX_WID = (40, 150), (14, 60)
BOX_ASPECT = (1.8, 7.0)
# 2026-12-01：桌上加了干扰物（透明塑料袋、白纸）以后，"挑最大的发白块"会挑中塑料袋（位置又在手教范围外，报够不着）；
# 不靠码时也挑中过 0 号码的白纸。药盒有大片蓝色印刷，这些干扰物没有，空桌面上这个蓝色阈值一个像素都不误检。
# 所以候选块里至少要有 MIN_BLUE_PX 个蓝色像素、占块面积 MIN_BLUE_FRAC 以上，在合格的块里挑蓝色像素最多的。
# 存档的 look 图里，真药盒的蓝色像素最少 534 个、占 43%；塑料袋、白纸、码的白纸都是 0。
MIN_BLUE_PX, MIN_BLUE_FRAC = 100, 0.10
PAPER_SCALE = 2.5  # 码外面那张白纸比黑色方块大约 2.3 倍；按 2.5 挖，留一圈余量（11-28：v2 第 18 次药盒挨着白纸，按 2.3 挖会连成一块）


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


def find_box(frame: np.ndarray, corners: dict | None = None, A: np.ndarray | None = None) -> dict | None:
    """药盒在输入画面里的中心、长边方向（度，0 = 画面水平）、面积；找不到返回 None。
    corners：已经认好的码角点（640×360 像素），不给就在 frame 上认。
    A：直接给定"输入画面 → 基准画面"的仿射（不靠码时用缓存的那个）。给了 A 就不再挖"没认出的码"的白纸：桌上本来就没有码。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (S < SAT_MAX) & (V > VAL_MIN)
    blue = (H >= BLUE_H[0]) & (H <= BLUE_H[1]) & (S >= BLUE_S) & (V >= BLUE_V)
    red = ((H <= RED_H[0]) | (H >= RED_H[1])) & (S >= RED_S) & (V >= RED_V)
    blue_mask = blue.astype(np.uint8)
    mask = (white | blue | red).astype(np.uint8) * 255
    markerless = A is not None
    if A is None:
        A = to_ref(frame, corners)
    roi = np.zeros_like(mask)
    poly = area_polygon(None if A is None else cv2.invertAffineTransform(A))
    cv2.fillPoly(roi, [poly.astype(np.int32)], 255)
    mask &= roi
    found = {} if markerless and not corners else (marker_corners(frame) if corners is None else corners)
    for c in found.values():
        m = c.mean(0)
        cv2.fillPoly(mask, [(m + (c - m) * PAPER_SCALE).astype(np.int32)], 0)
    if A is not None and not markerless:  # 被挡住、没认出来的码，它的白纸也挖掉（按基准位置和已认出码的大小）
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
    best = None
    for c in cs:
        area = cv2.contourArea(c)
        if area <= 80:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        L_, W_ = max(w, h), min(w, h)
        if not (BOX_LEN[0] <= L_ <= BOX_LEN[1] and BOX_WID[0] <= W_ <= BOX_WID[1] and BOX_ASPECT[0] <= L_ / max(W_, 1) <= BOX_ASPECT[1]):
            continue  # 大小、形状不像药盒（白纸残片、反光、被挡掉一大半、和别的东西连在一起）
        cm = np.zeros_like(blue_mask)
        cv2.drawContours(cm, [c], -1, 1, -1)
        n_blue = int((blue_mask & cm).sum())
        if n_blue < MIN_BLUE_PX or n_blue < MIN_BLUE_FRAC * area:
            continue  # 没有蓝色印刷：塑料袋、白纸、码的白纸
        if best is None or n_blue > best[0]:
            best = (n_blue, c, cx, cy, w, h, ang, area)
    if best is None:
        return None
    n_blue, c, cx, cy, w, h, ang, area = best
    if w < h:
        ang += 90
    return dict(center=np.array([cx, cy]), angle=((ang + 90) % 180) - 90, length=max(w, h), width=min(w, h),
                area=float(area), blue_px=n_blue, contour=c)


def apply(A: np.ndarray, p: np.ndarray) -> np.ndarray:
    return A[:, :2] @ p + A[:, 2]


# ---------------------------------------------------------------------------------------------------------------
# 不靠码（2026-12-01）。本人把桌上的四个码撤了以后，look 因为"认出的码少于 3 个"直接报错——其实药盒照样找得到，
# 缺的只是"输入画面 → 基准画面"这一步对齐。过去 5 天 193 张认出码的照片里，这个对齐每次只修正约 2 像素（相机没动过），
# 所以：
#   1. 认出 ≥ 3 个码时照旧用码，并把这次的仿射存成缓存（CAMERA_CACHE）；没有码时用缓存的仿射。
#   2. 相机是否被碰过，改用不靠码的检查：拿底座、桌沿、墙、床这些不动的背景和一张基准照片（STAND_REF）做 ORB 特征匹配，
#      RANSAC 估计相似变换，算起点区四个角被挪了多少像素；超过 MOVE_ALARM_PX 就报警（look 不再给出坐标）。
#      起点区（药盒在那里来来去去）不参与匹配；收纳盒里的药盒、人手之类变化的东西由 RANSAC 当外点剔掉。
# ---------------------------------------------------------------------------------------------------------------
CAMERA_CACHE = ROOT / "agent" / "calibration" / "stand_camera.json"
STAND_REF = ROOT / "agent" / "calibration" / "stand_reference.jpg"
CHECK_W, CHECK_H = 960, 540   # 特征匹配用的分辨率（1920×1080 缩一半），比 640×360 准，也够快
MOVE_ALARM_PX = 4.0           # 起点区四角在 640×360 画面里挪超过这么多像素就报警（码时代的相机偏移提示是 3 像素）
MIN_INLIERS = 30              # 内点少于这个数就说"没法确认"（背景被大面积遮挡、光线剧变）；相似变换只有 4 个自由度，30 个内点足够


def save_camera_cache(A: np.ndarray, markers: list[int], note: str = "") -> None:
    from datetime import datetime

    CAMERA_CACHE.write_text(json.dumps(dict(A=np.asarray(A, float).round(6).tolist(), markers=sorted(int(m) for m in markers),
                                            time=datetime.now().isoformat(timespec="seconds"), note=note),
                                       ensure_ascii=False, indent=1))


def cached_affine() -> np.ndarray | None:
    if not CAMERA_CACHE.exists():
        return None
    return np.array(json.loads(CAMERA_CACHE.read_text())["A"], float)


def _static_mask(shape: tuple[int, int], A: np.ndarray | None) -> np.ndarray:
    """特征匹配只看不动的背景：挖掉起点区（放大 1.25 倍再挖，药盒、手、手臂影子都在这里）。"""
    h, w = shape
    m = np.full((h, w), 255, np.uint8)
    poly = area_polygon(None if A is None else cv2.invertAffineTransform(A))
    c = poly.mean(0)
    poly = (c + (poly - c) * 1.25) * (w / W)
    cv2.fillPoly(m, [poly.astype(np.int32)], 0)
    return m


def save_stand_reference(big: np.ndarray) -> str:
    small = cv2.resize(big, (CHECK_W, CHECK_H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(STAND_REF), small)
    return str(STAND_REF)


def camera_shift(big: np.ndarray, A: np.ndarray | None = None, ref: np.ndarray | None = None) -> dict:
    """当前支架相机画面和基准照片比，相机挪了多少。status：ok / moved / unverified（匹配不够）/ no_reference。
    shift_px：起点区四角在 640×360 画面里的最大位移。"""
    if ref is None:
        if not STAND_REF.exists():
            return {"status": "no_reference"}
        ref = cv2.imread(str(STAND_REF))
    cur = cv2.resize(big, (CHECK_W, CHECK_H), interpolation=cv2.INTER_AREA)
    ref = cv2.resize(ref, (CHECK_W, CHECK_H), interpolation=cv2.INTER_AREA) if ref.shape[1] != CHECK_W else ref
    g1, g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    mask = _static_mask(g1.shape, A)
    orb = cv2.ORB_create(nfeatures=5000)
    k1, d1 = orb.detectAndCompute(g1, mask)
    k2, d2 = orb.detectAndCompute(g2, mask)
    if d1 is None or d2 is None or len(k1) < MIN_INLIERS or len(k2) < MIN_INLIERS:
        return {"status": "unverified", "reason": "too_few_features"}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return {"status": "unverified", "reason": "too_few_matches", "matches": len(good)}
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    T, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    n_in = int(inl.sum()) if inl is not None else 0
    if T is None or n_in < MIN_INLIERS:
        return {"status": "unverified", "reason": "too_few_inliers", "inliers": n_in}
    poly = area_polygon(None if A is None else cv2.invertAffineTransform(A)) * (CHECK_W / W)
    moved = np.array([T[:, :2] @ p + T[:, 2] - p for p in poly])
    shift = float(np.abs(moved).max()) * (W / CHECK_W)
    rot = float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))
    return {"status": "moved" if shift > MOVE_ALARM_PX else "ok", "shift_px": round(shift, 2), "rotation_deg": round(rot, 3),
            "inliers": n_in, "matches": len(good)}
