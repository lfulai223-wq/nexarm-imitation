"""关节空间的平滑轨迹（2026-11-28，agent v3）：经过一串途经点的样条 + 按速度、加速度上限做时间参数化。

为什么在关节空间做：厂家 URDF 拟合出来的运动学误差有 1–4 cm（roadmap 2026-11-25），按它走笛卡尔直线并不准；
关节空间不求逆解，也就没有奇异点问题，要守的只是关节限位和"别蹭到东西"。原来的路线（每段关节直线、匀速、段间停 0.4 秒）
已经验证过不碰桌面、不刮收纳盒边沿，这里用同样的途经点，只把段与段之间连成一条光滑曲线、去掉中途停顿。

  - 路径：途经点之间还是关节直线，只在拐角处用二次 Bézier 圆滑过渡（过渡半径可调），所以和原来的折线最多差约半径的四分之一，
    竖直下降、竖直抬起这类直线段保持原样（`deviation()` 量出和折线的最大差）。先试过 PCHIP 样条，和折线差 30–90 计数，拐角抄近路太多，没用。
  - 时间：沿路径找满足 |q'·ṡ| ≤ V、|q'·s̈ + q''·ṡ²| ≤ A 的最快 ṡ(s)（前向、后向各扫一遍，即简化的 TOPP），首尾速度为 0。
    不限 jerk；用较小的加速度上限让起停柔和。几十个点的路径，计算几毫秒。
"""

from __future__ import annotations

import numpy as np

RATE = 50.0  # 下发指令频率（Hz），和 robot.py 一致


class Path:
    """途经点之间走关节直线，拐角处用二次 Bézier 圆滑过渡（过渡半径 blend 计数，最多占相邻两段各 40%）。
    和原来的折线路线最多差约 blend / 4（90° 拐角处），直线段（比如竖直下降）保持原样。
    弧长按 6 个关节的欧氏距离算；q'、q'' 对弧长求导（稠密采样上做差分）。"""

    def __init__(self, waypoints, blend: float = 60.0, step: float = 1.0) -> None:
        P = np.asarray(waypoints, float)
        keep = [0] + [i for i in range(1, len(P)) if np.abs(P[i] - P[i - 1]).max() > 1e-6]
        self.P = P[keep]
        pieces = []
        if len(self.P) == 1:
            pts = self.P.copy()
        else:
            cur = self.P[0]
            for k in range(1, len(self.P)):
                a, b = self.P[k - 1], self.P[k]
                if k < len(self.P) - 1:
                    c = self.P[k + 1]
                    r = min(blend, 0.4 * np.linalg.norm(b - a), 0.4 * np.linalg.norm(c - b))
                    p_in = b + (a - b) / np.linalg.norm(a - b) * r
                    p_out = b + (c - b) / np.linalg.norm(c - b) * r
                    pieces.append(("line", cur, p_in))
                    pieces.append(("bez", p_in, b, p_out))
                    cur = p_out
                else:
                    pieces.append(("line", cur, b))
            out = []
            for pc in pieces:
                if pc[0] == "line":
                    L = np.linalg.norm(pc[2] - pc[1])
                    n = max(2, int(np.ceil(L / step)) + 1)
                    tt = np.linspace(0, 1, n)[:, None]
                    seg = pc[1] + (pc[2] - pc[1]) * tt
                else:
                    p0, p1, p2 = pc[1], pc[2], pc[3]
                    L = np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1)
                    n = max(3, int(np.ceil(L / step)) + 1)
                    tt = np.linspace(0, 1, n)[:, None]
                    seg = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * p1 + tt**2 * p2
                out.append(seg if not out else seg[1:])
            pts = np.vstack(out)
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        good = np.r_[True, d > 1e-9]
        pts = pts[good]
        self.u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        self.pts = pts
        self.length = float(self.u[-1])
        if len(pts) > 2:
            self.d1 = np.gradient(pts, self.u, axis=0)
            self.d2 = np.gradient(self.d1, self.u, axis=0)
        else:
            self.d1 = np.zeros_like(pts)
            self.d2 = np.zeros_like(pts)
        self.s = self.u  # 兼容 time_parameterize 里的分段查找（按稠密点，不再用途经点分段）
        # 每个稠密点属于原来的第几段（给 seg_scale 用）：按最近的途经点区间
        seg_id = np.zeros(len(pts), int)
        if len(self.P) > 1:
            for i, x in enumerate(pts):
                dists = []
                for a, b in zip(self.P[:-1], self.P[1:]):
                    ab = b - a
                    r = float(np.clip((x - a) @ ab / (ab @ ab), 0, 1))
                    dists.append(np.linalg.norm(x - (a + r * ab)))
                seg_id[i] = int(np.argmin(dists))
        self.seg_id = seg_id

    def eval(self, u: np.ndarray, der: int = 0) -> np.ndarray:
        u = np.clip(np.atleast_1d(u), 0, self.length)
        src = (self.pts, self.d1, self.d2)[der]
        return np.stack([np.interp(u, self.u, src[:, j]) for j in range(src.shape[1])], axis=1)


def time_parameterize(path: Path, vmax, amax, seg_scale=None, n: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """返回 (t, q)：按 RATE 采样的时间和关节指令。vmax、amax 可以是标量或每个关节一个值（计数/秒、计数/秒²）。
    seg_scale：每段（相邻途经点之间）的速度系数，例如贴近桌面的那段用 0.5，和原来 VSLOW = VMAX / 2 一样。"""
    if path.length < 1e-6:
        return np.array([0.0]), path.P[:1].copy()
    dof = path.P.shape[1]
    V = np.broadcast_to(np.asarray(vmax, float), (dof,))
    A = np.broadcast_to(np.asarray(amax, float), (dof,))
    u = np.linspace(0, path.length, n)
    d1, d2 = path.eval(u, 1), path.eval(u, 2)
    eps = 1e-9
    # 速度上限和"弯道"上限（向心项 q''ṡ² 不能单独超过 A）
    sd_v = np.min(V / np.maximum(np.abs(d1), eps), axis=1)
    if seg_scale is not None:
        k = np.round(np.interp(u, path.u, path.seg_id)).astype(int)
        sd_v = sd_v * np.asarray(seg_scale, float)[k]
    sd_c = np.min(np.sqrt(A / np.maximum(np.abs(d2), eps)), axis=1)
    sd_max = np.minimum(sd_v, sd_c)

    def acc_bounds(i: int, sd: float) -> tuple[float, float]:
        lo, hi = -np.inf, np.inf
        for j in range(dof):
            a, c = d1[i, j], d2[i, j] * sd * sd
            if abs(a) < 1e-9:
                continue
            l, h = sorted(((-A[j] - c) / a, (A[j] - c) / a))
            lo, hi = max(lo, l), min(hi, h)
        return lo, hi

    du = u[1] - u[0]
    sd = np.zeros(n)
    for i in range(n - 1):  # 前向：尽量加速
        _, hi = acc_bounds(i, sd[i])
        sd[i + 1] = min(sd_max[i + 1], np.sqrt(max(sd[i] ** 2 + 2 * max(hi, 0) * du, 0)))
    sd[-1] = 0.0
    for i in range(n - 1, 0, -1):  # 后向：保证来得及减速
        lo, _ = acc_bounds(i, sd[i])
        sd[i - 1] = min(sd[i - 1], np.sqrt(max(sd[i] ** 2 - 2 * min(lo, 0) * du, 0)))
    sd[0] = 0.0
    mid = 0.5 * (sd[1:] + sd[:-1])
    dt = np.where(mid > 1e-9, du / np.maximum(mid, 1e-9), 0)
    t = np.r_[0.0, np.cumsum(dt)]
    T = float(t[-1])
    ts = np.arange(0, T + 1e-9, 1 / RATE)
    if ts[-1] < T:
        ts = np.r_[ts, T]
    us = np.interp(ts, t, u)
    return ts, path.eval(us)


def plan(waypoints, vmax, amax, seg_scale=None) -> tuple[np.ndarray, np.ndarray]:
    """seg_scale 按输入的途经点分段给；重复的途经点会被 Path 去掉，这里同步去掉对应的段。"""
    path = Path(waypoints)
    if seg_scale is not None:
        P = np.asarray(waypoints, float)
        keep = [0] + [i for i in range(1, len(P)) if np.abs(P[i] - P[i - 1]).max() > 1e-6]
        seg_scale = [seg_scale[i - 1] for i in keep[1:]]
    return time_parameterize(path, vmax, amax, seg_scale)


def deviation(waypoints, q: np.ndarray) -> float:
    """平滑路径和原来的折线路线（相邻途经点之间关节直线）最大差多少计数（取每个采样点到折线的最近距离，按关节取最大）。"""
    P = np.asarray(waypoints, float)
    worst = 0.0
    for x in q:
        best = np.inf
        for a, b in zip(P[:-1], P[1:]):
            ab = b - a
            L = float(ab @ ab)
            r = 0.0 if L < 1e-9 else float(np.clip((x - a) @ ab / L, 0, 1))
            best = min(best, float(np.abs(x - (a + r * ab)).max()))
        worst = max(worst, best)
    return worst


def stop_and_go_time(waypoints, vmax: float, settle: float = 0.4) -> float:
    """原来的走法要多久：每段关节直线、匀速 vmax、至少 0.4 秒，段后停 settle 秒（Arm.move 的逻辑）。"""
    P = np.asarray(waypoints, float)
    return float(sum(max(0.4, np.abs(b - a)[:5].max() / vmax) + settle for a, b in zip(P[:-1], P[1:])))
