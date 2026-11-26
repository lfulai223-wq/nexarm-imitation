#!/usr/bin/env python3
"""手教对照表 → 抓取姿势（2026-11-26，agent 方案）。

输入：agent/calibration/teach_points.jsonl（agent/teach.py 记的 20 个点：药盒在基准画面里的中心、朝向，上方和夹取时的关节角）。
给一个新的药盒中心 (x, y)（基准画面像素）和朝向 a（度），算上方、夹取两个姿势（6 个关节，夹爪张开）：
  - 关节 1–3：药盒中心的二次多项式，带一点岭回归（20 个点，边上不至于甩出去）；
  - 关节 4：用"肩 + 肘 − 腕俯仰 = 常数"（手教时夹爪竖直朝下，这个和的标准差只有 30 计数）由 2、3 算出；
  - 关节 5：夹爪相对底座的转角由药盒在画面里的朝向决定，用手教的 20 对做周期为 180° 的插值；
    夹爪对称，转 θ 和 θ ± 180° 一样，取落在 [WRIST_LO, WRIST_HI] 里、离中位最近的那个（避开 ±91° 外的卡住区，见 wrist_check.py）。

    V=~/nexarm-teleop-latency/vendor-nexarm/finsh/.venv/bin/python
    $V agent/grasp_map.py          # 打印留一法误差
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# 手教表放在仓库里（agent/calibration/），别人克隆下来也能跑；"image" 字段指向 outputs/agent_teach/ 里的照片，照片拍到房间，不进 git
POINTS = ROOT / "agent" / "calibration" / "teach_points.jsonl"
WRIST_LO, WRIST_HI = 2048 - 1030, 2048 + 1030
GRIP_OPEN = 1198
RIDGE = 0.3
CPD = 4096 / 360  # 每度多少计数


def load(path: Path = POINTS) -> list[dict]:
    return [json.loads(l) for l in path.open()]


def _feat(X: np.ndarray) -> np.ndarray:
    x, y = (X[:, 0] - 310) / 60, (X[:, 1] - 200) / 50
    return np.c_[np.ones(len(x)), x, y, x * x, x * y, y * y]


def _ridge(F: np.ndarray, Y: np.ndarray) -> np.ndarray:
    reg = RIDGE * np.eye(F.shape[1])
    reg[0, 0] = 0
    return np.linalg.solve(F.T @ F + reg, F.T @ Y)


def _wrap180(d: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(d) + 90) % 180 - 90


class GraspMap:
    def __init__(self, pts: list[dict]):
        self.X = np.array([p["box"]["center_ref"] for p in pts])
        self.A = np.array([p["box"]["angle_ref"] for p in pts])
        self.models = {}
        for kind in ("hover", "grasp"):
            J = np.array([p[kind] for p in pts], float)
            self.models[kind] = dict(w=_ridge(_feat(self.X), J[:, :3]), pitch=float(np.mean(J[:, 1] + J[:, 2] - J[:, 3])))
        G = np.array([p["grasp"] for p in pts], float)
        rel = _wrap180((G[:, 4] - G[:, 0]) / CPD)  # 夹爪相对底座的转角（度）
        order = np.argsort(self.A)
        self.wa, self.wr = self.A[order], np.unwrap(rel[order] * 2, period=360) / 2  # 去掉 ±90 跳变，便于插值
        self.lo, self.hi = self.X.min(0), self.X.max(0)

    def wrist_rel(self, a: float) -> float:
        """药盒在画面里的朝向（度）→ 夹爪相对底座的转角（度），周期 180°。"""
        xa = np.r_[self.wa - 180, self.wa, self.wa + 180]
        yr = np.r_[self.wr + self._period_shift(), self.wr, self.wr - self._period_shift()]
        return float(np.interp(_wrap180(a), xa, yr))

    def _period_shift(self) -> float:
        # 朝向转一圈（180°），夹爪相对转角变化 −180°（画面里朝向增大，夹爪转角减小）
        return 180.0

    def inside(self, xy: np.ndarray, margin: float = 10.0) -> bool:
        """在手教点覆盖的范围里（外扩 margin 像素）才允许抓。"""
        return bool(np.all(xy >= self.lo - margin) and np.all(xy <= self.hi + margin))

    def pose(self, xy, a: float, kind: str) -> list[int]:
        m = self.models[kind]
        j123 = (_feat(np.atleast_2d(np.asarray(xy, float))) @ m["w"])[0]
        j4 = j123[1] + j123[2] - m["pitch"]
        base = j123[0] + self.wrist_rel(a) * CPD
        cands = [base + k * 2048 for k in (-2, -1, 0, 1, 2)]
        ok = [c for c in cands if WRIST_LO <= c <= WRIST_HI]
        j5 = min(ok, key=lambda c: abs(c - 2048)) if ok else min(max(base, WRIST_LO), WRIST_HI)
        return [int(round(v)) for v in (*j123, j4, j5)] + [GRIP_OPEN]


def loo() -> None:
    pts = load()
    errs = {"hover": [], "grasp": []}
    werr = []
    for i in range(len(pts)):
        gm = GraspMap(pts[:i] + pts[i + 1:])
        p = pts[i]
        for kind in errs:
            pred = gm.pose(p["box"]["center_ref"], p["box"]["angle_ref"], kind)
            errs[kind].append(np.array(pred[:4]) - np.array(p[kind][:4]))
        pred = gm.pose(p["box"]["center_ref"], p["box"]["angle_ref"], "grasp")
        true_rel = _wrap180((p["grasp"][4] - p["grasp"][0]) / CPD)
        pred_rel = _wrap180((pred[4] - pred[0]) / CPD)
        werr.append(abs(_wrap180(pred_rel - true_rel)))
    for kind, e in errs.items():
        e = np.abs(np.array(e))
        print(f"{kind}: 关节 1–4 留一法误差中位数 {np.median(e, 0).round(0)}，最差 {e.max(0).round(0)}（计数，11.4 计数 = 1°）")
    print(f"夹爪转角留一法误差中位数 {np.median(werr):.0f}°，最差 {max(werr):.0f}°")


if __name__ == "__main__":
    loo()
