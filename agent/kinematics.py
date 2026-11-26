"""NexArm 从臂运动学（2026-11-25，agent 方案）。

关节原点和轴取自厂家 URDF（nexarm_description/urdf/nexarm.urdf，SolidWorks 导出，单位米）。
舵机读数 → 关节角：q = SIGN × (读数 − 2048) × 2π / 4096；SIGN 和夹爪中心离 5 号关节的距离 TOOL 用示范数据定
（所有示范第一次合爪时夹爪中心的高度应该差不多，见 agent/calibrate.py）。坐标系：底座中心为原点，z 向上，单位米。
"""

from __future__ import annotations

import numpy as np

# (原点 xyz, 转轴)：base→j1→j2→j3→j4→j5
JOINTS = [
    (np.array([0.00042383, 0.0, 0.071003]), np.array([0.0, 0.0, -1.0])),
    (np.array([-0.00041844, 0.03728, 0.039446]), np.array([0.0, 1.0, 0.0])),
    (np.array([0.0348, -0.01893, 0.22535]), np.array([0.0, 1.0, 0.0])),
    (np.array([0.027316, 0.0, -0.14239]), np.array([0.0, 1.0, 0.0])),
    (np.array([0.049832, -0.018351, -0.00031098]), np.array([0.99998, 0.0, -0.0060546])),
]
SIGN = np.array([1, 1, 1, 1, 1])  # calibrate.py 定
TOOL = 0.08  # 5 号关节到夹爪中心沿工具轴的距离（米），calibrate.py 定
CPR = 4096


def counts_to_rad(c: np.ndarray, sign: np.ndarray = SIGN) -> np.ndarray:
    return sign * (np.asarray(c, float)[..., :5] - 2048) * 2 * np.pi / CPR


def rad_to_counts(q: np.ndarray, sign: np.ndarray = SIGN) -> np.ndarray:
    return np.asarray(q) / (2 * np.pi) * CPR * sign + 2048


def _rot(axis: np.ndarray, a: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def fk(q: np.ndarray, tool: float = TOOL) -> tuple[np.ndarray, np.ndarray]:
    """关节角（弧度，5 个）→ 夹爪中心位置、工具朝向矩阵（列 0 是工具轴）。"""
    R, p = np.eye(3), np.zeros(3)
    for (o, ax), a in zip(JOINTS, q):
        p = p + R @ o
        R = R @ _rot(ax, a)
    return p + R @ np.array([tool, 0, 0]), R


def _rot_batch(axis: np.ndarray, a: np.ndarray) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def fk_batch(q: np.ndarray, tool: float = TOOL) -> tuple[np.ndarray, np.ndarray]:
    """q: (N, 5) 弧度 → 位置 (N, 3)、朝向 (N, 3, 3)。"""
    n = len(q)
    R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    p = np.zeros((n, 3))
    for k, (o, ax) in enumerate(JOINTS):
        p = p + R @ o
        R = R @ _rot_batch(ax, q[:, k])
    return p + R @ np.array([tool, 0, 0]), R
