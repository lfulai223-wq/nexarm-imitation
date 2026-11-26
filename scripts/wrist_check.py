#!/usr/bin/env python3
"""查从臂手腕旋转关节（ID 5，wrist_roll）顺时针过 90° 卡住的原因（2026-11-25）。

示范和评测数据里，读数在约 1000 和约 686 之间停不住（中心 2048，90° ≈ 1024 计数），
从臂在两处之间一帧跳过去。断电用手转没有往回顶的力，所以分两步查：

    V=~/nexarm-teleop-latency/vendor-nexarm/finsh/.venv/bin/python
    $V scripts/wrist_check.py hand    # 不上力，人用手慢慢转手腕，只读位置：读数本身会不会跳
    $V scripts/wrist_check.py step    # 上力，只动手腕：目标 1150 → 650 → 1150，每步 25 计数，看从臂跟不跟得上

hand：整条从臂断力（会软下来，先把从臂放在休息姿势或用手托住），25 秒里以 50 Hz 读位置。
      手转得再慢读数还是一下跳过几百，说明是舵机读数（编码器）的问题；读数连续，说明读数没问题，问题在上力以后的控制。
step：先把当前姿势写成目标再上力（不会突然动），其余关节保持不动，只有手腕按步走；
      加速度、速度和遥操作时一样（100 / 2000）。跑完回到开始时的手腕位置，力保持开着（和遥操作结束时一样）。
      开始前把从臂摆到夹爪离桌面有空间、转手腕不会碰到东西的姿势。

结果存到 outputs/wrist_check/（每次读数一行），终端打印读数的空档和跳变。
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from nexarm_teleop import FOLLOWER_PORT
from nexarm_teleop.driver import NexArmPort
from voice import say

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "wrist_check"
WRIST = 4  # 0 起算：第 5 个关节
JUMP = 80  # 相邻两次读数（20 ms）差超过这么多算跳变


CMD_SET_TORQUE = 61  # 固件里的老力矩指令：桥接模式下 ESP32 直接广播给全部舵机（见出厂程序 system_task_handle.cpp）


def torque(arm: NexArmPort, on: bool) -> None:
    """98 号（转给协处理器再广播）和 61 号（ESP32 直接广播）都发：2026-11-25 只发 98 号时手腕仍然拧不动。"""
    for _ in range(2):
        arm.set_torque(on)
        arm.send(CMD_SET_TORQUE, bytes([1 if on else 0]))
        time.sleep(0.05)


def read(arm: NexArmPort) -> list[int] | None:
    try:
        p = arm.read_positions(timeout_s=0.1).positions
    except TimeoutError:
        return None
    if not all(0 <= x <= 4095 for x in p) or (p[4] == 544 and p[5] == 8192):
        return None
    return p


def summarize(pos: np.ndarray, lo: int = 600, hi: int = 1150) -> None:
    w = pos[:, WRIST]
    d = np.diff(w)
    big = np.flatnonzero(np.abs(d) > JUMP)
    print(f"手腕读数范围 {w.min():.0f}–{w.max():.0f}，共 {len(w)} 次")
    print(f"相邻读数差超过 {JUMP} 的 {len(big)} 次：" + "，".join(f"{w[i]:.0f}→{w[i + 1]:.0f}" for i in big[:20]))
    seen = np.zeros(hi - lo + 1, bool)
    for v in w:
        if lo <= v <= hi:
            seen[int(v) - lo] = True
    # 读数之间的空档（连续 40 计数以上没读到过），只看 lo–hi 这一段
    gaps, start = [], None
    for k, s in enumerate(seen):
        if not s and start is None:
            start = k
        if s and start is not None:
            if k - start >= 40:
                gaps.append((lo + start, lo + k - 1))
            start = None
    print(f"{lo}–{hi} 之间没读到过的空档（≥ 40 计数）：" + ("，".join(f"{a}–{b}" for a, b in gaps) or "没有"))


def save(rows: list[list], header: list[str], tag: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def hand(arm: NexArmPort, secs: float) -> None:
    say("请托住从臂，马上断力。")
    torque(arm, False)
    time.sleep(0.5)
    say("开始。用手把手腕慢慢顺时针转到底，再慢慢转回来。")
    rows, t0 = [], time.perf_counter()
    while (t := time.perf_counter() - t0) < secs:
        p = read(arm)
        if p is not None:
            rows.append([round(t, 3), *p])
        time.sleep(max(0.0, 0.02 - (time.perf_counter() - t0 - t)))
    say("停。从臂保持断力。")
    path = save(rows, ["t", "j1", "j2", "j3", "j4", "j5", "j6"], "hand")
    summarize(np.array([r[1:] for r in rows]))
    print(path)


def step(arm: NexArmPort, top: int, bottom: int, size: int, dwell: float) -> None:
    say("五秒后上力。请把从臂托在夹爪悬空、转手腕碰不到东西的位置，听到上力再松手。")
    time.sleep(5)
    p0 = None
    for _ in range(5):
        p0 = read(arm) or p0
    if p0 is None:
        raise SystemExit("读不到从臂位置")
    start_w = p0[WRIST]
    arm.set_motion_params(acc=100, speed=2000)
    arm.write_positions(p0)  # 先把目标设成当前姿势，上力时不会动
    time.sleep(0.05)
    torque(arm, True)
    say("已经上力，请松手。三秒后手腕开始转，手不要碰。")
    time.sleep(3)
    goals = list(range(top, bottom - 1, -size)) + list(range(bottom, top + 1, size))
    rows, t0 = [], time.perf_counter()

    def go(goal: int, secs: float) -> None:
        target = list(p0)
        target[WRIST] = goal
        arm.write_positions(target)
        t_end = time.perf_counter() + secs
        while time.perf_counter() < t_end:
            p = read(arm)
            if p is not None:
                rows.append([round(time.perf_counter() - t0, 3), goal, *p])
            time.sleep(0.02)

    go(top, 1.5)  # 先到起点
    for g in goals:
        go(g, dwell)
    go(start_w, 1.5)
    say("测完了。")
    path = save(rows, ["t", "goal", "j1", "j2", "j3", "j4", "j5", "j6"], "step")
    arr = np.array(rows, float)
    # 每一步最后 3 次读数的平均，和目标比
    print(f"{'目标':>6} {'读数':>6} {'差':>5}   （每步停 {dwell} 秒，取最后 3 次读数）")
    for g in goals:
        m = arr[:, 1] == g
        if m.sum() >= 3:
            v = arr[m][-3:, 2 + WRIST].mean()
            flag = "  <-- 没跟上" if abs(v - g) > 60 else ""
            print(f"{g:6d} {v:6.0f} {v - g:5.0f}{flag}")
    summarize(arr[:, 2:])
    print(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["hand", "step"])
    ap.add_argument("--secs", type=float, default=25.0, help="hand：读多少秒")
    ap.add_argument("--top", type=int, default=1150)
    ap.add_argument("--bottom", type=int, default=650)
    ap.add_argument("--size", type=int, default=25)
    ap.add_argument("--dwell", type=float, default=0.4)
    args = ap.parse_args()
    if not 500 <= args.bottom < args.top <= 1600:
        ap.error("step 的范围限制在 500–1600")
    with NexArmPort(FOLLOWER_PORT) as arm:
        arm.enter_bridge_mode()
        if args.mode == "hand":
            hand(arm, args.secs)
        else:
            step(arm, args.top, args.bottom, args.size, args.dwell)


if __name__ == "__main__":
    main()
