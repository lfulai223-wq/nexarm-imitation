#!/usr/bin/env python3
"""手教抓取点（2026-11-25，agent 方案）：药盒在哪 ↔ 从臂怎么夹，记成对照表。

用厂家 URDF 加示范数据定不准关节零位（误差 1–4 cm），所以改成手教：每个点
  1. 从臂移开、药盒摆好 → → 拍支架相机，自动找药盒（中心、朝向，换到基准画面坐标）；
  2. 夹爪移到药盒正上方约 5 cm、对准中间 → → 记"上方"关节角；
  3. 下到刚好能夹的高度、合上夹住 → → 记"夹取"关节角。
之后 agent/grasp_map.py 用这些点插值：给一个新的药盒位置和朝向，算出上方和夹取姿势。

遥操作和项目一 scripts/teleop.py 一样（主臂读数 → 映射 → 写从臂，50 Hz，每周期每关节最多变 60 计数，
启动时主从姿势差太大就等对齐、2 秒平滑过渡）。另外把从臂手腕两个关节限制在中心 ±1036 计数（约 ±91°）以内：
超出时从臂会卡住（2026-11-25 wrist_check.py），这样教出来的姿势都是从臂真能到的。

按键（全局监听）：→ 下一步   ← 这个点重来   Esc 存盘退出
提示用 scripts/voice.py（女声 + 桌面通知）。结果追加到 agent/calibration/teach_points.jsonl（照片在 outputs/agent_teach/img/），重新运行接着编号。

    V=~/nexarm-teleop-latency/vendor-nexarm/finsh/.venv/bin/python
    $V agent/teach.py            # 开始前两条臂都放在休息姿势
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "agent"))
import vision  # noqa: E402
from check_setup import CAMERAS, apply_exposure  # noqa: E402
from voice import say  # noqa: E402

from nexarm_teleop import FOLLOWER_PORT, LEADER_PORT  # noqa: E402
from nexarm_teleop.driver import NexArmPort  # noqa: E402
from nexarm_teleop.protocol import map_leader_to_follower  # noqa: E402

OUT = ROOT / "outputs" / "agent_teach"
WRIST_LO, WRIST_HI = 2048 - 1036, 2048 + 1036
MAX_STEP, RATE, RAMP, MAX_START_DIFF = 60, 50.0, 2.0, 500
# 建议的摆放（和评测用的叫法一样），覆盖起点区各处和三种朝向；照着摆不用很准，拍照会量出实际位置
PLAN = [("正中", "横放"), ("左上", "竖放"), ("右下", "斜放"), ("上边中间", "横放"), ("左边中间", "斜放"),
        ("右上", "竖放"), ("下边中间", "横放"), ("左下", "斜放"), ("中偏右上", "横放"), ("右边中间", "竖放"),
        ("中偏左下", "横放"), ("正中", "竖放"), ("左上", "横放"), ("右下", "竖放"), ("中偏左上", "斜放"),
        ("中偏右下", "横放"), ("下边中间", "斜放"), ("上边中间", "竖放"), ("右上", "横放"), ("左下", "竖放")]


def clamp_cmd(cmd: list[int]) -> list[int]:
    c = list(cmd)
    c[3] = min(c[3], WRIST_HI)
    c[4] = max(WRIST_LO, min(WRIST_HI, c[4]))
    return c


class Teleop(threading.Thread):
    """后台遥操作；latest 是最近一次从臂读数。"""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.leader, self.follower = NexArmPort(LEADER_PORT), NexArmPort(FOLLOWER_PORT)
        self.latest: list[int] | None = None
        self.stop_flag = threading.Event()
        self.error: Exception | None = None

    def start_arms(self) -> None:
        self.leader.open()
        self.follower.open()
        self.follower.enter_bridge_mode()
        start = self.follower.read_positions().positions
        warned = False
        while True:
            target = clamp_cmd(map_leader_to_follower(self.leader.read_positions().positions))
            far = [i + 1 for i in range(5) if abs(start[i] - target[i]) > MAX_START_DIFF]
            if not far:
                break
            if not warned:
                say(f"主臂和从臂姿势差太大，关节 {'、'.join(map(str, far))}。请把主臂摆成和从臂一样的姿势。")
                warned = True
            time.sleep(0.2)
        self.start_pos = start
        self.follower.set_motion_params(100, 2000)
        self.follower.write_positions(start)
        time.sleep(0.05)
        self.follower.set_torque(True)
        self.follower.send(61, bytes([1]))  # 老力矩指令，ESP32 直接广播（见 scripts/wrist_check.py）

    def run(self) -> None:
        try:
            last_cmd, last_leader = list(self.start_pos), None
            t0 = time.perf_counter()
            nxt = t0
            while not self.stop_flag.is_set():
                try:
                    lead = self.leader.read_positions(timeout_s=0.05).positions
                    if any(p <= 5 or p >= 4090 for p in lead):
                        lead = last_leader
                    last_leader = lead or last_leader
                except TimeoutError:
                    lead = last_leader
                if lead is not None:
                    target = clamp_cmd(map_leader_to_follower(lead))
                    el = time.perf_counter() - t0
                    if el < RAMP:
                        target = [round(s + el / RAMP * (t - s)) for s, t in zip(self.start_pos, target)]
                    cmd = [c + max(-MAX_STEP, min(MAX_STEP, t - c)) for c, t in zip(last_cmd, target)]
                    self.follower.write_positions(cmd)
                    last_cmd = cmd
                try:
                    p = self.follower.read_positions(timeout_s=0.05).positions
                    if all(0 <= x <= 4095 for x in p) and not (p[4] == 544 and p[5] == 8192):
                        self.latest = p
                except TimeoutError:
                    pass
                nxt += 1 / RATE
                time.sleep(max(0.0, nxt - time.perf_counter()))
        except Exception as e:  # noqa: BLE001
            self.error = e

    def close(self) -> None:
        self.stop_flag.set()
        self.join(timeout=1)
        # 停在原地、保持力矩（和录制时一样，不断力，免得从臂掉下来）
        if self.latest is not None:
            self.follower.write_positions(self.latest)
        self.leader.close()
        self.follower.close()


def snapshot() -> np.ndarray | None:
    cam = CAMERAS["front"]
    cap = cv2.VideoCapture(cam["path"], cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    f = None
    for _ in range(15):
        ok, fr = cap.read()
        f = fr if ok else f
    cap.release()
    return f


def detect(big: np.ndarray) -> tuple[dict | None, np.ndarray]:
    small = cv2.resize(big, (vision.W, vision.H), interpolation=cv2.INTER_AREA)
    b = vision.find_box(small)
    A = vision.to_ref(small)
    over = small.copy()
    if b is not None:
        cv2.drawContours(over, [b["contour"]], -1, (0, 255, 0), 2)
        cv2.circle(over, tuple(int(x) for x in b["center"]), 4, (0, 0, 255), -1)
    if b is None or A is None:
        return None, over
    d = A[:, :2] @ np.array([np.cos(np.radians(b["angle"])), np.sin(np.radians(b["angle"]))])
    ang = float(((np.degrees(np.arctan2(d[1], d[0])) + 90) % 180) - 90)
    c = vision.apply(A, b["center"])
    return dict(center_ref=[float(c[0]), float(c[1])], angle_ref=ang, length=float(b["length"]),
                width=float(b["width"]), area=float(b["area"])), over


def main() -> None:
    from pynput import keyboard

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "img").mkdir(exist_ok=True)
    log = ROOT / "agent" / "calibration" / "teach_points.jsonl"  # 照片留在 OUT/img（不进 git）
    done = sum(1 for _ in log.open()) if log.exists() else 0
    keys: queue.Queue[str] = queue.Queue()

    def on_press(key):
        if key == keyboard.Key.right:
            keys.put("next")
        elif key == keyboard.Key.left:
            keys.put("redo")
        elif key == keyboard.Key.esc:
            keys.put("quit")

    apply_exposure(CAMERAS["front"])
    tele = Teleop()
    say("开始手教抓取点。正在连接两条臂。")
    tele.start_arms()
    tele.start()
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    say(f"遥操作已开始。已经教了 {done} 个点。右箭头下一步，左箭头这个点重来，Esc 退出。")

    def wait() -> str:
        while True:
            if tele.error:
                raise tele.error
            try:
                return keys.get(timeout=0.2)
            except queue.Empty:
                pass

    k = done
    try:
        while k < len(PLAN):
            pos, ori = PLAN[k]
            say(f"第 {k + 1} 个点：{pos}，{ori}。先把从臂移开、让出起点区，摆好药盒，按右箭头拍照。")
            step, rec = 0, {}
            while step < 3:
                a = wait()
                if a == "quit":
                    raise KeyboardInterrupt
                if a == "redo":
                    say(f"重来第 {k + 1} 个点：{pos}，{ori}。从臂移开，摆好药盒，按右箭头拍照。")
                    step, rec = 0, {}
                    continue
                if step == 0:
                    big = snapshot()
                    if big is None:
                        say("相机打不开，再按右箭头试一次。")
                        continue
                    box, over = detect(big)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(str(OUT / "img" / f"p{k + 1:02d}_{stamp}.jpg"), big)
                    cv2.imwrite(str(OUT / "img" / f"p{k + 1:02d}_{stamp}_det.jpg"), over)
                    if box is None:
                        say("没找到药盒。确认药盒在四个码中间、手臂没挡住，再按右箭头。")
                        continue
                    rec = dict(point=k + 1, plan=[pos, ori], time=stamp, image=f"img/p{k + 1:02d}_{stamp}.jpg", box=box)
                    print(f"   药盒：基准画面 ({box['center_ref'][0]:.0f}, {box['center_ref'][1]:.0f})，朝向 {box['angle_ref']:.0f}°", flush=True)
                    say("拍好了。把夹爪移到药盒正上方约五厘米，对准药盒中间，按右箭头。")
                    step = 1
                elif step == 1:
                    rec["hover"] = list(tele.latest)
                    say("记下了。慢慢下到刚好能夹住的高度，合上夹爪夹住，按右箭头。")
                    step = 2
                else:
                    rec["grasp"] = list(tele.latest)
                    with log.open("a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"   上方 {rec['hover']}\n   夹取 {rec['grasp']}", flush=True)
                    say(f"第 {k + 1} 个点记好了。张开夹爪，把药盒放下。")
                    step = 3
            k += 1
        say("二十个点都教完了。")
    except KeyboardInterrupt:
        say(f"退出。一共记了 {k} 个点。")
    finally:
        listener.stop()
        tele.close()


if __name__ == "__main__":
    main()
