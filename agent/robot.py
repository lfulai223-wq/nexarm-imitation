#!/usr/bin/env python3
"""给 Claude 用的机械臂命令（2026-11-26，agent 方案）。每条命令单独运行、做完退出，结果打印成一行 JSON。

    V=~/nexarm-teleop-latency/vendor-nexarm/finsh/.venv/bin/python
    $V agent/robot.py park            # 手臂移到收纳盒上方，让出起点区（看图前先做）
    $V agent/robot.py look            # 支架相机找药盒：中心、朝向、是否在可抓范围；存图
    $V agent/robot.py hover           # 移到上一次 look 找到的药盒正上方约 5 cm，夹爪张开、手腕对准
    $V agent/robot.py wrist           # 手臂相机拍一张（看药盒是否在夹爪正下方）
    $V agent/robot.py nudge DX DY     # 目标点在基准画面里挪 DX、DY 像素（约 2–3 mm/像素）再回到上方
    $V agent/robot.py descend         # 从上方下到夹取高度（慢）
    $V agent/robot.py grip close|open # 合上（碰到药盒后只多压 40 计数）/ 张开
    $V agent/robot.py lift            # 回到上方
    $V agent/robot.py place           # 按示范里的路线送到收纳盒上方、张开、回到 park
    $V agent/robot.py state           # 关节读数、夹爪是否夹着东西
    $V agent/robot.py front           # 支架相机拍一张（不找药盒）

安全层（Claude 只能调这些命令，不能直接发关节角）：
  - 每个目标先夹到 LIMITS 里（示范数据里各关节 0.5%–99.5% 的范围再收 50 计数；手腕两个关节不超过中心 ±1030，避开卡住区）；
  - 关节空间直线插值，最快 VMAX 计数/秒（约 35°/秒），下降时更慢；
  - 药盒不在手教点覆盖的范围里就拒绝 hover；
  - 运动中 Ctrl+C：停在当前位置、保持力矩。
状态（当前目标点、微调量）存在 outputs/agent_runs/state.json。
"""

from __future__ import annotations

import argparse
import json
import sys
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
from grasp_map import GRIP_OPEN, GraspMap, load  # noqa: E402
from voice import say  # noqa: E402

from nexarm_teleop import FOLLOWER_PORT  # noqa: E402
from nexarm_teleop.driver import NexArmPort  # noqa: E402

RUNS = ROOT / "outputs" / "agent_runs"
STATE = RUNS / "state.json"
LIMITS = np.array([[1520, 2700], [1400, 2080], [1320, 2880], [1860, 3078], [1018, 3078], [1190, 2100]])
VMAX, VSLOW = 400.0, 200.0  # 计数/秒
RATE = 50.0
# 示范里从夹起到松手的路线（150 条示范的中位数，见 roadmap 2026-11-26）；手腕、夹爪在运行时填
CARRY_MID = [1850, 1883, 2201, 2888]
CARRY_PRE = [1607, 1659, 2573, 2871]
RELEASE = [1599, 1632, 2591, 2863]
PARK = [1719, 1841, 2246, 2820, 1523, GRIP_OPEN]  # 示范松手 1 秒后的姿势：在收纳盒那边，让出起点区
# 竖直往上的方向：手教 20 个点"上方 − 夹取"的平均（肩 +102、肘 +5、腕俯仰 +88 ≈ 5 cm）。
# 2026-11-26 第一次 hover 从起始姿势（手臂收着）直接插值到上方，路上夹爪下沉碰到了药盒；
# 改成：先在离开的地方竖直抬高，在高处平移到目标正上方，再竖直下到上方。
UP = np.array([0, 102, 5, 88, 0, 0])
CLEAR = 1.6  # 在上方姿势基础上再抬 1.6 个 UP（约 8 cm）作为平移高度
GRIP_MAX = 2100  # 合爪时指令最多到这里
# 读数到 HOLD_MAX 以上就当什么都没夹到。2026-11-26 空合 3 次读数 2096 / 2097 / 2109（指令 − 读数只有 3–5）；
# 夹药盒宽面 1838、窄面（药盒被顶翻后）2033，指令 − 读数 40 / 69。原来的门槛 2040 离窄面只差 7。
HOLD_MAX = 2080
SQUEEZE = 40
# 会动的命令开始前用语音报一句（女声 + 桌面通知），让人知道机械臂要动了
SPOKEN = {"park": "移到收纳盒那边", "look": "拍照找药盒", "hover": "移到药盒上方", "nudge": "微调位置",
          "descend": "下降", "grip close": "合上夹爪", "grip open": "张开夹爪", "lift": "抬起", "place": "送进收纳盒"}


LOG = RUNS / "log.jsonl"
_CMD: list[str] = []


def out(**kw) -> None:
    """打印一行 JSON，同时追加到 outputs/agent_runs/log.jsonl（统计每次用了几条命令、多长时间）。"""
    line = json.dumps(kw, ensure_ascii=False)
    print(line)
    RUNS.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(dict(time=datetime.now().isoformat(timespec="seconds"), cmd=_CMD, **kw), ensure_ascii=False) + "\n")


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(s: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, ensure_ascii=False, indent=1))


class Arm:
    def __init__(self) -> None:
        self.port = NexArmPort(FOLLOWER_PORT)
        self.port.open()
        self.port.enter_bridge_mode()
        p = self.read()
        # 夹着药盒时，夹爪目标用合爪时存下的指令（比读数多压 SQUEEZE）；否则每条命令开头都会把夹爪目标重设成读数、松掉那一点压力
        g = load_state().get("grip_cmd")
        if g is not None and abs(g - p[5]) < 150:
            p = [*p[:5], int(g)]
        self.port.set_motion_params(100, 2000)
        self.port.write_positions(p)  # 先把目标设成当前姿势再上力，不会突然动
        time.sleep(0.05)
        self.port.set_torque(True)
        self.port.send(61, bytes([1]))  # 老力矩指令，ESP32 直接广播（见 scripts/wrist_check.py）
        self.cmd = list(p)

    def read(self) -> list[int]:
        for _ in range(10):
            try:
                p = self.port.read_positions(timeout_s=0.1).positions
            except TimeoutError:
                continue
            if all(0 <= x <= 4095 for x in p) and not (p[4] == 544 and p[5] == 8192):
                return p
        raise RuntimeError("读不到从臂位置")

    def move(self, target, vmax: float = VMAX) -> list[int]:
        """关节空间直线插值到 target（先夹到 LIMITS），返回到达后的读数。"""
        target = np.clip(np.asarray(target, float), LIMITS[:, 0], LIMITS[:, 1])
        start = np.array(self.read(), float)
        dur = max(0.4, float(np.max(np.abs(target - start)[:5])) / vmax)
        n = int(dur * RATE)
        t0 = time.perf_counter()
        try:
            for k in range(1, n + 1):
                c = start + (target - start) * k / n
                self.port.write_positions([int(round(v)) for v in c])
                self.cmd = [int(round(v)) for v in c]
                time.sleep(max(0.0, t0 + k / RATE - time.perf_counter()))
        except KeyboardInterrupt:
            p = self.read()
            self.port.write_positions(p)
            raise
        time.sleep(0.4)
        return self.read()

    def close(self) -> None:
        self.port.close()


def snap(cam_name: str, size=None) -> np.ndarray | None:
    cam = CAMERAS[cam_name]
    apply_exposure(cam)
    cap = cv2.VideoCapture(cam["path"], cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    w, h = size or (cam["w"], cam["h"])
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam["fourcc"]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    f = None
    for _ in range(15):
        ok, fr = cap.read()
        f = fr if ok else f
    cap.release()
    return f


def save_img(img: np.ndarray, tag: str) -> str:
    d = RUNS / "img"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}.jpg"
    cv2.imwrite(str(p), img)
    return str(p)


def cmd_look(_args) -> None:
    big = snap("front", (1920, 1080))
    if big is None:
        return out(ok=False, error="支架相机打不开")
    small = cv2.resize(big, (vision.W, vision.H), interpolation=cv2.INTER_AREA)
    b, A = vision.find_box(small), vision.to_ref(small)
    over = small.copy()
    poly = vision.area_polygon(None if A is None else cv2.invertAffineTransform(A)).astype(np.int32)
    cv2.polylines(over, [poly], True, (255, 0, 255), 1)
    if b is not None:
        cv2.drawContours(over, [b["contour"]], -1, (0, 255, 0), 2)
    img = save_img(over, "look")
    if A is None:
        return out(ok=False, error="认出的码少于 3 个（手臂挡住了？先 park）", image=img)
    if b is None:
        return out(ok=True, found=False, image=img)
    d = A[:, :2] @ np.array([np.cos(np.radians(b["angle"])), np.sin(np.radians(b["angle"]))])
    ang = float(((np.degrees(np.arctan2(d[1], d[0])) + 90) % 180) - 90)
    c = vision.apply(A, b["center"])
    gm = GraspMap(load())
    reach = gm.inside(c)
    st = load_state()  # 保留阶段，只换目标
    st.update(target=dict(center_ref=[float(c[0]), float(c[1])], angle_ref=ang), offset=[0.0, 0.0])
    save_state(st)
    out(ok=True, found=True, center_ref=[round(float(c[0]), 1), round(float(c[1]), 1)], angle_deg=round(ang),
        reachable=reach, image=img)


def _target_poses(st: dict) -> tuple[list[int], list[int], np.ndarray]:
    t = st["target"]
    xy = np.array(t["center_ref"]) + np.array(st.get("offset", [0, 0]))
    gm = GraspMap(load())
    if not gm.inside(xy):
        raise SystemExit(json.dumps(dict(ok=False, error="目标点不在手教覆盖的范围里，拒绝移动", target=xy.round(1).tolist()),
                                    ensure_ascii=False))
    hover, grasp = gm.pose(xy, t["angle_ref"], "hover"), gm.pose(xy, t["angle_ref"], "grasp")
    # 手腕用同一个分支（朝向接近 ±90° 时两个姿势可能各选一边，下降时手腕会转半圈）
    grasp[4] = int(np.clip(hover[4] + grasp[0] - hover[0], LIMITS[4, 0], LIMITS[4, 1]))
    return hover, grasp, xy


def set_phase(phase: str) -> None:
    st = load_state()
    st["phase"] = phase
    save_state(st)


def raised(pose, k: float = CLEAR) -> list[int]:
    return [int(round(v)) for v in np.asarray(pose, float) + k * UP]


def leave_table(arm: "Arm", phase: str | None) -> list[int]:
    """在桌面附近（上方或夹取高度）时先原地竖直抬到平移高度。"""
    cur = arm.read()
    if phase == "grasp":
        cur = arm.move(raised(cur, 1.0), VSLOW)
    if phase in ("grasp", "hover"):
        cur = arm.move(raised(cur), VSLOW)
    return cur


def cmd_hover(_args) -> None:
    st = load_state()
    if "target" not in st:
        return out(ok=False, error="还没有目标，先 look")
    hover, _, xy = _target_poses(st)
    arm = Arm()
    try:
        cur = arm.read()
        if st.get("phase") == "grasp":  # 刚在桌面高度：原地抬回上方（手教的上方就在夹取点正上方）
            arm.move([*hover[:5], cur[5]], VSLOW)
        else:
            leave_table(arm, st.get("phase"))
            arm.move(raised(hover))  # 在高处平移到目标正上方
        p = arm.move(hover, VSLOW)  # 竖直下到上方
        set_phase("hover")
        out(ok=True, at="hover", target_ref=xy.round(1).tolist(), joints=p)
    finally:
        arm.close()


def cmd_nudge(args) -> None:
    st = load_state()
    if "target" not in st:
        return out(ok=False, error="还没有目标，先 look")
    off = np.array(st.get("offset", [0, 0])) + [args.dx, args.dy]
    if np.abs(off).max() > 30:
        return out(ok=False, error="累计微调超过 30 像素，先重新 look")
    st["offset"] = off.tolist()
    save_state(st)
    hover, _, xy = _target_poses(st)
    arm = Arm()
    try:
        if load_state().get("phase") != "hover":
            return out(ok=False, error="微调只能在上方做，先 hover")
        p = arm.move(hover, VSLOW)
        out(ok=True, at="hover", offset=off.tolist(), target_ref=xy.round(1).tolist(), joints=p)
    finally:
        arm.close()


def cmd_descend(_args) -> None:
    st = load_state()
    if "target" not in st:
        return out(ok=False, error="还没有目标，先 look")
    hover, grasp, xy = _target_poses(st)
    arm = Arm()
    try:
        cur = arm.read()
        if max(abs(cur[i] - hover[i]) for i in range(5)) > 60:
            return out(ok=False, error="不在这个目标的上方，先 hover", joints=cur)
        grasp[5] = cur[5]
        p = arm.move(grasp, VSLOW)
        set_phase("grasp")
        out(ok=True, at="grasp", joints=p)
    finally:
        arm.close()


def holding(p: list[int], cmd6: int) -> bool:
    return 1350 < p[5] < HOLD_MAX and cmd6 - p[5] > 15


def cmd_grip(args) -> None:
    arm = Arm()
    try:
        cur = arm.read()
        if args.action == "open":
            p = arm.move([*cur[:5], GRIP_OPEN], 800)
            st = load_state()
            st.pop("grip_cmd", None)
            save_state(st)
            return out(ok=True, gripper=p[5])
        # 慢慢合：指令每 20 ms 加 15，读数跟不上（被药盒顶住）就停，只比读数多压 SQUEEZE
        c = cur[5]
        while c < GRIP_MAX:
            c += 15
            arm.port.write_positions([*cur[:5], c])
            time.sleep(0.02)
            r = arm.read()[5]
            if c - r > 80:
                break
        r = arm.read()[5]
        final = min(c, r + SQUEEZE) if c - r > 80 else c
        arm.port.write_positions([*cur[:5], final])
        time.sleep(0.4)
        p = arm.read()
        st = load_state()
        st["grip_cmd"] = int(final)
        save_state(st)
        out(ok=True, gripper=p[5], command=final, holding=holding(p, final))
    finally:
        arm.close()


def cmd_lift(_args) -> None:
    st = load_state()
    hover, _, _ = _target_poses(st)
    arm = Arm()
    try:
        # 夹爪目标用 arm.cmd[5]（Arm 已换成合爪时存下的 grip_cmd）；用读数会松掉多压的那点力，holding 也永远是 false
        p = arm.move([*hover[:5], arm.cmd[5]], VSLOW)
        set_phase("hover")
        out(ok=True, at="hover", joints=p, holding=holding(p, arm.cmd[5]))
    finally:
        arm.close()


def cmd_place(_args) -> None:
    arm = Arm()
    try:
        if load_state().get("phase") != "hover":
            return out(ok=False, error="先 lift 回到上方再 place")
        cur = arm.read()
        g, w = arm.cmd[5], cur[4]
        arm.move([*raised(cur)[:5], g], VSLOW)
        arm.move([*CARRY_MID, w, g])
        arm.move([*CARRY_PRE, w, g])
        arm.move([*RELEASE, w, g], VSLOW)
        arm.move([*RELEASE, w, GRIP_OPEN], 800)
        st = load_state()
        st.pop("grip_cmd", None)
        save_state(st)
        p = arm.move(PARK)
        set_phase("park")
        out(ok=True, at="park", joints=p)
    finally:
        arm.close()


def cmd_park(_args) -> None:
    st = load_state()
    arm = Arm()
    try:
        leave_table(arm, st.get("phase"))
        p = arm.move(PARK)
        set_phase("park")
        out(ok=True, at="park", joints=p)
    finally:
        arm.close()


def cmd_state(_args) -> None:
    arm = Arm()
    try:
        p = arm.read()
        out(ok=True, joints=p, gripper=p[5], gripper_open=p[5] < GRIP_OPEN + 40)
    finally:
        arm.close()


def cmd_wrist(_args) -> None:
    f = snap("wrist")
    out(ok=f is not None, image=save_img(f, "wrist") if f is not None else None)


def cmd_front(_args) -> None:
    f = snap("front")
    out(ok=f is not None, image=save_img(f, "front") if f is not None else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("park", "look", "hover", "descend", "lift", "place", "state", "wrist", "front"):
        sub.add_parser(name).add_argument("--quiet", action="store_true", help="不播报")
    n = sub.add_parser("nudge")
    n.add_argument("--quiet", action="store_true")
    n.add_argument("dx", type=float)
    n.add_argument("dy", type=float)
    g = sub.add_parser("grip")
    g.add_argument("action", choices=["open", "close"])
    g.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    _CMD[:] = sys.argv[1:]
    words = SPOKEN.get(args.cmd if args.cmd != "grip" else f"grip {args.action}")
    if words and not args.quiet:
        say(words)
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
