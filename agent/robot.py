#!/usr/bin/env python3
"""给 Claude 用的机械臂命令（2026-11-26，agent 方案）。每条命令单独运行、做完退出，结果打印成一行 JSON。

    V=~/nexarm-teleop-latency/vendor-nexarm/finsh/.venv/bin/python
    $V agent/robot.py park            # 手臂移到收纳盒上方，让出起点区（看图前先做）
    $V agent/robot.py look            # 支架相机找药盒：中心、朝向、是否在可抓范围；存图
    $V agent/robot.py hover           # 移到上一次 look 找到的药盒正上方约 5 cm，夹爪张开、手腕对准（一条平滑轨迹，v3）
    $V agent/robot.py wrist           # 手臂相机拍一张，另存一张画了标尺的（读药盒左右边缘在标尺上的位置）
    $V agent/robot.py align L R       # 按手腕照片标尺上读到的药盒左右边缘，横向挪正（闭环：再拍、再读、再 align）
    $V agent/robot.py nudge DX DY     # 目标点在基准画面里挪 DX、DY 像素（约 2–3 mm/像素）再回到上方
    $V agent/robot.py pick            # 从上方下到夹取高度并合爪；没夹到就张开、回到上方（v3，代替 descend + grip close）
    $V agent/robot.py carry           # 夹着药盒直接平滑送进收纳盒、张开、回 park；离桌约 2 cm 和途中实时看夹爪读数，没夹住就停下回 park（v3）
    $V agent/robot.py descend         # 从上方下到夹取高度（慢）
    $V agent/robot.py grip close|open # 合上（碰到药盒后只多压 40 计数）/ 张开
    $V agent/robot.py lift            # 回到上方
    $V agent/robot.py place           # 按示范里的路线送到收纳盒上方、张开、回到 park
    $V agent/robot.py state           # 关节读数、夹爪是否夹着东西
    $V agent/robot.py front           # 支架相机拍一张（不找药盒）

安全层（Claude 只能调这些命令，不能直接发关节角）：
  - 每个目标先夹到 LIMITS 里（示范数据里各关节 0.5%–99.5% 的范围再收 50 计数；手腕两个关节不超过中心 ±1030，避开卡住区）；
  - 关节空间直线插值，最快 VMAX 计数/秒（约 35°/秒），下降时更慢；hover、pick、carry 用 traj.py：同样的途经点，拐角圆滑过渡、
    按速度和加速度上限分配时间，中途不停（和原来折线最多差约 12 计数）；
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
import traj  # noqa: E402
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
# 手腕相机标尺（2026-11-28）。夹爪张开时两指在手腕画面里位置固定，内沿从 31 张照片的暗像素频率图量出：
# 左指 x ≈ 190 + 0.16 (y − 240)，右指 x ≈ 507 − 0.095 (y − 240)。在 RULER_Y 这一行读药盒左右边缘。
RULER_Y = 330
FINGER_L = round(190 + 0.16 * (RULER_Y - 240))   # 204
FINGER_R = round(507 - 0.095 * (RULER_Y - 240))  # 498
GRIP_CX = (FINGER_L + FINGER_R) / 2              # 351：两指中线，药盒中心要对到这里
ALIGN_TOL = 12      # 中心偏差（手腕像素）在这以内、两边余量够，就不用挪
MIN_GAP = 15        # 每根手指内沿到药盒边缘至少这么多手腕像素（看得到桌面）
ALIGN_STEP_MAX = 8  # 每次 align 在基准画面里最多挪这么多像素（约 1 cm）
ALIGN_TOTAL_MAX = 20
ALIGN_CALLS_MAX = 4
ALIGN_CAL = ROOT / "agent" / "calibration" / "wrist_align.json"
# 药盒中心横向偏 1 个基准像素，手腕画面里偏多少像素（带符号，按夹爪分支归一）；第一次上机前是估计值：
# 药盒宽在基准画面约 23 像素、在手腕画面约 240 像素 → 约 10。符号未知，第一次 align 之后按实测更新。
ALIGN_GAIN0 = 10.0
# 平滑轨迹（v3，2026-11-28）：加速度上限；离线在 20 个手教位置上比较，carry 由 5.8 秒降到 4.2 秒（中位数），和原折线最多差约 12 计数
AMAX = 800.0
CHECK_UP = 0.4      # carry 先抬 0.4 个 UP（约 2 cm）再判断夹没夹住
RIM_UP = 0.3        # 收纳盒边沿前的途经点（CARRY_PRE）再抬 0.3 个 UP，给拐角圆滑和药盒下垂留余量
DROP_CYCLES = 3     # 途中连续这么多个周期判定没夹着，才算掉了
# 会动的命令开始前用语音报一句（女声 + 桌面通知），让人知道机械臂要动了
SPOKEN = {"park": "移到收纳盒那边", "look": "拍照找药盒", "hover": "移到药盒上方", "nudge": "微调位置", "align": "对正",
          "descend": "下降", "pick": "下降夹取", "carry": "送进收纳盒", "grip close": "合上夹爪", "grip open": "张开夹爪", "lift": "抬起", "place": "送进收纳盒"}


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

    def follow(self, q: np.ndarray, monitor=None) -> tuple[list[int], int | None]:
        """按 traj.RATE 依次下发 q 的每一行（先夹到 LIMITS）。monitor(i, 读数) 返回 True 就在当前位置停下。
        返回 (最后读数, 停下时的行号或 None)。有 monitor 时每个周期读一次从臂（约 5 ms）。"""
        q = np.clip(np.asarray(q, float), LIMITS[:, 0], LIMITS[:, 1])
        t0 = time.perf_counter()
        try:
            for i, row in enumerate(q):
                c = [int(round(v)) for v in row]
                self.port.write_positions(c)
                self.cmd = c
                if monitor is not None:
                    try:
                        p = self.port.read_positions(timeout_s=0.015).positions
                    except TimeoutError:
                        p = None
                    if p is not None and monitor(i, p):
                        hold = self.read()
                        self.port.write_positions([*hold[:5], c[5]])
                        self.cmd = [*hold[:5], c[5]]
                        return hold, i
                time.sleep(max(0.0, t0 + (i + 1) / traj.RATE - time.perf_counter()))
        except KeyboardInterrupt:
            p = self.read()
            self.port.write_positions(p)
            raise
        time.sleep(0.2)
        return self.read(), None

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
    # 码在 1920×1080 原图上认；认出的基准码不到 4 个就重拍，最多拍 3 张，用认出码最多的那张
    # （2026-11-28：第 15、20 次都是这一帧没认出 1 号码）
    best = None
    for k in range(3):
        big = snap("front", (1920, 1080))
        if big is None:
            return out(ok=False, error="支架相机打不开")
        corners = vision.marker_corners_full(big)
        if best is None or len(corners) > len(best[1]):
            best = (big, corners, k + 1)
        if len(corners) >= 4:
            break
    big, corners, shots = best
    small = cv2.resize(big, (vision.W, vision.H), interpolation=cv2.INTER_AREA)
    b, A = vision.find_box(small, corners), vision.to_ref(small, corners)
    over = small.copy()
    poly = vision.area_polygon(None if A is None else cv2.invertAffineTransform(A)).astype(np.int32)
    cv2.polylines(over, [poly], True, (255, 0, 255), 1)
    if b is not None:
        cv2.drawContours(over, [b["contour"]], -1, (0, 255, 0), 2)
    img = save_img(over, "look")
    if A is None:
        return out(ok=False, error="拍了 3 张，认出的码都少于 3 个（手臂挡住了？先 park）", markers=sorted(corners), image=img)
    if b is None:
        return out(ok=True, found=False, image=img)
    d = A[:, :2] @ np.array([np.cos(np.radians(b["angle"])), np.sin(np.radians(b["angle"]))])
    ang = float(((np.degrees(np.arctan2(d[1], d[0])) + 90) % 180) - 90)
    c = vision.apply(A, b["center"])
    gm = GraspMap(load())
    reach = gm.inside(c)
    st = load_state()  # 保留阶段，只换目标
    st.update(target=dict(center_ref=[float(c[0]), float(c[1])], angle_ref=ang), offset=[0.0, 0.0])
    st.pop("align", None)
    save_state(st)
    out(ok=True, found=True, center_ref=[round(float(c[0]), 1), round(float(c[1]), 1)], angle_deg=round(ang),
        reachable=reach, markers=sorted(corners), shots=shots, image=img)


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
        cur = arm.cmd
        phase = st.get("phase")
        if phase == "grasp":  # 刚在桌面高度：原地竖直抬回上方（手教的上方就在夹取点正上方）
            wp, sc = [cur, [*hover[:5], cur[5]]], [0.5]
        else:
            # 一条平滑轨迹：（在桌面附近就先原地竖直抬高）→ 高处平移到目标正上方 → 竖直下到上方
            wp, sc = [cur], []
            if phase == "hover":
                wp.append(raised(cur))
                sc.append(0.5)
            wp += [raised(hover), hover]
            sc += [1.0, 0.5]
        _, qs = traj.plan(wp, VMAX, AMAX, seg_scale=sc)
        p, _ = arm.follow(qs)
        set_phase("hover")
        out(ok=True, at="hover", target_ref=xy.round(1).tolist(), joints=p, seconds=round(len(qs) / traj.RATE, 1))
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


def _close_gripper(arm: "Arm") -> tuple[list[int], int]:
    """慢慢合爪：指令每 20 ms 加 15，读数跟不上（被药盒顶住）就停，只比读数多压 SQUEEZE。返回 (读数, 最终指令)。"""
    cur = arm.read()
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
    arm.cmd = [*cur[:5], final]
    time.sleep(0.4)
    return arm.read(), final


def cmd_pick(_args) -> None:
    """下降 + 合爪（v3）。没夹到就张开、竖直回到上方，Claude 按流程重新 look。"""
    st = load_state()
    if "target" not in st:
        return out(ok=False, error="还没有目标，先 look")
    hover, grasp, _ = _target_poses(st)
    arm = Arm()
    try:
        cur = arm.read()
        if st.get("phase") != "hover" or max(abs(cur[i] - hover[i]) for i in range(5)) > 60:
            return out(ok=False, error="不在这个目标的上方，先 hover", joints=cur)
        _, qs = traj.plan([arm.cmd, [*grasp[:5], arm.cmd[5]]], VSLOW, AMAX)
        arm.follow(qs)
        set_phase("grasp")
        p, final = _close_gripper(arm)
        st = load_state()
        st["grip_cmd"] = int(final)
        save_state(st)
        if holding(p, final):
            return out(ok=True, at="grasp", holding=True, gripper=p[5], command=final)
        # 没夹到：张开、竖直回到上方
        arm.move([*p[:5], GRIP_OPEN], 800)
        st = load_state()
        st.pop("grip_cmd", None)
        save_state(st)
        _, qs = traj.plan([arm.cmd, hover], VSLOW, AMAX)
        p2, _ = arm.follow(qs)
        set_phase("hover")
        out(ok=True, at="hover", holding=False, gripper=p[5], command=final, joints=p2)
    finally:
        arm.close()


class _WristRecorder:
    """carry 途中在后台读手腕相机，按需存下当前帧（留档给 Claude 事后看，不参与实时判断）。"""

    def __init__(self) -> None:
        import threading

        self.frame = None
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self) -> None:
        cam = CAMERAS["wrist"]
        apply_exposure(cam)
        cap = cv2.VideoCapture(cam["path"], cv2.CAP_V4L2)
        if not cap.isOpened():
            return
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam["fourcc"]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["w"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["h"])
        while not self.stop:
            ok, f = cap.read()
            if ok:
                self.frame = f
        cap.release()

    def save(self, tag: str) -> str | None:
        return save_img(self.frame, tag) if self.frame is not None else None

    def close(self) -> None:
        self.stop = True
        self.t.join(timeout=1.0)


def cmd_carry(args) -> None:
    """夹着药盒直接送进收纳盒（v3）：一条平滑轨迹 夹取点 → 离桌约 2 cm（检查点）→ 平移高度 → CARRY_MID → CARRY_PRE（再抬 RIM_UP）→ RELEASE，
    张开、回 park。过检查点时夹爪读数不像夹着东西，或者途中连续 DROP_CYCLES 个周期不像夹着，就当场停下、张开、回 park，报 placed: false。"""
    st = load_state()
    dry = getattr(args, "dry", False)
    if dry:  # 空跑：不夹东西、不看夹爪，只走路线（上机前用支架相机看会不会刮到收纳盒边沿）
        if st.get("phase") not in ("grasp", "hover") or "grip_cmd" in st:
            return out(ok=False, error="空跑要夹爪空着、在上方或夹取高度")
    elif st.get("phase") != "grasp" or "grip_cmd" not in st:
        return out(ok=False, error="先 pick 夹住药盒再 carry")
    hover, grasp, _ = _target_poses(st)
    arm = Arm()
    rec = _WristRecorder()
    try:
        cur = arm.read()
        g, w = arm.cmd[5], cur[4]
        G = np.array([*cur[:5], g], float)
        chk = G + CHECK_UP * UP
        hi = np.array([*raised(hover)[:5], g], float)
        mid = np.array([*CARRY_MID, w, g], float)
        pre = np.array([*CARRY_PRE, w, g], float) + RIM_UP * UP
        rel = np.array([*RELEASE, w, g], float)
        path_pts = [G, chk, hi, mid, pre, rel]
        ts, qs = traj.plan(path_pts, VMAX, AMAX, seg_scale=[0.5, 0.5, 1.0, 1.0, 0.5])
        # 检查点在轨迹里的行号：离 chk 最近的那一行
        i_chk = int(np.argmin(np.abs(qs[:, :5] - chk[:5]).max(1)))
        state = dict(bad=0, why=None, chk_img=None)

        def monitor(i: int, p) -> bool:
            if i == i_chk:
                state["chk_img"] = rec.save("carry_check")
            if i < i_chk:
                return False
            if holding(p, g):
                state["bad"] = 0
                return False
            state["bad"] += 1
            if i <= i_chk + DROP_CYCLES or state["bad"] >= DROP_CYCLES:
                state["why"] = "离桌约 2 cm 时夹爪没夹着东西" if i <= i_chk + DROP_CYCLES else "运输途中药盒掉了"
                return True
            return False

        p, stopped = arm.follow(qs, None if dry else monitor)
        if stopped is not None:
            img = rec.save("carry_stop")
            arm.move([*p[:5], GRIP_OPEN], 800)
            st = load_state()
            st.pop("grip_cmd", None)
            save_state(st)
            _, back = traj.plan([arm.cmd, raised(arm.cmd), PARK], VMAX, AMAX, seg_scale=[0.5, 1.0])
            p2, _ = arm.follow(back)
            set_phase("park")
            return out(ok=True, placed=False, reason=state["why"], gripper=p[5], command=g, check_image=state["chk_img"],
                       stop_image=img, joints=p2)
        mid_img = rec.save("carry_release")
        arm.move([*rel[:5], GRIP_OPEN], 800)
        st = load_state()
        st.pop("grip_cmd", None)
        save_state(st)
        _, back = traj.plan([arm.cmd, PARK], VMAX, AMAX)
        p2, _ = arm.follow(back)
        set_phase("park")
        out(ok=True, placed=True, at="park", seconds=round(len(qs) / traj.RATE, 1), check_image=state["chk_img"],
            release_image=mid_img, joints=p2)
    finally:
        rec.close()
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


def ruler(img: np.ndarray) -> np.ndarray:
    """在手腕照片上画标尺：RULER_Y 一行，每 10 像素一个刻度、每 50 像素标数字；黄点是两指内沿，青线是两指中线。"""
    o = img.copy()
    y = RULER_Y
    cv2.line(o, (0, y), (o.shape[1] - 1, y), (0, 255, 255), 1)
    for x in range(0, o.shape[1], 10):
        big = x % 50 == 0
        cv2.line(o, (x, y - (9 if big else 4)), (x, y + (9 if big else 4)), (0, 255, 255), 1)
        if big:
            cv2.putText(o, str(x), (x - 12, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(o, str(x), (x - 12, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for x in (FINGER_L, FINGER_R):
        cv2.circle(o, (x, y), 5, (0, 255, 255), -1)
    cv2.line(o, (int(GRIP_CX), y - 40), (int(GRIP_CX), y + 40), (255, 255, 0), 1)
    return o


def cmd_wrist(_args) -> None:
    f = snap("wrist")
    if f is None:
        return out(ok=False, error="手臂相机打不开")
    raw = save_img(f, "wrist")
    out(ok=True, image=save_img(ruler(f), "wrist_ruler"), raw=raw, brightness=round(float(f.mean())),
        ruler_y=RULER_Y, finger_left=FINGER_L, finger_right=FINGER_R, center=GRIP_CX)


def _branch(st: dict, hover: list[int]) -> int:
    """手腕选的是哪一支（0 或 1）：同一个药盒朝向，手腕可以转 θ 或 θ ± 180°，相机跟着转半圈，画面左右会反过来。"""
    gm = GraspMap(load())
    base = hover[0] + gm.wrist_rel(st["target"]["angle_ref"]) * (4096 / 360)
    return int(round((hover[4] - base) / 2048)) % 2


def _align_gain() -> tuple[float, str]:
    if ALIGN_CAL.exists():
        c = json.loads(ALIGN_CAL.read_text())
        return float(c["gain"]), f"calibration ({c.get('n', 0)} measurements)"
    return ALIGN_GAIN0, "initial guess (sign unknown)"


def cmd_align(args) -> None:
    """按 Claude 在标尺上读到的药盒左右边缘（手腕像素，RULER_Y 那一行）横向挪正。
    只沿药盒短边方向（垂直于长边）挪：药盒长边方向差一点不影响夹。挪完要再 wrist、再读、再 align，直到 aligned。
    同一个目标的上一次 align 记在 state.json 里：这次的偏差和上次比，就实测出"挪 1 个基准像素、画面里动几个像素"，
    符号猜错了也会在第二次自己改过来。"""
    st = load_state()
    if "target" not in st:
        return out(ok=False, error="还没有目标，先 look")
    if st.get("phase") != "hover":
        return out(ok=False, error="align 只能在上方做，先 hover")
    L, R = float(args.left), float(args.right)
    if not (0 <= L < R <= 640) or R - L < 60:
        return out(ok=False, error="左右边缘读数不对（要 0 ≤ 左 < 右 ≤ 640，宽度至少 60）")
    e = (L + R) / 2 - GRIP_CX
    gl, gr = L - FINGER_L, FINGER_R - R
    hover, _, _ = _target_poses(st)
    k = _branch(st, hover)
    a = np.radians(st["target"]["angle_ref"])
    n = np.array([-np.sin(a), np.cos(a)])  # 基准画面里垂直于药盒长边的单位向量
    tkey = [round(v, 1) for v in st["target"]["center_ref"]]
    hist = st.get("align") if st.get("align", {}).get("target") == tkey else None
    calls = hist["calls"] if hist else 0
    g0, src = _align_gain()
    g = g0 * (-1) ** k
    # 上一次 align 挪过，这次的偏差就是挪完的结果：先实测增益（对正了也测，标定才准），再决定挪不挪
    if hist and abs(hist["step"]) > 0.5 and not hist.get("measured"):
        gm_ = (e - hist["e"]) / hist["step"]
        if 3 <= abs(gm_) <= 40:  # 实测的增益（画面像素 / 基准像素）合理，就用它，并存成标定（按分支归一）
            g, src = gm_, "measured from the last align"
            cal = json.loads(ALIGN_CAL.read_text()) if ALIGN_CAL.exists() else {"n": 0, "history": []}
            gk = gm_ * (-1) ** k
            m = cal["n"]
            cal["gain"] = gk if m == 0 or np.sign(cal.get("gain", gk)) != np.sign(gk) else (cal["gain"] * m + gk) / (m + 1)
            cal["n"] = m + 1
            cal["history"] = (cal.get("history", []) + [dict(time=datetime.now().isoformat(timespec="seconds"),
                                                              gain=round(gk, 2), branch=k)])[-30:]
            ALIGN_CAL.write_text(json.dumps(cal, ensure_ascii=False, indent=1))
            hist["measured"] = True
            st["align"] = hist
            save_state(st)
    if abs(e) <= ALIGN_TOL and gl >= MIN_GAP and gr >= MIN_GAP:
        return out(ok=True, aligned=True, moved=False, error_px=round(e), gap_left=round(gl), gap_right=round(gr),
                   gain=round(g, 1), gain_source=src)
    if R - L > FINGER_R - FINGER_L - 2 * MIN_GAP:
        return out(ok=False, aligned=False, error="药盒比两指间距减去两边余量还宽，挪不出两边余量（药盒是不是翻成了宽面、或者斜着？）",
                   width=round(R - L))
    if calls >= ALIGN_CALLS_MAX:
        return out(ok=False, aligned=False, error=f"已经 align {calls} 次还没对正，停下", error_px=round(e))
    lim = ALIGN_STEP_MAX if src != "initial guess (sign unknown)" else ALIGN_STEP_MAX / 2  # 符号还没标定时第一步走小一点
    step = float(np.clip(-e / g, -lim, lim))
    off = np.array(st.get("offset", [0, 0])) + step * n
    if np.linalg.norm(off) > ALIGN_TOTAL_MAX:
        return out(ok=False, aligned=False, error=f"累计要挪超过 {ALIGN_TOTAL_MAX} 个基准像素（约 3 cm），先重新 look", error_px=round(e))
    st["offset"] = off.tolist()
    st["align"] = dict(target=tkey, e=e, step=step, calls=calls + 1, branch=k)
    save_state(st)
    hover, _, xy = _target_poses(st)  # 不在手教覆盖范围里会在这里拒绝
    arm = Arm()
    try:
        p = arm.move(hover, VSLOW)
        out(ok=True, aligned=False, moved=True, error_px=round(e), gap_left=round(gl), gap_right=round(gr),
            step_ref=round(step, 1), offset=[round(v, 1) for v in off], gain=round(g, 1), gain_source=src,
            calls=calls + 1, target_ref=xy.round(1).tolist(), joints=p)
    finally:
        arm.close()


def cmd_front(_args) -> None:
    f = snap("front")
    out(ok=f is not None, image=save_img(f, "front") if f is not None else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("park", "look", "hover", "descend", "lift", "place", "state", "wrist", "front", "pick", "carry"):
        sp = sub.add_parser(name)
        sp.add_argument("--quiet", action="store_true", help="不播报")
        if name == "carry":
            sp.add_argument("--dry", action="store_true", help="空跑路线：夹爪空着、不判断夹没夹住")
    al = sub.add_parser("align")
    al.add_argument("--quiet", action="store_true")
    al.add_argument("left", type=float)
    al.add_argument("right", type=float)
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
