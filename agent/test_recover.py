"""recover / park / demo 启动的单元测试：用假串口，不碰真机。

    $V -m unittest discover -s agent -p 'test_*.py' -v
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.argv = sys.argv[:1]
import numpy as np  # noqa: E402

import robot  # noqa: E402

REST_TODAY = [2040, 1614, 1500, 1907, 2060, 1195]  # 2026-11-30 实测的上电初始姿态


class FakePort:
    """最简单的从臂：读数 = 最后写下的指令（夹爪按 gripper 给定）。"""

    pose = list(REST_TODAY)
    writes: list[list[int]] = []

    def __init__(self, *_a) -> None:
        pass

    def open(self) -> None: ...
    def enter_bridge_mode(self) -> None: ...
    def set_motion_params(self, *_a) -> None: ...
    def set_torque(self, *_a) -> None: ...
    def send(self, *_a) -> None: ...
    def close(self) -> None: ...

    def write_positions(self, c) -> None:
        FakePort.pose = list(c)
        FakePort.writes.append(list(c))

    def read_positions(self, timeout_s=0.1):
        return types.SimpleNamespace(positions=list(FakePort.pose))


class RecoverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.patches = [
            patch.object(robot, "NexArmPort", FakePort),
            patch.object(robot, "STATE", self.tmp / "state.json"),
            patch.object(robot, "LOG", self.tmp / "log.jsonl"),
            patch.object(robot, "RUNS", self.tmp),
            patch.object(robot.time, "sleep", lambda _s: None),
        ]
        for p in self.patches:
            p.start()
        FakePort.writes = []

    def tearDown(self) -> None:
        for p in self.patches:
            p.stop()

    def run_cmd(self, name: str) -> dict:
        buf = io.StringIO()
        with redirect_stdout(buf):
            getattr(robot, f"cmd_{name}")(types.SimpleNamespace())
        return json.loads(buf.getvalue().strip().splitlines()[-1])

    def moves(self) -> np.ndarray:
        """Arm() 初始化时会把当前姿态写一次（不动），去掉开头和当前姿态相同的写入。"""
        w = np.array(FakePort.writes, float)
        start = w[0]
        k = 0
        while k < len(w) and np.abs(w[k, :5] - start[:5]).max() < 1:
            k += 1
        return w[k:]

    def test_classify_known_and_unknown_poses(self) -> None:
        self.assertEqual(robot.classify_pose(REST_TODAY)[0], "table")
        self.assertEqual(robot.classify_pose([1720, 1814, 2240, 2827, 1524, 1202])[0], "park")
        self.assertEqual(robot.classify_pose([*robot.RELEASE, 1500, 1200])[0], "bin")
        self.assertIsNone(robot.classify_pose([1600, 1450, 2700, 2000, 2048, 1200])[0])

    def test_recover_from_rest_pose_rises_first_then_parks(self) -> None:
        FakePort.pose = list(REST_TODAY)
        robot.save_state({"phase": "park"})  # 过时的记录：断电前是 park
        r = self.run_cmd("recover")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["recovered_from"], "table")
        m = self.moves()
        # 第一段沿 UP（肩、腕俯仰增大，底座基本不动）：前 15 个周期底座变化很小，肩和腕俯仰都在增大
        first = m[:15]
        self.assertLess(np.abs(first[:, 0] - REST_TODAY[0]).max(), 5)
        self.assertTrue(np.all(np.diff(first[:, 1]) >= 0) and first[-1, 1] > REST_TODAY[1])
        self.assertTrue(np.all(np.diff(first[:, 3]) >= 0) and first[-1, 3] > REST_TODAY[3])
        # 最高点（肩）至少到原地抬高 CLEAR·UP 附近，最后停在 PARK
        self.assertGreater(m[:, 1].max(), REST_TODAY[1] + 0.9 * robot.CLEAR * robot.UP[1])
        self.assertLess(np.abs(m[-1, :5] - np.array(robot.PARK[:5])).max(), 3)
        self.assertEqual(robot.load_state()["phase"], "park")

    def test_recover_refuses_unknown_pose_without_moving(self) -> None:
        FakePort.pose = [1600, 1450, 2700, 2000, 2048, 1200]
        r = self.run_cmd("recover")
        self.assertFalse(r["ok"])
        self.assertEqual(len(self.moves()), 0)

    def test_recover_refuses_closed_gripper_without_moving(self) -> None:
        FakePort.pose = [*REST_TODAY[:5], 1830]
        r = self.run_cmd("recover")
        self.assertFalse(r["ok"])
        self.assertEqual(len(self.moves()), 0)

    def test_park_with_stale_phase_uses_measured_pose(self) -> None:
        FakePort.pose = list(REST_TODAY)
        robot.save_state({"phase": "park"})
        r = self.run_cmd("park")
        self.assertTrue(r["ok"], r)
        m = self.moves()
        self.assertTrue(np.all(np.diff(m[:15, 1]) >= 0) and m[14, 1] > REST_TODAY[1])  # 先抬，不是直接插值
        self.assertLess(np.abs(m[-1, :5] - np.array(robot.PARK[:5])).max(), 3)

    def test_park_refuses_unknown_pose_with_stale_phase(self) -> None:
        FakePort.pose = [1600, 1450, 2700, 2000, 2048, 1200]
        robot.save_state({"phase": "park"})
        r = self.run_cmd("park")
        self.assertFalse(r["ok"])
        self.assertEqual(len(self.moves()), 0)

    def _two_aligns(self, strict: bool) -> dict:
        """在上方连做两次 align：第一次挪一步，第二次用两次偏差之差实测增益。返回调用后的标定文件内容。"""
        cal = self.tmp / "wrist_align.json"
        cal.write_text(json.dumps({"n": 20, "gain": 5.411, "history": []}))
        with patch.object(robot, "ALIGN_CAL", cal):
            st = {"target": {"center_ref": [320.0, 210.0], "angle_ref": 20.0}, "offset": [0.0, 0.0], "phase": "hover"}
            hover, _, _ = robot._target_poses(st)
            FakePort.pose = list(hover)
            robot.save_state(st)
            args = types.SimpleNamespace(left=300.0, right=470.0, strict=strict)  # 偏右 34 px
            buf = io.StringIO()
            with redirect_stdout(buf):
                robot.cmd_align(args)
                robot.cmd_align(types.SimpleNamespace(left=280.0, right=450.0, strict=strict))  # 挪完还偏 14 px
            outs = [json.loads(l) for l in buf.getvalue().strip().splitlines()]
            self.assertTrue(outs[0]["moved"])  # 右边余量 28 < 35：要挪
            self.assertTrue(outs[-1]["aligned"])  # 余量 76 / 48 都 ≥ 35：对正，不再挪
            self.assertEqual(outs[-1]["gain_source"], "calibration (20 measurements)")  # 有标定时挪动只用标定增益
            self.assertIsNotNone(outs[-1]["measured_gain"])  # 实测值照样算出来、报出来
            return json.loads(cal.read_text())

    def test_strict_align_does_not_write_calibration(self) -> None:
        c = self._two_aligns(strict=True)
        self.assertEqual((c["n"], c["gain"]), (20, 5.411))

    def test_manual_align_still_updates_calibration(self) -> None:
        c = self._two_aligns(strict=False)
        self.assertEqual(c["n"], 21)

    def test_feedforward_off_without_file_clipped_and_inside_coverage(self) -> None:
        gm = robot.GraspMap(robot.load())
        with patch.object(robot, "HOVER_BIAS", self.tmp / "none.json"):
            self.assertEqual(robot.hover_feedforward([320, 210], 20, gm), 0.0)
        bias = self.tmp / "hover_bias.json"
        with patch.object(robot, "HOVER_BIAS", bias):
            bias.write_text(json.dumps({"coef": [50.0, 0, 0], "x0": 310, "y0": 200, "sx": 60, "sy": 50}))
            self.assertEqual(robot.hover_feedforward([320, 210], 20, gm), robot.FF_MAX)  # 夹到 ±FF_MAX
            bias.write_text(json.dumps({"coef": [-2.5, 0, 0], "x0": 310, "y0": 200, "sx": 60, "sy": 50}))
            self.assertAlmostEqual(robot.hover_feedforward([320, 210], 20, gm), -2.5)
            # 挪完会出手教覆盖范围：不预校正
            edge = [float(gm.hi[0]) + 9.0, 210.0]
            bias.write_text(json.dumps({"coef": [6.0, 0, 0], "x0": 310, "y0": 200, "sx": 60, "sy": 50}))
            self.assertEqual(robot.hover_feedforward(edge, -90, gm), 0.0)  # 角度 −90°：短边方向 n = (1, 0)，往 x 外挪

    def test_calibrated_step_cap_is_12_uncalibrated_is_4(self) -> None:
        for cal_exists, expected in ((True, robot.ALIGN_STEP_MAX), (False, robot.ALIGN_STEP_UNCAL)):
            cal = self.tmp / f"cal_{cal_exists}.json"
            if cal_exists:
                cal.write_text(json.dumps({"n": 20, "gain": 5.411, "history": []}))
            with patch.object(robot, "ALIGN_CAL", cal):
                st = {"target": {"center_ref": [320.0, 210.0], "angle_ref": 20.0}, "offset": [0.0, 0.0], "phase": "hover"}
                hover, _, _ = robot._target_poses(st)
                FakePort.pose = list(hover)
                robot.save_state(st)
                buf = io.StringIO()
                with redirect_stdout(buf):  # 偏 −100 px：远超一步能纠的量，看步长被夹到多少
                    robot.cmd_align(types.SimpleNamespace(left=200.0, right=302.0, strict=True))
                r = json.loads(buf.getvalue().strip().splitlines()[-1])
                self.assertAlmostEqual(abs(r["step_ref"]), expected, places=1)

    def test_off_centre_box_with_enough_gaps_is_accepted_without_moving(self) -> None:
        """11-30 那次 4 次 align：第一张读数 247 / 412（偏 −22，余量 43 / 86），按新判据直接对正。"""
        cal = self.tmp / "cal.json"
        cal.write_text(json.dumps({"n": 20, "gain": 5.411, "history": []}))
        with patch.object(robot, "ALIGN_CAL", cal):
            st = {"target": {"center_ref": [354.7, 184.6], "angle_ref": 42.0}, "offset": [0.0, 0.0], "phase": "hover"}
            hover, _, _ = robot._target_poses(st)
            FakePort.pose = list(hover)
            robot.save_state(st)
            buf = io.StringIO()
            with redirect_stdout(buf):
                robot.cmd_align(types.SimpleNamespace(left=247.0, right=412.0, strict=True))
            r = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertTrue(r["aligned"])
        self.assertFalse(r["moved"])
        self.assertEqual(FakePort.writes, [])  # 连串口都没打开

    def test_gap_below_threshold_moves(self) -> None:
        cal = self.tmp / "cal.json"
        cal.write_text(json.dumps({"n": 20, "gain": 5.411, "history": []}))
        with patch.object(robot, "ALIGN_CAL", cal):
            st = {"target": {"center_ref": [320.0, 210.0], "angle_ref": 20.0}, "offset": [0.0, 0.0], "phase": "hover"}
            hover, _, _ = robot._target_poses(st)
            FakePort.pose = list(hover)
            robot.save_state(st)
            buf = io.StringIO()
            with redirect_stdout(buf):  # 右边余量 498 − 468 = 30 < 35
                robot.cmd_align(types.SimpleNamespace(left=300.0, right=468.0, strict=True))
            r = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertTrue(r["moved"])

    def test_demo_recovers_before_scanning_and_stops_if_recover_fails(self) -> None:
        calls = []

        def fake_runner(*words):
            calls.append(words[0])
            if words[0] == "state":
                return {"ok": True, "joints": REST_TODAY, "gripper_open": True}
            if words[0] == "recover":
                return {"ok": False, "error": "认不出"}
            raise AssertionError(f"recover 失败后不应再调用 {words}")

        with patch.object(robot.auto_demo, "CommandRunner", lambda *_a, **_k: fake_runner):
            r = self.run_cmd("demo")
        self.assertFalse(r["ok"])
        self.assertEqual(calls, ["state", "recover"])

    def test_demo_starts_loop_after_successful_recover(self) -> None:
        calls = []

        def fake_runner(*words):
            calls.append(words[0])
            if words[0] == "state":
                return {"ok": True, "joints": REST_TODAY, "gripper_open": True}
            if words[0] == "recover":
                return {"ok": True, "at": "park"}
            return {"ok": True}

        class FakeLoop:
            def __init__(self, runner, emit=None) -> None:
                self.runner = runner

            def run(self):
                calls.append("loop")
                return {"ok": True, "stopped": True, "reason": "test", "successes": 0}

        with patch.object(robot.auto_demo, "CommandRunner", lambda *_a, **_k: fake_runner), \
                patch.object(robot.auto_demo, "DemoLoop", FakeLoop):
            r = self.run_cmd("demo")
        self.assertTrue(r["demo"])
        self.assertEqual(calls, ["state", "recover", "loop"])


if __name__ == "__main__":
    unittest.main()
