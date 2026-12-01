from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from auto_demo import CommandRunner, DemoLoop
from wrist_vision import detect_edges, detect_edges_robust, finger_edges


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def edges(left=270, right=430):
    return {"ok": True, "left": left, "right": right, "confidence": 0.9}


class DemoLoopTest(unittest.TestCase):
    def test_command_runner_forces_quiet_and_reads_last_json(self) -> None:
        completed = type("Done", (), {
            "stdout": "debug line\n{\"ok\": true, \"aligned\": true}\n",
            "stderr": "",
            "returncode": 0,
        })()
        with patch("auto_demo.subprocess.run", return_value=completed) as run:
            result = CommandRunner(Path("/tmp/robot.py"), python="python-test")("align", "--strict", 270, 430)
        self.assertEqual(result, {"ok": True, "aligned": True})
        self.assertEqual(run.call_args.args[0], ["python-test", "/tmp/robot.py", "align", "--strict", "270", "430", "--quiet"])

    def test_immediate_success_resets_window_and_commands_are_quiet_at_runner_boundary(self) -> None:
        clock = FakeClock()
        calls = []
        looks = iter([
            {"ok": True, "found": True, "reachable": True},
            {"ok": True, "found": False},
            {"ok": True, "found": False},
            {"ok": True, "found": False},
        ])

        def command(*words):
            calls.append(words)
            if words[0] == "look":
                return next(looks)
            if words[0] == "wrist":
                return {"ok": True, "auto_edges": edges()}
            if words[0] == "align":
                return {"ok": True, "aligned": True}
            if words[0] == "pick":
                return {"ok": True, "holding": True}
            if words[0] == "carry":
                return {"ok": True, "placed": True}
            return {"ok": True}

        result = DemoLoop(command, clock=clock, sleep=clock.sleep).run()
        self.assertTrue(result["ok"])
        self.assertEqual(result["successes"], 1)
        self.assertEqual([call[0] for call in calls].count("look"), 4)
        self.assertIn(("align", "--strict", 270, 430), calls)
        self.assertEqual(clock.now, 60.0)

    def test_carry_drop_is_terminal(self) -> None:
        clock = FakeClock()

        def command(*words):
            if words[0] == "look":
                return {"ok": True, "found": True, "reachable": True}
            if words[0] == "wrist":
                return {"ok": True, "auto_edges": edges()}
            if words[0] == "align":
                return {"ok": True, "aligned": True}
            if words[0] == "pick":
                return {"ok": True, "holding": True}
            if words[0] == "carry":
                return {"ok": True, "placed": False, "reason": "运输途中药盒掉了"}
            return {"ok": True}

        result = DemoLoop(command, clock=clock, sleep=clock.sleep).run()
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "carry_failed")

    def test_low_confidence_parks_then_uses_later_slots(self) -> None:
        clock = FakeClock()
        looks = iter([
            {"ok": True, "found": True, "reachable": True},
            {"ok": True, "found": False},
            {"ok": True, "found": False},
            {"ok": True, "found": False},
        ])
        calls = []

        def command(*words):
            calls.append(words)
            if words[0] == "look":
                return next(looks)
            if words[0] == "wrist":
                return {"ok": True, "auto_edges": {"ok": False, "reason": "no_stable_component"}}
            return {"ok": True}

        result = DemoLoop(command, clock=clock, sleep=clock.sleep).run()
        self.assertTrue(result["ok"])
        self.assertIn(("park",), calls)
        self.assertEqual(clock.now, 60.0)


class TrialTest(unittest.TestCase):
    def _command(self, looks, pick_holding=True):
        looks = iter(looks)

        def command(*words):
            if words[0] == "look":
                return next(looks)
            if words[0] == "wrist":
                return {"ok": True, "auto_edges": edges()}
            if words[0] == "align":
                return {"ok": True, "aligned": True}
            if words[0] == "pick":
                return {"ok": True, "holding": pick_holding}
            if words[0] == "carry":
                return {"ok": True, "placed": True}
            return {"ok": True}
        return command

    def test_success_on_second_attempt_counts_two_attempts(self) -> None:
        cmd = self._command([{"ok": True, "found": False}, {"ok": True, "found": True, "reachable": True}])
        r = DemoLoop(cmd).run_trial()
        self.assertEqual((r["placed"], r["attempts"], r["stage"]), (True, 2, "ok"))

    def test_three_soft_failures_report_last_stage(self) -> None:
        cmd = self._command([{"ok": True, "found": True, "reachable": False}] * 3)
        r = DemoLoop(cmd).run_trial()
        self.assertEqual((r["placed"], r["attempts"], r["stage"]), (False, 3, "refused"))

    def test_hard_failure_stops_immediately(self) -> None:
        cmd = self._command([{"ok": False, "error": "camera"}] * 3)
        r = DemoLoop(cmd).run_trial()
        self.assertEqual((r["placed"], r["attempts"]), (False, 1))
        self.assertTrue(r["hard"])


class WristVisionTest(unittest.TestCase):
    def test_detects_stable_blue_box_edges(self) -> None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(image, (260, 250), (430, 400), (180, 60, 20), -1)
        found = detect_edges(image, ruler_y=330, finger_left=204, finger_right=498)
        self.assertTrue(found["ok"], found)
        self.assertAlmostEqual(found["left"], 260, delta=3)
        self.assertAlmostEqual(found["right"], 430, delta=3)

    def test_rejects_empty_image(self) -> None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        found = detect_edges(image, ruler_y=330, finger_left=204, finger_right=498)
        self.assertFalse(found["ok"])

    def test_robust_uses_ruler_row_when_clear(self) -> None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(image, (260, 250), (430, 420), (180, 60, 20), -1)
        found = detect_edges_robust(image, ruler_y=330)
        self.assertTrue(found["ok"], found)
        self.assertEqual(found["row"], 330)
        self.assertAlmostEqual(found["left"], 260, delta=3)

    def test_robust_switches_row_when_ruler_row_is_shadowed(self) -> None:
        # 11-30 的失败：手臂影子压在标尺行的药盒印刷上（这里把 300–360 行涂黑），下面几行还看得到蓝色
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(image, (260, 250), (430, 420), (180, 60, 20), -1)
        cv2.rectangle(image, (0, 300), (639, 360), (20, 20, 20), -1)
        found = detect_edges_robust(image, ruler_y=330)
        self.assertTrue(found["ok"], found)
        self.assertNotEqual(found["row"], 330)
        # 换算回标尺行时保持到手指的余量：左余量 = 实际读到的左边缘 − 那一行的左指内沿
        fl_row, _ = finger_edges(found["row"])
        self.assertAlmostEqual(found["left"] - 204, found["raw_left"] - fl_row, delta=0.6)

    def test_robust_rejects_window_clamped_at_finger(self) -> None:
        # 只有一条贴着左指的蓝边：窗口会顶到手指边界，不能当成药盒边缘
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        for y in range(240, 460):
            fl, _ = finger_edges(y)
            cv2.line(image, (fl, y), (fl + 60, y), (180, 60, 20), 1)
        found = detect_edges_robust(image, ruler_y=330)
        self.assertFalse(found["ok"], found)

    def test_robust_rejects_when_no_row_is_confident(self) -> None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(image, (260, 250), (430, 420), (180, 60, 20), -1)
        cv2.rectangle(image, (0, 240), (639, 479), (20, 20, 20), -1)  # 整个手指区都在影子里
        self.assertFalse(detect_edges_robust(image, ruler_y=330)["ok"])


if __name__ == "__main__":
    unittest.main()
