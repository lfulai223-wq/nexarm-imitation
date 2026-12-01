"""Timed, unattended pick-and-place orchestration.

This module deliberately contains no servo or camera access.  It invokes the
existing ``robot.py`` command interface one command at a time, so the normal
joint limits, phase checks, hold monitor, and Ctrl+C behaviour stay in force.
Keeping the scheduler here also makes its time logic unit-testable without
hardware.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


SCAN_SECONDS = (3.0, 30.0, 60.0)


@dataclass
class CommandRunner:
    """Run one existing robot command and return its final JSON object."""

    script: Path
    python: str = sys.executable
    timeout_s: float = 120.0

    def __call__(self, *words: object) -> dict[str, Any]:
        command = [self.python, str(self.script), *(str(word) for word in words), "--quiet"]
        try:
            done = subprocess.run(
                command,
                cwd=str(self.script.parent),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"命令超时（{self.timeout_s:.0f} 秒）", "command": list(words)}

        result = None
        for line in reversed(done.stdout.splitlines()):
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                result = parsed
                break
        if result is None:
            return {
                "ok": False,
                "error": "命令没有返回 JSON",
                "command": list(words),
                "returncode": done.returncode,
                "stderr": done.stderr.strip()[-500:],
            }
        if done.returncode:
            result = dict(result)
            result["ok"] = False
            result.setdefault("error", f"命令退出码 {done.returncode}")
            result["stderr"] = done.stderr.strip()[-500:]
        return result


class DemoLoop:
    """Run immediate detection, then 3/30/60-second windows after success."""

    def __init__(
        self,
        command: Callable[..., dict[str, Any]],
        emit: Callable[[dict[str, Any]], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        scan_seconds: tuple[float, ...] = SCAN_SECONDS,
    ) -> None:
        self.command = command
        self.emit = emit or (lambda _event: None)
        self.clock = clock
        self.sleep = sleep
        self.scan_seconds = scan_seconds

    def _event(self, event: str, **detail: Any) -> None:
        self.emit({"event": event, **detail})

    def _wait_until(self, deadline: float) -> None:
        # Short sleeps make Ctrl+C responsive while the arm is parked.
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                return
            self.sleep(min(remaining, 0.2))

    def _park_after_soft_failure(self, why: str, **detail: Any) -> tuple[str, dict[str, Any]]:
        parked = self.command("park")
        if not parked.get("ok"):
            self._event("hard_failure", reason="park_failed", source=why, result=parked)
            return "hard", {"reason": "park_failed", "source": why, "result": parked}
        self._event("soft_failure", reason=why, **detail)
        return "soft", {"reason": why, **detail}

    def _align(self) -> tuple[str, dict[str, Any]]:
        for attempt in range(1, 5):
            wrist = self.command("wrist")
            if not wrist.get("ok"):
                self._event("hard_failure", reason="wrist_failed", result=wrist)
                return "hard", {"reason": "wrist_failed", "result": wrist}
            edges = wrist.get("auto_edges")
            self._event("wrist_edges", attempt=attempt, image=wrist.get("auto_image"), edges=edges)
            if not isinstance(edges, dict) or not edges.get("ok"):
                return self._park_after_soft_failure("wrist_low_confidence", image=wrist.get("raw"), edges=edges)

            # ``--strict`` marks automatic readings: align uses them for this box
            # only and never writes the global gain calibration.  Acceptance is
            # the same gap rule as for human readings (both gaps >= GAP_OK).
            aligned = self.command("align", "--strict", edges["left"], edges["right"])
            if not aligned.get("ok"):
                # This is a geometric refusal (wide/uncentred box), not a reason to
                # keep the arm hovering above an object until the next scan.
                return self._park_after_soft_failure("align_refused", result=aligned)
            self._event("align", attempt=attempt, result=aligned)
            if aligned.get("aligned"):
                return "ready", {"align_calls": attempt}
            if not aligned.get("moved"):
                return self._park_after_soft_failure("align_no_progress", result=aligned)
        return self._park_after_soft_failure("align_limit")

    def _attempt(self, slot: str) -> tuple[str, dict[str, Any]]:
        self._event("scan", slot=slot)
        look = self.command("look")
        if not look.get("ok"):
            self._event("hard_failure", reason="look_failed", result=look)
            return "hard", {"reason": "look_failed", "result": look}
        if not look.get("found"):
            self._event("no_box", slot=slot, image=look.get("image"))
            return "soft", {"reason": "no_box", "image": look.get("image")}
        if not look.get("reachable"):
            self._event("unreachable", slot=slot, image=look.get("image"), target=look.get("center_ref"))
            return "soft", {"reason": "unreachable", "image": look.get("image")}

        hover = self.command("hover")
        if not hover.get("ok"):
            self._event("hard_failure", reason="hover_failed", result=hover)
            return "hard", {"reason": "hover_failed", "result": hover}
        aligned, detail = self._align()
        if aligned != "ready":
            return aligned, detail

        pick = self.command("pick")
        if not pick.get("ok"):
            self._event("hard_failure", reason="pick_failed", result=pick)
            return "hard", {"reason": "pick_failed", "result": pick}
        if not pick.get("holding"):
            return self._park_after_soft_failure("empty_grasp", result=pick)

        carry = self.command("carry")
        if not carry.get("ok") or not carry.get("placed"):
            # A monitored drop leaves the object's position unknown.  Never start
            # another autonomous motion until the operator has cleared the table.
            self._event("hard_failure", reason="carry_failed", result=carry)
            return "hard", {"reason": "carry_failed", "result": carry}
        self._event("placed", slot=slot, carry=carry)
        return "success", {"carry": carry, "align": detail}

    # 评测用（2026-12-01）：一次试抓 = 最多 max_attempts 次尝试，和 v1、v2 的规则一样（agent 自己重试算数）；
    # 软失败（没找到、够不着、读尺不准、对正被拒、夹空）后立刻再试，硬失败（掉落、相机 / 串口错误）立刻停。
    STAGE = {"no_box": "not_found", "unreachable": "refused", "wrist_low_confidence": "wrist_check",
             "align_refused": "wrist_check", "align_no_progress": "wrist_check", "align_limit": "wrist_check",
             "empty_grasp": "grip", "carry_failed": "place"}

    def run_trial(self, max_attempts: int = 3) -> dict[str, Any]:
        reasons = []
        try:
            for k in range(1, max_attempts + 1):
                outcome, detail = self._attempt(f"trial_attempt_{k}")
                if outcome == "success":
                    return {"ok": True, "placed": True, "attempts": k, "stage": "ok", "reasons": reasons}
                reasons.append(detail["reason"])
                if outcome == "hard":
                    return {"ok": True, "placed": False, "attempts": k, "stage": self.STAGE.get(detail["reason"], "other"),
                            "reasons": reasons, "hard": True}
            return {"ok": True, "placed": False, "attempts": max_attempts,
                    "stage": self.STAGE.get(reasons[-1], "other"), "reasons": reasons}
        except KeyboardInterrupt:
            self._event("stopped", reason="interrupted")
            return {"ok": False, "placed": False, "stage": "stopped", "reasons": reasons + ["interrupted"]}

    def run(self) -> dict[str, Any]:
        """Run until a hard fault, Ctrl+C, or a window has no successful pick."""
        successes = 0
        try:
            # The initial scan makes a box already on the table react immediately.
            outcome, detail = self._attempt("initial")
            if outcome == "hard":
                return {"ok": False, "stopped": True, "reason": detail["reason"], "successes": successes}
            if outcome == "success":
                successes += 1
                self._event("window_started", after_successes=successes)
            else:
                self._event("window_started", after_successes=successes, initial=detail["reason"])

            while True:
                window_start = self.clock()
                last_soft: dict[str, Any] | None = None
                for seconds in self.scan_seconds:
                    self._wait_until(window_start + seconds)
                    outcome, detail = self._attempt(f"{int(seconds)}s")
                    if outcome == "hard":
                        return {"ok": False, "stopped": True, "reason": detail["reason"], "successes": successes}
                    if outcome == "success":
                        successes += 1
                        self._event("window_started", after_successes=successes)
                        break
                    last_soft = detail
                else:
                    self._event("stopped", reason="no_success_in_window", last=last_soft)
                    return {
                        "ok": True,
                        "stopped": True,
                        "reason": "no_success_in_window",
                        "successes": successes,
                        "last": last_soft,
                    }
        except KeyboardInterrupt:
            # Child motion commands hold their current position on Ctrl+C.  Do not
            # issue a compensating move here: the operator has explicitly stopped it.
            self._event("stopped", reason="interrupted")
            return {"ok": False, "stopped": True, "reason": "interrupted", "successes": successes}
