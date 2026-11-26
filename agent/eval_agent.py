#!/usr/bin/env python3
"""agent 方案的成功率测试（2026-11-26）：报摆放位置、等操作者按键、记结果。不碰机械臂。

一次试抓的顺序（Claude 按 agent/CLAUDE.md 跑流程，这个工具只管人这一侧）：
    ./r park                                   # 手臂先让开
    $V agent/eval_agent.py next --name X       # 语音报第 N 个位置，操作者摆好按 →（Esc 退出）
    ……Claude 按流程跑 park → look → … → place → look，最多 3 次尝试……
    $V agent/eval_agent.py result --name X --attempts A --stage S --note "…"
                                               # 语音请操作者看收纳盒：放进按 S，没放进按 F
结果追加到 outputs/agent_eval/X/results.csv，下一次 next 自动接着编号。位置用第二份位置表（和第二轮 ACT-102、π0.5 RTC 同一组）。

判定（本人 2026-11-26 定，严格）：药盒最后在收纳盒里、中途没有人碰过、agent 也没停下来问人，才算成功；
agent 按流程自己重试（最多 3 次尝试）算数；覆盖范围检查拒绝、agent 停下问人、有人伸手，都算失败。
会动的命令每条点确认不算帮忙。

    V=~/nexarm-teleop-latency/vendor-nexarm/finsh/.venv/bin/python
    $V agent/eval_agent.py selftest     # 不等按键，用假按键走一遍，核对 CSV
"""

from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_trials import TRIALS2  # noqa: E402
from voice import say  # noqa: E402

BASE = ROOT / "outputs" / "agent_eval"
FIELDS = ["trial", "position", "orientation", "outcome", "attempts", "stage", "note", "start", "end", "seconds"]
WAIT_S = 540  # 等按键最多 9 分钟就退出（Bash 命令有 10 分钟上限），再调一次接着等
STAGES = ("ok", "refused", "not_found", "wrist_check", "grip", "lift", "place", "stopped", "hand", "other")


def wait_key(allowed: dict[str, str], fake: list[str] | None = None) -> str | None:
    """等操作者按 allowed 里的键，返回对应的值；超时返回 None。"""
    if fake is not None:
        while fake:
            k = fake.pop(0)
            if k in allowed:
                return allowed[k]
        return None
    from pynput import keyboard

    q: queue.Queue[str] = queue.Queue()

    def on_press(key):
        name = key.name if isinstance(key, keyboard.Key) else getattr(key, "char", None)
        if name:
            q.put(name.lower())

    with keyboard.Listener(on_press=on_press):
        deadline = time.monotonic() + WAIT_S
        while time.monotonic() < deadline:
            try:
                k = q.get(timeout=0.2)
            except queue.Empty:
                continue
            if k in allowed:
                return allowed[k]
    return None


def rows(d: Path) -> list[dict]:
    p = d / "results.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def out(**kw) -> None:
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def cmd_next(name: str, base: Path = BASE, quiet: bool = False, fake: list[str] | None = None) -> None:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    n = len(rows(d)) + 1
    if n > len(TRIALS2):
        return out(ok=True, done=True, trials=n - 1)
    pos, ori = TRIALS2[n - 1]
    say(f"第 {n} 次：{pos}，{ori}。摆好以后按右方向键。", quiet=quiet)
    k = wait_key({"right": "go", "esc": "quit"}, fake)
    if k is None:
        return out(ok=True, trial=n, waiting=True, hint="超时没按键，再调一次 next")
    if k == "quit":
        return out(ok=True, trial=n, quit=True)
    (d / "pending.json").write_text(json.dumps({"trial": n, "start": datetime.now().isoformat(timespec="seconds"),
                                                "t0": time.time()}))
    say("开始。手离开，等它停下。", quiet=quiet)
    out(ok=True, trial=n, position=pos, orientation=ori, start=True)


def cmd_result(name: str, attempts: int, stage: str, note: str, base: Path = BASE, quiet: bool = False,
               fake: list[str] | None = None) -> None:
    d = base / name
    pend = d / "pending.json"
    if not pend.exists():
        return out(ok=False, error="没有进行中的试抓，先 next")
    p = json.loads(pend.read_text())
    n = p["trial"]
    if n != len(rows(d)) + 1:
        return out(ok=False, error=f"pending 是第 {n} 次，但 CSV 已有 {len(rows(d))} 行")
    if "end" not in p:  # 结束时间按第一次调 result 算（等按键超时再调一次时不变）
        p.update(end=datetime.now().isoformat(timespec="seconds"), secs=round(time.time() - p["t0"]))
        pend.write_text(json.dumps(p))
    end, secs = p["end"], p["secs"]
    say(f"第 {n} 次结束。请看收纳盒：放进去了按 S，没放进、或者有人碰过药盒按 F。", quiet=quiet)
    k = wait_key({"s": "success", "f": "fail"}, fake)
    if k is None:
        return out(ok=True, trial=n, waiting=True, hint="超时没按键，再调一次 result（时间按第一次调用算）")
    if k == "success" and stage != "ok":
        # 判定是严格的：agent 停下问过人或被拒绝，药盒就算后来进了盒子也是失败
        say("这次 agent 停下过，按规则记失败。", quiet=quiet)
        k = "fail"
        note = (note + "；" if note else "") + "操作者按了 S，但 agent 停下过，按严格判定记失败"
    pos, ori = TRIALS2[n - 1]
    new = not (d / "results.csv").exists()
    with (d / "results.csv").open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(trial=n, position=pos, orientation=ori, outcome=k, attempts=attempts, stage=stage,
                        note=note, start=p["start"], end=end, seconds=secs))
    pend.unlink()
    r = rows(d)
    wins = sum(x["outcome"] == "success" for x in r)
    say(f"记下了，{'成功' if k == 'success' else '失败'}。目前 {wins} / {len(r)}。", quiet=quiet)
    out(ok=True, trial=n, outcome=k, total=f"{wins}/{len(r)}")


def selftest() -> None:
    with tempfile.TemporaryDirectory() as t:
        b = Path(t)
        cmd_next("x", b, True, ["a", "right"])
        cmd_result("x", 1, "ok", "", b, True, ["q", "s"])
        cmd_next("x", b, True, ["right"])
        cmd_result("x", 0, "refused", "不在覆盖范围", b, True, ["s"])  # 操作者按 S 也要记失败
        cmd_next("x", b, True, ["right"])
        cmd_result("x", 2, "ok", "第 1 次没夹住", b, True, ["f"])
        cmd_next("x", b, True, ["esc"])
        r = rows(b / "x")
        assert [x["outcome"] for x in r] == ["success", "fail", "fail"], r
        assert [(x["position"], x["orientation"]) for x in r] == TRIALS2[:3]
        assert "严格判定" in r[1]["note"] and not (b / "x" / "pending.json").exists()
        cmd_next("x", b, True, ["right"])
        assert json.loads((b / "x" / "pending.json").read_text())["trial"] == 4
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["next", "result", "selftest"])
    ap.add_argument("--name", default="agent_v1_fixed2")
    ap.add_argument("--attempts", type=int, default=1, help="agent 一共尝试了几次（0 = 没抓就停了）")
    ap.add_argument("--stage", choices=STAGES, default="ok", help="ok = 没停下；其余是在哪一步停下或失败")
    ap.add_argument("--note", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.action == "selftest":
        return selftest()
    if a.action == "next":
        return cmd_next(a.name, quiet=a.quiet)
    cmd_result(a.name, a.attempts, a.stage, a.note, quiet=a.quiet)


if __name__ == "__main__":
    main()
