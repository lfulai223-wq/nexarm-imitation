#!/usr/bin/env python3
"""第二份位置表 20 个位置的逐次对照表（2026-11-28）：ACT-102、π0.5 RTC（11-22 第二轮）、agent v1（11-26–28）、agent v2（加 align 之后）。

    $V agent/compare_eval.py            # 打印 Markdown 表，同时写 outputs/agent_eval/compare_fixed2.md
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_trials import TRIALS2  # noqa: E402

OUT = ROOT / "outputs" / "agent_eval" / "compare_fixed2.md"
MARK = {"success": "✅", "fail": "❌"}


def policy(session: str) -> dict[int, str]:
    rows = csv.DictReader((ROOT / "results" / "trials.csv").open())
    return {int(r["trial"]): r["operator_result"] for r in rows if r["session"] == session}


def agent(name: str) -> dict[int, dict]:
    p = ROOT / "outputs" / "agent_eval" / name / "results.csv"
    return {int(r["trial"]): r for r in csv.DictReader(p.open())} if p.exists() else {}


def main() -> None:
    act, rtc = policy("act102_100k_r2"), policy("pi05_12k_rtc_r2")
    v1, v2 = agent("agent_v1_fixed2"), agent("agent_v2_fixed2")
    lines = ["| # | 位置 | 朝向 | ACT-102 | π0.5 RTC | agent v1 | v1 失败在 | agent v2 | v2 尝试 / 失败在 | v2 备注 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, (pos, ori) in enumerate(TRIALS2, 1):
        a, b, c, d = act.get(i), rtc.get(i), v1.get(i), v2.get(i)
        v1s = "" if not c or c["outcome"] == "success" else c["stage"]
        if d:
            v2r = MARK[d["outcome"]]
            v2s = f'{d["attempts"]}' + ("" if d["outcome"] == "success" else f' / {d["stage"]}')
            note = d["note"].replace("|", "/")[:60]
        else:
            v2r, v2s, note = "…", "", ""
        lines.append(f"| {i} | {pos} | {ori} | {MARK.get(a, '')} | {MARK.get(b, '')} | {MARK[c['outcome']] if c else ''} | {v1s} | {v2r} | {v2s} | {note} |")

    def tot(d, key=None):
        vals = [(x[key] if key else x) for x in d.values()]
        return f"{sum(v == 'success' for v in vals)}/{len(vals)}"
    lines.append(f"| | **合计** | | **{tot(act)}** | **{tot(rtc)}** | **{tot(v1, 'outcome')}** | | **{tot(v2, 'outcome') if v2 else '0/0'}** | | |")
    text = "\n".join(lines)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("# 第二份位置表逐次对照（严格口径）\n\nACT-102、π0.5 RTC：2026-11-22 交替测；agent v1：11-26–28；agent v2：加手腕 align、原图认码之后。\n"
                   "不同日子、没有交替，只作参考。\n\n" + text + "\n")
    print(text)


if __name__ == "__main__":
    main()
