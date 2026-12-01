#!/usr/bin/env python3
"""Fit the hover pre-correction from logged align runs (2026-11-30).

Each `look` that found a box is paired with the first `align` after it. The first align reading tells how far the
gripper still had to move across the box (perpendicular to its long axis, in reference px) from where `hover` put it.
Add any pre-correction that `look` already applied, and you have the correction the box really needed. Fit that
needed correction as a ridge-regularised linear function of the box centre (x, y) and write
`calibration/hover_bias.json`. `look` then applies the prediction, clipped to ±FF_MAX, so `hover` starts closer.

Why it is systematic: the 20 taught grasps were recorded with the white-only box detection, and the current detection
also counts blue and red, which shifts the measured centre. Only runs with the current vision code count (default
start 2026-11-28 23:40).

    V=~/nexarm-teleop-latency/vendor-nexarm/finsh/.venv/bin/python
    $V agent/fit_hover_bias.py             # print leave-one-out numbers, write calibration/hover_bias.json
    $V agent/fit_hover_bias.py --dry-run   # print only
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))
LOG = ROOT / "outputs" / "agent_runs" / "log.jsonl"
OUT = ROOT / "agent" / "calibration" / "hover_bias.json"
X0, Y0, SX, SY = 310.0, 200.0, 60.0, 50.0  # same feature scaling as grasp_map
RIDGE = 0.5


def features(x: float, y: float) -> np.ndarray:
    return np.array([1.0, (x - X0) / SX, (y - Y0) / SY])


def gather(since: str, gain: float) -> np.ndarray:
    """Rows: x, y, angle, needed correction (reference px along the box's short axis, same sign convention as align)."""
    sys.argv = sys.argv[:1]
    import robot  # noqa: E402  (imports the driver; no hardware is opened)

    rows, look, waiting = [], None, False
    for line in LOG.open():
        x = json.loads(line)
        if x.get("time", "") < since:
            continue
        cmd = (x.get("cmd") or [None])[0]
        if cmd == "look" and x.get("found"):
            look, waiting = x, True
            continue
        if cmd == "align" and waiting and look is not None and "error_px" in x:
            waiting = False
            st = dict(target=dict(center_ref=look["center_ref"], angle_ref=look["angle_deg"]), offset=[0, 0])
            try:
                hover, _, _ = robot._target_poses(st)
            except SystemExit:
                continue
            g = gain * (-1) ** robot._branch(st, hover)
            needed = -x["error_px"] / g + float(look.get("feedforward_ref", 0.0))
            rows.append((*look["center_ref"], look["angle_deg"], needed))
    return np.array(rows, float)


def fit(rows: np.ndarray) -> np.ndarray:
    X = np.array([features(r[0], r[1]) for r in rows])
    return np.linalg.solve(X.T @ X + RIDGE * np.eye(3), X.T @ rows[:, 3])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-11-28T23:40")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    gain = json.loads((ROOT / "agent" / "calibration" / "wrist_align.json").read_text())["gain"]
    rows = gather(a.since, gain)
    y = rows[:, 3]
    loo = []
    for i in range(len(rows)):
        m = np.ones(len(rows), bool)
        m[i] = False
        loo.append(y[i] - features(rows[i, 0], rows[i, 1]) @ fit(rows[m]))
    loo = np.abs(np.array(loo))
    w = fit(rows)
    tol = 7 / abs(gain)  # demo's 7 px centre tolerance, in reference px
    summary = dict(
        coef=[round(float(v), 3) for v in w], x0=X0, y0=Y0, sx=SX, sy=SY, n=int(len(rows)), since=a.since,
        median_abs_before=round(float(np.median(np.abs(y))), 2), median_abs_loo_after=round(float(np.median(loo)), 2),
        within_tol_before=round(float(np.mean(np.abs(y) <= tol)), 2), within_tol_loo_after=round(float(np.mean(loo <= tol)), 2),
        fitted=datetime.now().isoformat(timespec="seconds"),
    )
    print(json.dumps(summary, ensure_ascii=False))
    if not a.dry_run:
        OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
