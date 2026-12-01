#!/usr/bin/env python3
"""Score automatic wrist edges against prior human ``align L R`` entries.

It reads runtime logs and images without modifying either.  The default log is
the normal agent log; missing old images are reported but do not abort a run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import wrist_vision


ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "outputs" / "agent_runs"
FINGER_L, FINGER_R, RULER_Y, CENTER = 204, 498, 330, 351.0
GAP_OK = 40      # align 的对正判据（robot.py）：两边余量都 ≥ 40 px 就不挪
DANGER_GAP = 15  # 人工量出某边余量小于这个，就算手指可能压到盒边的危险情况


def safe(left: float, right: float) -> bool:
    """人工读数下是否安全：两边余量都至少 DANGER_GAP。"""
    return left - FINGER_L >= DANGER_GAP and FINGER_R - right >= DANGER_GAP


def auto_safe(left: float, right: float) -> bool:
    """align 会不会直接判对正、不挪（自动读数）。"""
    return left - FINGER_L >= GAP_OK and FINGER_R - right >= GAP_OK


def labels(log: Path):
    wrist: str | None = None
    for raw in log.read_text().splitlines():
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        cmd = row.get("cmd", [])
        if cmd and cmd[0] == "wrist" and row.get("raw"):
            wrist = row["raw"]
        elif cmd and cmd[0] == "align" and len(cmd) >= 3 and wrist:
            try:
                yield Path(wrist), float(cmd[1]), float(cmd[2])
            except (TypeError, ValueError):
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, default=RUNS / "log.jsonl")
    args = ap.parse_args()
    rows = list(labels(args.log))
    scored: list[dict] = []
    missing = 0
    for path, left, right in rows:
        image = cv2.imread(str(path))
        if image is None:
            missing += 1
            continue
        pred = wrist_vision.detect_edges_robust(image, ruler_y=RULER_Y)  # 和 robot.py wrist 用的同一个读法
        record = {"image": str(path), "human_left": left, "human_right": right, "prediction": pred}
        if pred.get("ok"):
            record["left_error"] = pred["left"] - left
            record["right_error"] = pred["right"] - right
            record["center_error"] = (pred["left"] + pred["right"] - left - right) / 2
            record["auto_accepts"] = auto_safe(pred["left"], pred["right"])
            record["false_auto_safe"] = record["auto_accepts"] and not safe(left, right)
        scored.append(record)

    confident = [row for row in scored if row["prediction"].get("ok")]
    edge_errors = [abs(row["left_error"]) for row in confident] + [abs(row["right_error"]) for row in confident]
    report = {
        "labels": len(rows),
        "images_scored": len(scored),
        "missing_images": missing,
        "confident": len(confident),
        "confidence_coverage": round(len(confident) / len(scored), 3) if scored else 0.0,
        "median_abs_edge_error_px": round(float(np.median(edge_errors)), 2) if edge_errors else None,
        "max_abs_edge_error_px": round(float(np.max(edge_errors)), 2) if edge_errors else None,
        "median_abs_center_error_px": round(float(np.median([abs(row["center_error"]) for row in confident])), 2) if confident else None,
        "auto_accepts_without_move": sum(bool(row.get("auto_accepts")) for row in confident),
        "false_auto_safe": sum(bool(row.get("false_auto_safe")) for row in confident),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
