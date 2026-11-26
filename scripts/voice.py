#!/usr/bin/env python3
"""语音 + 文字提示（2026-11-25）：Piper 女声朗读，同时弹桌面通知、打印到终端。

原来用 spd-say（espeak），本人觉得不清楚，换成 Piper 神经网络语音：中文用 zh_CN-huayan（女声），
英文用 en_US-lessac（女声）。Piper 装在单独的虚拟环境 ~/.local/share/piper-tts/venv（pip install piper-tts），
声音模型在 ~/.local/share/piper-tts/voices（python -m piper.download_voices）。同一句话合成一次后缓存成 wav，再说就直接放。
Piper 不可用时退回 spd-say，通知照弹。

    from voice import say
    say("把药盒放在上边中间，横放")

    python scripts/voice.py "测试一下"    # 直接试听
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

PIPER_HOME = Path.home() / ".local" / "share" / "piper-tts"
PIPER = PIPER_HOME / "venv" / "bin" / "piper"
VOICES = {"zh": PIPER_HOME / "voices" / "zh_CN-huayan-medium.onnx",
          "en": PIPER_HOME / "voices" / "en_US-lessac-medium.onnx"}
CACHE = PIPER_HOME / "cache"
HAN = re.compile(r"[一-鿿]")


def _wav(text: str) -> Path | None:
    model = VOICES["zh" if HAN.search(text) else "en"]
    if not (PIPER.exists() and model.exists()):
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{hashlib.sha1((model.name + text).encode()).hexdigest()[:16]}.wav"
    if not out.exists():
        r = subprocess.run([str(PIPER), "-m", str(model), "-f", str(out)], input=text.encode(),
                           capture_output=True, check=False)
        if r.returncode != 0 or not out.exists():
            return None
    return out


def notify(text: str) -> None:
    subprocess.run(["notify-send", "-u", "critical", "-t", "8000", "机械臂", text], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def say(text: str, quiet: bool = False) -> None:
    """打印、弹通知、朗读（朗读完才返回）。quiet 时只打印和弹通知。"""
    print(f"[voice] {text}", flush=True)
    notify(text)
    if quiet:
        return
    wav = _wav(text)
    if wav is not None:
        subprocess.run(["aplay", "-q", str(wav)], check=False)
    else:
        subprocess.run(["spd-say", "--wait", text], check=False)


if __name__ == "__main__":
    say(" ".join(sys.argv[1:]) or "语音测试：这是新的提示声音。")
