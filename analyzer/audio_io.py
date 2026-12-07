"""音声ファイルの読み込み。ffmpeg経由で webm/m4a/mp3/wav などを 16kHz mono float32 に変換する。"""
from __future__ import annotations

import subprocess

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", path,
        "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
