"""テスト用の合成音声（声らしい倍音＋ピッチ変動＋音節リズム）と単語タイムスタンプを作る。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 16000


@dataclass
class SynthSeg:
    text: str
    dur: float = 3.0
    f0_shift_st: float = 0.0   # 話者基準からの高さ（半音）
    f0_range_st: float = 2.0   # 抑揚の幅（半音）
    amp: float = 0.1
    gap_before: float = 0.5


def _voice(dur: float, base_f0: float, shift: float, rng_st: float, amp: float,
           rs: np.random.RandomState) -> np.ndarray:
    t = np.arange(int(dur * SR)) / SR
    st = shift + rng_st / 2 * np.sin(2 * np.pi * 0.8 * t + rs.rand() * 6)
    f0 = base_f0 * 2 ** (st / 12)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    sig = sum(np.sin(k * phase) / k for k in range(1, 6))
    env = 0.55 + 0.45 * np.abs(np.sin(np.pi * 4 * t))  # 音節リズム（約8音節/秒）
    fade = np.minimum(1, np.minimum(t, dur - t) / 0.03)
    return amp * sig * env * fade / 1.5


def make_talk(segs: list[SynthSeg], base_f0: float = 140.0, seed: int = 0
              ) -> tuple[np.ndarray, dict]:
    rs = np.random.RandomState(seed)
    chunks, words, cursor = [], [], 0.0
    for s in segs:
        chunks.append(np.zeros(int(s.gap_before * SR)))
        cursor += s.gap_before
        chunks.append(_voice(s.dur, base_f0, s.f0_shift_st, s.f0_range_st, s.amp, rs))
        pieces = [s.text[i:i + 3] for i in range(0, len(s.text), 3)]
        step = s.dur / len(pieces)
        for i, p in enumerate(pieces):
            words.append({"start": round(cursor + i * step, 3),
                          "end": round(cursor + (i + 1) * step - 0.02, 3), "text": p})
        cursor += s.dur
    chunks.append(np.zeros(int(0.5 * SR)))
    audio = np.concatenate(chunks).astype(np.float32)
    audio += (rs.randn(len(audio)) * 0.002).astype(np.float32)
    return audio, {"language": "ja", "words": words}


NORMAL = "今日はプロジェクトの進捗について説明します。"
OPENING = "はい、ではですね、見方を変えるという点についてお話ししていきます。"
UNSETTLED = "えー、こういう見方を、こう、型にはまって、まあ、見てみましょうという、"
EMPHASIS = "ここが一番伝えたいことで、本当に大きな変化なんです！"
HESITANT = "えーと、あのー、まあ、その部分は、えー、たぶん大丈夫かと。"

DEMO_SEGMENTS = [
    # 冒頭の決まり文句：声は張っているが熱ではない
    SynthSeg(OPENING, f0_shift_st=2.0, f0_range_st=7.0, amp=0.25),
    SynthSeg(NORMAL),
    SynthSeg("まず背景として市場の状況を整理しておきます。"),
    # 声は大きいが言葉を探している
    SynthSeg(UNSETTLED, f0_shift_st=2.5, f0_range_st=8.0, amp=0.28),
    SynthSeg("次にスケジュールについて共有します。", gap_before=0.8),
    SynthSeg(EMPHASIS, f0_shift_st=3.0, f0_range_st=9.0, amp=0.3, gap_before=1.5),
    SynthSeg("それから体制についても簡単に触れます。"),
    SynthSeg(HESITANT, f0_shift_st=-1.0, f0_range_st=0.7, amp=0.05),
    SynthSeg("最後に今後の進め方をまとめます。"),
    SynthSeg("予算は前回の計画どおりで進めています。"),
]
