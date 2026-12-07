"""セグメントごとの音響特徴量（抑揚・声の高さ・音量・話速・間・フィラー）を算出する。"""
from __future__ import annotations

import numpy as np
import parselmouth

from models import Features, Segment
from segmenter import count_fillers, count_restarts, strip_for_rate

HOP_SEC = 0.01


class ProsodyTracks:
    """音声全体のF0とRMSを一度だけ計算し、セグメントごとに切り出す。"""

    def __init__(self, audio: np.ndarray, sr: int, pitch_floor: float = 70.0,
                 pitch_ceiling: float = 500.0):
        snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch(time_step=HOP_SEC, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
        self.f0 = pitch.selected_array["frequency"]  # 無声は0
        self.f0_times = pitch.xs()

        voiced = self.f0[self.f0 > 0]
        self.f0_median = float(np.median(voiced)) if voiced.size else 0.0

        frame = int(0.025 * sr)
        hop = int(HOP_SEC * sr)
        n = max(0, 1 + (len(audio) - frame) // hop)
        if n:
            idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
            rms = np.sqrt(np.mean(audio[idx] ** 2, axis=1))
        else:
            rms = np.zeros(0)
        self.db = 20 * np.log10(rms + 1e-10)
        self.db_times = (np.arange(n) * hop + frame / 2) / sr
        # 発話フレーム判定のしきい値（ノイズフロアと最大音量の両方から決める）
        if n:
            self.active_db = max(np.percentile(self.db, 10) + 6, np.percentile(self.db, 95) - 40)
        else:
            self.active_db = 0.0

    def _slice(self, times: np.ndarray, values: np.ndarray, start: float, end: float) -> np.ndarray:
        return values[(times >= start) & (times < end)]

    def pitch_stats(self, start: float, end: float) -> tuple[float, float, float]:
        """(抑揚[半音], 高さ[半音], 有声率) を返す。"""
        f0 = self._slice(self.f0_times, self.f0, start, end)
        if f0.size == 0 or self.f0_median <= 0:
            return 0.0, 0.0, 0.0
        voiced = f0[f0 > 0]
        ratio = voiced.size / f0.size
        if voiced.size < 5:
            return 0.0, 0.0, ratio
        st = 12 * np.log2(voiced / self.f0_median)
        return float(np.percentile(st, 90) - np.percentile(st, 10)), float(np.median(st)), ratio

    def loudness(self, start: float, end: float) -> float:
        db = self._slice(self.db_times, self.db, start, end)
        if db.size == 0:
            return float(self.active_db)
        active = db[db > self.active_db]
        return float(np.mean(active if active.size else db))


def _speaking_time(seg: Segment, gap_threshold: float = 0.3) -> float:
    """セグメント長から、単語間の長い無音を除いた実発話時間。"""
    total = seg.end - seg.start
    for a, b in zip(seg.words, seg.words[1:]):
        gap = b.start - a.end
        if gap > gap_threshold:
            total -= gap
    return max(total, 0.2)


def compute_features(segments: list[Segment], tracks: ProsodyTracks, duration: float,
                     max_pause: float = 3.0) -> None:
    for i, seg in enumerate(segments):
        pr, pl, vr = tracks.pitch_stats(seg.start, seg.end)
        prev_end = segments[i - 1].end if i > 0 else 0.0
        next_start = segments[i + 1].start if i + 1 < len(segments) else duration
        seg.features = Features(
            pitch_range=pr,
            pitch_level=pl,
            loudness=tracks.loudness(seg.start, seg.end),
            rate=len(strip_for_rate(seg.text)) / _speaking_time(seg),
            pause_before=float(min(max(seg.start - prev_end, 0.0), max_pause)),
            pause_after=float(min(max(next_start - seg.end, 0.0), max_pause)),
            filler_count=count_fillers(seg.text),
            restart_count=count_restarts(seg.text),
            gap_count=sum(1 for a, b in zip(seg.words, seg.words[1:]) if b.start - a.end >= 0.5),
            voiced_ratio=vr,
        )
