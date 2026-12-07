"""話者自身のベースラインに対する相対値（ロバストzスコア）から「熱量」を算出する。"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from models import Segment
from segmenter import strip_for_rate


@dataclass
class EnergyWeights:
    pitch_range: float = 0.30   # 抑揚が大きい
    loudness: float = 0.25      # 声が大きい
    pitch_level: float = 0.15   # 声が高い（高揚）
    rate_dev: float = 0.10      # 普段より速い/遅い（高揚 or 強調）
    pause: float = 0.10         # 前後に溜め（間）がある
    filler: float = -0.25       # フィラーが多い＝迷い（マイナス）
    gain: float = 1.2           # シグモイドの傾き
    high_threshold: float = 0.65
    hesitant_threshold: float = 0.45

    @classmethod
    def from_dict(cls, d: dict) -> "EnergyWeights":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


def _raw_metrics(seg: Segment) -> dict[str, float]:
    f = seg.features
    chars = max(len(strip_for_rate(seg.text)), 1)
    return {
        "pitch_range": f.pitch_range,
        "loudness": f.loudness,
        "pitch_level": f.pitch_level,
        "rate": f.rate,
        "pause": f.pause_before + 0.5 * f.pause_after,
        "filler": f.filler_count / chars * 10,  # 10文字あたりのフィラー数
    }


# 特徴量ごとの最小スケール。これ未満のばらつきは知覚できない誤差とみなし、
# 一本調子の話者で微小な差が過大評価されるのを防ぐ。
MIN_SCALE = {
    "pitch_range": 1.0,  # 半音
    "loudness": 1.5,     # dB
    "pitch_level": 0.7,  # 半音
    "rate": 0.8,         # 文字/秒
    "pause": 0.3,        # 秒
    "filler": 0.5,       # 10文字あたり
}


def _robust_stats(values: np.ndarray, min_scale: float) -> tuple[float, float]:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * 1.4826
    return med, max(mad, min_scale)


def score_segments(segments: list[Segment], weights: EnergyWeights | None = None
                   ) -> dict[str, dict[str, float]]:
    """各セグメントに z / contributions / energy / tags を書き込み、ベースラインを返す。"""
    w = weights or EnergyWeights()
    if not segments:
        return {}
    raws = [_raw_metrics(s) for s in segments]
    keys = list(raws[0].keys())
    baseline: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in raws], dtype=float)
        center, scale = _robust_stats(vals, MIN_SCALE[k])
        baseline[k] = {"center": center, "scale": scale}

    def z(k: str, v: float) -> float:
        s = baseline[k]["scale"]
        if s < 1e-6:
            return 0.0
        return float(np.clip((v - baseline[k]["center"]) / s, -3, 3))

    for seg, raw in zip(segments, raws):
        zs = {k: z(k, raw[k]) for k in keys}
        # フィラーは多くの人で中央値が0になりzスコアが不安定なので、絶対量（10文字あたり）を使う
        zs["filler"] = float(min(raw["filler"], 3.0))
        contrib = {
            "pitch_range": w.pitch_range * zs["pitch_range"],
            "loudness": w.loudness * zs["loudness"],
            "pitch_level": w.pitch_level * zs["pitch_level"],
            "rate_dev": w.rate_dev * abs(zs["rate"]),
            "pause": w.pause * max(zs["pause"], 0.0),
            "filler": w.filler * zs["filler"],
        }
        total = sum(contrib.values())
        seg.z = {k: round(v, 3) for k, v in zs.items()}
        seg.contributions = {k: round(v, 3) for k, v in contrib.items()}
        seg.energy = round(1 / (1 + math.exp(-w.gain * total * 2)), 3)

    _tag(segments, w)
    return baseline


def _tag(segments: list[Segment], w: EnergyWeights) -> None:
    energies = np.array([s.energy for s in segments])
    top_cut = np.percentile(energies, 80) if len(segments) >= 5 else energies.max()
    for s in segments:
        s.tags = []
        if s.energy >= w.high_threshold and s.energy >= top_cut:
            s.tags.append("high-energy")
        if s.energy < w.hesitant_threshold and (s.features.filler_count >= 2 or s.z.get("filler", 0) >= 1):
            s.tags.append("hesitant")
        # 直前に長い間（溜め）を置いてから話し出した
        if s.features.pause_before >= 1.0 and s.z.get("pause", 0) >= 1.5 and s.energy >= 0.5:
            s.tags.append("dramatic-pause")
        # 普段よりゆっくり、かつ声を張って話した
        if s.z.get("rate", 0) <= -1.5 and s.z.get("loudness", 0) >= 0.5:
            s.tags.append("slow-emphasis")
