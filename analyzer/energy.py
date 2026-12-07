"""話者自身のベースラインに対する相対値から「声の勢い」と「迷い」を出し、熱量（heat）にまとめる。

  energy     : 声の勢い（抑揚・音量・高さ・話速変化・溜め）を、本人の普段の話し方に対するzスコアで評価
  hesitation : 迷い（フィラー・言い直し・文中の途切れ）の密度
  heat       : energy × (1 - hesitation_penalty × hesitation) × (決まり文句なら formulaic_factor)

勢いがあっても迷いが多い発話は heat を下げ、「unsettled（言葉が定まっていない）」として別に示す。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from models import Segment
from segmenter import is_formulaic, strip_for_rate


@dataclass
class EnergyWeights:
    pitch_range: float = 0.30   # 抑揚が大きい
    loudness: float = 0.25      # 声が大きい
    pitch_level: float = 0.15   # 声が高い（高揚）
    rate_dev: float = 0.10      # 普段より速い/遅い（高揚 or 強調）
    pause: float = 0.10         # 前後に溜め（間）がある
    gain: float = 1.2           # シグモイドの傾き
    hesitation_penalty: float = 0.6   # 迷いが最大のとき heat を何割下げるか
    hesitation_scale: float = 0.8     # 迷い密度（10文字あたり）がこの値で約63%に達する
    formulaic_factor: float = 0.5     # 冒頭の決まり文句の heat 倍率
    high_threshold: float = 0.65
    low_threshold: float = 0.45
    unsettled_hesitation: float = 0.5

    @classmethod
    def from_dict(cls, d: dict) -> "EnergyWeights":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


# 特徴量ごとの最小スケール。これ未満のばらつきは知覚できない誤差とみなし、
# 一本調子の話者で微小な差が過大評価されるのを防ぐ。
MIN_SCALE = {
    "pitch_range": 1.0,  # 半音
    "loudness": 1.5,     # dB
    "pitch_level": 0.7,  # 半音
    "rate": 0.8,         # 文字/秒
    "pause": 0.3,        # 秒
}


def _raw_metrics(seg: Segment) -> dict[str, float]:
    f = seg.features
    return {
        "pitch_range": f.pitch_range,
        "loudness": f.loudness,
        "pitch_level": f.pitch_level,
        "rate": f.rate,
        # 直後の間は次の発話の「溜め」であることが多いので、直前の間だけを見る
        "pause": f.pause_before,
    }


def hesitation_score(seg: Segment, scale: float) -> float:
    f = seg.features
    chars = max(len(strip_for_rate(seg.text)), 1)
    density = (f.filler_count + f.restart_count + 0.5 * f.gap_count) / chars * 10
    return 1 - math.exp(-density / scale)


def _robust_stats(values: np.ndarray, min_scale: float) -> tuple[float, float]:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * 1.4826
    return med, max(mad, min_scale)


def score_segments(segments: list[Segment], weights: EnergyWeights | None = None
                   ) -> dict[str, dict[str, float]]:
    """各セグメントに z / contributions / energy / hesitation / heat / tags を書き込み、ベースラインを返す。"""
    w = weights or EnergyWeights()
    if not segments:
        return {}
    raws = [_raw_metrics(s) for s in segments]
    baseline: dict[str, dict[str, float]] = {}
    for k in MIN_SCALE:
        center, scale = _robust_stats(np.array([r[k] for r in raws], dtype=float), MIN_SCALE[k])
        baseline[k] = {"center": center, "scale": scale}

    for seg, raw in zip(segments, raws):
        zs = {k: float(np.clip((raw[k] - b["center"]) / b["scale"], -3, 3)) for k, b in baseline.items()}
        contrib = {
            "pitch_range": w.pitch_range * zs["pitch_range"],
            "loudness": w.loudness * zs["loudness"],
            "pitch_level": w.pitch_level * zs["pitch_level"],
            "rate_dev": w.rate_dev * abs(zs["rate"]),
            "pause": w.pause * max(zs["pause"], 0.0),
        }
        energy = 1 / (1 + math.exp(-w.gain * sum(contrib.values()) * 2))
        hes = hesitation_score(seg, w.hesitation_scale)
        heat = energy * (1 - w.hesitation_penalty * hes)
        formulaic = is_formulaic(seg)
        if formulaic:
            heat *= w.formulaic_factor

        seg.z = {k: round(v, 3) for k, v in zs.items()}
        seg.contributions = {k: round(v, 3) for k, v in contrib.items()}
        seg.energy = round(energy, 3)
        seg.hesitation = round(hes, 3)
        seg.heat = round(heat, 3)
        seg.tags = ["formulaic"] if formulaic else []

    _tag(segments, w)
    return baseline


def _tag(segments: list[Segment], w: EnergyWeights) -> None:
    heats = np.array([s.heat for s in segments])
    top_cut = np.percentile(heats, 80) if len(segments) >= 5 else heats.max()
    for s in segments:
        # 間や話速だけで上がったものは除き、声そのもの（抑揚・音量・高さ）に勢いがあるときだけ
        vocal = sum(s.contributions.get(k, 0) for k in ("pitch_range", "loudness", "pitch_level"))
        if s.heat >= w.high_threshold and s.heat >= top_cut and vocal > 0:
            s.tags.append("high-energy")
        # 勢いはあるが迷いが多い＝言いたいことはあるが言葉が定まっていない（練り直し候補）
        if s.energy >= w.high_threshold and s.hesitation >= w.unsettled_hesitation:
            s.tags.append("unsettled")
        elif s.heat < w.low_threshold and s.hesitation >= w.unsettled_hesitation:
            s.tags.append("hesitant")
        # 直前に長い間（溜め）を置いてから話し出した
        if s.features.pause_before >= 1.0 and s.z.get("pause", 0) >= 1.5 and s.heat >= 0.5:
            s.tags.append("dramatic-pause")
        # 普段よりゆっくり、かつ声を張って話した
        if s.z.get("rate", 0) <= -1.5 and s.z.get("loudness", 0) >= 0.5:
            s.tags.append("slow-emphasis")
