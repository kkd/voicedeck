"""分析結果のデータ構造。web側（TypeScript）の型と1対1で対応させる。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Features:
    pitch_range: float = 0.0   # 抑揚: F0の p90-p10（半音）
    pitch_level: float = 0.0   # 声の高さ: 話者中央値からの差（半音）
    loudness: float = 0.0      # 音量: 発話フレームのRMS平均（dB）
    rate: float = 0.0          # 話速: 文字/秒
    pause_before: float = 0.0  # 直前の間（秒）
    pause_after: float = 0.0   # 直後の間（秒）
    filler_count: int = 0      # フィラー（えー、あのー等）の数
    voiced_ratio: float = 0.0  # 有声フレームの割合


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    features: Features = field(default_factory=Features)
    z: dict[str, float] = field(default_factory=dict)        # 話者ベースラインに対するzスコア
    contributions: dict[str, float] = field(default_factory=dict)  # 熱量への各特徴量の寄与
    energy: float = 0.0
    tags: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    duration: float
    language: str
    segments: list[Segment]
    baseline: dict[str, dict[str, float]]  # 特徴量ごとの mean/std
    weights: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)
