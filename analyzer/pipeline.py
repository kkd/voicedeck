"""音声ファイル → 文字起こし → セグメント化 → 音響特徴量 → 熱量 の一連の処理。"""
from __future__ import annotations

from audio_io import SAMPLE_RATE, load_audio
from energy import EnergyWeights, score_segments
from models import AnalysisResult
from prosody import ProsodyTracks, compute_features
from segmenter import segment_words
from transcribe import Transcriber


def analyze(audio_path: str, transcriber: Transcriber,
            weights: EnergyWeights | None = None, prompt: str | None = None) -> AnalysisResult:
    weights = weights or EnergyWeights()
    audio = load_audio(audio_path, SAMPLE_RATE)
    duration = len(audio) / SAMPLE_RATE
    words, language = transcriber.transcribe(audio, SAMPLE_RATE, prompt)
    segments = segment_words(words)
    tracks = ProsodyTracks(audio, SAMPLE_RATE)
    compute_features(segments, tracks, duration)
    baseline = score_segments(segments, weights)
    return AnalysisResult(duration=duration, language=language, segments=segments,
                          baseline=baseline, weights=weights.to_dict())
