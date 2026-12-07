"""文字起こし。Transcriber インターフェースで実装を差し替えられるようにする。"""
from __future__ import annotations

import json
import platform
import sys
from typing import Protocol

import numpy as np

from models import Word

# Whisperはフィラーを省略しがちなので、フィラー入りの文をプロンプトに与えて書き起こしやすくする
FILLER_PROMPT = "えーと、あのー、まあ、そうですね、うーん、今日はですね、えー、お話しします。"


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int, prompt: str | None = None
                   ) -> tuple[list[Word], str]:
        """単語（日本語では数文字単位のトークン）とタイムスタンプ、言語コードを返す。

        prompt: テーマや固有名詞（語彙の誤認識を減らすヒント）
        """
        ...


def _default_device() -> str:
    """Apple Silicon の Mac では MPS を試す。それ以外は ctranslate2 の自動選択に任せる。"""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    return "auto"


class FasterWhisperTranscriber:
    def __init__(self, model: str = "large-v3-turbo", device: str = "auto",
                 compute_type: str = "int8", language: str = "ja"):
        self.model_name = model
        self.compute_type = compute_type
        self.language = language
        self.device = _default_device() if device == "auto" else device
        self.model = self._load(self.device)

    def _load(self, device: str):
        from faster_whisper import WhisperModel

        try:
            return WhisperModel(self.model_name, device=device, compute_type=self.compute_type)
        except Exception as e:  # MPS非対応のビルド等
            if device != "mps":
                raise
            print(f"[warn] MPS を使えないため CPU に切り替えます: {e}", file=sys.stderr)
            self.device = "cpu"
            return WhisperModel(self.model_name, device="cpu", compute_type=self.compute_type)

    def _run(self, audio: np.ndarray, initial_prompt: str):
        segments, info = self.model.transcribe(
            audio,
            language=self.language,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            condition_on_previous_text=False,
        )
        words: list[Word] = []
        for seg in segments:  # ジェネレータなので、ここで実際の推論が走る
            seg_words = seg.words or []
            for i, w in enumerate(seg_words):
                words.append(Word(start=w.start, end=w.end, text=w.word, prob=w.probability,
                                  seg_break=i == len(seg_words) - 1))
        return words, info.language

    def transcribe(self, audio: np.ndarray, sr: int, prompt: str | None = None
                   ) -> tuple[list[Word], str]:
        assert sr == 16000, "faster-whisper expects 16kHz audio"
        initial_prompt = FILLER_PROMPT + (f"テーマ: {prompt}。" if prompt else "")
        try:
            return self._run(audio, initial_prompt)
        except Exception as e:
            if self.device != "mps":
                raise
            print(f"[warn] MPS で失敗したため CPU で再実行します: {e}", file=sys.stderr)
            self.device = "cpu"
            self.model = self._load("cpu")
            return self._run(audio, initial_prompt)


class JsonTranscriber:
    """事前に用意した単語タイムスタンプJSONを使う（テスト・他STTの結果の持ち込み用）。

    形式: {"language": "ja", "words": [{"start": 0.0, "end": 0.4, "text": "今日は"}, ...]}
    """

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            self.data = json.load(f)

    def transcribe(self, audio: np.ndarray, sr: int, prompt: str | None = None
                   ) -> tuple[list[Word], str]:
        words = [Word(start=w["start"], end=w["end"], text=w["text"], prob=w.get("prob", 1.0),
                      seg_break=w.get("seg_break", False))
                 for w in self.data["words"]]
        return words, self.data.get("language", "ja")
