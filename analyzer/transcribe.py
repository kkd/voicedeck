"""文字起こし。Transcriber インターフェースで実装を差し替えられるようにする。"""
from __future__ import annotations

import json
from typing import Protocol

import numpy as np

from models import Word

# Whisperはフィラーを省略しがちなので、フィラー入りの文をプロンプトに与えて書き起こしやすくする
FILLER_PROMPT = "えーと、あのー、まあ、そうですね、うーん、今日はですね、えー、お話しします。"


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, sr: int) -> tuple[list[Word], str]:
        """単語（日本語では数文字単位のトークン）とタイムスタンプ、言語コードを返す。"""
        ...


class FasterWhisperTranscriber:
    def __init__(self, model: str = "medium", device: str = "auto", compute_type: str = "int8",
                 language: str = "ja"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language

    def transcribe(self, audio: np.ndarray, sr: int) -> tuple[list[Word], str]:
        assert sr == 16000, "faster-whisper expects 16kHz audio"
        segments, info = self.model.transcribe(
            audio,
            language=self.language,
            word_timestamps=True,
            initial_prompt=FILLER_PROMPT,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            condition_on_previous_text=False,
        )
        words: list[Word] = []
        for seg in segments:
            for w in seg.words or []:
                words.append(Word(start=w.start, end=w.end, text=w.word, prob=w.probability))
        return words, info.language


class JsonTranscriber:
    """事前に用意した単語タイムスタンプJSONを使う（テスト・他STTの結果の持ち込み用）。

    形式: {"language": "ja", "words": [{"start": 0.0, "end": 0.4, "text": "今日は"}, ...]}
    """

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            self.data = json.load(f)

    def transcribe(self, audio: np.ndarray, sr: int) -> tuple[list[Word], str]:
        words = [Word(start=w["start"], end=w["end"], text=w["text"], prob=w.get("prob", 1.0))
                 for w in self.data["words"]]
        return words, self.data.get("language", "ja")
