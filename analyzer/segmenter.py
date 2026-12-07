"""単語列を「文」単位のセグメントにまとめる。迷い・決まり文句の検出もここに置く。"""
from __future__ import annotations

import re

from models import Segment, Word

SENTENCE_END = re.compile(r"[。．.！!？?]\s*$")
COMMA_END = re.compile(r"[、，,]\s*$")

# 単独で使われるフィラー（長い順にマッチ）
FILLERS = ["えーっと", "えーと", "ええと", "えっと", "えー", "あのー", "あの", "うーん", "んー",
           "まあ", "まぁ", "そのー"]
_FILLER_RE = re.compile("|".join(sorted(map(re.escape, FILLERS), key=len, reverse=True)))
# 読点が続くときだけフィラーとみなす語（「こう、」は数え、「こういう」は数えない）
_PUNCT_FILLER_RE = re.compile(r"(?:^|(?<=[、，,。\s]))(?:こう|その|なんか|ま)[、，,]")
_DESUNE_RE = re.compile(r"ですね[、，,]")
# 言い直し：3〜8文字の語句が（読点を挟んで）すぐ繰り返される
_RESTART_RE = re.compile(r"([^、，,。\s]{3,8})[、，,]?\1")

# 話し始めの決まり文句。冒頭 FORMULAIC_WINDOW 秒以内のセグメントにだけ適用する
FORMULAIC_PATTERNS = [
    re.compile(r"^(はい|それでは|では)[、，,\s]"),
    re.compile(r"お話(し|を)し"),
    re.compile(r"始め(ます|たいと|ていき|させて)"),
    re.compile(r"よろしくお願い"),
]
FORMULAIC_WINDOW = 20.0


def count_fillers(text: str) -> int:
    return (len(_FILLER_RE.findall(text)) + len(_PUNCT_FILLER_RE.findall(text))
            + len(_DESUNE_RE.findall(text)))


def count_restarts(text: str) -> int:
    return len(_RESTART_RE.findall(text))


def is_formulaic(seg: Segment) -> bool:
    return seg.start < FORMULAIC_WINDOW and any(p.search(seg.text) for p in FORMULAIC_PATTERNS)


def strip_for_rate(text: str) -> str:
    """話速計算用に句読点・空白・記号を除く。"""
    return re.sub(r"[\s、。，．,.！!？?「」『』（）()…ー〜~]", "", text)


def _duration(g: list[Word]) -> float:
    return g[-1].end - g[0].start


def _split_long(g: list[Word], max_sec: float) -> list[list[Word]]:
    """max_sec を超えるグループを、最も長い単語間ギャップ（読点の後を優先）で再帰的に割る。"""
    if _duration(g) <= max_sec or len(g) < 2:
        return [g]
    best, best_score = 1, -1.0
    for i in range(1, len(g)):
        score = g[i].start - g[i - 1].end
        if COMMA_END.search(g[i - 1].text):
            score += 0.15
        # 端すぎる位置での分割は避ける
        if min(g[i - 1].end - g[0].start, g[-1].end - g[i].start) < 1.0:
            score -= 1.0
        if score > best_score:
            best, best_score = i, score
    return _split_long(g[:best], max_sec) + _split_long(g[best:], max_sec)


def segment_words(words: list[Word], pause_split: float = 0.7, max_sec: float = 8.0,
                  min_chars: int = 4, break_min_sec: float = 3.0) -> list[Segment]:
    """句点、長い間、Whisperのセグメント境界（3秒以上たまったとき）で区切り、長すぎれば割る。"""
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        if cur and w.start - cur[-1].end >= pause_split:
            groups.append(cur)
            cur = []
        cur.append(w)
        if SENTENCE_END.search(w.text) or (w.seg_break and _duration(cur) >= break_min_sec):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    groups = [part for g in groups for part in _split_long(g, max_sec)]

    # 極端に短いセグメント（相槌・フィラーのみ等）は直前に結合
    merged: list[list[Word]] = []
    for g in groups:
        text = "".join(w.text for w in g)
        if merged and len(strip_for_rate(text)) < min_chars:
            merged[-1].extend(g)
        else:
            merged.append(g)

    return [
        Segment(id=i, start=g[0].start, end=g[-1].end,
                text="".join(w.text for w in g).strip(), words=g)
        for i, g in enumerate(merged)
    ]
