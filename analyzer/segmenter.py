"""単語列を「文」単位のセグメントにまとめる。"""
from __future__ import annotations

import re

from models import Segment, Word

SENTENCE_END = re.compile(r"[。．.！!？?]\s*$")
FILLERS = ["えーっと", "えーと", "ええと", "えっと", "えー", "あのー", "あの", "うーん", "んー",
           "まあ", "まぁ", "なんか", "そのー"]
_FILLER_RE = re.compile("|".join(sorted(map(re.escape, FILLERS), key=len, reverse=True)))


def count_fillers(text: str) -> int:
    return len(_FILLER_RE.findall(text))


def strip_for_rate(text: str) -> str:
    """話速計算用に句読点・空白・記号を除く。"""
    return re.sub(r"[\s、。，．,.！!？?「」『』（）()…ー〜~]", "", text)


def segment_words(words: list[Word], pause_split: float = 0.7, max_sec: float = 15.0,
                  min_chars: int = 4) -> list[Segment]:
    """句点、長い間（pause_split秒以上）、最大長で区切る。"""
    groups: list[list[Word]] = []
    cur: list[Word] = []
    for i, w in enumerate(words):
        if cur:
            gap = w.start - cur[-1].end
            too_long = w.end - cur[0].start > max_sec
            if gap >= pause_split or too_long:
                groups.append(cur)
                cur = []
        cur.append(w)
        if SENTENCE_END.search(w.text):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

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
