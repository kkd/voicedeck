"""PoC用CLI: 録音ファイルを分析して熱量ヒートマップをターミナルに表示し、JSONを書き出す。

例:
  python cli.py talk.webm --model medium --out result.json
  python cli.py talk.wav --transcript words.json      # 文字起こし済みJSONを使う
  python cli.py talk.wav --weights my_weights.json    # 重みを調整して再スコア
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata

from energy import EnergyWeights
from pipeline import analyze
from transcribe import FasterWhisperTranscriber, JsonTranscriber

FEATURE_LABELS = {
    "pitch_range": "抑揚", "loudness": "音量", "pitch_level": "声の高さ",
    "rate_dev": "話速変化", "pause": "溜め", "filler": "フィラー",
}


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _truncate(s: str, width: int) -> str:
    out, w = "", 0
    for c in s:
        cw = 2 if unicodedata.east_asian_width(c) in "WF" else 1
        if w + cw > width - 1:
            return out + "…"
        out += c
        w += cw
    return out


def _fmt_time(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def _drivers(contrib: dict[str, float], n: int = 2) -> str:
    top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]
    return " ".join(f"{FEATURE_LABELS[k]}{'+' if v >= 0 else '-'}" for k, v in top if abs(v) > 0.05)


def print_report(result, text_width: int = 48) -> None:
    print(f"\n長さ {_fmt_time(result.duration)} / セグメント {len(result.segments)} / 言語 {result.language}\n")
    print(f"{'時刻':<7} {'熱量':<13} {'要因':<18} 発話")
    print("-" * 90)
    for s in result.segments:
        bar = "█" * round(s.energy * 10)
        tags = ",".join(s.tags)
        drv = _drivers(s.contributions)
        print(f"{_fmt_time(s.start):<8} {bar:<10} {s.energy:.2f} {drv}{' ' * max(1, 20 - _width(drv))}"
              f"{_truncate(s.text, text_width)}{'  [' + tags + ']' if tags else ''}")

    ranked = sorted(result.segments, key=lambda s: s.energy, reverse=True)
    print("\n▼ 熱量が高い発話 TOP5")
    for s in ranked[:5]:
        print(f"  {s.energy:.2f} {_fmt_time(s.start)} {s.text}")
    hes = [s for s in result.segments if "hesitant" in s.tags]
    if hes:
        print("\n▼ 迷いが見える発話")
        for s in hes:
            print(f"  {s.energy:.2f} {_fmt_time(s.start)} {s.text}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--model", default="medium", help="faster-whisper モデル (small/medium/large-v3)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--transcript", help="単語タイムスタンプJSON（指定時はWhisperを使わない）")
    ap.add_argument("--weights", help="熱量の重みJSON")
    ap.add_argument("--out", help="分析結果JSONの出力先")
    args = ap.parse_args(argv)

    weights = EnergyWeights()
    if args.weights:
        with open(args.weights, encoding="utf-8") as f:
            weights = EnergyWeights.from_dict(json.load(f))

    if args.transcript:
        transcriber = JsonTranscriber(args.transcript)
    else:
        print(f"Whisper({args.model}) を読み込み中…", file=sys.stderr)
        transcriber = FasterWhisperTranscriber(args.model, device=args.device)

    result = analyze(args.audio, transcriber, weights)
    print_report(result)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"\n→ {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
