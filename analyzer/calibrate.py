"""熱量の結果を本人の実感と突き合わせるツール。

  python calibrate.py label result.json --audio 録音.m4a   # 区間を聞きながら 1/2/3 で評価
  python calibrate.py report result.json                   # 評価との一致度を表示

評価は result.labels.json に保存される。録音が3本以上たまったら重みの自動調整に使う。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

RATING_LABELS = {1: "熱なし", 2: "普通", 3: "熱あり"}
PROMPT = "  この発話に熱は乗っていましたか？ 評価 [1=熱なし 2=普通 3=熱あり / r=もう一度 s=飛ばす q=終了] > "


def labels_path(result_path: str) -> str:
    base, _ = os.path.splitext(result_path)
    return base + ".labels.json"


def load_labels(result_path: str) -> dict[int, int]:
    path = labels_path(result_path)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f)["labels"].items()}


def save_labels(result_path: str, labels: dict[int, int]) -> None:
    with open(labels_path(result_path), "w", encoding="utf-8") as f:
        json.dump({"result": os.path.basename(result_path),
                   "scale": RATING_LABELS, "labels": {str(k): v for k, v in sorted(labels.items())}},
                  f, ensure_ascii=False, indent=2)


def rankdata(x) -> np.ndarray:
    """同順位は平均順位にする（scipy.stats.rankdata 相当）。"""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    ra, rb = rankdata(np.asarray(a, float)), rankdata(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _player() -> list[str] | None:
    if shutil.which("afplay"):
        return ["afplay"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]
    return None


def _play(audio: str, start: float, end: float, player: list[str]) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        clip = tmp.name
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.2f}",
                        "-to", f"{end:.2f}", "-i", audio, clip], check=True)
        subprocess.run(player + [clip], check=False)
    finally:
        os.unlink(clip)


def cmd_label(args) -> int:
    with open(args.result, encoding="utf-8") as f:
        segments = json.load(f)["segments"]
    labels = load_labels(args.result)
    player = _player() if args.audio else None
    if not args.audio:
        print("※ --audio が指定されていないため、音声は流れません。文字だけを見て評価します。\n")
    elif not player:
        print("※ 再生コマンド（afplay/ffplay）が見つからないため、文字だけを見て評価します。\n")

    todo = [s for s in segments if args.redo or s["id"] not in labels]
    print("発話を1つずつ聞いて、熱が乗っていたかを評価します（全{}件、残り{}件）。".format(len(segments), len(todo)))
    print("  1. 音声が流れ終わると「評価 [...] >」が出ます")
    print("  2. 1=熱なし / 2=普通 / 3=熱あり のどれかを入力して Enter")
    print("  3. 最後まで終わると、熱量との一致度が表示されます（q で途中保存して終了、次回は続きから）")
    print("  ※ 先入観を避けるため、熱量の数値は表示しません\n")

    for seg in todo:
        dur = seg["end"] - seg["start"]
        print(f"[{seg['id'] + 1}/{len(segments)}] {seg['start']:.1f}秒〜  {seg['text']}")
        play = bool(player)
        while True:
            if play:
                print(f"  ▶ 再生中…（{dur:.1f}秒）", flush=True)
                _play(args.audio, seg["start"], seg["end"], player)
                play = False
            ans = input(PROMPT).strip().lower()
            if ans in {"1", "2", "3"}:
                labels[seg["id"]] = int(ans)
                print(f"  → {RATING_LABELS[int(ans)]}\n")
                break
            if ans == "s":
                print("  → 飛ばしました\n")
                break
            if ans == "q":
                save_labels(args.result, labels)
                print(f"途中まで保存しました → {labels_path(args.result)}")
                print("もう一度同じコマンドを実行すると続きから再開します。")
                return 0
            if ans == "r":
                play = bool(player)
                if not play:
                    print("  （音声なしのため再生できません）")
            else:
                print("  1・2・3 のどれかを入力してください（r=もう一度聞く s=飛ばす q=終了）")
        save_labels(args.result, labels)
    print(f"\n→ {labels_path(args.result)}")
    return cmd_report(args)


def cmd_report(args) -> int:
    with open(args.result, encoding="utf-8") as f:
        segments = {s["id"]: s for s in json.load(f)["segments"]}
    labels = load_labels(args.result)
    if not labels:
        print("評価がありません。先に label を実行してください。")
        return 1
    ids = [i for i in labels if i in segments]
    heat = np.array([segments[i].get("heat", segments[i]["energy"]) for i in ids])
    rating = np.array([labels[i] for i in ids])

    print(f"\n評価済み {len(ids)}/{len(segments)} 発話")
    print(f"順位相関（Spearman）: {spearman(heat, rating):.2f}   ※1に近いほど実感と一致\n")
    for r, name in RATING_LABELS.items():
        sel = heat[rating == r]
        if sel.size:
            print(f"  {name}（{sel.size}件）: 熱量の平均 {sel.mean():.2f}")

    # 熱量順位と評価順位の差が大きいものをずれとして表示
    diff = (rankdata(heat) - rankdata(rating)) / len(ids)
    order = np.argsort(-np.abs(diff))
    print("\n▼ 実感とのずれが大きい発話")
    shown = 0
    for k in order:
        if abs(diff[k]) < 0.25 or shown >= 5:
            break
        s = segments[ids[k]]
        kind = "高く出すぎ" if diff[k] > 0 else "低く出すぎ"
        print(f"  {kind} 熱量{heat[k]:.2f} 評価:{RATING_LABELS[rating[k]]}  {s['start']:.1f}s {s['text']}")
        shown += 1
    if shown == 0:
        print("  なし")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label", help="発話を聞きながら評価する")
    p.add_argument("result")
    p.add_argument("--audio", help="元の録音ファイル（指定すると区間を再生）")
    p.add_argument("--redo", action="store_true", help="評価済みの発話も評価し直す")
    p.set_defaults(func=cmd_label)
    p = sub.add_parser("report", help="評価との一致度を表示する")
    p.add_argument("result")
    p.set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
