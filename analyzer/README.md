# VoiceDeck Analyzer（PoC）

録音した発話を「文字起こし ＋ 声の熱量（感情の乗り）」に分解する分析部分。
VoiceDeck 全体のステップ3（発話分析）を担当する。

## セットアップ
必要なもの: Python 3.11+、ffmpeg

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

初回実行時、Hugging Face から Whisper モデルをダウンロードする（medium で約1.5GB）。

## 使い方（CLI）
```bash
.venv/bin/python cli.py 録音.m4a --model medium --out result.json
```
- `--model`: `small`（速い）/ `medium`（標準）/ `large-v3`（高精度・遅い）
- `--transcript words.json`: 文字起こし済みの単語タイムスタンプを使い、Whisperを省略する
- `--weights weights.json`: 熱量の重みを変えて再スコアする（下記）

## 熱量スコアの仕組み
文ごとに以下を測り、**その録音の中での本人の普段の話し方**を基準に相対化（中央値・MADによるロバストzスコア）してから重み付けして合算し、0〜1にする。

| 特徴量 | 意味 | 既定の重み |
|---|---|---|
| pitch_range | 抑揚（声の高さの変動幅, 半音） | +0.30 |
| loudness | 音量（dB） | +0.25 |
| pitch_level | 声の高さ（本人の中央値からの差） | +0.15 |
| rate_dev | 話速が普段と違う（速い＝高揚／遅い＝強調） | +0.10 |
| pause | 直前・直後の間（溜め） | +0.10 |
| filler | 「えー」「あのー」等の多さ（迷い） | −0.25 |

タグ: `high-energy`（熱量上位）, `hesitant`（迷い）, `dramatic-pause`（溜めてから話した）, `slow-emphasis`（ゆっくり声を張った）

重みの変更例（`weights.json`）:
```json
{"pitch_range": 0.4, "loudness": 0.2, "filler": -0.1}
```

## APIサーバー
```bash
.venv/bin/uvicorn main:app --port 8001
curl -F file=@録音.webm -F model=medium localhost:8001/analyze
```

## テスト
合成音声（強調文・迷い文・普通の文）で、強調文が最上位、迷い文が最下位になることを確認する。
```bash
.venv/bin/python -m pytest -q
```
