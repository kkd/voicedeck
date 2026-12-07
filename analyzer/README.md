# VoiceDeck Analyzer（PoC）

録音した発話を「文字起こし ＋ 声の熱量（感情の乗り）」に分解する分析部分。
VoiceDeck 全体のステップ3（発話分析）を担当する。

## セットアップ
必要なもの: Python 3.11+、ffmpeg

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

初回実行時、Hugging Face から Whisper モデルをダウンロードする（既定の large-v3-turbo で約1.6GB）。

## 使い方（CLI）
```bash
.venv/bin/python cli.py 録音.m4a --prompt "研修 心理学 無意識" --out result.json
```
- `--model`: `large-v3-turbo`（既定）/ `medium`（軽い）/ `large-v3`（最高精度・遅い）
- `--prompt`: テーマや固有名詞。文字起こしの誤認識（「無意識」→「分意識」など）を減らす
- `--device`: `auto`（既定。Apple Silicon の Mac では MPS を試し、使えなければ CPU）/ `cpu` / `cuda`
- `--transcript words.json`: 文字起こし済みの単語タイムスタンプを使い、Whisperを省略する
- `--weights weights.json`: 熱量の重みを変えて再スコアする（下記）

## 熱量スコアの仕組み
文ごとに2つの軸を測り、掛け合わせて **熱量（heat）** にする。

```
熱量 = 声の勢い × (1 − 0.6 × 迷い) × (冒頭の決まり文句なら 0.5)
```

**声の勢い（energy）**：以下を、その録音の中での本人の普段の話し方を基準に相対化（中央値・MADによるロバストzスコア）し、重み付けして合算 → 0〜1。

| 特徴量 | 意味 | 既定の重み |
|---|---|---|
| pitch_range | 抑揚（声の高さの変動幅, 半音） | 0.30 |
| loudness | 音量（dB） | 0.25 |
| pitch_level | 声の高さ（本人の中央値からの差） | 0.15 |
| rate_dev | 話速が普段と違う（速い＝高揚／遅い＝強調） | 0.10 |
| pause | 直前の間（溜め） | 0.10 |

**迷い（hesitation）**：フィラー（えー、あのー、「こう、」「ですね、」等）、言い直し（「見方を、見方を」）、文中の途切れの密度 → 0〜1。

声に勢いがあっても迷いが多い発話は、熱量を下げたうえで「練り直し候補」（`unsettled`）として別に示す。言いたいことはあるが、まだ言葉が定まっていない箇所なので、アウトラインを練り直すときの手がかりになる。

| タグ | 意味 |
|---|---|
| `high-energy` | 熱量上位（声そのものに勢いがあるもののみ） |
| `unsettled` | 勢いはあるが迷いが多い（練り直し候補） |
| `hesitant` | 熱量が低く迷いが多い |
| `formulaic` | 冒頭20秒以内の決まり文句（「はい、では」「お話しします」等） |
| `dramatic-pause` | 1秒以上溜めてから話した |
| `slow-emphasis` | 普段よりゆっくり、声を張った |

重みの変更例（`weights.json`、`--weights` で指定）:
```json
{"pitch_range": 0.4, "loudness": 0.2, "hesitation_penalty": 0.4}
```

## 実感との突き合わせ
```bash
.venv/bin/python calibrate.py label result.json --audio 録音.m4a
.venv/bin/python calibrate.py report result.json
```
`label` は発話ごとに区間を再生し、1=熱なし / 2=普通 / 3=熱あり で評価する（先入観を避けるため熱量は表示しない）。`report` は熱量と評価の順位相関と、ずれの大きい発話を表示する。評価は `result.labels.json` に保存され、録音が3本以上たまったら重みの自動調整に使う予定。

## APIサーバー
```bash
.venv/bin/uvicorn main:app --port 8001
curl -F file=@録音.webm -F prompt="研修 心理学" localhost:8001/analyze
```

## テスト
合成音声で、強調文が最上位、静かな迷い文が最下位、声を張った決まり文句とフィラーだらけの文が上位に来ないことを確認する。
```bash
.venv/bin/python -m pytest -q
```
