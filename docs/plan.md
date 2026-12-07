# 発話駆動プレゼン作成アプリ「VoiceDeck」実装プラン

## Context
プレゼンを作るとき、机上でアウトラインを詰めるより「実際に話してみて、熱が乗った部分を軸に組み直す」方が伝わる構成になる。
本アプリは「アウトライン → 発話・録音 → 文字起こし＋声の熱量分析 → アウトライン再構成」のループを回し、納得できたらスライドを生成し、最後にスライドで通し練習（テスト）までできるようにする。

確定事項：**Webアプリ / 音響特徴量＋LLMで感情分析 / アプリ内HTMLスライド / 自分用（認証なし・ローカル運用）**
新規開発（既存コードなし）。

---

## 全体アーキテクチャ

```
[Browser: Next.js (React)]
  ├ セットアップ画面（テーマ・アウトライン・持ち時間）
  ├ 録音画面（MediaRecorder, アウトライン表示＋タイマー）
  ├ 分析画面（文字起こし＋熱量ヒートマップ＋新旧アウトラインdiff）
  ├ スライド編集/プレゼン画面（reveal.js or 自前HTML）
  └ リハーサル画面（スライド送り＋録音＋講評）
        │ HTTP
[Next.js API Routes (Node)] ── Claude API（構成・再構成・スライド生成・講評）
        │ HTTP
[Python 分析サービス (FastAPI)]
  ├ faster-whisper（日本語, 単語タイムスタンプ）
  ├ librosa / parselmouth（ピッチ・音量・話速・間）
  └ 熱量スコア算出
[SQLite (Prisma) + ローカル音声ファイル保存]
```

- 音声処理はPythonが圧倒的に楽なため、分析だけFastAPIに分離。Next.jsと`docker compose`または2プロセスで起動。
- LLMはClaude（`claude-opus-5-5` を再構成・スライド生成に、軽い処理は `claude-sonnet-5-5`）。出力はすべて構造化JSON（tool use / JSON schema）で受け取る。

---

## データモデル（SQLite）

- **Project**: id, theme, durationSec, audience(任意), createdAt
- **OutlineVersion**: id, projectId, version, parentVersion, items(JSON), changeLog(JSON: 何をなぜ変えたか), createdAt
  - item: `{id, title, keyPoints[], targetSec, origin: "user"|"emerged"}`
- **Take**（1回の発話）: id, projectId, outlineVersionId, kind("outline"|"rehearsal"), audioPath, durationSec
- **Analysis**: takeId, transcript(JSON: 単語+タイムスタンプ), segments(JSON), sectionMap(JSON), summary
  - segment: `{start, end, text, energy(0-1), features{pitchVar, loudness, rate, pauseBefore}, tags[]}`
- **Deck**: id, projectId, outlineVersionId, slides(JSON), theme
  - slide: `{id, outlineItemId, layout, title, body[], visualHint, speakerNotes, targetSec}`

アウトラインはバージョン管理し、ループの履歴（v1→v2→v3…）を見返せる・戻せるようにする。

---

## 各ステップの実装

### 1. インプット
- フォーム：テーマ、持ち時間（分）、簡易アウトライン（箇条書きテキスト）、聴衆（任意）。
- Claudeでテキスト→構造化アウトライン（各項目に時間配分 `targetSec` を自動割当）。ユーザーが編集して v1 確定。

### 2. 発話・録音
- `MediaRecorder`（webm/opus）で録音。画面にはアウトライン＋経過時間/残り時間。
- 任意で「今どの項目を話しているか」をユーザーがキー（→）で送れるようにする（セクション境界の手がかり。なくても後で自動推定）。
- 録音後アップロード → Python分析を非同期実行、進捗表示。

### 3. 分析＋再構成（コア）
**3a. 文字起こし**: faster-whisper（`large-v3`、GPUなければ`medium`）で単語タイムスタンプ付き。文単位にセグメント化。

**3b. 熱量（感情の乗り）スコア**: セグメントごとに音響特徴量を算出し、**話者自身のベースラインに対するz-score**で正規化（人による声質差を吸収）。
- ピッチ変動幅（F0の標準偏差/レンジ）… 抑揚
- 音量（RMS）の平均・ピーク … 力み
- 話速（モーラ/秒 or 文字/秒）の変化 … 早口＝高揚 / ゆっくり＝強調
- 直前・直後の間（ポーズ）… 溜め
- フィラー（「えー」「あの」）頻度 … 迷い（マイナス要素）
- `energy = 重み付き和 → 0-1にスケール`。重みは設定で調整可能にしておく（PoC後にチューニング）。
- 上位セグメントに `"high-energy"`、フィラー多・低エネルギー区間に `"hesitant"` タグ。

**3c. セクション対応付け**: Claudeに transcript + アウトラインを渡し、各セグメントがどのアウトライン項目に該当するか／どれにも該当しない「脱線（新しい話題）」かを判定。項目ごとの実話時間 vs `targetSec` も算出。

**3d. アウトライン再構成（Claude）**: 入力＝現アウトライン、セクション対応付き transcript（各文に energy・tag 付与）、持ち時間、過去の changeLog。指示方針：
- 熱量の高い部分＝本人が本当に伝えたいこと → 中心に据える／前に出す／独立項目に昇格
- 脱線だが熱量が高い話題 → 新項目として取り込み候補（`origin: "emerged"`）
- 熱量が低く迷いが多い項目 → 削る・統合・言い回しの再検討を提案
- 持ち時間に収まるよう時間再配分
- 出力：新アウトライン＋変更理由（各変更に根拠となった発話の引用とタイムスタンプ）

**分析画面UI**: 
- 文字起こしを熱量でヒートマップ表示（クリックでその箇所の音声を再生）
- 項目ごとの時間バー（目標 vs 実際）
- 旧→新アウトラインのdiff、変更ごとに「採用/却下」選択 → 手で編集して次バージョン確定

### 4. ループ
- 確定した新バージョンで再び録音画面へ。プロジェクト画面でバージョン履歴と各回の熱量推移（項目別）を表示し、収束具合を可視化。
- 「このアウトラインで確定」ボタンでステップ5へ。

### 5. スライド生成
- Claudeに 確定アウトライン＋直近テイクの transcript（本人の言い回し・熱量の高いフレーズ）を渡し、slides JSON を生成。
  - 熱量の高いフレーズはキーメッセージとしてスライドの見出しに採用
  - 発話内容から speakerNotes を作成（本人の言葉ベース）
  - layout は数種類のテンプレート（title / bullets / big-statement / two-column / quote）から選択
- HTMLレンダリング：reveal.js をReactでラップ（矢印キー送り・全画面・発表者ビュー）。アプリ内で文言編集可能。PDF書き出しはブラウザ印刷で対応。

### 6. スライドでリハーサル（テスト）
- プレゼンモードで録音しつつ、スライド遷移のタイムスタンプを記録（セクション境界が正確に取れる）。
- 分析：スライドごとの実時間 vs 目標、熱量、speakerNotes のキーポイントの言及漏れ（Claudeで判定）、フィラー数、総時間。
- 講評レポート＋「アウトラインに戻る」「スライドを修正」の導線。必要ならステップ3の再構成ロジックをスライド単位で再利用。

---

## ディレクトリ構成（案）
```
voicedeck/
  web/                 Next.js (App Router, TypeScript, Tailwind)
    app/(screens)/...  setup, record, analysis, deck, rehearsal
    app/api/...        projects, takes, outline, deck, rehearsal
    lib/claude.ts      Claude呼び出し・プロンプト・JSON schema
    lib/db.ts          Prisma
    components/        Recorder, HeatmapTranscript, OutlineDiff, SlideDeck
  analyzer/            Python FastAPI
    main.py            /analyze エンドポイント
    transcribe.py      faster-whisper
    prosody.py         librosa/parselmouth 特徴量
    energy.py          正規化・スコアリング
  data/audio/          録音ファイル
  docker-compose.yml
```

---

## 開発フェーズ
1. **PoC（最重要・1〜2週）**: analyzer単体で「録音ファイル → 文字起こし＋熱量セグメント」をCLIで出力。自分の録音数本で、熱量の高い箇所が体感と一致するか検証し重みを調整。Claudeの再構成プロンプトもスクリプトで試す。
2. **MVPループ**: セットアップ → 録音 → 分析画面 → 新アウトライン確定 → 再録音（ステップ1〜4）。
3. **スライド生成**（ステップ5）。
4. **リハーサル＆講評**（ステップ6）。
5. 磨き込み：バージョン履歴可視化、熱量推移グラフ、重みのUI調整、リアルタイム文字起こし（任意）。

## 主なリスクと対策
- **熱量スコアが体感とズレる** → 話者ベースラインz-score＋重み調整、分析画面で「ここは熱が乗っていた/いない」をユーザーが補正でき、その補正を再構成の入力に含める。
- **日本語の話速算出** → 文字数ベースで開始、必要なら形態素解析（fugashi）でモーラ数に。
- **Whisper処理時間** → 10分音声でCPUだと数分。GPUなし環境では`medium`＋進捗表示、またはOpenAI等のSTT APIに差し替え可能なインターフェースにしておく。
- **LLMが元の意図を壊しすぎる** → 変更は提案形式で個別に採用/却下、全変更に根拠引用を必須化。

## 検証方法
- analyzer: 既知のサンプル音声（自分で強弱をつけて読んだ原稿）で、強調した文が上位energyに来ることをpytestで確認。
- Claude連携: 固定transcript＋アウトラインを入力にしたスナップショットテスト（JSON schema適合・持ち時間内に収まるか）。
- E2E: Playwrightで「セットアップ→ダミー音声アップロード→分析→アウトライン確定→スライド生成→プレゼン表示」を通す。
- 実地: 自分の実際のプレゼンテーマで3ループ回し、アウトラインが収束するか・スライドが使えるかを確認。
