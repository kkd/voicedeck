import json
import math

from calibrate import cmd_report, load_labels, rankdata, save_labels, spearman


def test_rankdata_ties():
    assert list(rankdata([10, 20, 20, 30])) == [1, 2.5, 2.5, 4]


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert math.isnan(spearman([1, 2, 3], [2, 2, 2]))


def test_labels_roundtrip_and_report(tmp_path, capsys):
    result = tmp_path / "result.json"
    segs = [{"id": i, "start": i * 3.0, "end": i * 3.0 + 2, "text": f"発話{i}", "energy": h, "heat": h}
            for i, h in enumerate([0.9, 0.2, 0.5, 0.8])]
    result.write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")
    save_labels(str(result), {0: 3, 1: 1, 2: 2, 3: 1})
    assert load_labels(str(result)) == {0: 3, 1: 1, 2: 2, 3: 1}

    class Args:
        pass
    a = Args()
    a.result = str(result)
    assert cmd_report(a) == 0
    out = capsys.readouterr().out
    assert "高く出すぎ" in out and "発話3" in out  # 熱量0.8なのに評価は「熱なし」


def test_label_flow(tmp_path, monkeypatch, capsys):
    from calibrate import PROMPT, cmd_label

    result = tmp_path / "result.json"
    segs = [{"id": i, "start": i * 3.0, "end": i * 3.0 + 2, "text": f"発話{i}", "energy": h, "heat": h}
            for i, h in enumerate([0.9, 0.2, 0.5])]
    result.write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")

    answers = iter(["x", "3", "s", "1"])  # 無効な入力 → 再入力、飛ばす も確認
    prompts = []
    monkeypatch.setattr("builtins.input", lambda p: prompts.append(p) or next(answers))

    class Args:
        pass
    a = Args()
    a.result, a.audio, a.redo = str(result), None, False
    assert cmd_label(a) == 0
    assert load_labels(str(result)) == {0: 3, 2: 1}
    assert all(p == PROMPT for p in prompts) and "1=熱なし" in PROMPT
    out = capsys.readouterr().out
    assert "→ 熱あり" in out and "1・2・3 のどれかを入力" in out and "音声は流れません" in out
