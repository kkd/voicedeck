import json

import soundfile as sf

from energy import EnergyWeights
from pipeline import analyze
from tests.synth import DEMO_SEGMENTS, SR, make_talk
from transcribe import JsonTranscriber


def run_demo(tmp_path, weights=None):
    audio, words = make_talk(DEMO_SEGMENTS)
    wav = tmp_path / "talk.wav"
    sf.write(wav, audio, SR)
    wj = tmp_path / "words.json"
    wj.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    return analyze(str(wav), JsonTranscriber(str(wj)), weights)


def test_emphasized_segment_scores_highest(tmp_path):
    res = run_demo(tmp_path)
    assert len(res.segments) == len(DEMO_SEGMENTS)
    top = max(res.segments, key=lambda s: s.energy)
    assert "一番伝えたい" in top.text
    assert "high-energy" in top.tags
    assert top.energy > 0.8
    f = top.features
    assert f.pitch_range > 6 and f.pitch_level > 1.5  # 合成時の +3半音・9半音幅を概ね検出


def test_hesitant_segment_scores_lowest(tmp_path):
    res = run_demo(tmp_path)
    low = min(res.segments, key=lambda s: s.energy)
    assert "えーと" in low.text
    assert "hesitant" in low.tags
    assert low.energy < 0.2


def test_normal_segments_stay_middle(tmp_path):
    res = run_demo(tmp_path)
    normals = [s for s in res.segments if "一番" not in s.text and "えーと" not in s.text]
    assert all(0.25 < s.energy < 0.75 for s in normals), [(s.text, s.energy) for s in normals]
    assert not any("high-energy" in s.tags for s in normals)


def test_weights_change_scores(tmp_path):
    base = run_demo(tmp_path)
    no_filler = run_demo(tmp_path, EnergyWeights(filler=0.0))
    b = next(s for s in base.segments if "えーと" in s.text)
    n = next(s for s in no_filler.segments if "えーと" in s.text)
    assert n.energy > b.energy


def test_result_is_json_serializable(tmp_path):
    res = run_demo(tmp_path)
    json.dumps(res.to_dict(), ensure_ascii=False)


def test_tags_only_where_expected(tmp_path):
    res = run_demo(tmp_path)
    tagged = {s.text[:6]: s.tags for s in res.segments if s.tags}
    assert set(tagged) == {"ここが一番伝", "えーと、あの"}, tagged
