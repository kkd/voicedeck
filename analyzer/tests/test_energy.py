import json

import soundfile as sf

from energy import EnergyWeights
from pipeline import analyze
from tests.synth import DEMO_SEGMENTS, EMPHASIS, HESITANT, OPENING, SR, UNSETTLED, make_talk
from transcribe import JsonTranscriber


def run_demo(tmp_path, weights=None):
    audio, words = make_talk(DEMO_SEGMENTS)
    wav = tmp_path / "talk.wav"
    sf.write(wav, audio, SR)
    wj = tmp_path / "words.json"
    wj.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    return analyze(str(wav), JsonTranscriber(str(wj)), weights)


def seg(res, text):
    return next(s for s in res.segments if s.text == text)


def test_emphasized_segment_scores_highest(tmp_path):
    res = run_demo(tmp_path)
    assert len(res.segments) == len(DEMO_SEGMENTS)
    top = max(res.segments, key=lambda s: s.heat)
    assert top.text == EMPHASIS
    assert "high-energy" in top.tags
    assert top.heat > 0.8
    f = top.features
    assert f.pitch_range > 6 and f.pitch_level > 1.5  # 合成時の +3半音・9半音幅を概ね検出


def test_formulaic_opening_is_damped(tmp_path):
    s = seg(run_demo(tmp_path), OPENING)
    assert s.energy > 0.8            # 声の勢いはある
    assert "formulaic" in s.tags
    assert "high-energy" not in s.tags
    assert s.heat < 0.5


def test_loud_but_hesitant_is_unsettled(tmp_path):
    s = seg(run_demo(tmp_path), UNSETTLED)
    assert s.energy > 0.8            # 声の勢いはある
    assert s.features.filler_count == 3  # えー、こう、まあ（「こういう」は数えない）
    assert "unsettled" in s.tags
    assert "high-energy" not in s.tags
    assert s.heat < 0.65


def test_quiet_hesitant_segment_scores_lowest(tmp_path):
    res = run_demo(tmp_path)
    low = min(res.segments, key=lambda s: s.heat)
    assert low.text == HESITANT
    assert "hesitant" in low.tags
    assert low.heat < 0.2


def test_normal_segments_stay_middle(tmp_path):
    res = run_demo(tmp_path)
    special = {OPENING, UNSETTLED, EMPHASIS, HESITANT}
    normals = [s for s in res.segments if s.text not in special]
    assert all(0.25 < s.heat < 0.75 for s in normals), [(s.text, s.heat) for s in normals]
    assert not any(s.tags for s in normals), [(s.text, s.tags) for s in normals]


def test_hesitation_penalty_is_configurable(tmp_path):
    base = seg(run_demo(tmp_path), UNSETTLED)
    off = seg(run_demo(tmp_path, EnergyWeights(hesitation_penalty=0.0)), UNSETTLED)
    assert off.heat > base.heat and off.heat == off.energy


def test_result_is_json_serializable(tmp_path):
    res = run_demo(tmp_path)
    json.dumps(res.to_dict(), ensure_ascii=False)
