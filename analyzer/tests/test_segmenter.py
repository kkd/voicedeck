from models import Segment, Word
from segmenter import count_fillers, count_restarts, is_formulaic, segment_words, strip_for_rate


def w(s, e, t, brk=False):
    return Word(start=s, end=e, text=t, seg_break=brk)


def test_split_on_sentence_end_and_pause():
    words = [w(0, .5, "今日は"), w(.5, 1, "晴れです。"), w(1.1, 1.6, "明日は"), w(1.6, 2, "雨"),
             w(3.0, 3.5, "でしょう")]  # 1秒の間で区切る
    segs = segment_words(words)
    assert [s.text for s in segs] == ["今日は晴れです。", "明日は雨", "でしょう"]


def test_short_segment_merged_into_previous():
    words = [w(0, 1, "説明します。"), w(2, 2.3, "はい")]
    segs = segment_words(words)
    assert len(segs) == 1 and segs[0].text == "説明します。はい"


def test_long_segment_split_at_largest_gap():
    # 12秒、句点なし。6秒地点の読点の後に0.4秒の間がある
    words = []
    t = 0.0
    for i in range(24):
        text = "ことばを、" if i == 11 else "ことばを"
        words.append(w(t, t + 0.45, text))
        t += 0.5 + (0.4 if i == 11 else 0)
    segs = segment_words(words)
    assert len(segs) == 2
    assert segs[0].text.endswith("、")
    assert all(s.end - s.start <= 8.0 for s in segs)


def test_whisper_boundary_splits_only_after_3_seconds():
    words = [w(0, 1, "まずは"), w(1, 1.5, "ここ", brk=True), w(1.5, 3, "そして次に"),
             w(3, 3.5, "話します", brk=True), w(3.5, 5, "最後の話題を"), w(5, 6, "します")]
    segs = segment_words(words)
    assert [s.text for s in segs] == ["まずはここそして次に話します", "最後の話題をします"]


def test_fillers():
    assert count_fillers("えーと、あのー、まあ大丈夫です") == 3
    assert count_fillers("今日の天気は晴れ") == 0
    # 読点が続くときだけ数える
    assert count_fillers("こういう見方を、こう、型にはまって") == 1
    assert count_fillers("その部分は、その、難しい") == 1
    assert count_fillers("まずはですね、説明します") == 1
    assert strip_for_rate("えー、今日は。") == "え今日は"


def test_restarts():
    assert count_restarts("見方を、見方を変える") == 1
    assert count_restarts("いろいろな見方を変える") == 0  # 2文字の畳語は対象外


def test_formulaic():
    def s(text, start=0.0):
        return Segment(id=0, start=start, end=start + 3, text=text)

    assert is_formulaic(s("はい、ではですね、少しお話ししていきます。"))
    assert is_formulaic(s("よろしくお願いします。"))
    assert not is_formulaic(s("はい、ではですね、お話しします。", start=30))  # 冒頭以外は対象外
    assert not is_formulaic(s("これから研修を進めたいと思います。"))
