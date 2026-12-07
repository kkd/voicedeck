from models import Word
from segmenter import count_fillers, segment_words, strip_for_rate


def w(s, e, t):
    return Word(start=s, end=e, text=t)


def test_split_on_sentence_end_and_pause():
    words = [w(0, .5, "今日は"), w(.5, 1, "晴れです。"), w(1.1, 1.6, "明日は"), w(1.6, 2, "雨"),
             w(3.0, 3.5, "でしょう")]  # 1秒の間で区切る
    segs = segment_words(words)
    assert [s.text for s in segs] == ["今日は晴れです。", "明日は雨", "でしょう"]


def test_short_segment_merged_into_previous():
    words = [w(0, 1, "説明します。"), w(2, 2.3, "はい")]
    segs = segment_words(words)
    assert len(segs) == 1 and segs[0].text == "説明します。はい"


def test_fillers():
    assert count_fillers("えーと、あのー、まあ大丈夫です") == 3
    assert count_fillers("今日の天気は晴れ") == 0
    assert strip_for_rate("えー、今日は。") == "え今日は"
