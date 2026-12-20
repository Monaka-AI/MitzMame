import pytest

from mitzmame.core.diff import DiffKind, classify, differing_spans
from mitzmame.core.models import Analysis, CharSpan, Suw, attach_offsets, check_suw_sequence
from mitzmame.core.notation import format_suws, parse_suws, same_analysis, split_units


def test_notation_roundtrip():
    text = "出〈出る【デル】動詞-一般・未然形-一般〉 ＋ ない〈ない【ナイ】助動詞・終止形-一般〉 ＋ で〈て【テ】助詞-接続助詞〉"
    suws = parse_suws(text, offset=2)
    assert [s.surface for s in suws] == ["出", "ない", "で"]
    assert (suws[0].start, suws[2].end) == (2, 6)
    assert suws[0].cform == "未然形-一般" and suws[2].cform is None
    assert format_suws(suws) == text


def test_notation_plus_without_spaces_and_inside_brackets():
    assert split_units("a〈b【B】名詞〉＋c〈＋【プラス】補助記号-一般〉") == ["a〈b【B】名詞〉", "c〈＋【プラス】補助記号-一般〉"]
    with pytest.raises(ValueError):
        parse_suws("壊れた記法")


def test_same_analysis_ignores_extra_fields():
    a = parse_suws("で〈て【テ】助詞-接続助詞〉")
    b = [a[0].model_copy(update={"goshu": "和", "pron": "デ"})]
    assert same_analysis(a, b)


def _s(surface, start, pos="名詞-普通名詞-一般", lemma=None, reading="", cform=None):
    return Suw(start=start, end=start + len(surface), surface=surface, lemma=lemma or surface, lemma_reading=reading,
               pos=pos, cform=cform)


def test_classify():
    a = [_s("で", 0, "助詞-接続助詞", "て", "テ")]
    assert classify(a, [_s("で", 0, "助動詞", "だ", "ダ", "連用形-一般")]) == [
        DiffKind.POS_MAJOR, DiffKind.LEMMA, DiffKind.READING, DiffKind.CFORM]
    assert classify(a, [_s("で", 0, "助詞-格助詞", "で", "デ")]) == [DiffKind.POS_MINOR, DiffKind.LEMMA, DiffKind.READING]
    assert classify([_s("研究", 0), _s("所", 2)], [_s("研究所", 0)]) == [DiffKind.BOUNDARY]
    assert classify(a, a) == []


def test_differing_spans():
    a = [_s("国立", 0), _s("研究", 2), _s("所", 4)]
    b = [_s("国立", 0), _s("研究所", 2)]
    assert differing_spans(a, b) == [CharSpan(start=2, end=5)]


def test_offsets_and_sequence_check():
    assert attach_offsets("A B", ["A", "B"]) == [(0, 1), (2, 3)]
    with pytest.raises(ValueError):
        attach_offsets("AB", ["A", "C"])
    check_suw_sequence("A B", [_s("A", 0), _s("B", 2)])
    with pytest.raises(ValueError):
        Analysis(sentence_id="x", text="AB", suw=[_s("A", 0)])


def test_suw_accepts_null_reading():
    s = Suw(start=0, end=1, surface="、", lemma="、", lemma_reading=None, pos="補助記号-読点")
    assert s.lemma_reading == ""
