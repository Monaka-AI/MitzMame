from pathlib import Path

import pytest
from sqlalchemy import select

from mitzmame.analyzer.client import MonakaAnalyzer, MonakaConfig
from mitzmame.core import db as m
from mitzmame.core.models import CharSpan, ScoredAnalysis, WordCandidate
from mitzmame.core.notation import format_suws, parse_suws
from mitzmame.evaluation.score import score_run
from mitzmame.reviewer.candidates import lattice_paths, prepare_candidates
from mitzmame.reviewer.detect import DetectSettings, RawFlag, detect, import_sentences, merge_flags
from mitzmame.reviewer.run import Reviewer, ReviewSettings
from tests.fakes.monaka_mcp import make_native
from tests.test_reviewer import FakeLLM

DATA = Path(__file__).parent / "data"


def _w(notation, start, prob, best=False):
    s = parse_suws(notation, offset=start)[0]
    return WordCandidate(**s.model_dump(), marginal_prob=prob, best=best)


def test_lattice_paths_and_candidates():
    best = parse_suws("研究〈研究【ケンキュウ】名詞-普通名詞-サ変可能〉＋所〈所【ショ】接尾辞-名詞的-一般〉＋へ〈へ【ヘ】助詞-格助詞〉")
    lat = [_w("研究〈研究【ケンキュウ】名詞-普通名詞-サ変可能〉", 0, 0.6, True), _w("所〈所【ショ】接尾辞-名詞的-一般〉", 2, 0.6, True),
           _w("研究所〈研究所【ケンキュウジョ】名詞-普通名詞-一般〉", 0, 0.4), _w("所〈所【トコロ】名詞-普通名詞-一般〉", 2, 0.3),
           _w("へ〈へ【ヘ】助詞-格助詞〉", 3, 1.0, True)]
    paths = lattice_paths(lat, CharSpan(start=0, end=3))
    assert [len(p) for _, p in paths] == [1, 2, 2]  # 0.4（研究所）、0.36（研究＋所）、0.18（研究＋所【トコロ】）
    assert paths[0][0] == pytest.approx(0.4) and paths[0][1][0].surface == "研究所"
    # N-best に同じ解析が並んでも、候補ではまとめる。範囲の両端に境界がない N-best は使わない
    nb = [ScoredAnalysis(rank=1, cost=0, suw=best), ScoredAnalysis(rank=2, cost=10, suw=best),
          ScoredAnalysis(rank=3, cost=20, suw=parse_suws("研究所〈研究所【ケンキュウジョ】名詞-普通名詞-一般〉＋へ〈へ【ヘ】助詞-格助詞〉"))]
    cs = prepare_candidates(CharSpan(start=0, end=3), best, nb, lat)
    assert cs.sources == ["rank1", "nbest:3", "lattice"]
    assert format_suws(cs.items[2]) == "研究〈研究【ケンキュウ】名詞-普通名詞-サ変可能〉 ＋ 所〈所【トコロ】名詞-普通名詞-一般〉"
    assert cs.index_of(parse_suws("研究所〈研究所【ケンキュウジョ】名詞-普通名詞-一般〉")) == 2
    with pytest.raises(ValueError):  # 1位の境界にそろわない範囲
        prepare_candidates(CharSpan(start=1, end=3), best, nb, lat)


def test_merge_flags():
    f = merge_flags([RawFlag(CharSpan(start=0, end=2), {"a"}, {"p": 0.5}), RawFlag(CharSpan(start=1, end=3), {"b"}, {"p": 0.3}),
                     RawFlag(CharSpan(start=3, end=4), {"c"})])
    assert [(x.span.start, x.span.end, sorted(x.kinds), x.values) for x in f] == [
        (0, 3, ["a", "b"], {"p": 0.3}), (3, 4, ["c"], {})]


@pytest.mark.anyio
async def test_detect_with_gold_and_review(sf):
    with sf() as s:
        assert import_sentences(s, DATA / "sentences_sample.jsonl", "テスト") == 3
    st = DetectSettings(marginal_threshold=0.85)
    async with MonakaAnalyzer(make_native(), MonakaConfig(supplement=False)) as an:
        run, stats = await detect(sf, an, "E1-detect", "テスト", st)
    d = stats.as_dict()
    # 「で」の2か所は疑義（N-best と周辺確率）。「研究|所」は長単位の境界の疑義だが、候補が1つなので記録しない
    assert d["flags"] == 2 and d["dropped_few_candidates"] == 1
    assert d["by_kind"]["nbest_split"] == 2 and d["by_kind"]["low_marginal"] == 2 and d["by_kind"]["luw_uncertain"] == 1
    # gold との違い：「研究所」（拾えない）と「外で」の「で」（拾えたが正解が候補にない）
    assert (d["gold_error_spans"], d["gold_errors_flagged"]) == (2, 1)
    assert (d["gold_aligned_flags"], d["gold_in_candidates"]) == (2, 1)
    with sf() as s:
        flags = s.scalars(select(m.Flag).where(m.Flag.run_id == run.id).order_by(m.Flag.item_key)).all()
        assert [f.item_key for f in flags] == ["d1:1@5-6", "d2:1@1-2"]
        assert [len(f.candidates) for f in flags] == [3, 3]
        assert flags[0].extra["gold_choice"] == 1 and flags[1].extra["gold_choice"] is None
        base = score_run(s, run.id).as_dict()
    assert base["model"] == "rank1" and base["counts"] == {"correct": 1, "incorrect": 1}
    assert base["coverage"] == {"k": 1, "n": 2, "rate": 0.5, "ci95": base["coverage"]["ci95"]}
    # detect の疑義をそのまま review run に渡せる
    rv = Reviewer(sf, FakeLLM(), None, ReviewSettings(dataset="E1-detect", model_alias="fake", evidence="none"))
    r = await rv.run()
    with sf() as s:
        rep = score_run(s, r.id).as_dict()
    assert rep["items"] == 2 and rep["counts"] == {"correct": 1, "incorrect": 1}
