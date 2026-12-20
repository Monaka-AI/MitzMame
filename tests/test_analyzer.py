import pytest

from mitzmame.analyzer.client import AnalyzerError, MemoryCache, MonakaAnalyzer, MonakaConfig
from mitzmame.core.models import SentenceIn
from mitzmame.core.notation import format_suws
from tests.fakes.monaka_mcp import make_current, make_native

pytestmark = pytest.mark.anyio


async def test_current_monaka_segment_luw():
    cfg = MonakaConfig(supplement=False)
    async with MonakaAnalyzer(make_current(), cfg) as an:
        assert an.capabilities["analyze"] is False and an.capabilities["nbest"] is False
        a = (await an.analyze([SentenceIn(id="s1", text="国立国語研究所へ行く")]))[0]
    assert [s.surface for s in a.suw] == ["国立", "国語", "研究", "所", "へ", "行く"]
    assert [(l.suw_from, l.suw_to, l.surface) for l in a.luw] == [(0, 4, "国立国語研究所"), (4, 5, "へ"), (5, 6, "行く")]
    assert a.suw[3].start == 6 and a.analyzer.version == "0.0.0-fake"


async def test_current_monaka_rejects_split():
    async with MonakaAnalyzer(make_current(), MonakaConfig(supplement=False)) as an:
        with pytest.raises(AnalyzerError):
            await an.analyze([SentenceIn(id="s1", text="外に出る。待つ")])


async def test_native_tools_and_cache():
    cache = MemoryCache()
    async with MonakaAnalyzer(make_native(), MonakaConfig(supplement=False), cache=cache) as an:
        assert an.capabilities["analyze"] and an.capabilities["nbest"]
        s = SentenceIn(id="s1", text="外に出ないで待つ")
        a = (await an.analyze([s]))[0]
        assert a.analyzer.dic_version == "fake-1"
        assert a.suw[2].lemma == "出る" and a.suw[2].ctype == "下一段-ダ行"
        nb = await an.nbest(s, n=3)
        assert [x.rank for x in nb] == [1, 2, 3]
        assert format_suws(nb[2].suw[4:5]) == "で〈だ【ダ】助動詞・連用形-一般〉"
        n_cached = len(cache.data)
        await an.analyze([SentenceIn(id="s2", text="外に出ないで待つ")])
        assert len(cache.data) == n_cached  # 同じ文はキャッシュから


async def test_native_batch_scores_candidates_chunk():
    server = make_native()
    async with MonakaAnalyzer(server, MonakaConfig(supplement=False, batch_size=2)) as an:
        assert all(an.capabilities.values())
        sents = [SentenceIn(id=f"s{i}", text=t) for i, t in enumerate(["外で待つ", "国立国語研究所へ行く", "外に出ないで待つ"])]
        res = await an.analyze(sents, with_scores=True)
        assert [a.sentence_id for a in res] == ["s0", "s1", "s2"]
        assert [n for t, n in server.calls if t == "analyze"] == [2, 1]  # batch_size ごとにまとめて呼ぶ
        a = res[1]
        assert a.luw[0].start == 0 and a.luw[0].end == 7
        assert a.luw_scores and min(x.luw_start_prob for x in a.luw_scores) == 0.05
        # 確率なしは別のキャッシュ
        await an.analyze(sents[:1])
        assert [n for t, n in server.calls if t == "analyze"] == [2, 1, 1]
        # 語の候補
        cands = await an.candidates(sents[2], a.suw[0].span.model_copy(update={"start": 5, "end": 6}))
        assert {(c.lemma, c.best) for c in cands} == {("て", True), ("で", False), ("だ", False)}
        # 短単位を直して長単位を作り直す：「研究所」を1語にする
        fixed = a.suw[:2] + [a.suw[2].model_copy(update={"end": 7, "surface": "研究所", "lemma": "研究所",
                                                         "pos": "名詞-普通名詞-一般"})] + a.suw[4:]
        b = await an.chunk(sents[1], fixed)
        assert b.suw[2].surface == "研究所" and b.luw[0].surface == "国立国語研究所" and b.luw[0].suw_to == 3
