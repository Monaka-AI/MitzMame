"""本物の Monaka MCP に対する契約テスト（MCP 設計書 4.6）

    MITZMAME_MONAKA_CMD="/path/to/monaka_mcp --model bccwj_core_bigbird_onnx_int8" pytest -m monaka
"""

import os
import shlex

import pytest

from mitzmame.analyzer.client import MonakaAnalyzer, MonakaConfig
from mitzmame.core.models import SentenceIn, check_suw_sequence

CMD = os.environ.get("MITZMAME_MONAKA_CMD")
pytestmark = [pytest.mark.anyio, pytest.mark.monaka,
              pytest.mark.skipif(not CMD, reason="MITZMAME_MONAKA_CMD が未設定")]

SENTENCES = ["外に出ないで待つ", "国立国語研究所へ行く", "今日は いい天気ですね"]


@pytest.fixture
def config():
    cmd = shlex.split(CMD or "")
    return MonakaConfig(command=cmd[0] if cmd else None, args=cmd[1:])


async def test_tools_and_analysis(config):
    async with MonakaAnalyzer(config=config) as an:
        assert "segment_luw" in an.tools or "analyze" in an.tools
        assert an.server_version
        for i, text in enumerate(SENTENCES):
            a = (await an.analyze([SentenceIn(id=str(i), text=text)]))[0]
            check_suw_sequence(text, a.suw)  # 連結すると文に戻る・文字位置が正しい
            assert all(s.lemma and s.pos for s in a.suw)
            # 長単位は短単位を漏れなく覆う
            assert a.luw[0].suw_from == 0 and a.luw[-1].suw_to == len(a.suw)
            assert all(x.suw_to == y.suw_from for x, y in zip(a.luw, a.luw[1:]))
            assert a.analyzer.dic_version


async def test_nbest(config):
    async with MonakaAnalyzer(config=config) as an:
        nb = await an.nbest(SentenceIn(id="n", text=SENTENCES[0]), n=3)
        assert nb and nb[0].rank == 1
        for x in nb:
            check_suw_sequence(SENTENCES[0], x.suw)


async def test_annotation_tools(config):
    """Monaka の dev/annotation で追加されたツール（設計書 4.2〜4.5）"""
    async with MonakaAnalyzer(config=config) as an:
        if "analyze" not in an.tools:
            pytest.skip("この Monaka には analyze がない（dev/annotation より前）")
        assert {"suw_nbest", "suw_candidates", "chunk_suw"} <= an.tools
        sents = [SentenceIn(id=str(i), text=t) for i, t in enumerate(SENTENCES)]
        res = await an.analyze(sents, with_scores=True)
        assert [a.sentence_id for a in res] == ["0", "1", "2"]  # 分割せず、ID のとおりに返る
        for a in res:
            assert a.analyzer.note is None and a.analyzer.version and a.analyzer.dic_version
            assert all(s.lemma_reading is not None for s in a.suw)
            assert a.luw_scores and len(a.luw_scores) == len(a.suw)
            for l in a.luw:
                assert a.text[l.start:l.end] == l.surface
        # N-best の1位は analyze の短単位と同じ
        nb = await an.nbest(sents[0], n=5)
        assert [s.surface for s in nb[0].suw] == [s.surface for s in res[0].suw]
        assert all(x.cost is not None for x in nb)
        # 語の候補は範囲に重なり、最良の解析の語を含む
        a = res[0]
        de = next(s for s in a.suw if s.surface == "で")
        cands = await an.candidates(sents[0], de.span, min_prob=0.0)
        assert cands and all(c.start < de.end and de.start < c.end for c in cands)
        assert any(c.best and c.lemma == de.lemma for c in cands)
        # 渡した短単位で長単位を作り直す（そのまま渡せば analyze と同じ長単位になる）
        b = await an.chunk(sents[1], res[1].suw)
        assert [(l.suw_from, l.suw_to) for l in b.luw] == [(l.suw_from, l.suw_to) for l in res[1].luw]
