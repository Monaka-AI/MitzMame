from pathlib import Path

import pytest
from sqlalchemy import select

from mitzmame.core import db as m
from mitzmame.reference.client import ReferenceClient
from mitzmame.reference.loaders import build_lexicon, load_guidelines
from mitzmame.reference.server import CallContext, build_server
from mitzmame.reviewer.dataset import import_replay

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.anyio


@pytest.fixture
def loaded(sf):
    with sf() as s:
        import_replay(s, DATA / "replay_sample.jsonl", "E0")
        load_guidelines(s, DATA / "guidelines_sample.jsonl")
    return sf


async def test_guidelines_and_logging(loaded):
    async with ReferenceClient(build_server(loaded), CallContext(run_id="r1")) as rc:
        r = await rc.call("search_guidelines", {"words": ["で"]})
        assert [x["id"] for x in r["items"]] == ["guideline:T-01"]
        r = await rc.call("search_guidelines", {"words": ["所"], "status": "decided"})
        assert r["items"] == []
    with loaded() as s:
        calls = s.scalars(select(m.McpCall)).all()
        assert [c.run_id for c in calls] == ["r1", "r1"] and calls[0].returned_ids == ["guideline:T-01"]


async def test_decisions_exclude_and_destination(loaded):
    with loaded() as s:
        sent = s.scalar(select(m.Sentence).where(m.Sentence.source_key == "doc-a:1"))
        test_docs = [str(d) for d in s.scalars(select(m.Document.id).where(m.Document.split == "test"))]
    async with ReferenceClient(build_server(loaded)) as rc:
        r = await rc.call("search_decisions", {"words": ["で"]})
        assert len(r["items"]) == 3  # t-001, t-002, t-004（t-003 は「で」を含まない）
        # 評価する文そのものの判断は返さない
        r = await rc.call("search_decisions", {"words": ["で"]}, exclude_sentence_ids=[str(sent.id)])
        assert len(r["items"]) == 2
        # 試験用の文書の判断は返さない
        r = await rc.call("search_decisions", {"words": ["で"]}, exclude_documents=test_docs)
        assert len(r["items"]) == 1 and r["items"][0]["proposed"] == "で〈て【テ】助詞-接続助詞〉"
        # 外部の LLM 向けには、公開の文書の判断だけ
        r = await rc.call("search_decisions", {"words": ["で"]}, destination="external")
        assert r["items"] == []


async def test_lookup_lexeme(sf, tmp_path):
    lex = tmp_path / "lex.csv"
    lex.write_text("研究所,1,1,100,名詞,普通名詞,一般,*,*,*,ケンキュウジョ,研究所,研究所,ケンキュージョ,研究所,ケンキュージョ,漢\n",
                   encoding="utf-8")
    with sf() as s:
        assert build_lexicon(s, lex, "test") == 1
    async with ReferenceClient(build_server(sf)) as rc:
        r = await rc.call("lookup_lexeme", {"surface": "研究所"})
        assert r["items"][0]["lemma_reading"] == "ケンキュウジョ" and r["items"][0]["goshu"] == "漢"
