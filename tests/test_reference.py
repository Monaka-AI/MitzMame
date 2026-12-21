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


async def test_decisions_ranked_by_similarity(loaded):
    with loaded() as s:
        sent = s.scalar(select(m.Sentence).where(m.Sentence.source_key == "doc-a:1"))  # 外に出ない［で］待つ
    q = {"words": ["で", "て"], "span": "で",
         "analyses": ["で〈で【デ】助詞-接続助詞〉", "で〈て【テ】助詞-接続助詞〉"],
         "pos_sets": ["助詞-接続助詞", "助詞-接続助詞"], "left": "外に出ない", "right": "待つ"}
    async with ReferenceClient(build_server(loaded)) as rc:
        r = await rc.call("search_decisions", q, exclude_sentence_ids=[str(sent.id)])
        # 家に入らない［で］帰る（同じ表層・候補2つ・直前「ない」）が、外［で］待つ（同じ表層・候補1つ・直後「待つ」）より上
        assert [x["context"] for x in r["items"]] == ["家に入らない［で］帰る", "外［で］待つ"]
        top = r["items"][0]
        assert top["similarity"] == 3 + 4 + 2 and "直前「ない」" in top["similar_points"]
        # 最低点を上げると、似ていない判断は返さない
        r = await rc.call("search_decisions", {**q, "min_score": 8}, exclude_sentence_ids=[str(sent.id)])
        assert len(r["items"]) == 1


def test_similarity_words_and_pos_set():
    from mitzmame.reference.similar import Query, similarity
    q = Query(span="で", analyses=["a", "b"], pos_sets=["助詞-格助詞", "助動詞"], left="学生", right="ある",
              left_word="学生")
    c = Query(span="で", analyses=["a", "b"], pos_sets=["助動詞", "助詞-格助詞"], left="先生", right="ない",
              left_word="学生")
    score, why = similarity(q, c)
    assert score == 3 + 5 + 2 + 2 and why == ["同じ表層", "同じ候補", "同じ品詞の迷い", "前の語「学生」"]
    assert similarity(Query(span="で"), Query(span="に"))[0] == 0


async def test_lookup_lexeme(sf, tmp_path):
    lex = tmp_path / "lex.csv"
    lex.write_text("研究所,1,1,100,名詞,普通名詞,一般,*,*,*,ケンキュウジョ,研究所,研究所,ケンキュージョ,研究所,ケンキュージョ,漢\n",
                   encoding="utf-8")
    with sf() as s:
        assert build_lexicon(s, lex, "test") == 1
    async with ReferenceClient(build_server(sf)) as rc:
        r = await rc.call("lookup_lexeme", {"surface": "研究所"})
        assert r["items"][0]["lemma_reading"] == "ケンキュウジョ" and r["items"][0]["goshu"] == "漢"


def test_split_rulebook():
    from mitzmame.reference.rulebook import split_rules
    # 版面のテキストをまねた作例（ページの末尾はノンブル）
    p1 = """はじめに
 本書は規程をまとめたものである。
                                   1
"""
    p2 = """皿     短単位認定規程       Version   1．3
第1    短単位認定規程
 短単位は，最小単位が結合したものである。
1   一般
    原則として，最小単位2個の1次結合は1短単位とする。
1．1 以下に挙げるものは，全体で1短単位とする。
（1）略称
補則4の1      体言＋動詞
                                   一   63一
"""
    p3 = """資料    要注意語
「一が〜」
ID   代表形      品詞
568アメガシタ      名詞
                                  （1）
"""
    rows = split_rules(["", p1, p2, p3], "第4版", first_page=2)
    assert [r["code"] for r in rows] == ["はじめに", "短単位認定規程", "短単位認定規程/第1/前文", "短単位認定規程/第1/1",
                                         "短単位認定規程/第1/1．1", "短単位認定規程/第1/補則4の1", "要注意語", "要注意語/が/p(1)"]
    r = rows[4]
    assert r["version"] == "第4版" and r["title"].endswith("1．1 以下に挙げるものは，全体で1短単位とする。（p.63）")
    assert "（1）略称" in r["text"] and "63" not in r["text"]


def test_code_order():
    from mitzmame.reference.server import _code_order
    codes = ["a/2．10", "a/補則1", "a/2．9", "a/前文", "a/1#2", "a/1", "a/10"]
    assert sorted(codes, key=_code_order) == ["a/前文", "a/1", "a/1#2", "a/2．9", "a/2．10", "a/10", "a/補則1"]


async def test_guidelines_when(sf, tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join([
        '{"code": "W-1", "keys": [], "when": {"pos_all": ["副詞", "形状詞"]}, "text": "副詞と形状詞なら副詞（作例）"}',
        '{"code": "W-2", "keys": [], "when": {"pos_each": ["名詞-固有名詞-人名"], "diff_any": ["品詞（細分類）"]}, "text": "人名の種類（作例）"}',
        '{"code": "W-3", "keys": ["町"], "when": {"diff_any": ["読み"]}, "text": "町の読み（作例）"}',
        '{"code": "W-4", "keys": [], "text": "条件も語もない目安は引かない（作例）"}']), encoding="utf-8")
    with sf() as s:
        load_guidelines(s, p)
    async with ReferenceClient(build_server(sf)) as rc:
        ids = lambda r: [x["id"] for x in r["items"]]
        r = await rc.call("search_guidelines", {"words": ["ばりばり"], "pos": [["副詞"], ["形状詞-一般"]], "diffs": ["品詞（大分類）"]})
        assert ids(r) == ["guideline:W-1"]
        # 人名が一部の候補にしかないときは引かない（pos_each）
        r = await rc.call("search_guidelines", {"words": ["オ"], "pos": [["名詞-普通名詞-一般"], ["名詞-固有名詞-人名-姓"]],
                                                "diffs": ["品詞（細分類）"]})
        assert ids(r) == []
        r = await rc.call("search_guidelines", {"words": ["ペ"], "pos": [["名詞-固有名詞-人名-一般"], ["名詞-固有名詞-人名-姓"]],
                                                "diffs": ["品詞（細分類）"]})
        assert ids(r) == ["guideline:W-2"]
        # 語があっても条件（読みの違い）がなければ引かない。品詞・違いを渡さない呼び出しでも、条件のない目安は引ける
        assert ids(await rc.call("search_guidelines", {"words": ["町"], "diffs": ["境界"]})) == []
        assert ids(await rc.call("search_guidelines", {"words": ["町"], "diffs": ["読み"]})) == ["guideline:W-3"]
