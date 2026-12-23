from pathlib import Path

import pytest
from sqlalchemy import select

from mitzmame.core import db as m
from mitzmame.evaluation.score import gold_for, score_run, verdict
from mitzmame.reference.client import ReferenceClient
from mitzmame.reference.loaders import load_guidelines, load_rules
from mitzmame.reference.server import build_server
from mitzmame.reviewer.dataset import import_replay
from mitzmame.reviewer.llm import DataClassificationError, LLMResult, ModelSpec
from mitzmame.reviewer.run import Reviewer, ReviewSettings, validate_output

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.anyio


class FakeLLM:
    """決まった規則で答える LLM：根拠に T-01 があれば「て」を選ぶ。なければ候補1"""

    def __init__(self, destination="local"):
        self.spec = ModelSpec(alias="fake", model="fake/model", destination=destination)
        self.prompts = []

    async def complete(self, messages, schema):
        user = messages[-1]["content"]
        self.prompts.append(user)
        n = schema["properties"]["choice"]["maximum"]
        choice, ev = 1, []
        if "[guideline:T-01]" in user:
            for i in range(1, n + 1):
                if f"{i}. で〈て【テ】" in user:
                    choice, ev = i, ["guideline:T-01", "guideline:NOT-GIVEN"]
        return LLMResult({"choice": choice, "confidence": "high", "reason": "test", "evidence": ev, "abstain": False}, {}, 1.0)


@pytest.fixture
def loaded(sf):
    with sf() as s:
        run, n = import_replay(s, DATA / "replay_sample.jsonl", "E0")
        assert n == 4
        assert import_replay(s, DATA / "replay_sample.jsonl", "E0")[1] == 0  # 2回目は足さない
        load_guidelines(s, DATA / "guidelines_sample.jsonl")
        load_rules(s, DATA / "rules_sample.jsonl")
    return sf, run.id


async def test_review_run_and_score(loaded):
    sf, import_id = loaded
    llm = FakeLLM()
    async with ReferenceClient(build_server(sf)) as ref:
        run = await Reviewer(sf, llm, ref, ReviewSettings(dataset="E0", model_alias="fake")).run()
    with sf() as s:
        props = {p.flag_id: p for p in s.scalars(select(m.Proposal).where(m.Proposal.run_id == run.id))}
        assert len(props) == 4 and all(p.valid for p in props.values())
        warn = [p.error for p in props.values() if p.error]
        assert warn and "NOT-GIVEN" in warn[0]  # 渡していない根拠の id は取り除いて警告
        assert all("guideline:NOT-GIVEN" not in p.evidence for p in props.values())
        # 試験用の文書（doc-b）の判断は根拠に出ない
        assert not any("過去の判断" in p and "入らないで" in p for p in llm.prompts)
        rep = score_run(s, run.id).as_dict()
        base = score_run(s, import_id).as_dict()
    # t-001 正しい（て）、t-002 正しい（て）、t-003 判定待ち、t-004 候補1（判定は「候補2 ではない」）→ 判定待ち
    assert rep["counts"] == {"correct": 2, "pending": 2}
    assert rep["change_precision"]["k"] == 2 and rep["agreement_with_baseline"]["n"] == 4
    # 基準（Claude）：t-001 正、t-002 誤、t-003 待、t-004 誤
    assert base["counts"] == {"correct": 1, "incorrect": 2, "pending": 1}
    assert base["change_precision_by_confidence"]["high"]["k"] == 1


async def test_resume_skips_done(loaded):
    sf, _ = loaded
    async with ReferenceClient(build_server(sf)) as ref:
        rv = Reviewer(sf, FakeLLM(), ref, ReviewSettings(dataset="E0", model_alias="fake", limit=2))
        run = await rv.run()
        rv.s.limit = None
        await rv.run(resume=run.id)
    with sf() as s:
        assert len(s.scalars(select(m.Proposal).where(m.Proposal.run_id == run.id)).all()) == 4


async def test_external_refused_for_internal_data(loaded):
    sf, _ = loaded
    with pytest.raises(DataClassificationError):
        await Reviewer(sf, FakeLLM("external"), None, ReviewSettings(dataset="E0", model_alias="fake", evidence="none")).run()


def test_validate_output():
    assert validate_output({"choice": 3, "confidence": "high"}, 2, set())[0] is None
    assert validate_output({"choice": 1, "confidence": "sure"}, 2, set())[0] is None
    out, err = validate_output({"choice": 2, "confidence": "low"}, 2, set())
    assert out.choice == 2 and err is None


def test_verdict_rules():
    from mitzmame.reviewer.dataset import ReplayItem  # noqa: F401
    from mitzmame.evaluation.score import Gold
    assert verdict(2, True, Gold(choice=2)) == "correct"
    assert verdict(1, True, Gold(in_candidates=False)) == "incorrect"
    assert verdict(2, True, Gold(not_choice=2)) == "incorrect"
    assert verdict(1, True, Gold(not_choice=2)) == "pending"
    assert verdict(None, False, Gold(choice=1)) == "invalid"


def test_rule_queries():
    from mitzmame.core.notation import parse_suws
    from mitzmame.reviewer.rulekeys import rule_queries
    de = [parse_suws("で〈で【デ】助詞-格助詞〉"), parse_suws("で〈だ【ダ】助動詞・連用形-一般〉")]
    assert [q.query for q in rule_queries(de)] == ["「で」"]
    sho = [parse_suws("研究〈研究【ケンキュウ】名詞-普通名詞-サ変可能〉＋所〈所【ショ】接尾辞-名詞的-一般〉"),
           parse_suws("研究所〈研究所【ケンキュウジョ】名詞-普通名詞-一般〉")]
    assert [(q.query, q.in_title) for q in rule_queries(sho)] == [("名詞と接辞", True), ("研究所", False)]
    nm = [parse_suws("所〈所【ショ】接尾辞-名詞的-一般〉"), parse_suws("所〈所【トコロ】名詞-普通名詞-一般〉")]
    assert [q.query for q in rule_queries(nm)] == ["「所」", "名詞と接辞"]


@pytest.mark.anyio
async def test_rules_in_prompt(loaded):
    sf, _ = loaded
    llm = FakeLLM()
    async with ReferenceClient(build_server(sf)) as ref:
        await Reviewer(sf, llm, ref, ReviewSettings(dataset="E0", model_alias="fake", rule_version="テスト版")).run()
    joined = "\n".join(llm.prompts)
    assert "[rule:テスト版:同語異語判別規程/細則8/1]" in joined and "形状詞に後続する「で」は助動詞とする" in joined
    # 節の見出しで当たったので、節の説明（目的）と条の一覧も渡す。前文は一覧に出さない
    assert "[rule:テスト版:同語異語判別規程/細則8]" in joined and "条の一覧：" in joined
    assert "仕分ける基準を定める" in joined and "- 前文" not in joined and "[rule:テスト版:同語異語判別規程/細則8/0]" not in joined
    with sf() as s:  # 規程の検索も mcp_call に残る
        tools = {c.tool for c in s.scalars(select(m.McpCall))}
    assert {"search_rules", "get_rule"} <= tools


def test_score_article_uses_neighbors_and_direction():
    from mitzmame.core.notation import parse_suws
    from mitzmame.reviewer.rulekeys import context_terms, score_article
    de = [parse_suws("で〈で【デ】助詞-格助詞〉"), parse_suws("で〈だ【ダ】助動詞・連用形-一般〉")]
    after_keiyo = context_terms(de, {"surface": "静か", "lemma": "静か", "pos": "形状詞-一般"}, None)
    after_noun = context_terms(de, {"surface": "学生", "lemma": "学生", "pos": "名詞-普通名詞-一般"}, None)
    keiyo = "1  形状詞に後続する「で」は，助動詞一連用形とする。"
    other = "9  上記のいずれにも該当しないものは格助詞とする。"
    assert score_article(keiyo, after_keiyo) > score_article(other, after_keiyo)
    assert score_article(keiyo, after_noun) < score_article(other, after_noun)
    # 「格助詞後続」は後ろの語のこと。前に格助詞があっても点を足さない
    v = [parse_suws("待つ〈待つ【マツ】動詞-一般・終止形-一般〉"), parse_suws("待つ〈待つ【マツ】動詞-一般・連体形-一般〉")]
    head = "4  格助詞・係助詞後続"
    before = context_terms(v, {"surface": "を", "lemma": "を", "pos": "助詞-格助詞"}, None)
    after = context_terms(v, None, {"surface": "を", "lemma": "を", "pos": "助詞-格助詞"})
    assert score_article(head, before) < score_article(head, after)


def test_decision_evidence_text():
    from mitzmame.reviewer.run import _evidence_text
    t = _evidence_text({"id": "decision:x", "span_text": "で", "context": "外に出ない［で］待つ",
                        "similar_points": ["同じ表層", "同じ候補"], "proposal_status": "correct",
                        "proposed": "で〈て【テ】助詞-接続助詞〉", "correct_analysis": None, "acceptable": []})
    assert t == "過去の判断（似ている点：同じ表層・同じ候補）：外に出ない［で］待つ\n正しい解析：で〈て【テ】助詞-接続助詞〉"


def test_potential_verb():
    from mitzmame.core.models import Suw
    from mitzmame.reviewer.rulekeys import potential_verb
    v = lambda lemma, r: [Suw(start=0, end=2, surface="きれ", lemma=lemma, lemma_reading=r, pos="動詞-非自立可能")]
    assert potential_verb([v("切る", "キル"), v("切れる", "キレル")]) == {"可能動詞"}
    assert potential_verb([v("行う", "オコナウ"), v("行く", "イク")]) == set()


def test_output_schema_limits_evidence_and_keeps_prompt_order():
    """根拠は渡した id からだけ選ばせ、書く順はプロンプトの例にそろえる"""
    from mitzmame.reviewer.run import output_schema
    sc = output_schema(2, ["rule:a", "guideline:b", "rule:a"])
    assert sc["properties"]["evidence"] == {"type": "array", "items": {"type": "string", "enum": ["rule:a", "guideline:b"]},
                                            "maxItems": 2}
    assert list(sc["properties"]) == ["reason", "choice", "confidence", "evidence", "abstain"] == sc["required"]
    assert output_schema(2, [])["properties"]["evidence"]["maxItems"] == 0
    assert list(output_schema(2, [], reason_first=False)["properties"])[0] == "choice"
