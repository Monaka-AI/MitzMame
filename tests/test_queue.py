"""待ち行列・ワーカー・複数の推奨（docs/multi-llm-design.md）"""

from pathlib import Path

import pytest
from sqlalchemy import func, select

from mitzmame.core import db as m
from mitzmame.reference.client import ReferenceClient
from mitzmame.reference.loaders import load_guidelines, load_rules
from mitzmame.reference.server import build_server
from mitzmame.reviewer.dataset import import_replay
from mitzmame.reviewer.llm import DataClassificationError, LLMResult, ModelSpec, QueueConfig
from mitzmame.reviewer.queue import (SERVICE, Worker, auto_models, dataset_flag_ids, enqueue, recommendations,
                                     refresh, retry_failed)

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.anyio
PROMPT = "choose_v3"


class FixedLLM:
    """いつも同じ候補を選ぶ LLM（候補の数を超えるときは候補1）"""

    def __init__(self, spec: ModelSpec, choice: int):
        self.spec, self.choice, self.prompts = spec, choice, []

    async def complete(self, messages, schema):
        self.prompts.append(messages[-1]["content"])
        n = schema["properties"]["choice"]["maximum"]
        c = self.choice if self.choice <= n else 1
        return LLMResult({"choice": c, "confidence": "high", "reason": f"{self.spec.alias}", "evidence": [],
                          "abstain": False}, {}, 1.0)


def specs(**extra) -> dict[str, ModelSpec]:
    out = {"a": ModelSpec(alias="a", model="fake/a", auto=["import", "update"]),
           "b": ModelSpec(alias="b", model="fake/b", auto=["import"])}
    out.update(extra)
    return out


@pytest.fixture
def loaded(sf):
    with sf() as s:
        run, _ = import_replay(s, DATA / "replay_sample.jsonl", "E0")
        load_guidelines(s, DATA / "guidelines_sample.jsonl")
        load_rules(s, DATA / "rules_sample.jsonl")
        ids = list(s.scalars(select(m.Flag.id).where(m.Flag.run_id == run.id)))
    return sf, ids


def worker(sf, sp, ref, llms: dict, **kw) -> Worker:
    return Worker(sf, sp, QueueConfig(prompt=PROMPT), ref, llm_factory=lambda spec: llms[spec.alias], **kw)


async def test_enqueue_work_and_recommend(loaded):
    sf, ids = loaded
    sp = specs()
    with sf() as s:
        assert [x.alias for x in auto_models(sp, "update")] == ["a"]
        r = enqueue(s, ids, auto_models(sp, "import"), "import", PROMPT)
        assert r.added == 8
        assert enqueue(s, ids, auto_models(sp, "import"), "import", PROMPT).already_queued == 8  # 二重に積まない
        # オンデマンドは優先度が高いので先に流れる
        enqueue(s, ids[:1], [ModelSpec(alias="c", model="fake/c")], "on_demand", PROMPT, priority=10)
    llms = {"a": FixedLLM(sp["a"], 1), "b": FixedLLM(sp["b"], 2), "c": FixedLLM(ModelSpec(alias="c", model="fake/c"), 2)}
    sp["c"] = llms["c"].spec
    order = []
    async with ReferenceClient(build_server(sf)) as ref:
        w = worker(sf, sp, ref, llms, log=order.append)
        done = await w.run(once=True)
    assert done == {"done": 9}
    assert order[0].startswith("c\t")
    with sf() as s:
        runs = s.scalars(select(m.AnalysisRun).where(m.AnalysisRun.kind == SERVICE)).all()
        assert sorted(r.name for r in runs) == ["a/choose_v3", "b/choose_v3", "c/choose_v3"]
        jobs = s.scalars(select(m.ReviewJob)).all()
        assert all(j.status == "done" and j.proposal_id for j in jobs)
        assert all(p.input_hash for p in s.scalars(select(m.Proposal).where(m.Proposal.run_id.in_([r.id for r in runs]))))
        recs = {r.flag_id: r for r in recommendations(s, ids)}
        first = recs[str(ids[0])]
        assert first.summary == "split" and first.votes == {1: ["a"], 2: ["b", "c"]}
        assert {r.summary for r in recs.values()} <= {"split", "agree"}
        # 入力が変わっていなければ積まない。force なら積む
        again = enqueue(s, ids, auto_models(sp, "import"), "import", PROMPT)
        assert again.added == 0 and again.up_to_date == 8
        assert enqueue(s, ids[:1], [sp["a"]], "on_demand", PROMPT, force=True).added == 1
        assert recommendations(s, ids[:1])[0].pending == ["a"]


async def test_refresh_marks_stale_and_requeues(loaded):
    sf, ids = loaded
    sp = specs()
    with sf() as s:
        enqueue(s, ids, auto_models(sp, "import"), "import", PROMPT)
    async with ReferenceClient(build_server(sf)) as ref:
        await worker(sf, sp, ref, {"a": FixedLLM(sp["a"], 1), "b": FixedLLM(sp["b"], 1)}).run()
    with sf() as s:
        flag = s.get(m.Flag, ids[0])
        sent = s.get(m.Sentence, flag.sentence_id)
        sent.context_after = ["更新された後ろの文。"]
        s.commit()
        marked, r = refresh(s, sp, PROMPT, "E0")
        assert marked == 2               # a と b の提案が古くなる
        assert r.added == 1              # 積み直すのは auto に update のある a だけ
        rec = recommendations(s, ids[:1])[0]
        assert all(p.stale for p in rec.proposals) and rec.summary == "none" and rec.pending == ["a"]
        assert dataset_flag_ids(s, "E0") == sorted(ids, key=lambda i: s.get(m.Flag, i).item_key)


async def test_external_only_public(loaded):
    sf, ids = loaded
    ext = ModelSpec(alias="x", model="fake/x", destination="external", auto=["import"])
    sp = {"x": ext}
    with sf() as s:
        doc_a = s.scalar(select(m.Document).where(m.Document.name == "doc-a"))
        doc_a.classification = "public"
        sent = s.scalar(select(m.Sentence).where(m.Sentence.document_id == doc_a.id))
        sent.context_before = ["文脈いち。", "文脈に。"]
        sent.context_after = ["文脈さん。", "文脈よん。"]
        s.commit()
        r = enqueue(s, ids, [ext], "import", PROMPT)
        assert r.added == 1 and r.refused == 3      # 公開の doc-a の1件だけ積む
        with pytest.raises(DataClassificationError):
            enqueue(s, ids, [ext], "on_demand", PROMPT, strict=True)
    llm = FixedLLM(ext, 1)
    async with ReferenceClient(build_server(sf)) as ref:
        assert await worker(sf, sp, ref, {"x": llm}).run() == {"done": 1}
    assert "文脈に。" in llm.prompts[0] and "文脈さん。" in llm.prompts[0]
    assert "文脈いち。" not in llm.prompts[0] and "文脈よん。" not in llm.prompts[0]  # 外部へは前後1文だけ

    # 積んだあとで区分が厳しくなったら、ワーカーが止める（二重の止め）
    with sf() as s:
        enqueue(s, ids, [ext], "on_demand", PROMPT, force=True)
        s.scalar(select(m.Document).where(m.Document.name == "doc-a")).classification = "internal"
        s.commit()
    async with ReferenceClient(build_server(sf)) as ref:
        assert await worker(sf, sp, ref, {"x": llm}).run() == {"refused": 1}
    assert len(llm.prompts) == 1
    with sf() as s:
        assert s.scalar(select(func.count()).select_from(m.LlmCall)) == 1


async def test_daily_limit_and_retry(loaded):
    sf, ids = loaded
    lim = ModelSpec(alias="x", model="fake/x", daily_limit=1)
    with sf() as s:
        enqueue(s, ids, [lim], "on_demand", PROMPT)

    class Broken(FixedLLM):
        async def complete(self, messages, schema):
            self.prompts.append(1)
            return LLMResult(None, {}, 1.0, error="ConnectionError: 接続できません")

    llm = Broken(lim, 1)
    async with ReferenceClient(build_server(sf)) as ref:
        assert await worker(sf, {"x": lim}, ref, {"x": llm}).run() == {"failed": 1}  # 1日1回まで
    with sf() as s:
        assert s.scalar(select(func.count()).select_from(m.ReviewJob).where(m.ReviewJob.status == "queued")) == 3
        assert retry_failed(s) == 1
