"""Web API（docs/api.md）"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from mitzmame import auth
from mitzmame.api.app import create_app
from mitzmame.api.auth import CSRF_HEADER
from mitzmame.core import db as m
from mitzmame.reference.client import ReferenceClient
from mitzmame.reference.loaders import load_guidelines, load_rules
from mitzmame.reference.server import build_server
from mitzmame.reviewer.dataset import import_replay
from mitzmame.reviewer.llm import LLMResult, ModelSpec, QueueConfig
from mitzmame.reviewer.queue import Worker, enqueue

DATA = Path(__file__).parent / "data"
PW = "correct-horse-7"


class FixedLLM:
    def __init__(self, spec: ModelSpec, choice: int):
        self.spec, self.choice = spec, choice

    async def complete(self, messages, schema):
        n = schema["properties"]["choice"]["maximum"]
        return LLMResult({"choice": min(self.choice, n), "confidence": "high", "reason": self.spec.alias,
                          "evidence": [], "abstain": False}, {}, 1.0)


SPECS = {"qwen": ModelSpec(alias="qwen", model="fake/qwen", auto=["import"]),
         "swallow": ModelSpec(alias="swallow", model="fake/swallow", auto=["import"]),
         "ext": ModelSpec(alias="ext", model="fake/ext", destination="external", daily_limit=500)}
CFG = QueueConfig(prompt="choose_v3", rule_version="第4版")


@pytest.fixture
def client(sf):
    with sf() as s:
        import_replay(s, DATA / "replay_sample.jsonl", "E0")
        load_guidelines(s, DATA / "guidelines_sample.jsonl")
        load_rules(s, DATA / "rules_sample.jsonl")
        auth.create_user(s, "kento", "検討者", ["reviewer"], PW)  # 見本の疑義は判定済みなので、変えられる検討者で試す
    with TestClient(create_app(sf, SPECS, CFG)) as c:
        r = c.post("/api/v1/auth/login", json={"login_id": "kento", "password": PW})
        c.headers[CSRF_HEADER] = r.json()["csrf_token"]
        yield c, sf


async def work(sf, choices: dict[str, int]):
    llms = {k: FixedLLM(SPECS[k], v) for k, v in choices.items()}
    async with ReferenceClient(build_server(sf)) as ref:
        w = Worker(sf, SPECS, CFG, ref, models=list(choices), llm_factory=lambda spec: llms[spec.alias])
        return await w.run(once=True)


def flag_id(c, item: str) -> str:
    items = c.get("/api/v1/datasets/E0/flags").json()["items"]
    return next(x["id"] for x in items if x["item_key"] == item)


def test_health_models_datasets(client):
    c, _ = client
    assert c.get("/api/v1/health").json()["status"] == "ok"
    ms = {x["alias"]: x for x in c.get("/api/v1/models").json()}
    assert ms["ext"]["destination"] == "external" and ms["ext"]["daily_limit"] == 500
    assert "api_key" not in str(ms)
    ds = c.get("/api/v1/datasets").json()
    assert [(x["name"], x["flags"], x["decided"]) for x in ds] == [("E0", 4, 4)]
    lst = c.get("/api/v1/datasets/E0/flags", params={"split": "test"}).json()
    assert lst["total"] == 3 and all(x["split"] == "test" for x in lst["items"])
    assert c.get("/api/v1/datasets/nothing/flags").status_code == 404
    assert c.get("/openapi.json").status_code == 200


@pytest.mark.anyio
async def test_recommendations_after_worker(client):
    c, sf = client
    fid = flag_id(c, "t-002")  # 候補が3つ
    d = c.get(f"/api/v1/flags/{fid}").json()
    assert d["recommendation"]["summary"] == "none" and len(d["candidates"]) == 3
    assert d["span"] == "で" and d["sentence"] == "家に入らないで帰る"
    # 自動の2モデルを積んで流す：割れる
    with sf() as s:
        enqueue(s, [__import__("uuid").UUID(fid)], [SPECS["qwen"], SPECS["swallow"]], "import", CFG.prompt)
    assert c.get(f"/api/v1/flags/{fid}/recommendation").json()["pending"] == ["qwen", "swallow"]
    await work(sf, {"qwen": 2, "swallow": 3})
    r = c.get(f"/api/v1/flags/{fid}/recommendation").json()
    assert r["summary"] == "split" and r["pick"] is None
    assert r["votes"] == {"2": ["qwen"], "3": ["swallow"]}
    split = c.get("/api/v1/datasets/E0/flags", params={"summary": "split"}).json()
    assert [x["id"] for x in split["items"]] == [fid]
    q = c.get("/api/v1/queue").json()
    assert q["total"] == {"done": 2} and q["pending"] == 0


@pytest.mark.anyio
async def test_analyze_on_demand(client):
    c, sf = client
    fid = flag_id(c, "t-001")
    body = {"models": ["qwen"]}
    r = c.post(f"/api/v1/flags/{fid}/analyze", json=body)
    assert r.status_code == 202 and r.json()["added"] == 1
    assert c.post(f"/api/v1/flags/{fid}/analyze", json=body).json()["already_queued"] == 1
    # 外部のモデルには、公開でないデータは送れない
    r = c.post(f"/api/v1/flags/{fid}/analyze", json={"models": ["ext"]})
    assert r.status_code == 403 and "外部" in r.json()["detail"]
    assert c.post(f"/api/v1/flags/{fid}/analyze", json={"models": ["nope"]}).status_code == 422
    with sf() as s:
        job = s.scalars(select(m.ReviewJob)).one()
        assert (job.trigger, job.priority, job.requested_by) == ("on_demand", CFG.on_demand_priority, "kento")
    await work(sf, {"qwen": 2})
    r = c.get(f"/api/v1/flags/{fid}/recommendation").json()
    assert r["summary"] == "single" and r["pick"] == 2


@pytest.mark.anyio
async def test_decisions(client):
    c, sf = client
    fid = flag_id(c, "t-002")
    with sf() as s:
        enqueue(s, [__import__("uuid").UUID(fid)], [SPECS["qwen"], SPECS["swallow"]], "import", CFG.prompt)
    await work(sf, {"qwen": 2, "swallow": 3})
    url = f"/api/v1/flags/{fid}/decisions"
    assert c.post(url, json={"status": "confirmed"}).status_code == 422          # choice がない
    assert c.post(url, json={"choice": 4}).status_code == 422                    # 範囲の外
    assert c.post(url, json={"choice": 3, "adopted_model": "qwen"}).status_code == 422  # qwen は候補2
    r = c.post(url, json={"choice": 2, "adopted_model": "qwen", "memo": "目安 1.6-04"})
    assert r.status_code == 201
    d = r.json()
    assert (d["choice"], d["adopted_model"], d["followed"], d["user"], d["rule_version"]) == (2, "qwen", ["qwen"], "kento", "第4版")
    h = c.post(url, json={"status": "hold", "memo": "要相談"}).json()
    assert h["status"] == "hold" and h["choice"] is None
    detail = c.get(f"/api/v1/flags/{fid}").json()
    assert [x["status"] for x in detail["decisions"]][-2:] == ["confirmed", "hold"]
    with sf() as s:
        dec = s.scalars(select(m.Decision).where(m.Decision.user == "kento", m.Decision.proposal_id.is_not(None))).one()
        assert dec.correct_analysis == s.get(m.Flag, dec.flag_id).candidates[1]
        assert dec.meta["summary"] == "split"
    # 判定のない疑義だけ：t-002 は判定したので出ない
    und = c.get("/api/v1/datasets/E0/flags", params={"undecided": True}).json()
    assert fid not in [x["id"] for x in und["items"]]


@pytest.fixture
def anyio_backend():
    return "asyncio"
