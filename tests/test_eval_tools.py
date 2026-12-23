"""考える出力の読み取り、評価のバンドル（eval bundle）と実行の取り込み（eval merge-runs）"""

from pathlib import Path

import pytest
from sqlalchemy import func, select

from mitzmame.core import db as m
from mitzmame.evaluation.bundle import BundleError, make_bundle, merge_runs
from mitzmame.evaluation.compare import build, thinking_enabled
from mitzmame.reference.client import ReferenceClient
from mitzmame.reference.loaders import load_guidelines, load_rules
from mitzmame.reference.server import build_server
from mitzmame.reviewer.dataset import import_replay
from mitzmame.reviewer.llm import LiteLLMChat, LLMResult, ModelSpec, parse_json, reasoning_text, strip_thinking
from mitzmame.reviewer.run import Reviewer, ReviewSettings

DATA = Path(__file__).parent / "data"


def test_strip_thinking_and_parse():
    assert parse_json('<think>候補2は…{"choice": 9}</think>\n{"choice": 1}') == {"choice": 1}
    assert parse_json('考えた内容（開きタグはテンプレート側）</think>```json\n{"choice": 2}\n```') == {"choice": 2}
    assert strip_thinking("<think>途中で切れた") == ""
    assert strip_thinking('{"choice": 1}') == '{"choice": 1}'
    with pytest.raises(ValueError):
        parse_json("<think>途中で切れた")


def test_reasoning_text_and_params():
    raw = {"choices": [{"message": {"content": '{"choice": 1}', "reasoning_content": "まず規程を見る"}}]}
    assert reasoning_text(raw) == "まず規程を見る"
    raw = {"choices": [{"message": {"content": '<think>まず規程</think>{"choice": 1}'}}]}
    assert reasoning_text(raw) == "まず規程"
    assert reasoning_text({}) == ""
    spec = ModelSpec(alias="x", model="hosted_vllm/x", extra={"api_key": "secret", "max_tokens": 16384,
                                                              "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}})
    p = LiteLLMChat(spec).params()
    assert "api_key" not in p and p["max_tokens"] == 16384
    assert thinking_enabled(p)
    assert not thinking_enabled({"temperature": 0})
    assert thinking_enabled({"reasoning_effort": "high"})


class FixedLLM:
    def __init__(self, alias: str, choice: int):
        self.spec, self.choice = ModelSpec(alias=alias, model=f"fake/{alias}"), choice

    async def complete(self, messages, schema):
        n = schema["properties"]["choice"]["maximum"]
        return LLMResult({"choice": min(self.choice, n), "confidence": "high", "reason": "", "evidence": [],
                          "abstain": False}, {"choices": [{"message": {"content": "{}", "reasoning_content": "考えた"}}]}, 5.0)


async def _review(sf, alias: str, choice: int) -> str:
    async with ReferenceClient(build_server(sf)) as ref:
        run = await Reviewer(sf, FixedLLM(alias, choice), ref,
                             ReviewSettings(dataset="E0", model_alias=alias, prompt="choose_v3")).run()
    return str(run.id)


@pytest.mark.anyio
async def test_bundle_and_merge(tmp_path):
    src = tmp_path / "work.sqlite"
    sf = m.session_factory(e := m.make_engine(f"sqlite:///{src}"))
    m.init_db(e)
    with sf() as s:
        import_replay(s, DATA / "replay_sample.jsonl", "E0")
        load_guidelines(s, DATA / "guidelines_sample.jsonl")
        load_rules(s, DATA / "rules_sample.jsonl")
    first = await _review(sf, "local-a", 1)
    e.dispose()

    out = tmp_path / "bundle" / "E0.sqlite"
    man = make_bundle(src, out, "E0")
    assert man["counts"]["removed_runs"] == 1 and man["counts"]["flags"] == 4
    assert man["corpora"] == [{"name": "テスト", "classification": "internal"}]
    assert (tmp_path / "bundle" / "E0.json").exists()
    with pytest.raises(BundleError):
        make_bundle(src, out, "E0")  # 上書きしない

    bsf = m.session_factory(be := m.make_engine(f"sqlite:///{out}"))
    with bsf() as s:
        assert s.scalar(select(func.count()).select_from(m.LlmCall)) == 0
        assert s.scalar(select(func.count()).select_from(m.Proposal)) == 4  # 基準の提案は残る
        assert s.scalar(select(func.count()).select_from(m.Rule)) > 0
    # 別の環境で流した（つもり）
    remote = await _review(bsf, "big-think", 2)
    be.dispose()

    assert merge_runs(f"sqlite:///{out}", f"sqlite:///{src}") == [remote]
    assert merge_runs(f"sqlite:///{out}", f"sqlite:///{src}") == []  # 二度は取り込まない
    sf = m.session_factory(e := m.make_engine(f"sqlite:///{src}"))
    with sf() as s:
        c = build(s, "E0", runs=[first, remote], pairs=[(first, remote)])
        assert len([x for x in c.systems if x.run is not None and x.run.kind == "review"]) == 2
        info = next(x.info for x in c.systems if x.key == remote)
        assert info["thinking_chars"] == 3 and info["calls"] == 4
        s.add(m.Corpus(name="ほか", classification="restricted"))
        s.commit()
    e.dispose()
    with pytest.raises(BundleError, match="以外のコーパス"):
        make_bundle(src, tmp_path / "x.sqlite", "E0")


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_last_run_ok(tmp_path):
    """docker/gpu.sh smoke：最後の review の提案がすべて有効なときだけ通す"""
    from mitzmame.core import db as m
    from mitzmame.evaluation.last_run import last_run_ok
    from mitzmame.reviewer.dataset import import_replay
    url = f"sqlite:///{tmp_path / 'x.sqlite'}"
    e = m.make_engine(url)
    m.init_db(e)
    sf = m.session_factory(e)
    out = []
    assert not last_run_ok(url, out.append)          # 実行がない
    with sf() as s:
        import_replay(s, Path(__file__).parent / "data" / "replay_sample.jsonl", "E0")
        fid = s.query(m.Flag).first().id
        run = m.AnalysisRun(kind="review", name="E0")
        s.add(run)
        s.flush()
        s.add(m.Proposal(run_id=run.id, flag_id=fid, model="x", choice=1, valid=True))
        s.commit()
        assert last_run_ok(url, out.append)
        s.add(m.Proposal(run_id=run.id, flag_id=fid, model="x", choice=None, valid=False, error="JSON として読めません"))
        s.commit()
    assert not last_run_ok(url, out.append)
    assert any("JSON として読めません" in x for x in out)


def test_docker_aliases_are_local():
    """GPU 機の Docker の別名は、どれも同じ機械の vLLM につなぐ（外部の接続先を混ぜない）"""
    from mitzmame.reviewer.llm import load_models
    specs = load_models(Path(__file__).parent.parent / "configs" / "models.docker.toml")
    assert {"train-base", "train-lora"} <= set(specs)
    assert {f"{a}-{x}" for a in ("big", "gemma4", "qwen38") for x in ("think", "nothink")} <= set(specs)
    assert all(x.destination == "local" and x.api_base == "http://vllm:8000/v1" for x in specs.values())


def test_truncated_answer_is_reported_as_length(monkeypatch):
    """答えの途中で上限に達したときは、JSON の誤りではなく上限と分かるように記録する"""
    import asyncio
    from types import SimpleNamespace as NS

    import pytest
    litellm = pytest.importorskip("litellm")
    from mitzmame.reviewer.llm import LiteLLMChat, ModelSpec

    async def fake(**kw):
        return NS(choices=[NS(message=NS(content='{"reason": "x", "evidence": ["rule:aaa'), finish_reason="length")],
                  model_dump=lambda: {})
    monkeypatch.setattr(litellm, "acompletion", fake)
    r = asyncio.run(LiteLLMChat(ModelSpec(alias="x", model="hosted_vllm/x")).complete([], {}))
    assert r.content is None and "max_tokens" in r.error and "途中で切れました" in r.error
