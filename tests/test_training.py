"""学習データの書き出しと、学習の設定（docs/runbook-qlora.md）"""

import json
from pathlib import Path

import pytest
from sqlalchemy import select

from mitzmame.core import db as m
from mitzmame.reference.client import ReferenceClient
from mitzmame.reference.loaders import load_guidelines, load_rules
from mitzmame.reference.server import build_server
from mitzmame.reviewer.dataset import import_replay
from mitzmame.training.config import (TrainConfig, TrainConfigError, check_data, mlx_iters, mlx_yaml, serve_hint,
                                      train_command)
from mitzmame.training.export import ExportError, ExportSettings, export
from mitzmame.training.hf_qlora import to_prompt_completion
from mitzmame.training.run import prepare

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.anyio


@pytest.fixture
def loaded(sf):
    with sf() as s:
        import_replay(s, DATA / "replay_sample.jsonl", "E0")
        load_guidelines(s, DATA / "guidelines_sample.jsonl")
        load_rules(s, DATA / "rules_sample.jsonl")
    return sf


async def _export(sf, tmp_path, **kw):
    st = ExportSettings(datasets=["E0"], out_dir=tmp_path / "data" / "train" / "e0", data_root=tmp_path / "data", **kw)
    async with ReferenceClient(build_server(sf)) as ref:
        return await export(sf, ref, st), st.out_dir


async def test_export_dev_only_by_default(loaded, tmp_path):
    with pytest.raises(ExportError, match="test"):
        await _export(loaded, tmp_path, splits=["dev", "test"])
    man, out = await _export(loaded, tmp_path)
    # dev は1箇所（t-001、基準が「正しい」→ 正解は候補2）
    assert man["counts"]["train"] + man["counts"]["valid"] == 1
    assert man["counts"]["skipped"] == {"split:test": 3}
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines() + (out / "valid.jsonl").read_text().splitlines()]
    msgs = rows[0]["messages"]
    assert [x["role"] for x in msgs] == ["system", "user", "assistant"]
    ans = json.loads(msgs[-1]["content"])
    assert list(ans) == ["reason", "choice", "confidence", "evidence", "abstain"]  # choose_v3 と同じ順
    # 候補の順番は入れ替わるが、選ぶのは同じ解析（基準が「正しい」とした候補2「で〈て…〉」）
    order = json.loads(((out / "train.meta.jsonl").read_text() + (out / "valid.meta.jsonl").read_text()).split("\n")[0])["order"]
    assert order[ans["choice"] - 1] == 2
    assert f"候補{ans['choice']}（で〈て【テ】助詞-接続助詞〉）" in ans["reason"]
    assert f"{ans['choice']}. で〈て【テ】助詞-接続助詞〉" in msgs[1]["content"]
    assert "外に出ない［で］待つ" in msgs[1]["content"]


async def test_export_with_test_and_gold_rules(loaded, tmp_path):
    man, out = await _export(loaded, tmp_path, splits=["dev", "test"], allow_test=True, reason="baseline")
    # t-002：正しい解析がある → 入る。t-003：unsure、t-004：基準が誤りで候補が3つ → 正解が決まらない
    meta = [json.loads(x) for p in ("train", "valid") for x in (out / f"{p}.meta.jsonl").read_text().splitlines()]
    assert sorted(x["item"] for x in meta) == ["t-001", "t-002"]
    assert man["counts"]["skipped"] == {"正解の候補が決まらない": 2}
    assert man["classification"] == "internal"
    # 根拠に試験用の文書の判断は入らない
    with loaded() as s:
        test_flags = {str(f.id) for f in s.scalars(select(m.Flag)) if f.item_key in ("t-002", "t-003", "t-004")}
    for x in meta:
        assert not any(e.split(":", 1)[1] in test_flags for e in x["evidence"] if e.startswith("decision:"))


async def test_export_without_shuffle_keeps_order(loaded, tmp_path):
    man, out = await _export(loaded, tmp_path, shuffle=False)
    row = json.loads(((out / "train.jsonl").read_text() + (out / "valid.jsonl").read_text()).split("\n")[0])
    assert json.loads(row["messages"][-1]["content"])["choice"] == 2 and man["shuffle"] is False


async def test_export_refuses_outside_data(loaded, tmp_path):
    st = ExportSettings(datasets=["E0"], out_dir=tmp_path / "elsewhere", data_root=tmp_path / "data")
    with pytest.raises(ExportError, match="data"):
        await export(loaded, None, st)


def _config(tmp_path, backend="mlx", **train):
    data = tmp_path / "data" / "train" / "e0"
    data.mkdir(parents=True, exist_ok=True)
    row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "{}"}]}
    (data / "train.jsonl").write_text((json.dumps(row) + "\n") * 10)
    (data / "valid.jsonl").write_text((json.dumps(row) + "\n") * 2)
    (data / "manifest.json").write_text("{}")
    lines = "\n".join(f"{k} = {v}" for k, v in train.items())
    p = tmp_path / "c.toml"
    p.write_text(f'name = "t"\nbackend = "{backend}"\nbase_model = "org/base"\ndata_dir = "{data}"\n'
                 f'output_dir = "{tmp_path / "out"}"\n[lora]\nr = 8\n[train]\n{lines}\n')
    return p


def test_mlx_config_and_command(tmp_path):
    p = _config(tmp_path, epochs=2, batch_size=2, grad_accum=4)
    cfg = TrainConfig.load(p)
    assert mlx_iters(cfg, 10) == 10
    y = json.loads(mlx_yaml(cfg, 10))
    assert y["mask_prompt"] is True and y["grad_accumulation_steps"] == 4 and y["lora_parameters"]["rank"] == 8
    cmd, man = prepare(cfg, p, length_check=False)
    assert cmd[1:4] == ["-m", "mlx_lm", "lora"] and (tmp_path / "out" / "mlx_lora.yaml").exists()
    assert (tmp_path / "out" / "config.toml").exists() and man["lines"] == {"train": 10, "valid": 2}
    assert "--adapter-path" in serve_hint(cfg)


def test_hf_config_and_checks(tmp_path):
    cfg = TrainConfig.load(_config(tmp_path, backend="hf"))
    assert train_command(cfg, Path("c.toml"))[1:3] == ["-m", "mitzmame.training.hf_qlora"]
    hint = serve_hint(cfg)
    assert "--enable-lora" in hint and 'model = "hosted_vllm/t"' in hint
    with pytest.raises(TrainConfigError, match="1バッチ"):
        check_data(TrainConfig.load(_config(tmp_path, batch_size=4)))  # 検証 2 件 < batch 4（mlx）
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "t"\nbackend = "cuda"\nbase_model = "x"\ndata_dir = "d"\noutput_dir = "o"\n')
    with pytest.raises(TrainConfigError, match="backend"):
        TrainConfig.load(bad)


def test_prompt_completion():
    row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "a"}]}
    pc = to_prompt_completion(row)
    assert len(pc["prompt"]) == 2 and pc["completion"][0]["content"] == "a"
    with pytest.raises(ValueError):
        to_prompt_completion({"messages": row["messages"][:2]})


def test_warmup_steps():
    """transformers 5 で warmup_ratio がなくなったので、回数に直して渡す"""
    from mitzmame.training.config import TrainParams
    from mitzmame.training.hf_qlora import warmup_steps
    assert warmup_steps(50, TrainParams(epochs=3, batch_size=2, grad_accum=8, warmup_ratio=0.05)) == 1   # 4回×3
    assert warmup_steps(1000, TrainParams(epochs=2, batch_size=2, grad_accum=5, warmup_ratio=0.1)) == 20
    assert warmup_steps(50, TrainParams(warmup_ratio=0)) == 0
