"""LLM の呼び出し（LiteLLM。仕様書 10章「LLM の切り替え」）

モデルは別名（alias）で指定し、接続先は configs/models.toml に書く::

    [models.reviewer-gemma4-31b]
    model = "hosted_vllm/google/gemma-4-31b-it"   # LiteLLM のモデル名
    api_base = "http://gpu01:8000/v1"
    destination = "local"                          # local|external
    # api_key_env = "OPENAI_API_KEY"               # 外部のときなど
    # auto = ["import", "update"]                  # 取り込み・更新のときに解析を積む（docs/multi-llm-design.md）
    # daily_limit = 500                            # 1日の呼び出し数の上限（外部 API の費用の歯止め）

待ち行列の既定は [queue] の節に書く（QueueConfig）。
"""

from __future__ import annotations

import json
import os
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class ModelSpec:
    alias: str
    model: str
    destination: str = "local"
    api_base: str | None = None
    api_key_env: str | None = None
    auto: list[str] = field(default_factory=list)  # 自動で積むきっかけ（import|update）
    daily_limit: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueueConfig:
    """待ち行列で流すときの既定（models.toml の [queue]）"""

    prompt: str = "choose_v3"
    rule_version: str | None = None
    evidence: str = "embed"
    max_rules: int = 3
    max_decisions: int = 3
    on_demand_priority: int = 10
    stuck_minutes: int = 30          # running のままこの分数たった依頼は拾い直す
    external_context: int = 1        # 外部の LLM に送る前後の文の数


def load_queue_config(path: Path | str = "configs/models.toml") -> QueueConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f).get("queue", {})
    return QueueConfig(**raw)


def load_models(path: Path | str = "configs/models.toml") -> dict[str, ModelSpec]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    out = {}
    for alias, d in raw.get("models", {}).items():
        d = dict(d)
        out[alias] = ModelSpec(alias=alias, model=d.pop("model"), destination=d.pop("destination", "local"),
                               api_base=d.pop("api_base", None), api_key_env=d.pop("api_key_env", None),
                               auto=list(d.pop("auto", [])), daily_limit=d.pop("daily_limit", None), extra=d)
    return out


class DataClassificationError(RuntimeError):
    pass


def check_destination(spec: ModelSpec, classification: str) -> None:
    """外部の LLM へ送ってよいのは「公開」のデータだけ（仕様書 6章）"""
    if spec.destination != "local" and classification != "public":
        raise DataClassificationError(
            f"区分が {classification!r} のデータは、外部の LLM（{spec.alias}）に送れません")


@dataclass
class LLMResult:
    content: dict | None
    raw: dict
    elapsed_ms: float
    error: str | None = None


class ChatLLM(Protocol):
    spec: ModelSpec

    async def complete(self, messages: list[dict], schema: dict) -> LLMResult: ...


class LiteLLMChat:
    def __init__(self, spec: ModelSpec, temperature: float = 0.0, seed: int = 0, max_tokens: int = 1024) -> None:
        self.spec = spec
        self.temperature, self.seed, self.max_tokens = temperature, seed, max_tokens

    async def complete(self, messages: list[dict], schema: dict) -> LLMResult:
        import litellm

        kwargs: dict[str, Any] = dict(model=self.spec.model, messages=messages, temperature=self.temperature,
                                      seed=self.seed, max_tokens=self.max_tokens,
                                      response_format={"type": "json_schema",
                                                       "json_schema": {"name": "review", "schema": schema, "strict": True}})
        if self.spec.api_base:
            kwargs["api_base"] = self.spec.api_base
        if self.spec.api_key_env:
            kwargs["api_key"] = os.environ[self.spec.api_key_env]
        kwargs.update(self.spec.extra)
        t0 = time.perf_counter()
        try:
            r = await litellm.acompletion(**kwargs)
        except Exception as e:
            return LLMResult(None, {}, (time.perf_counter() - t0) * 1000, error=f"{type(e).__name__}: {e}")
        elapsed = (time.perf_counter() - t0) * 1000
        raw = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        text = r.choices[0].message.content or ""
        try:
            return LLMResult(parse_json(text), raw, elapsed)
        except ValueError as e:
            return LLMResult(None, raw, elapsed, error=str(e))


def parse_json(text: str) -> dict:
    """応答から JSON を取り出す（構造化出力が効かないモデルが ```json で囲んだ場合も読む）"""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    try:
        v = json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            raise ValueError(f"JSON として読めません: {text[:200]!r}")
        v = json.loads(t[i:j + 1])
    if not isinstance(v, dict):
        raise ValueError("JSON がオブジェクトではありません")
    return v
