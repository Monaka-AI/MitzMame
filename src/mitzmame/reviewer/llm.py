"""LLM の呼び出し（LiteLLM。仕様書 10章「LLM の切り替え」）

モデルは別名（alias）で指定し、接続先は configs/models.toml に書く::

    [models.reviewer-gemma4-31b]
    model = "hosted_vllm/google/gemma-4-31b-it"   # LiteLLM のモデル名
    api_base = "http://gpu01:8000/v1"
    destination = "local"                          # local|external
    # api_key_env = "OPENAI_API_KEY"               # 外部のときなど
    # auto = ["import", "update"]                  # 取り込み・更新のときに解析を積む（docs/multi-llm-design.md）
    # daily_limit = 500                            # 1日の呼び出し数の上限（外部 API の費用の歯止め）

ほかの項目は LiteLLM の呼び出しにそのまま渡す（呼び出しの既定を上書きする）。考える（thinking）モデルでは::

    max_tokens = 16384                             # 考える分も出力の上限に数える
    temperature = 0.6                              # モデルの推奨する値（温度 0 だと繰り返しに陥るモデルがある）
    timeout = 1800                                 # 1回の呼び出しの秒
    extra_body = { chat_template_kwargs = { enable_thinking = true } }
    # structured_output = false                    # 接続先が「考える＋JSON Schema」を扱えないとき。答えは本文から読む

考えた内容は応答の reasoning_content（vLLM の --reasoning-parser）か、本文の <think>…</think> に入る。
どちらでも答えの JSON だけを読み、考えた内容は llm_call.response にそのまま残る。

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
        extra = dict(self.spec.extra)
        if not extra.pop("structured_output", True):  # 構造化出力と考える出力を同時に使えない接続先のため
            kwargs.pop("response_format")
        kwargs.update(extra)
        t0 = time.perf_counter()
        try:
            r = await litellm.acompletion(**kwargs)
        except Exception as e:
            return LLMResult(None, {}, (time.perf_counter() - t0) * 1000, error=f"{type(e).__name__}: {e}")
        elapsed = (time.perf_counter() - t0) * 1000
        raw = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        choice = r.choices[0]
        text = choice.message.content or ""
        if not strip_thinking(text).strip() and getattr(choice, "finish_reason", None) == "length":
            return LLMResult(None, raw, elapsed, error="出力の上限（max_tokens）に達し、答えの JSON がありません（考える途中で切れた）")
        try:
            return LLMResult(parse_json(text), raw, elapsed)
        except ValueError as e:
            if getattr(choice, "finish_reason", None) == "length":
                return LLMResult(None, raw, elapsed, error=f"出力の上限（max_tokens）に達し、答えの JSON が途中で切れました（{e}）")
            return LLMResult(None, raw, elapsed, error=str(e))

    def params(self) -> dict[str, Any]:
        """実行の記録に残す呼び出しの設定（鍵は残さない）"""
        out: dict[str, Any] = {"temperature": self.temperature, "seed": self.seed, "max_tokens": self.max_tokens}
        out.update({k: v for k, v in self.spec.extra.items() if "key" not in k.lower()})
        return out


THINK_END = "</think>"


def strip_thinking(text: str) -> str:
    """本文に入った考えた内容（<think>…</think>）を除く。閉じタグだけのとき（開きタグがテンプレート側）も除く"""
    if THINK_END in text:
        return text.rsplit(THINK_END, 1)[1]
    if text.lstrip().startswith("<think>"):
        return ""  # 考える途中で切れた
    return text


def reasoning_text(raw: dict) -> str:
    """応答の記録から、考えた内容を取り出す（reasoning_content か、本文の <think>…</think>）"""
    try:
        msg = raw["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return ""
    r = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if r:
        return r
    content = msg.get("content") or ""
    if THINK_END in content:
        return content.rsplit(THINK_END, 1)[0].replace("<think>", "", 1)
    return ""


def parse_json(text: str) -> dict:
    """応答から JSON を取り出す（構造化出力が効かないモデルが ```json で囲んだ場合も読む）"""
    t = strip_thinking(text).strip()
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
