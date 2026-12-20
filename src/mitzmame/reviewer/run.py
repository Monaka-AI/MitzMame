"""文の評価検討：Claude 評価の再現モード（MCP 設計書 6章・9章の 4）

評価の実績にある箇所と候補をそのまま使い、モデルだけ替えて流す。
根拠は「埋め込み」方式（参照MCP を reviewer が呼んでプロンプトに入れる）か、根拠なし。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jinja2
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from ..core import db as m
from ..core.models import Suw
from ..core.notation import format_suws
from .rulekeys import rule_queries
from ..reference.client import ReferenceClient
from .llm import ChatLLM, check_destination

PROMPT_DIR = Path(__file__).parent / "prompts"


class ReviewOutput(BaseModel):
    """LLM の出力の形（設計書 6.6）"""

    choice: int
    confidence: str = Field(pattern="^(high|medium|low)$")
    reason: str = ""
    evidence: list[str] = []
    abstain: bool = False


def output_schema(n_candidates: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "choice": {"type": "integer", "minimum": 1, "maximum": n_candidates},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "reason": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "abstain": {"type": "boolean"},
        },
        "required": ["choice", "confidence", "reason", "evidence", "abstain"],
        "additionalProperties": False,
    }


@dataclass
class Prompt:
    version: str
    env_template: jinja2.Template

    @classmethod
    def load(cls, name_or_path: str) -> "Prompt":
        p = Path(name_or_path)
        if not p.suffix:
            p = PROMPT_DIR / f"{name_or_path}.jinja"
        env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(p.parent)), keep_trailing_newline=True,
                                 undefined=jinja2.StrictUndefined)
        return cls(version=p.stem, env_template=env.get_template(p.name))

    def messages(self, **ctx) -> list[dict]:
        mod = self.env_template.make_module(ctx)
        return [{"role": "system", "content": str(mod.system()).strip()},
                {"role": "user", "content": str(mod.user()).strip()}]


@dataclass
class ReviewSettings:
    dataset: str
    model_alias: str
    prompt: str = "choose_v2"
    evidence: str = "embed"          # embed|none（tools は後で）
    split: str | None = None         # dev|test で絞る
    exclude_test_documents: bool = True  # 根拠から試験用の文書の判断を除く
    concurrency: int = 4
    limit: int | None = None
    rule_version: str | None = None
    max_evidence: int = 8
    max_rules: int = 3               # 規程の条の最大数（max_evidence とは別枠）
    rule_chars: int = 1500           # 条文1つあたりの最大文字数（長い条は先頭だけ）


def _words(cands: list[list[dict]]) -> list[str]:
    return sorted({w for c in cands for x in c for w in (x["surface"], x["lemma"]) if w})


def _evidence_text(item: dict) -> str:
    if item["id"].startswith("guideline:"):
        st = {"decided": "決定", "under_revision": "規程を修正中", "open": "未決"}.get(item.get("status"), item.get("status"))
        return f"判定の目安（{st}）：{item['text']}"
    if item["id"].startswith("decision:"):
        verdict = item.get("proposal_status")
        if item.get("correct_analysis"):
            return f"過去の判断：「{item['span_text']}」の正しい解析は {item['correct_analysis']}"
        if verdict == "correct" and item.get("proposed"):
            return f"過去の判断：「{item['span_text']}」は {item['proposed']} が正しい"
        if verdict == "incorrect" and item.get("proposed"):
            return f"過去の判断：「{item['span_text']}」を {item['proposed']} とするのは誤り"
        return f"過去の判断：「{item['span_text']}」{item.get('memo') or ''}"
    if item["id"].startswith("rule:"):
        return f"規程 {item.get('title', '')}\n{item.get('text') or item.get('excerpt', '')}"
    return str(item)


def validate_output(content: dict | None, n_candidates: int, given_ids: set[str]) -> tuple[ReviewOutput | None, str | None]:
    """設計書 6.6 の検証。根拠の id は、渡していないものを取り除き、警告として残す"""
    if content is None:
        return None, "応答がありません"
    try:
        out = ReviewOutput.model_validate(content)
    except ValidationError as e:
        return None, f"形式の誤り: {e.errors()[0]['msg']}"
    if not 1 <= out.choice <= n_candidates:
        return None, f"choice {out.choice} が候補の範囲（1〜{n_candidates}）にありません"
    unknown = [x for x in out.evidence if x not in given_ids]
    if unknown:
        out.evidence = [x for x in out.evidence if x in given_ids]
        return out, f"警告：渡していない根拠の id を取り除きました: {unknown}"
    return out, None


class Reviewer:
    def __init__(self, sf: sessionmaker[Session], llm: ChatLLM, reference: ReferenceClient | None,
                 settings: ReviewSettings) -> None:
        self.sf, self.llm, self.ref, self.s = sf, llm, reference, settings
        self.prompt = Prompt.load(settings.prompt)

    def _start_run(self, resume: uuid.UUID | None) -> m.AnalysisRun:
        with self.sf() as s:
            if resume is not None:
                run = s.get(m.AnalysisRun, resume)
                if run is None:
                    raise ValueError(f"実行 {resume} がありません")
                return run
            run = m.AnalysisRun(kind="review", name=self.s.dataset, model=self.llm.spec.alias,
                                prompt_version=self.prompt.version,
                                settings={"dataset": self.s.dataset, "evidence": self.s.evidence, "split": self.s.split,
                                          "model": self.llm.spec.model, "destination": self.llm.spec.destination,
                                          "exclude_test_documents": self.s.exclude_test_documents,
                                          "rule_version": self.s.rule_version, "temperature": 0, "seed": 0})
            s.add(run)
            s.commit()
            return run

    def _targets(self, run_id: uuid.UUID) -> tuple[list[tuple], list[str]]:
        with self.sf() as s:
            src = s.scalar(select(m.AnalysisRun).where(m.AnalysisRun.kind.in_(["import", "detect"]), m.AnalysisRun.name == self.s.dataset)
                         .order_by(m.AnalysisRun.started_at.desc()).limit(1))
            if src is None:
                raise ValueError(f"データセット {self.s.dataset} が取り込まれていません")
            done = set(s.scalars(select(m.Proposal.flag_id).where(m.Proposal.run_id == run_id)))
            q = (select(m.Flag, m.Sentence, m.Document, m.Corpus)
                 .join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
                 .join(m.Document, m.Sentence.document_id == m.Document.id)
                 .join(m.Corpus, m.Document.corpus_id == m.Corpus.id)
                 .where(m.Flag.run_id == src.id).order_by(m.Flag.item_key))
            if self.s.split:
                q = q.where(m.Document.split == self.s.split)
            rows = [r for r in s.execute(q).all() if r[0].id not in done]
            test_docs = [str(d) for d in s.scalars(select(m.Document.id).where(m.Document.split == "test"))]
        if self.s.limit is not None:
            rows = rows[: self.s.limit]
        return rows, test_docs

    async def _gather_evidence(self, flag: m.Flag, sent: m.Sentence, corpus: m.Corpus, run_id: str,
                               test_docs: list[str]) -> list[dict]:
        if self.s.evidence == "none" or self.ref is None:
            return []
        words = _words(flag.candidates)
        ctx = dict(run_id=run_id, exclude_sentence_ids=[str(sent.id)], corpus=corpus.name,
                   destination=self.llm.spec.destination, rule_version=self.s.rule_version,
                   exclude_documents=test_docs if self.s.exclude_test_documents else [])
        items: list[dict] = []
        g = await self.ref.call("search_guidelines", {"words": words, "limit": self.s.max_evidence}, **ctx)
        items += g["items"]
        d = await self.ref.call("search_decisions", {"words": words, "limit": self.s.max_evidence}, **ctx)
        items += d["items"]
        items = items[: self.s.max_evidence]
        return items + await self._gather_rules(flag, items, ctx)

    async def _gather_rules(self, flag: m.Flag, found: list[dict], ctx: dict) -> list[dict]:
        """規程の条：目安が指している条を先に、次に候補の違いから引いた条（設計書 6.4）"""
        if self.s.max_rules <= 0:
            return []
        codes: list[str] = []
        for e in found:
            if e.get("rule_ref"):
                r = await self.ref.call("get_rule", {"code": e["rule_ref"]}, **ctx)
                if r.get("item"):
                    codes.append(r["item"]["id"])
        cands = [[Suw(**x) for x in c] for c in flag.candidates]
        for q in rule_queries(cands):
            if len(codes) >= self.s.max_rules:
                break
            r = await self.ref.call("search_rules", {"query": q.query, "in_title": q.in_title, "limit": 2}, **ctx)
            for x in r["items"]:
                if x["id"] not in codes:
                    codes.append(x["id"])
        out = []
        for rid in codes[: self.s.max_rules]:
            _, version, code = rid.split(":", 2)
            r = await self.ref.call("get_rule", {"code": code, "version": version}, **ctx)
            if r.get("item"):
                it = r["item"]
                text = it["text"] if len(it["text"]) <= self.s.rule_chars else it["text"][: self.s.rule_chars] + "…（以下略）"
                out.append({"id": it["id"], "title": it["title"], "text": text})
        return out

    async def _one(self, run: m.AnalysisRun, row: tuple, test_docs: list[str], sem: asyncio.Semaphore) -> None:
        flag, sent, doc, corpus = row
        async with sem:
            ev = await self._gather_evidence(flag, sent, corpus, str(run.id), test_docs)
            ev_view = [{"id": e["id"], "text": _evidence_text(e)} for e in ev]
            cands = [format_suws([Suw(**x) for x in c]) for c in flag.candidates]
            msgs = self.prompt.messages(text=sent.text, start=flag.start, end=flag.end, candidates=cands,
                                        context_before=sent.context_before or [], context_after=sent.context_after or [],
                                        evidence=ev_view, rule_version=self.s.rule_version)
            res = await self.llm.complete(msgs, output_schema(len(cands)))
        out, err = validate_output(res.content, len(cands), {e["id"] for e in ev}) if res.error is None else (None, res.error)
        with self.sf() as s:
            s.add(m.LlmCall(run_id=run.id, flag_id=flag.id, model_alias=self.llm.spec.alias, model=self.llm.spec.model,
                            destination=self.llm.spec.destination, request={"messages": msgs},
                            response=res.raw or None, error=res.error, elapsed_ms=res.elapsed_ms))
            s.add(m.Proposal(run_id=run.id, flag_id=flag.id, layer="llm", model=self.llm.spec.alias,
                             prompt_version=self.prompt.version,
                             choice=out.choice if out else None, abstain=out.abstain if out else False,
                             confidence=out.confidence if out else None, reason=out.reason if out else None,
                             evidence=out.evidence if out else [], valid=out is not None, error=err))
            s.commit()

    async def run(self, resume: uuid.UUID | None = None, progress=None) -> m.AnalysisRun:
        run = self._start_run(resume)
        rows, test_docs = self._targets(run.id)
        for _f, _s, doc, corpus in rows:  # 送れないデータが1件でもあれば、始める前に止める
            check_destination(self.llm.spec, doc.classification or corpus.classification)
        sem = asyncio.Semaphore(self.s.concurrency)
        done = 0

        async def wrapped(r):
            nonlocal done
            await self._one(run, r, test_docs, sem)
            done += 1
            if progress:
                progress(done, len(rows))

        await asyncio.gather(*(wrapped(r) for r in rows))
        with self.sf() as s:
            r = s.get(m.AnalysisRun, run.id)
            r.finished_at = m.now()
            s.commit()
        return run
