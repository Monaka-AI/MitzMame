"""文の評価検討：Claude 評価の再現モード（MCP 設計書 6章・9章の 4）

評価の実績にある箇所と候補をそのまま使い、モデルだけ替えて流す。
根拠は「埋め込み」方式（参照MCP を reviewer が呼んでプロンプトに入れる）か、根拠なし。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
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
from ..core.diff import classify
from ..core.models import Suw
from ..core.notation import format_suws
from ..reference.similar import pos_signature
from .rulekeys import context_terms, is_general, potential_verb, rule_queries, score_article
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


def output_schema(n_candidates: int, evidence_ids: list[str], reason_first: bool = True) -> dict:
    """構造化出力の形。

    - evidence は渡した id からだけ選ばせる（自由な文字列にすると、id を延々と書き続けて出力の上限に達することがある）
    - vLLM は properties の順に書かせるので、プロンプトの例と同じ順にする（choose_v3 は reason が先）
    """
    ids = list(dict.fromkeys(evidence_ids))
    evidence = {"type": "array", "items": {"type": "string", "enum": ids} if ids else {"type": "string"},
                "maxItems": len(ids)}
    props = {
        "choice": {"type": "integer", "minimum": 1, "maximum": n_candidates},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
        "evidence": evidence,
        "abstain": {"type": "boolean"},
    }
    if reason_first:
        props = {"reason": props.pop("reason"), **props}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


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
    max_evidence: int = 8            # 判定の目安の最大数
    max_decisions: int = 3           # 過去の判断の最大数（0 なら使わない）
    similar_decisions: bool = True   # 過去の判断を似ている度合いで選ぶ（false なら語が同じものを新しい順）
    max_rules: int = 3               # 規程の条の最大数（max_evidence とは別枠）
    rule_chars: int = 1500           # 条文1つあたりの最大文字数（長い条は先頭だけ）
    max_rule_sections: int = 1       # 条の一覧（見出しだけ）を渡す節の最大数
    only_judged: bool = False        # 判定のある箇所だけ流す（採点できるものだけ）
    external_context: int = 1        # 外部の LLM に送る前後の文の数（仕様書 6章：対象文＋前後1文）


def input_hash(sent: m.Sentence, flag: m.Flag, prompt_version: str) -> str:
    """提案の入力のハッシュ（文・前後の文脈・箇所・候補・プロンプトの版）。根拠は入れない"""
    key = {"text": sent.text, "before": sent.context_before or [], "after": sent.context_after or [],
           "start": flag.start, "end": flag.end, "candidates": flag.candidates, "prompt": prompt_version}
    return hashlib.sha256(json.dumps(key, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def _words(cands: list[list[dict]]) -> list[str]:
    return sorted({w for c in cands for x in c for w in (x["surface"], x["lemma"]) if w})


def _evidence_text(item: dict) -> str:
    if item["id"].startswith("guideline:"):
        st = {"decided": "決定", "under_revision": "規程を修正中", "open": "未決"}.get(item.get("status"), item.get("status"))
        return f"判定の目安（{st}）：{item['text']}"
    if item["id"].startswith("decision:"):
        verdict = item.get("proposal_status")
        if item.get("context"):
            head = "過去の判断" + (f"（似ている点：{'・'.join(item['similar_points'])}）" if item.get("similar_points") else "")
            ans = item.get("correct_analysis") or (item.get("proposed") if verdict == "correct" else None)
            lines = [f"{head}：{item['context']}"]
            if ans:
                also = [a for a in item.get("acceptable") or [] if a != ans]
                lines.append(f"正しい解析：{ans}" + (f"（{'、'.join(also)} も可）" if also else ""))
            elif verdict == "incorrect" and item.get("proposed"):
                lines.append(f"誤り：{item['proposed']}")
            if item.get("memo"):
                lines.append(f"メモ：{item['memo']}")
            return "\n".join(lines)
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


def _toc_item(section: str, items: list[dict], chosen: set[str], intro: list[str], max_chars: int) -> dict:
    """節の説明（目的・概要）と条の一覧（見出しだけ）。本文を渡した条には印を付ける"""
    first = items[0]
    head = first["title"].rsplit(" " + first["code"].rsplit("/", 1)[-1].split("#")[0] + " ", 1)[0]
    head = head.split("（p.")[0]
    version = first["id"].split(":", 2)[1]
    parts = []
    body = "\n".join(t for t in intro if len(t) > 40)  # 見出しだけの前文は除く
    if body:
        parts.append(body if len(body) <= max_chars else body[:max_chars] + "…（以下略）")
    parts.append("条の一覧：")
    for y in items:
        art = y["code"].rsplit("/", 1)[-1]
        if art == "前文":
            continue
        rest = y["title"].rsplit(" " + art.split("#")[0] + " ", 1)[-1]
        parts.append(f"- {art} {rest[:60]}" + ("（本文あり）" if y["id"] in chosen else ""))
    return {"id": f"rule:{version}:{section}", "title": f"{head}（節の説明と条の一覧）", "text": "\n".join(parts)}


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

    def _params(self) -> dict:
        """呼び出しの設定（温度・出力の上限・考えるかどうかなど）。偽の LLM では空"""
        f = getattr(self.llm, "params", None)
        if not callable(f):
            return {}
        params = f()
        return {"params": params} | {k: params[k] for k in ("temperature", "seed") if k in params}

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
                                          "rule_version": self.s.rule_version, "max_rules": self.s.max_rules,
                                          "max_decisions": self.s.max_decisions,
                                          "similar_decisions": self.s.similar_decisions,
                                          "guidelines": len(s.scalars(select(m.Guideline.id)).all()),
                                          "temperature": 0, "seed": 0, **self._params()})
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
            if self.s.only_judged:  # 人の判定（正解）がある箇所だけ
                q = q.where(m.Flag.id.in_(select(m.Decision.flag_id)))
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
        cands = [[Suw(**x) for x in c] for c in flag.candidates]
        diffs = sorted({k.value for o in cands[1:] for k in classify(cands[0], o)} | potential_verb(cands)) if cands else []
        pos = [[x.pos for x in c if x.pos] for c in cands]
        g = await self.ref.call("search_guidelines", {"words": words, "limit": self.s.max_evidence,
                                                      "pos": pos, "diffs": diffs}, **ctx)
        items += g["items"]
        items = items[: self.s.max_evidence]
        if self.s.max_decisions > 0:
            extra = getattr(flag, "extra", None) or {}
            args: dict = {"words": words, "limit": self.s.max_decisions}
            if self.s.similar_decisions:
                args.update(span=sent.text[flag.start:flag.end],
                            analyses=[format_suws([Suw(**x) for x in c]) for c in flag.candidates],
                            pos_sets=[pos_signature(c) for c in flag.candidates],
                            left=sent.text[max(0, flag.start - 8):flag.start], right=sent.text[flag.end:flag.end + 8],
                            left_word=(extra.get("left") or {}).get("surface"),
                            right_word=(extra.get("right") or {}).get("surface"))
            d = await self.ref.call("search_decisions", args, **ctx)
            items += d["items"]
        return items + await self._gather_rules(flag, items, ctx)

    async def _gather_rules(self, flag: Any, found: list[dict], ctx: dict) -> list[dict]:
        """規程の条（設計書 6.4）

        1. 目安の rule_ref が指す条（必ず入れる）
        2. 候補の違いから引いた条。節の見出しで当たったとき（細則8「出現形「で」の品詞分類」など）は、
           節の条の一覧（見出しだけ）を渡し、本文は前後の語・候補の品詞で点数の高い条から選ぶ
        本文を渡す条は max_rules まで、条の一覧は max_rule_sections 節まで。
        """
        if self.s.max_rules <= 0:
            return []
        cands = [[Suw(**x) for x in c] for c in flag.candidates]
        extra = getattr(flag, "extra", None) or {}
        terms = context_terms(cands, extra.get("left"), extra.get("right"))

        forced: list[str] = []
        for e in found:
            if e.get("rule_ref"):
                r = await self.ref.call("get_rule", {"code": e["rule_ref"]}, **ctx)
                if r.get("item"):
                    forced.append(r["item"]["id"])
        pool: list[str] = []          # 点数で選ぶ条（見つけた順）
        sections: list[tuple[str, list[dict]]] = []
        for q in rule_queries(cands):
            r = await self.ref.call("search_rules", {"query": q.query, "in_title": q.in_title, "limit": 3}, **ctx)
            for x in r["items"]:
                code = x["id"].split(":", 2)[2]
                section = code.rsplit("/", 1)[0]
                if q.in_title and "/" in code and section not in [sc for sc, _ in sections]:
                    lst = (await self.ref.call("list_rules", {"section": section}, **ctx))["items"]
                    # 節の見出しで当たった（節のどの条の見出しにも問い合わせの語が出る）
                    if len(lst) > 1 and all(q.query in y["title"] for y in lst):
                        if len(sections) < self.s.max_rule_sections:
                            sections.append((section, lst))
                        pool += [y["id"] for y in lst if y["id"] not in pool]
                        continue
                if x["id"] not in pool:
                    pool.append(x["id"])

        texts: dict[str, dict] = {}
        for rid in dict.fromkeys(forced + pool):
            _, version, code = rid.split(":", 2)
            r = await self.ref.call("get_rule", {"code": code, "version": version}, **ctx)
            if r.get("item"):
                texts[rid] = r["item"]
        general = {rid for rid in pool if rid in texts and is_general(rid, texts[rid]["text"])}
        ranked = sorted((rid for rid in pool if rid in texts and rid not in forced and rid not in general),
                        key=lambda rid: -score_article(texts[rid]["text"], terms))  # 同点は見つけた順
        chosen = [rid for rid in forced if rid in texts][: self.s.max_rules]
        chosen += ranked[: self.s.max_rules - len(chosen)]

        out = []
        for section, lst in sections:
            intro = [texts[y["id"]]["text"] for y in lst if y["id"] in general]
            out.append(_toc_item(section, lst, set(chosen), intro, self.s.rule_chars))
        for rid in chosen:
            it = texts[rid]
            text = it["text"] if len(it["text"]) <= self.s.rule_chars else it["text"][: self.s.rule_chars] + "…（以下略）"
            out.append({"id": it["id"], "title": it["title"], "text": text})
        return out

    async def build_messages(self, run_id: uuid.UUID | str, flag: m.Flag, sent: m.Sentence, corpus: m.Corpus,
                             test_docs: list[str] | None = None) -> tuple[list[dict], list[dict], list[str]]:
        """プロンプト（system・user）、渡した根拠、候補の表記を作る（学習データの書き出しも同じものを使う）"""
        ev = await self._gather_evidence(flag, sent, corpus, str(run_id), test_docs or [])
        ev_view = [{"id": e["id"], "text": _evidence_text(e)} for e in ev]
        cands = [format_suws([Suw(**x) for x in c]) for c in flag.candidates]
        before, after = sent.context_before or [], sent.context_after or []
        if self.llm.spec.destination != "local":  # 外部へは最小限の文脈だけ
            k = self.s.external_context
            before, after = (before[-k:] if k else []), after[:k]
        msgs = self.prompt.messages(text=sent.text, start=flag.start, end=flag.end, candidates=cands,
                                    context_before=before, context_after=after,
                                    evidence=ev_view, rule_version=self.s.rule_version)
        return msgs, ev, cands

    async def review_flag(self, run_id: uuid.UUID, flag: m.Flag, sent: m.Sentence, doc: m.Document,
                          corpus: m.Corpus, test_docs: list[str] | None = None) -> m.Proposal:
        """1つの疑義を流して、提案と LLM の呼び出しを記録する（待ち行列のワーカーも使う）"""
        check_destination(self.llm.spec, doc.classification or corpus.classification)
        msgs, ev, cands = await self.build_messages(run_id, flag, sent, corpus, test_docs)
        res = await self.llm.complete(msgs, output_schema(
            len(cands), [e["id"] for e in ev], reason_first=self.prompt.version not in ("choose_v1", "choose_v2")))
        out, err = validate_output(res.content, len(cands), {e["id"] for e in ev}) if res.error is None else (None, res.error)
        with self.sf() as s:
            s.add(m.LlmCall(run_id=run_id, flag_id=flag.id, model_alias=self.llm.spec.alias, model=self.llm.spec.model,
                            destination=self.llm.spec.destination, request={"messages": msgs},
                            response=res.raw or None, error=res.error, elapsed_ms=res.elapsed_ms))
            p = m.Proposal(run_id=run_id, flag_id=flag.id, layer="llm", model=self.llm.spec.alias,
                           prompt_version=self.prompt.version,
                           choice=out.choice if out else None, abstain=out.abstain if out else False,
                           confidence=out.confidence if out else None, reason=out.reason if out else None,
                           evidence=out.evidence if out else [], valid=out is not None, error=err,
                           input_hash=input_hash(sent, flag, self.prompt.version), stale=False)
            s.add(p)
            s.commit()
            return p

    async def _one(self, run: m.AnalysisRun, row: tuple, test_docs: list[str], sem: asyncio.Semaphore) -> None:
        flag, sent, doc, corpus = row
        async with sem:
            await self.review_flag(run.id, flag, sent, doc, corpus, test_docs)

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
