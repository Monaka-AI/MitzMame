"""評価の実績（Claude 基準セット E0）の取り込み（作業計画 P1・P4a）

国語研で Claude を使って評価した実績を、次の JSON Lines（仮の形）にしてから取り込む。
実績の元のファイルの形が分かったら、そこからこの形への変換を別に書く。

1行1箇所::

    {
      "item_id": "blog-0012",                    # 元の番号（必須・データセット内で一意）
      "corpus": "BCCWJ-core", "classification": "internal",   # public|internal|restricted
      "document": "OY01_00012", "split": "test",  # dev|test（文書単位で固定）
      "sentence_key": "OY01_00012:37",
      "text": "対象の文",
      "context_before": ["前の文"], "context_after": ["後の文"],
      "span": {"start": 5, "end": 6},            # 疑義の範囲（文字位置）
      "candidates": ["で〈て【テ】助詞-接続助詞〉", "で〈だ【ダ】助動詞・連用形-一般〉"],  # 試行の記法。1番目は MeCab の1位
      "baseline": {"model": "claude-…", "choice": 2, "confidence": "high", "reason": "…", "prompt_version": "…"},
      "judgment": {"proposal_status": "correct",          # correct|incorrect|allowed|unsure|null（未判定）
                   "current_status": "incorrect",         # 任意
                   "correct_analysis": null,               # 記法。両方誤りのとき
                   "rule_diff_item": null, "memo": null, "rule_version": null,
                   "acceptable": ["…"]},                  # 任意。ほかに正しいとする解析（どちらも可）
      "source": {"corpus": "BCCWJ", "register": "Yahoo!知恵袋", …},   # 任意。文書の出どころ（document.meta）
      "meta": {"sheet": "知恵袋", …}                      # 任意。箇所ごとの情報（flag.extra）
    }
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core import db as m
from ..core.models import CharSpan, Suw
from ..core.notation import parse_suws


class Baseline(BaseModel):
    model: str
    choice: int | None = None
    confidence: str | None = None
    reason: str | None = None
    prompt_version: str | None = None


class Judgment(BaseModel):
    proposal_status: str | None = None
    current_status: str | None = None
    correct_analysis: str | None = None
    rule_diff_item: str | None = None
    memo: str | None = None
    rule_version: str | None = None
    acceptable: list[str] = []


class ReplayItem(BaseModel):
    item_id: str
    corpus: str
    classification: str = "internal"
    document: str
    split: str | None = None
    sentence_key: str
    text: str
    context_before: list[str] = []
    context_after: list[str] = []
    span: CharSpan
    candidates: list[str]
    baseline: Baseline | None = None
    judgment: Judgment | None = None
    source: dict | None = None
    meta: dict | None = None

    def parsed_candidates(self) -> list[list[Suw]]:
        out = []
        target = self.text[self.span.start:self.span.end]
        for i, c in enumerate(self.candidates):
            suws = parse_suws(c, offset=self.span.start)
            if "".join(s.surface for s in suws) != target:
                raise ValueError(f"{self.item_id}: 候補{i + 1} を連結しても範囲の文字列 {target!r} になりません: {c}")
            out.append(suws)
        if not out:
            raise ValueError(f"{self.item_id}: 候補がありません")
        return out


def _get_or_create(s: Session, model, where: dict, **values):
    obj = s.scalar(select(model).filter_by(**where))
    if obj is None:
        obj = model(**where, **values)
        s.add(obj)
        s.flush()
    return obj


def import_replay(s: Session, path: Path, dataset: str) -> tuple[m.AnalysisRun, int]:
    """JSON Lines を取り込み、データセット名の import 実行を作る。同じデータセット名で再実行すると、その実行に足す"""
    run = s.scalar(select(m.AnalysisRun).where(m.AnalysisRun.kind == "import", m.AnalysisRun.name == dataset))
    if run is None:
        run = m.AnalysisRun(kind="import", name=dataset, settings={"source": str(path)})
        s.add(run)
        s.flush()
    existing = set(s.scalars(select(m.Flag.item_key).where(m.Flag.run_id == run.id)))
    n = 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = ReplayItem.model_validate(json.loads(line))
                cands = item.parsed_candidates()
            except Exception as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e
            if item.item_id in existing:
                continue
            corpus = _get_or_create(s, m.Corpus, {"name": item.corpus}, classification=item.classification)
            doc = _get_or_create(s, m.Document, {"corpus_id": corpus.id, "name": item.document}, split=item.split,
                                 meta=item.source)
            sent = _get_or_create(s, m.Sentence, {"document_id": doc.id, "source_key": item.sentence_key},
                                  text=item.text, context_before=item.context_before, context_after=item.context_after)
            words = [w for c in cands for x in c for w in (x.surface, x.lemma)]
            flag = m.Flag(run_id=run.id, sentence_id=sent.id, item_key=item.item_id, start=item.span.start,
                          end=item.span.end, source="replay", candidates=[[x.model_dump() for x in c] for c in cands],
                          search_text=m.search_text(words), extra=item.meta)
            s.add(flag)
            s.flush()
            prop = None
            if item.baseline is not None:
                b = item.baseline
                prop = m.Proposal(run_id=run.id, flag_id=flag.id, model=b.model, prompt_version=b.prompt_version,
                                  choice=b.choice, confidence=b.confidence, reason=b.reason,
                                  valid=b.choice is not None and 1 <= b.choice <= len(cands))
                s.add(prop)
                s.flush()
            j = item.judgment
            if j is not None and (j.proposal_status or j.current_status or j.correct_analysis or j.acceptable):
                correct = None
                if j.correct_analysis:
                    correct = [x.model_dump() for x in parse_suws(j.correct_analysis, offset=item.span.start)]
                acceptable = [[x.model_dump() for x in parse_suws(a, offset=item.span.start)] for a in j.acceptable]
                s.add(m.Decision(flag_id=flag.id, proposal_id=prop.id if prop else None,
                                 proposal_status=j.proposal_status, current_status=j.current_status,
                                 correct_analysis=correct, acceptable=acceptable or None,
                                 rule_diff_item=j.rule_diff_item, memo=j.memo,
                                 rule_version=j.rule_version, user="import"))
            existing.add(item.item_id)
            n += 1
    s.commit()
    return run, n
