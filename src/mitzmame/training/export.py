"""学習データの書き出し（作業計画 P6b の1。docs/runbook-qlora.md）

評価と同じプロンプト・同じ根拠（参照MCP）で、判定のある箇所を「プロンプト → 正しい答えの JSON」の組にする。
形は {"messages": [system, user, assistant]}（mlx-lm と TRL のどちらでも読める）。

守ること:
- 正解は採点と同じ決め方（evaluation/score.py の gold_for）。正解の候補が決まらない箇所は入れない
- 試験用（test）の文書は入れない（評価に使うため）。入れるときは allow_test を明示する
- 根拠からも試験用の文書の判断を除く（評価のときと同じ）
- 書き出し先は data/ の中だけ（本文を含むので。allow_outside_data で外せる）
- 候補の順番を箇所ごとに入れ替える（shuffle）。今のデータセットは「試行の見直しが MeCab の1位を変えた箇所」で
  できていて、正解が候補2に偏る。順番のままだと「候補2を選ぶ」ことを覚えてしまう
"""

from __future__ import annotations

import hashlib
import json
import random
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from ..core import db as m
from ..evaluation.score import gold_for
from ..reference.client import ReferenceClient
from ..reviewer.llm import ModelSpec
from ..reviewer.run import Reviewer, ReviewSettings

REASONS = ("template", "memo", "baseline")
LEVEL = {"public": 0, "internal": 1, "restricted": 2}


class ExportError(RuntimeError):
    pass


@dataclass
class ExportSettings:
    datasets: list[str]
    out_dir: Path
    prompt: str = "choose_v3"
    rule_version: str | None = None
    max_rules: int = 3
    max_decisions: int = 3
    splits: list[str] = field(default_factory=lambda: ["dev"])
    valid_ratio: float = 0.1          # 検証用に回す文書の割合（文書単位）
    reason: str = "template"          # template|memo|baseline（答えの JSON の reason に何を書くか）
    shuffle: bool = True              # 候補の順番を入れ替える（正解の位置の偏りを覚えさせない）
    seed: int = 0
    allow_test: bool = False
    allow_outside_data: bool = False
    data_root: Path = Path("data")


class _NoLLM:
    """プロンプトを作るだけのときの LLM の代わり（呼ばない）"""

    def __init__(self) -> None:
        self.spec = ModelSpec(alias="train-export", model="none", destination="local")

    async def complete(self, messages, schema):  # pragma: no cover - 呼ばれない
        raise RuntimeError("学習データの書き出しでは LLM を呼びません")


class _Shuffled:
    """候補の順番だけを入れ替えた疑義（DB には書かない）"""

    def __init__(self, flag: m.Flag, order: list[int]) -> None:
        self._flag, self.candidates = flag, [flag.candidates[i] for i in order]

    def __getattr__(self, name):
        return getattr(self._flag, name)


def _order(flag: m.Flag, seed: int) -> list[int]:
    rng = random.Random(f"{seed}:{flag.id}")
    order = list(range(len(flag.candidates)))
    rng.shuffle(order)
    return order


def _doc_bucket(doc_name: str) -> float:
    return int(hashlib.sha256(doc_name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _reason(kind: str, cands: list[str], choice: int, decision: m.Decision, baseline) -> str:
    if kind == "memo" and decision.memo:
        return decision.memo
    if kind == "baseline" and baseline is not None and baseline.choice == choice and baseline.reason:
        return baseline.reason
    return f"候補{choice}（{cands[choice - 1]}）が正しい解析。"


def replace_choice(bp, order: list[int]):
    """基準の提案の選択を、入れ替えたあとの番号にした写し（理由を使うときのため）"""
    if bp is None or not bp.choice:
        return bp
    from types import SimpleNamespace
    return SimpleNamespace(choice=order.index(bp.choice - 1) + 1, reason=bp.reason)


def answer_json(reason: str, choice: int) -> str:
    """choose_v3 の出力の形（reason を先に書く）"""
    return json.dumps({"reason": reason, "choice": choice, "confidence": "high", "evidence": [], "abstain": False},
                      ensure_ascii=False)


def _check_out_dir(st: ExportSettings) -> None:
    if st.allow_outside_data:
        return
    root, out = st.data_root.resolve(), st.out_dir.resolve()
    if root != out and root not in out.parents:
        raise ExportError(f"学習データには本文が入るので、{st.data_root}/ の中に書き出します（指定：{st.out_dir}）")


async def export(sf: sessionmaker[Session], ref: ReferenceClient | None, st: ExportSettings) -> dict:
    """学習データを書き出し、manifest を返す（out_dir に train.jsonl・valid.jsonl・manifest.json）"""
    if st.reason not in REASONS:
        raise ExportError(f"reason は {REASONS} のどれか")
    if "test" in st.splits and not st.allow_test:
        raise ExportError("試験用（test）の文書は評価に使うので、学習データに入れません（入れるときは allow_test）")
    _check_out_dir(st)
    rows: list[dict] = []
    skipped: Counter = Counter()
    classes: set[str] = set()
    run_tag = f"train-export:{uuid.uuid4()}"
    for ds in st.datasets:
        rv = Reviewer(sf, _NoLLM(), ref, ReviewSettings(dataset=ds, model_alias="train-export", prompt=st.prompt,
                                                       rule_version=st.rule_version, max_rules=st.max_rules,
                                                       max_decisions=st.max_decisions,
                                                       evidence="embed" if ref is not None else "none"))
        with sf() as s:
            src = s.scalar(select(m.AnalysisRun).where(m.AnalysisRun.kind.in_(["import", "detect"]), m.AnalysisRun.name == ds)
                           .order_by(m.AnalysisRun.started_at.desc()).limit(1))
            if src is None:
                raise ExportError(f"データセット {ds} が取り込まれていません")
            decisions = {}
            for d in s.scalars(select(m.Decision).join(m.Flag, m.Decision.flag_id == m.Flag.id)
                               .where(m.Flag.run_id == src.id).order_by(m.Decision.at)):
                decisions[d.flag_id] = d  # 同じ箇所に複数あれば新しいもの
            base = {p.flag_id: p for p in s.scalars(select(m.Proposal).where(m.Proposal.run_id == src.id))}
            test_docs = [str(x) for x in s.scalars(select(m.Document.id).where(m.Document.split == "test"))]
            items = []
            for flag, sent, doc, corpus in s.execute(
                    select(m.Flag, m.Sentence, m.Document, m.Corpus)
                    .join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
                    .join(m.Document, m.Sentence.document_id == m.Document.id)
                    .join(m.Corpus, m.Document.corpus_id == m.Corpus.id)
                    .where(m.Flag.run_id == src.id).order_by(m.Flag.item_key)):
                if flag.id not in decisions:
                    continue
                if doc.split not in st.splits:
                    skipped[f"split:{doc.split}"] += 1
                    continue
                g = gold_for(flag, base.get(flag.id), decisions[flag.id])
                if g.choice is None:
                    skipped["正解の候補が決まらない"] += 1
                    continue
                items.append((flag, sent, doc, corpus, g.choice, decisions[flag.id], base.get(flag.id)))
                classes.add(doc.classification or corpus.classification)
            for flag, sent, doc, corpus, choice, dec, bp in items:
                order = _order(flag, st.seed) if st.shuffle else list(range(len(flag.candidates)))
                choice = order.index(choice - 1) + 1  # 入れ替えたあとの正解の番号
                bp = replace_choice(bp, order)
                msgs, ev, cands = await rv.build_messages(run_tag, _Shuffled(flag, order), sent, corpus, test_docs)
                reason = _reason(st.reason, cands, choice, dec, bp)
                rows.append({"messages": msgs + [{"role": "assistant", "content": answer_json(reason, choice)}],
                             "meta": {"dataset": ds, "item": flag.item_key, "flag_id": str(flag.id), "document": doc.name,
                                      "split": doc.split, "choice": choice, "candidates": len(cands),
                                      "order": [i + 1 for i in order],
                                      "evidence": [e["id"] for e in ev],
                                      "judgment_source": (flag.extra or {}).get("judgment_source")}})
    if not rows:
        raise ExportError("書き出せる箇所がありません（判定と分け方を確かめてください）")
    train, valid = [], []
    for r in rows:
        (valid if _doc_bucket(r["meta"]["document"]) < st.valid_ratio else train).append(r)
    if not valid and len(train) > 1:  # 小さいデータでも検証用を1件は作る
        valid.append(train.pop())
    st.out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid)):
        with open(st.out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
        with open(st.out_dir / f"{name}.meta.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r["meta"], ensure_ascii=False) + "\n")
    worst = max(classes, key=lambda c: LEVEL.get(c, 2)) if classes else None
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": st.datasets, "prompt": st.prompt, "rule_version": st.rule_version,
        "max_rules": st.max_rules, "max_decisions": st.max_decisions, "splits": st.splits,
        "valid_ratio": st.valid_ratio, "reason": st.reason, "shuffle": st.shuffle, "seed": st.seed,
        "counts": {"train": len(train), "valid": len(valid), "skipped": dict(skipped),
                   "choices": dict(Counter(r["meta"]["choice"] for r in rows))},
        "classification": worst,
        "note": "本文を含む。data/ の外へ出さない。区分が restricted のものは、その区分を扱える環境でだけ学習する",
    }
    (st.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest

