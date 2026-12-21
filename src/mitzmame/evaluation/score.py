"""Claude 基準での採点（作業計画 P4b・P4d）

1箇所ごとに、人の判定から「正解の候補」を決め、モデルの選択を採点する。

正解の決め方（優先順）:
1. 判定に正しい解析（correct_analysis）があれば、それと一致する候補。一致する候補がなければ「正解が候補にない」
2. 基準（Claude）の選択が「正しい」と判定されていれば、その候補
3. 基準の選択が「誤り」と判定されていれば、正解は「その候補ではない」。候補が2つならもう一方が正解
4. それ以外（未判定・判断できない）は正解が分からない

採点:
- 正解が分かる → 選択が正解なら正しい、違えば誤り（正解が候補にないときは誤り）
- 「その候補ではない」だけ分かる → その候補を選べば誤り、ほかを選べば **判定待ち**
- 正解が分からない → 判定待ち

「どちらも可」（判定に acceptable がある）は、correct_analysis と acceptable のどれに当たる候補を選んでも正しい。
"""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core import db as m
from ..core.models import Suw
from ..core.notation import same_analysis


@dataclass
class Gold:
    choice: int | None = None          # 正解の候補番号
    not_choice: int | None = None      # 「この候補ではない」
    in_candidates: bool | None = None  # 正解が候補に入っているか（分かるときだけ）
    also: frozenset[int] = frozenset()  # ほかに正しいとする候補（どちらも可）

    def accepts(self, choice: int) -> bool:
        return choice == self.choice or choice in self.also


def gold_for(flag: m.Flag, baseline: m.Proposal | None, decision: m.Decision | None) -> Gold:
    n = len(flag.candidates)
    if decision is None:
        return Gold()
    acceptable = [decision.correct_analysis] if decision.correct_analysis else []
    acceptable += list(getattr(decision, "acceptable", None) or [])
    if acceptable:
        hits = []
        for i, c in enumerate(flag.candidates, 1):
            cs = [Suw(**x) for x in c]
            if any(same_analysis(cs, [Suw(**x) for x in a]) for a in acceptable):
                hits.append(i)
        if not hits:
            return Gold(in_candidates=False)
        # 正解の代表は、基準の選択が当たればそれ、なければ番号の小さい候補
        first = baseline.choice if baseline is not None and baseline.choice in hits else hits[0]
        return Gold(choice=first, in_candidates=True, also=frozenset(hits) - {first})
    if baseline is not None and baseline.choice:
        if decision.proposal_status in ("correct", "allowed"):
            return Gold(choice=baseline.choice, in_candidates=True)
        if decision.proposal_status == "incorrect":
            if n == 2:
                return Gold(choice=3 - baseline.choice, in_candidates=True)
            return Gold(not_choice=baseline.choice)
    return Gold()


def verdict(choice: int | None, valid: bool, g: Gold) -> str:
    """correct|incorrect|pending|invalid"""
    if not valid or choice is None:
        return "invalid"
    if g.choice is not None:
        return "correct" if g.accepts(choice) else "incorrect"
    if g.in_candidates is False:
        return "incorrect"
    if g.not_choice is not None and choice == g.not_choice:
        return "incorrect"
    return "pending"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


@dataclass
class Rate:
    k: int = 0
    n: int = 0

    def add(self, ok: bool) -> None:
        self.n += 1
        self.k += int(ok)

    def as_dict(self) -> dict:
        ci = wilson(self.k, self.n)
        return {"k": self.k, "n": self.n, "rate": self.k / self.n if self.n else None,
                "ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None}


@dataclass
class Report:
    run_id: str
    model: str | None
    items: int = 0
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    accuracy: Rate = field(default_factory=Rate)               # 採点できた箇所の正解率
    change_precision: Rate = field(default_factory=Rate)       # 候補1から変えたもののうち正しかった割合
    change_recall: Rate = field(default_factory=Rate)          # 正解が候補1以外の箇所で、正しく直せた割合
    harm: Rate = field(default_factory=Rate)                   # 正解が候補1の箇所で、誤りに変えた割合
    coverage: Rate = field(default_factory=Rate)               # 正解が候補に入っていた割合
    by_confidence: dict[str, Rate] = field(default_factory=lambda: defaultdict(Rate))  # 変えたものの確信度ごとの適合率
    agreement: Rate = field(default_factory=Rate)              # 基準（Claude）と同じ候補を選んだ割合
    abstain: int = 0

    def as_dict(self) -> dict:
        return {
            "run_id": self.run_id, "model": self.model, "items": self.items, "counts": dict(self.counts),
            "pending_rate": self.counts.get("pending", 0) / self.items if self.items else None,
            "accuracy": self.accuracy.as_dict(), "change_precision": self.change_precision.as_dict(),
            "change_recall": self.change_recall.as_dict(), "harm": self.harm.as_dict(),
            "coverage": self.coverage.as_dict(),
            "change_precision_by_confidence": {k: v.as_dict() for k, v in sorted(self.by_confidence.items())},
            "agreement_with_baseline": self.agreement.as_dict(), "abstain": self.abstain,
        }


def score_run(s: Session, run_id: uuid.UUID, dataset: str | None = None) -> Report:
    """review 実行（または import 実行そのもの＝基準の採点）を採点する"""
    run = s.get(m.AnalysisRun, run_id)
    if run is None:
        raise ValueError(f"実行 {run_id} がありません")
    dataset = dataset or run.name
    src = s.scalar(select(m.AnalysisRun).where(m.AnalysisRun.kind.in_(["import", "detect"]), m.AnalysisRun.name == dataset)
                      .order_by(m.AnalysisRun.started_at.desc()).limit(1))
    if src is None:
        raise ValueError(f"データセット {dataset} がありません")
    flags = {f.id: f for f in s.scalars(select(m.Flag).where(m.Flag.run_id == src.id))}
    baselines = {p.flag_id: p for p in s.scalars(select(m.Proposal).where(m.Proposal.run_id == src.id))}
    decisions: dict = {}
    for d in s.scalars(select(m.Decision).where(m.Decision.flag_id.in_(list(flags))).order_by(m.Decision.at)):
        decisions[d.flag_id] = d  # 最新の判定
    if run.kind == "detect":
        # detect の実行そのものを採点すると「MeCab の1位のまま（何も直さない）」の下限になる
        from types import SimpleNamespace
        props = {fid: SimpleNamespace(choice=1, valid=True, abstain=False, confidence=None) for fid in flags}
    else:
        props = {p.flag_id: p for p in s.scalars(select(m.Proposal).where(m.Proposal.run_id == run_id))}
    rep = Report(run_id=str(run_id), model=run.model if run.kind == "review" else ("baseline" if run.kind == "import" else "rank1"))
    for fid, p in props.items():
        flag = flags.get(fid)
        if flag is None:
            continue
        base = baselines.get(fid)
        g = gold_for(flag, base, decisions.get(fid))
        v = verdict(p.choice, p.valid, g)
        rep.items += 1
        rep.counts[v] += 1
        if p.abstain:
            rep.abstain += 1
        if g.in_candidates is not None:
            rep.coverage.add(g.in_candidates)
        if base is not None and base.choice and p.choice and run.kind == "review":
            rep.agreement.add(p.choice == base.choice)
        if v in ("correct", "incorrect"):
            ok = v == "correct"
            rep.accuracy.add(ok)
            if p.choice != 1:
                rep.change_precision.add(ok)
                rep.by_confidence[p.confidence or "none"].add(ok)
        if g.choice is not None and v != "invalid":
            if not g.accepts(1):  # 直す必要がある箇所
                rep.change_recall.add(g.accepts(p.choice))
            else:
                rep.harm.add(not g.accepts(p.choice))
    return rep
