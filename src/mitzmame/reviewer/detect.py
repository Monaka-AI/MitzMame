"""疑義の抽出（MCP 設計書 6.2）と detect 実行

文を Monaka MCP で解析し（analyze の長単位の確率・suw_nbest・suw_candidates）、要確認の範囲を選んで、
候補（6.3）をつけて作業用DBの flag に入れる。できた疑義の集まりは、実行の名前（データセット名）で
review run に渡せる。

文に gold（正解の短単位）があれば、範囲の正解を判定（decision、user="gold"）として入れ、
正解が候補に入っているか（網羅率）と、gold との違いのうち疑義として拾えた割合（抽出の再現率）を記録する。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from ..analyzer.client import MonakaAnalyzer
from ..core import db as m
from ..core.diff import differing_spans
from ..core.models import Analysis, CharSpan, ScoredAnalysis, SentenceIn, Suw, WordCandidate
from ..core.notation import parse_suws
from .candidates import exact_part, prepare_candidates


@dataclass
class DetectSettings:
    nbest_n: int = 5
    cost_margin: int = 1500          # N-best で、1位とのコストの差がこれ以下の解析との違いを疑義にする
    marginal_threshold: float = 0.8  # 1位の語の周辺確率がこれ未満なら疑義にする
    luw_band: tuple[float, float] = (0.2, 0.8)  # 長単位の先頭である確率がこの間なら、長単位の境界の疑義
    guideline_alt_prob: float = 0.01  # 判定の目安の語で、ほかの解析の周辺確率がこれ以上なら疑義にする
    lattice_min_prob: float = 0.001   # suw_candidates に渡す min_prob
    max_candidates: int = 6
    include_mismatch: bool = False    # gold との違いを疑義に入れる（抽出の評価では入れない）
    min_candidates: int = 2           # 候補がこれ未満の疑義は記録しない（数だけ数える）


@dataclass
class RawFlag:
    span: CharSpan
    kinds: set[str] = field(default_factory=set)
    values: dict[str, float] = field(default_factory=dict)

    def merge(self, other: "RawFlag") -> None:
        self.span = CharSpan(start=min(self.span.start, other.span.start), end=max(self.span.end, other.span.end))
        self.kinds |= other.kinds
        for k, v in other.values.items():
            # 小さいほど疑わしい値（コストの差・確率）は小さいほうを残す
            self.values[k] = min(v, self.values.get(k, v))


def neighbors(suws: list[Suw], span: CharSpan) -> dict:
    """範囲の前後の短単位（1位）。規程の条を選ぶ手がかりにする"""
    left = [x for x in suws if x.end <= span.start]
    right = [x for x in suws if x.start >= span.end]
    pick = lambda x: {"surface": x.surface, "lemma": x.lemma, "pos": x.pos, "cform": x.cform}
    return {"left": pick(left[-1]) if left else None, "right": pick(right[0]) if right else None}


def merge_flags(flags: list[RawFlag]) -> list[RawFlag]:
    """重なる範囲を1つにまとめる（接しているだけのものはまとめない）"""
    out: list[RawFlag] = []
    for f in sorted(flags, key=lambda f: (f.span.start, f.span.end)):
        if out and out[-1].span.overlaps(f.span):
            out[-1].merge(f)
        else:
            out.append(RawFlag(f.span, set(f.kinds), dict(f.values)))
    return out


def extract_flags(a: Analysis, nbest: list[ScoredAnalysis], lattice: list[WordCandidate], st: DetectSettings,
                  guideline_keys: set[str] = frozenset(), gold: list[Suw] | None = None) -> list[RawFlag]:
    best = a.suw
    raw: list[RawFlag] = []
    # nbest_split：コストの差が小さい解析との違い
    if nbest:
        c1 = nbest[0].cost
        for p in nbest[1:]:
            gap = (p.cost - c1) if (p.cost is not None and c1 is not None) else None
            if gap is not None and gap > st.cost_margin:
                continue
            for sp in differing_spans(best, p.suw):
                raw.append(RawFlag(sp, {"nbest_split"}, {"cost_gap": float(gap) if gap is not None else 0.0}))
    # low_marginal / guideline：ラティスの周辺確率
    by_span: dict[tuple[int, int], list[WordCandidate]] = {}
    for w in lattice:
        by_span.setdefault((w.start, w.end), []).append(w)
    for s in best:
        ws = by_span.get((s.start, s.end), [])
        mine = [w for w in ws if w.best] or [w for w in ws if w.lemma == s.lemma and w.pos == s.pos]
        if mine and mine[0].marginal_prob is not None and mine[0].marginal_prob < st.marginal_threshold:
            raw.append(RawFlag(s.span, {"low_marginal"}, {"marginal": mine[0].marginal_prob}))
        if guideline_keys and (s.surface in guideline_keys or s.lemma in guideline_keys):
            alts = [w for w in lattice if w.start < s.end and s.start < w.end and not w.best
                    and (w.marginal_prob or 0.0) >= st.guideline_alt_prob]
            if alts:
                raw.append(RawFlag(s.span, {"guideline"}, {}))
    # luw_uncertain：長単位の境界の確率（短単位の前の境界をまたぐ2語を範囲にする）
    for x in a.luw_scores or []:
        lo, hi = st.luw_band
        if x.suw > 0 and lo < x.luw_start_prob < hi:
            raw.append(RawFlag(CharSpan(start=best[x.suw - 1].start, end=best[x.suw].end), {"luw_uncertain"},
                               {"luw_start_prob": x.luw_start_prob}))
    if st.include_mismatch and gold is not None:
        for sp in differing_spans(best, gold):
            raw.append(RawFlag(sp, {"mismatch"}, {}))
    return merge_flags(raw)


def import_sentences(s: Session, path: Path, corpus: str, classification: str = "internal") -> int:
    """評価用の文を JSON Lines から取り込む

    1行の例::

        {"key": "OY01_00012:37", "document": "OY01_00012", "split": "test", "text": "文",
         "context_before": [], "context_after": [], "gold": "表層〈…〉 ＋ …"}   # gold は任意（文全体を記法で）
    """
    from .dataset import _get_or_create
    c = _get_or_create(s, m.Corpus, {"name": corpus}, classification=classification)
    n = 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            doc = _get_or_create(s, m.Document, {"corpus_id": c.id, "name": d["document"]}, split=d.get("split"))
            gold = None
            if d.get("gold"):
                try:
                    gold = [x.model_dump() for x in _realign(d["text"], parse_suws(d["gold"]))]
                except ValueError as e:
                    raise ValueError(f"{path}:{lineno}: gold を連結しても文になりません: {e}") from e
            sent = s.scalar(select(m.Sentence).where(m.Sentence.document_id == doc.id, m.Sentence.source_key == d["key"]))
            if sent is None:
                sent = m.Sentence(document_id=doc.id, source_key=d["key"], seq=n)
                s.add(sent)
            sent.text, sent.gold = d["text"], gold
            sent.context_before, sent.context_after = d.get("context_before", []), d.get("context_after", [])
            n += 1
    s.commit()
    return n


def _realign(text: str, suws: list[Suw]) -> list[Suw]:
    """記法から作った短単位に、文の中の本当の文字位置を付ける（空白を読み飛ばす）"""
    from ..core.models import attach_offsets
    offs = attach_offsets(text, [x.surface for x in suws])
    return [x.model_copy(update={"start": a, "end": b}) for x, (a, b) in zip(suws, offs)]


@dataclass
class DetectStats:
    sentences: int = 0
    flags: int = 0
    dropped_few_candidates: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    gold_sentences: int = 0
    gold_error_spans: int = 0       # 1位と gold の違いの範囲の数
    gold_errors_flagged: int = 0    # そのうち、記録した疑義（候補が2つ以上）の範囲と重なったもの
    gold_in_candidates: int = 0     # 記録した疑義のうち、正解が候補に入っていたもの
    gold_aligned_flags: int = 0     # 記録した疑義のうち、gold の境界が範囲の両端とそろっていたもの

    def as_dict(self) -> dict:
        d = asdict(self)
        d["detect_recall"] = self.gold_errors_flagged / self.gold_error_spans if self.gold_error_spans else None
        d["coverage"] = self.gold_in_candidates / self.gold_aligned_flags if self.gold_aligned_flags else None
        return d


async def detect(sf: sessionmaker[Session], analyzer: MonakaAnalyzer, name: str, corpus: str,
                 st: DetectSettings | None = None, split: str | None = None, limit: int | None = None,
                 use_guidelines: bool = True, progress=None) -> tuple[m.AnalysisRun, DetectStats]:
    st = st or DetectSettings()
    with sf() as s:
        q = (select(m.Sentence).join(m.Document, m.Sentence.document_id == m.Document.id)
             .join(m.Corpus, m.Document.corpus_id == m.Corpus.id).where(m.Corpus.name == corpus)
             .order_by(m.Document.name, m.Sentence.seq))
        if split:
            q = q.where(m.Document.split == split)
        sents = s.scalars(q).all()[: limit] if limit else s.scalars(q).all()
        keys: set[str] = set()
        if use_guidelines:
            for g in s.scalars(select(m.Guideline).where(m.Guideline.status == "decided")):
                keys |= set(g.keys or [])
        run = m.AnalysisRun(kind="detect", name=name, analyzer=analyzer.info().model_dump(),
                            settings={"corpus": corpus, "split": split, "detect": asdict(st),
                                      "use_guidelines": use_guidelines, "tools": sorted(analyzer.tools)})
        s.add(run)
        s.commit()
    stats = DetectStats()
    for i, sent in enumerate(sents, 1):
        si = SentenceIn(id=str(sent.id), text=sent.text)
        a = (await analyzer.analyze([si], with_scores=True))[0]
        nb = await analyzer.nbest(si, n=st.nbest_n) if analyzer.capabilities["nbest"] else []
        lat = await analyzer.candidates(si, CharSpan(start=0, end=len(sent.text)), min_prob=st.lattice_min_prob)
        gold = [Suw(**x) for x in sent.gold] if sent.gold else None
        flags = extract_flags(a, nb, lat, st, keys, gold)
        stats.sentences += 1
        stored: list[CharSpan] = []
        with sf() as s:
            for f in flags:
                cs = prepare_candidates(f.span, a.suw, nb, lat, max_candidates=st.max_candidates)
                for k in f.kinds:
                    stats.by_kind[k] = stats.by_kind.get(k, 0) + 1
                if len(cs) < st.min_candidates:
                    stats.dropped_few_candidates += 1
                    continue
                extra: dict = {"kinds": sorted(f.kinds), "values": f.values, "sources": cs.sources,
                               "scores": cs.scores, **neighbors(a.suw, f.span)}
                gold_part = exact_part(gold, f.span) if gold else None
                if gold is not None:
                    extra["gold_aligned"] = gold_part is not None
                    if gold_part is not None:
                        idx = cs.index_of(gold_part)
                        extra["gold_choice"] = idx
                        stats.gold_aligned_flags += 1
                        stats.gold_in_candidates += int(idx is not None)
                words = [w for c in cs.items for x in c for w in (x.surface, x.lemma)]
                flag = m.Flag(run_id=run.id, sentence_id=sent.id, item_key=f"{sent.source_key}@{f.span.start}-{f.span.end}",
                              start=f.span.start, end=f.span.end, source="+".join(sorted(f.kinds)),
                              candidates=[[x.model_dump() for x in c] for c in cs.items],
                              search_text=m.search_text(words), extra=extra)
                s.add(flag)
                s.flush()
                if gold_part is not None:
                    s.add(m.Decision(flag_id=flag.id, user="gold", correct_analysis=[x.model_dump() for x in gold_part],
                                     current_status="correct" if cs.index_of(gold_part) == 1 else "incorrect"))
                stats.flags += 1
                stored.append(f.span)
            s.commit()
        if gold is not None:
            stats.gold_sentences += 1
            for sp in differing_spans(a.suw, gold):
                stats.gold_error_spans += 1
                stats.gold_errors_flagged += int(any(x.overlaps(sp) for x in stored))  # 候補つきで記録した疑義だけ数える
        if progress:
            progress(i, len(sents))
    with sf() as s:
        r = s.get(m.AnalysisRun, run.id)
        r.settings = {**r.settings, "stats": stats.as_dict()}
        r.finished_at = m.now()
        s.commit()
    return run, stats
