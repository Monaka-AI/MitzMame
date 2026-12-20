"""候補の用意（MCP 設計書 6.3）

疑義の範囲（MeCab の1位の短単位の境界にそろった文字範囲）について、候補の解析を集める。

1. MeCab の1位のその範囲の部分を、必ず候補1にする
2. N-best の各解析のうち、範囲の両端に境界があるものの、その範囲の部分（順位の順）
3. ラティスの語（suw_candidates）を組み合わせて範囲をちょうど埋めるもの（周辺確率の積の大きい順）
4. 記法に出る項目（表層・語彙素・読み・品詞・活用形）で同じものはまとめる。N-best で、範囲の外だけが違う解析も
   ここで1つになる

評価のときに正解を候補に足すことはしない（網羅率を正しく測るため）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.diff import in_span
from ..core.models import CharSpan, ScoredAnalysis, Suw, WordCandidate
from ..core.notation import analysis_key as _key


@dataclass
class CandidateSet:
    span: CharSpan
    items: list[list[Suw]]
    sources: list[str]                       # rank1|nbest:k|lattice
    scores: list[float | None] = field(default_factory=list)  # ラティスの組み合わせの周辺確率の積、N-best のコストの差

    def __len__(self) -> int:
        return len(self.items)

    def index_of(self, analysis: list[Suw]) -> int | None:
        """analysis と同じ候補の番号（1 始まり）"""
        key = [_key(x) for x in analysis]
        for i, c in enumerate(self.items, 1):
            if [_key(x) for x in c] == key:
                return i
        return None


def exact_part(suws: list[Suw], span: CharSpan) -> list[Suw] | None:
    """解析の、範囲にちょうど収まる部分。範囲の両端に短単位の境界がなければ None"""
    part = in_span(suws, span)
    if not part or part[0].start != span.start or part[-1].end != span.end:
        return None
    return part


def lattice_paths(words: list[WordCandidate], span: CharSpan, max_paths: int = 50) -> list[tuple[float, list[Suw]]]:
    """範囲の中の語を組み合わせて、範囲をちょうど埋める並びを、周辺確率の積の大きい順に返す"""
    inside = [w for w in words if span.start <= w.start and w.end <= span.end and w.end > w.start]
    by_start: dict[int, list[WordCandidate]] = {}
    for w in inside:
        by_start.setdefault(w.start, []).append(w)
    for v in by_start.values():
        v.sort(key=lambda w: -(w.marginal_prob or 0.0))
    out: list[tuple[float, list[Suw]]] = []
    budget = [max_paths * 20]  # 探索の打ち切り（長い範囲で組み合わせが爆発しないように）

    def dfs(pos: int, acc: list[WordCandidate], prob: float) -> None:
        if budget[0] <= 0:
            return
        budget[0] -= 1
        if pos == span.end:
            out.append((prob, [Suw.model_validate(w.model_dump(exclude={"marginal_prob", "best"})) for w in acc]))
            return
        for w in by_start.get(pos, []):
            dfs(w.end, acc + [w], prob * (w.marginal_prob if w.marginal_prob is not None else 1.0))

    dfs(span.start, [], 1.0)
    out.sort(key=lambda x: -x[0])
    return out[:max_paths]


def prepare_candidates(span: CharSpan, best: list[Suw], nbest: list[ScoredAnalysis] | None = None,
                       lattice: list[WordCandidate] | None = None, max_candidates: int = 6,
                       max_lattice_paths: int = 50, min_path_prob: float = 0.0) -> CandidateSet:
    base = exact_part(best, span)
    if base is None:
        raise ValueError(f"範囲 {span.start}〜{span.end} が MeCab の1位の短単位の境界にそろっていません")
    cs = CandidateSet(span=span, items=[base], sources=["rank1"], scores=[None])
    seen = {tuple(_key(x) for x in base)}

    def add(part: list[Suw], source: str, score: float | None) -> None:
        k = tuple(_key(x) for x in part)
        if k in seen or len(cs.items) >= max_candidates:
            return
        seen.add(k)
        cs.items.append(part)
        cs.sources.append(source)
        cs.scores.append(score)

    if nbest:
        cost1 = nbest[0].cost
        for path in nbest[1:]:
            part = exact_part(path.suw, span)
            if part is not None:
                gap = path.cost - cost1 if path.cost is not None and cost1 is not None else None
                add(part, f"nbest:{path.rank}", gap)
    if lattice:
        for prob, part in lattice_paths(lattice, span, max_lattice_paths):
            if prob < min_path_prob:
                break
            add(part, "lattice", prob)
    return cs
