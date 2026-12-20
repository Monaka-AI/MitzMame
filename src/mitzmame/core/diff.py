"""2つの解析の違いを「誤りの類型」に分ける（仕様書 3.1、作業計画 P1）"""

from __future__ import annotations

from enum import Enum

from .models import CharSpan, Suw


class DiffKind(str, Enum):
    BOUNDARY = "境界"
    POS_MAJOR = "品詞（大分類）"
    POS_MINOR = "品詞（細分類）"
    LEMMA = "語彙素"
    READING = "読み"
    CTYPE = "活用型"
    CFORM = "活用形"


ORDER = list(DiffKind)


def in_span(suws: list[Suw], span: CharSpan) -> list[Suw]:
    return [s for s in suws if s.span.overlaps(span)]


def _norm(x: str | None) -> str | None:
    return None if x in (None, "", "*") else x


def classify(a: list[Suw], b: list[Suw]) -> list[DiffKind]:
    """a と b（同じ範囲の短単位の列）の違いの類型を、ORDER の順に返す。同じなら空"""
    kinds: set[DiffKind] = set()
    if [(s.start, s.end) for s in a] != [(s.start, s.end) for s in b]:
        kinds.add(DiffKind.BOUNDARY)
        # 境界が違うときは、文字位置が同じ短単位どうしだけを比べる
        bmap = {(s.start, s.end): s for s in b}
        pairs = [(s, bmap[(s.start, s.end)]) for s in a if (s.start, s.end) in bmap]
    else:
        pairs = list(zip(a, b))
    for x, y in pairs:
        if x.pos != y.pos:
            kinds.add(DiffKind.POS_MAJOR if x.pos.split("-")[0] != y.pos.split("-")[0] else DiffKind.POS_MINOR)
        if x.lemma != y.lemma:
            kinds.add(DiffKind.LEMMA)
        if x.lemma_reading != y.lemma_reading:
            kinds.add(DiffKind.READING)
        if _norm(x.ctype) is not None and _norm(y.ctype) is not None and x.ctype != y.ctype:
            kinds.add(DiffKind.CTYPE)
        if _norm(x.cform) != _norm(y.cform):
            kinds.add(DiffKind.CFORM)
    return [k for k in ORDER if k in kinds]


def differing_spans(a: list[Suw], b: list[Suw]) -> list[CharSpan]:
    """同じ文の2つの解析で、違いのある文字範囲（境界がそろうところで区切る）"""
    cuts_a = {s.start for s in a} | {s.end for s in a}
    cuts_b = {s.start for s in b} | {s.end for s in b}
    common = sorted(cuts_a & cuts_b)
    out: list[CharSpan] = []
    for lo, hi in zip(common, common[1:]):
        sp = CharSpan(start=lo, end=hi)
        if classify(in_span(a, sp), in_span(b, sp)):
            out.append(sp)
    return out
