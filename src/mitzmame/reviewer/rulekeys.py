"""疑義の候補から、規程の条を引くための手がかりを作る

候補どうしの違い（誤りの類型と品詞）を、規程集の見出しに出る語に対応づける。
規程集（BCCWJ 形態論情報規程集 第4版）の見出しの語に合わせている。版が変わって見出しが変わったら、
TOPIC_RULES を直す。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.diff import DiffKind, classify
from ..core.models import Suw


@dataclass(frozen=True)
class RuleQuery:
    query: str
    in_title: bool = True  # 見出しだけを探すか（False なら本文も）
    why: str = ""


def _pos_set(cands: list[list[Suw]]) -> set[str]:
    return {s.pos for c in cands for s in c}


def rule_queries(cands: list[list[Suw]]) -> list[RuleQuery]:
    """候補（1つめが MeCab の1位）から、規程の条を引く問い合わせを、重要な順に返す"""
    if not cands:
        return []
    base, others = cands[0], cands[1:]
    kinds: set[DiffKind] = set()
    for o in others:
        kinds |= set(classify(base, o))
    poss = _pos_set(cands)
    majors = {p.split("-")[0] for p in poss}
    out: list[RuleQuery] = []

    # 出現形ごとの細則（「で」「に」「か」など）。品詞が割れているときだけ
    if kinds & {DiffKind.POS_MAJOR, DiffKind.POS_MINOR, DiffKind.LEMMA}:
        for surf in sorted({s.surface for c in cands for s in c if len(s.surface) <= 2}):
            out.append(RuleQuery(f"「{surf}」", why=f"出現形「{surf}」の扱い"))

    # 品詞の組み合わせごとの判定基準
    if "名詞" in majors and majors & {"接尾辞", "接頭辞"}:
        out.append(RuleQuery("名詞と接辞", why="名詞と接辞の判定"))
    if any("助数詞" in p for p in poss):
        out.append(RuleQuery("助数詞", why="助数詞の判定"))
    if "動詞" in majors and "名詞" in majors:
        out.append(RuleQuery("転成名詞", why="動詞連用形と転成名詞の判定"))
    if DiffKind.CFORM in kinds:
        cforms = {(s.cform or "").split("-")[0] for c in cands for s in c}
        if {"終止形", "連体形"} <= cforms:
            out.append(RuleQuery("終止形・連体形", why="終止形・連体形の判定"))
    if DiffKind.POS_MINOR in kinds and majors & {"名詞"} and any("固有名詞" in p for p in poss):
        out.append(RuleQuery("固有名", why="固有名の扱い"))
    # 読みだけの違い（「四」のシ／ヨンなど）は規程集に条がないので引かない。判定の目安で補う

    # 境界の違い：まとめた形が、規程（要注意語・用例）に出ているか
    if DiffKind.BOUNDARY in kinds:
        longest = max((s.surface for c in cands for s in c), key=len)
        if len(longest) >= 2:
            out.append(RuleQuery(longest, in_title=False, why=f"「{longest}」の単位の認定"))

    seen, uniq = set(), []
    for q in out:
        if (q.query, q.in_title) not in seen:
            seen.add((q.query, q.in_title))
            uniq.append(q)
    return uniq
