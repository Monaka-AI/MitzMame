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


# ---- 節の中の条を選ぶ（細則8 のように、出現形で当たった節には条が多い） ----

GENERAL_HEADS = ("目的", "概要", "前文")          # 節全体の説明。条の一覧で見せるので、本文は後回し
CATCH_ALL_HEADS = ("いずれにも該当しない", "上記以外")  # 最後の受け皿の条


GENERIC_POS = {"一般", "普通名詞", "非自立可能"}  # どの条にも出る、手がかりにならない細分類


def _major_minor(pos: str) -> list[str]:
    return [p for p in pos.split("-")[:2] if p and p not in GENERIC_POS]


Terms = dict[str, tuple[int, int, str]]  # 語 → (見出しに出たときの重み, 本文に出たときの重み, 向き L/R/"")


def context_terms(cands: list[list[Suw]], left: dict | None, right: dict | None) -> Terms:
    """条を選ぶ手がかりの語と重み

    前後の語（表層形・品詞）が最も効く。「〜の＼で＼」「形状詞に後続する」「格助詞・係助詞後続」のように、
    細則の条の見出しは前後の語で書かれていることが多い。向き（L＝範囲の前、R＝後ろ）も覚えておく。
    候補の品詞は、どの条にも出やすいので軽くする。
    """
    terms: Terms = {}

    def add(t: str, title_w: int, text_w: int, side: str) -> None:
        if not t or t == "*":
            return
        old = terms.get(t)
        if old is None or title_w > old[0]:
            terms[t] = (title_w, text_w, side if old is None or old[2] == side else "")

    for nb, side in ((left, "L"), (right, "R")):
        if not nb or (nb.get("pos") or "").startswith(("補助記号", "空白")):
            continue
        surf = nb.get("surface") or ""
        add(surf, 5, 1 if len(surf) >= 2 else 0, side)
        if nb.get("lemma") and nb["lemma"] != surf:
            add(nb["lemma"], 4, 1 if len(nb["lemma"]) >= 2 else 0, side)
        for p in _major_minor(nb.get("pos") or ""):
            add(p, 4, 1, side)
    for c in cands:
        for s in c:
            for p in _major_minor(s.pos):
                add(p, 1, 0, "")
            if s.cform:
                add(s.cform.split("-")[0], 1, 0, "")
    return terms


def article_heading(text: str) -> str:
    """条の本文の1行目（番号と見出し）"""
    return text.strip().splitlines()[0] if text.strip() else ""


def _heading_side(head: str) -> str:
    """見出しが前後どちらの語のことを言っているか。「Xに後続する」は X が前、「X後続」は X が後ろ"""
    if "に後続" in head or "に続く" in head or "先行" in head:
        return "L"
    if "後続" in head:
        return "R"
    return ""


def is_general(code: str, text: str) -> bool:
    """節全体の説明（前文・目的・概要）か"""
    if code.endswith("/前文"):
        return True
    head = article_heading(text).lstrip("0123456789０１２３４５６７８９ 　")
    return head.startswith(GENERAL_HEADS)


def score_article(text: str, terms: Terms) -> int:
    head = article_heading(text)
    body = text[len(head):]
    want = _heading_side(head)
    score, in_body = 0, 0
    for t, (tw, xw, side) in terms.items():
        if t in head:
            if want and side and side != want:
                continue  # 向きが逆（前の格助詞と「格助詞後続」など）
            score += tw
        elif xw and t in body:
            in_body = max(in_body, xw)
    score += in_body  # 本文に出るのは1点まで（見出しを重く見る）
    if any(h in head for h in CATCH_ALL_HEADS):
        score += 2
    return score


# 五段動詞の語尾（ウ段）→ 可能動詞の語尾（エ段）。読みはカタカナ
_U_TO_E = dict(zip("ウクグスツヌブムル", "エケゲセテネベメレ"))


def potential_verb(cands: list[list[Suw]]) -> set[str]:
    """候補に、動詞とその可能動詞（切る／切れる、書く／書ける）の組があれば {"可能動詞"}"""
    readings = {x.lemma_reading for c in cands for x in c if x.pos.startswith("動詞") and x.lemma_reading}
    for r in readings:
        if len(r) >= 2 and r[-1] in _U_TO_E and r[:-1] + _U_TO_E[r[-1]] + "ル" in readings:
            return {"可能動詞"}
    return set()
