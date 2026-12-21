"""過去の判断の「似ている度合い」（MCP 設計書 5.1 search_decisions）

語が1つ同じなだけの判断（助詞「て」「で」など）が並ぶのを避けるため、次の点を点数にして並べる。

- 同じ表層の範囲か（3）
- 候補の解析の組が同じか（5）。一部だけ同じなら、同じ解析1つにつき 2（4 まで）
- 迷いの型が同じか（2）：候補の品詞の組（例 {助詞-格助詞, 助動詞}）が同じ
- 前後の文字が同じか：範囲の直前・直後の文字が何文字同じか（各 3 まで）
- 前後の語が同じか（各 2）：解析から取った前後の短単位（取れているときだけ）

点数の低い判断（min_score 未満）は返さない。
"""

from __future__ import annotations

from dataclasses import dataclass, field

W_SPAN = 3
W_SAME_SET = 5
W_SHARED = 2
MAX_SHARED = 4
W_POS_SET = 2
MAX_CHARS = 3
W_WORD = 2
MIN_SCORE = 5


@dataclass
class Query:
    span: str = ""
    analyses: list[str] = field(default_factory=list)   # 候補の解析（記法）
    pos_sets: list[str] = field(default_factory=list)   # 候補ごとの品詞の並び（「助詞-格助詞」「動詞-一般＋助詞-接続助詞」）
    left: str = ""                                     # 範囲の直前の文字
    right: str = ""                                    # 範囲の直後の文字
    left_word: str | None = None                       # 前の短単位の表層
    right_word: str | None = None                      # 後の短単位の表層


def _common_suffix(a: str, b: str, cap: int) -> int:
    n = 0
    while n < min(len(a), len(b), cap) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def _common_prefix(a: str, b: str, cap: int) -> int:
    n = 0
    while n < min(len(a), len(b), cap) and a[n] == b[n]:
        n += 1
    return n


def similarity(q: Query, c: Query) -> tuple[int, list[str]]:
    """点数と、似ている点（人に見せる短い説明）"""
    score, why = 0, []
    if q.span and q.span == c.span:
        score += W_SPAN
        why.append("同じ表層")
    qa, ca = set(q.analyses), set(c.analyses)
    if qa and qa == ca:
        score += W_SAME_SET
        why.append("同じ候補")
    elif qa & ca:
        score += min(MAX_SHARED, W_SHARED * len(qa & ca))
        why.append(f"候補{len(qa & ca)}つが同じ")
    if q.pos_sets and set(q.pos_sets) == set(c.pos_sets) and len(set(q.pos_sets)) > 1:
        score += W_POS_SET
        why.append("同じ品詞の迷い")
    nl = _common_suffix(q.left, c.left, MAX_CHARS)
    nr = _common_prefix(q.right, c.right, MAX_CHARS)
    if q.left_word and q.left_word == c.left_word:
        score += W_WORD
        why.append(f"前の語「{q.left_word}」")
    elif nl:
        score += nl
        why.append(f"直前「{q.left[-nl:]}」")
    if q.right_word and q.right_word == c.right_word:
        score += W_WORD
        why.append(f"後の語「{q.right_word}」")
    elif nr:
        score += nr
        why.append(f"直後「{q.right[:nr]}」")
    return score, why


def pos_signature(cand: list[dict]) -> str:
    """候補1つの品詞の並び（短単位を「＋」でつなぐ）"""
    return "＋".join(x.get("pos") or "" for x in cand)
