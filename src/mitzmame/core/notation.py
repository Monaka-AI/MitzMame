"""試行の記法（1行の書き方）

    表層〈語彙素【読み】品詞・活用形〉 ＋ 表層〈語彙素【読み】品詞・活用形〉

例：``で〈だ【ダ】助動詞・連用形-一般〉``。活用しない語は「・活用形」を書かない。
読みは語彙素読み。2語以上は「＋」（前後の空白は任意）でつなぐ。

記法には文字位置がないので、parse の結果の Suw の start/end は、
offset から表層形を順に並べた位置になる。
"""

from __future__ import annotations

import re

from .models import Suw

_UNIT = re.compile(r"^(?P<surface>[^〈〉]+)〈(?P<lemma>[^【】〈〉]*)【(?P<reading>[^【】]*)】(?P<rest>[^〈〉]*)〉$")
_SEP = re.compile(r"\s*＋\s*")


def format_suw(s: Suw) -> str:
    body = f"{s.lemma}【{s.lemma_reading}】{s.pos}"
    if s.cform and s.cform != "*":
        body += f"・{s.cform}"
    return f"{s.surface}〈{body}〉"


def format_suws(suws: list[Suw]) -> str:
    return " ＋ ".join(format_suw(s) for s in suws)


def parse_unit(text: str, start: int = 0) -> Suw:
    m = _UNIT.match(text.strip())
    if m is None:
        raise ValueError(f"記法として読めません: {text!r}")
    rest = m.group("rest")
    # 品詞には「・」を含まないので、最初の「・」より後を活用形とみなす
    pos, _, cform = rest.partition("・")
    surface = m.group("surface")
    return Suw(start=start, end=start + len(surface), surface=surface, lemma=m.group("lemma"),
               lemma_reading=m.group("reading"), pos=pos, cform=cform or None)


def split_units(text: str) -> list[str]:
    """「＋」で区切る。ただし〈〉の中の「＋」では区切らない"""
    units, buf, depth = [], "", 0
    i = 0
    while i < len(text):
        c = text[i]
        if c == "〈":
            depth += 1
        elif c == "〉":
            depth = max(depth - 1, 0)
        if c == "＋" and depth == 0:
            units.append(buf)
            buf = ""
        else:
            buf += c
        i += 1
    units.append(buf)
    return [u.strip() for u in units if u.strip()]


def parse_suws(text: str, offset: int = 0) -> list[Suw]:
    out: list[Suw] = []
    pos = offset
    for u in split_units(text):
        s = parse_unit(u, pos)
        out.append(s)
        pos = s.end
    return out


def same_analysis(a: list[Suw], b: list[Suw]) -> bool:
    """記法に出る項目（表層・語彙素・読み・品詞・活用形）で一致するか"""
    return [_key(x) for x in a] == [_key(x) for x in b]


def analysis_key(s: Suw) -> tuple:
    """記法に出る項目のキー（同じ解析かどうかの比較に使う）"""
    return _key(s)


def _key(s: Suw) -> tuple:
    cform = s.cform if s.cform and s.cform != "*" else None
    return (s.surface, s.lemma, s.lemma_reading, s.pos, cform)
