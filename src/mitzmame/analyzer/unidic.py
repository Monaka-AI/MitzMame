"""UniDic を fugashi で直接引く（一時的な補い。MCP 設計書 3.2）

Monaka の MCP に短単位の全項目と N-best が入るまで、Monaka と同じ辞書置き場の UniDic を
fugashi で引いて補う。Monaka に入ったら、この補いは使わなくなる。
"""

from __future__ import annotations

import hashlib
import os
import shlex
import tempfile
from functools import lru_cache
from pathlib import Path

from ..core.models import Suw, attach_offsets

#: Monaka の monaka.dsl.UNIDIC_FIELDS と同じ並び
UNIDIC_FIELDS = (
    "pos1", "pos2", "pos3", "pos4", "cType", "cForm", "lForm", "lemma", "orth", "pron",
    "orthBase", "pronBase", "goshu", "iType", "iForm", "fType", "fForm", "iConType", "fConType",
    "type", "kana", "kanaBase", "form", "formBase", "aType", "aConType", "aModType", "lid", "lemma_id",
)


def dic_dir(dic: str) -> Path:
    """Monaka と同じ規則で辞書のフォルダを探す（パス、MONAKA_DIC_DIR、~/.cache/monaka）"""
    p = Path(dic).expanduser()
    if p.is_dir():
        return p
    base = os.environ.get("MONAKA_DIC_DIR")
    if base is None:
        cache = os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
        base = str(Path(cache) / "monaka")
    p = Path(base) / dic
    if not p.is_dir():
        raise FileNotFoundError(f"UniDic の辞書が見つかりません: {p}")
    return p


@lru_cache(maxsize=None)
def dic_version(dic: str) -> str:
    """辞書の版。README に版の表記があればそれ、なければ sys.dic のハッシュの先頭"""
    d = dic_dir(dic)
    for readme in sorted(d.glob("README*")):
        for line in readme.read_text(encoding="utf-8", errors="ignore").splitlines()[:20]:
            low = line.lower()
            if "version" in low or "ver." in low or "版" in line:
                return line.strip()[:100]
    h = hashlib.sha256()
    sysdic = d / "sys.dic"
    with open(sysdic, "rb") as f:
        h.update(f.read(1 << 20))
    h.update(str(sysdic.stat().st_size).encode())
    return "sha256:" + h.hexdigest()[:16]


def _pos(feature: tuple[str, ...]) -> str:
    return "-".join(x for x in feature[:4] if x and x != "*")


def _opt(x: str | None) -> str | None:
    return None if x in (None, "", "*") else x


def feature_to_suw(surface: str, feature: tuple[str, ...], start: int) -> Suw:
    f = dict(zip(UNIDIC_FIELDS, feature))
    return Suw(start=start, end=start + len(surface), surface=surface,
               lemma=f.get("lemma", surface) if f.get("lemma", "*") != "*" else surface,
               lemma_reading=_opt(f.get("lForm")) or "", pos=_pos(feature),
               ctype=_opt(f.get("cType")), cform=_opt(f.get("cForm")),
               reading=_opt(f.get("kana")), pron=_opt(f.get("pron")), goshu=_opt(f.get("goshu")),
               orth_base=_opt(f.get("orthBase")))


class UniDicTagger:
    def __init__(self, dic: str = "gendai") -> None:
        import fugashi

        self.dic = dic
        d = dic_dir(dic)
        # MeCab は rc ファイルを要求するので、空のものを渡す（素性の出力形式は既定のまま使う）
        fd, self._rc = tempfile.mkstemp(prefix="mitzmame-mecabrc-")
        os.close(fd)
        self.tagger = fugashi.GenericTagger(f"-r {shlex.quote(self._rc)} -d {shlex.quote(str(d))}")

    def tokenize(self, text: str) -> list[Suw]:
        words = list(self.tagger(text))
        offs = attach_offsets(text, [w.surface for w in words])
        return [feature_to_suw(w.surface, tuple(w.feature), s) for w, (s, _) in zip(words, offs)]

    def nbest(self, text: str, n: int) -> list[list[Suw]]:
        out: list[list[Suw]] = []
        cur: list[tuple[str, tuple[str, ...]]] = []
        for line in self.tagger.nbest(text, n).splitlines():
            if line == "EOS":
                surfaces = [s for s, _ in cur]
                offs = attach_offsets(text, surfaces)
                out.append([feature_to_suw(s, f, o) for (s, f), (o, _) in zip(cur, offs)])
                cur = []
            elif line:
                surface, _, feat = line.partition("\t")
                cur.append((surface, tuple(_split_csv(feat))))
        return out


def _split_csv(s: str) -> list[str]:
    """MeCab の素性（CSV。"" で囲まれた値に , を含むことがある）を分ける"""
    import csv

    return next(csv.reader([s]))
