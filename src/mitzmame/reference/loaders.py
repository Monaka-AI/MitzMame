"""参照MCP のデータの読み込み（UniDic の索引・判定の目安・規程）"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..core import db as m


def _opt(x: str) -> str | None:
    return None if x in ("", "*") else x


def build_lexicon(s: Session, lex_csv: Path, dic: str, batch: int = 20000) -> int:
    """UniDic の lex.csv（表層, 左文脈ID, 右文脈ID, コスト, pos1..4, cType, cForm, lForm, lemma, orth, pron, orthBase, pronBase, goshu, …）から索引を作る"""
    s.execute(delete(m.Lexeme).where(m.Lexeme.dic == dic))
    n, buf = 0, []
    with open(lex_csv, encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 17:
                continue
            feat = row[4:]
            pos = "-".join(x for x in feat[0:4] if x and x != "*")
            buf.append(dict(dic=dic, surface=row[0], pos=pos, ctype=_opt(feat[4]), cform=_opt(feat[5]),
                            lemma_reading=feat[6], lemma=feat[7], orth_base=_opt(feat[10]), goshu=_opt(feat[12])))
            if len(buf) >= batch:
                s.execute(m.Lexeme.__table__.insert(), buf)
                n += len(buf)
                buf = []
    if buf:
        s.execute(m.Lexeme.__table__.insert(), buf)
        n += len(buf)
    s.commit()
    return n


def load_guidelines(s: Session, path: Path) -> int:
    """判定の目安を JSON Lines から読み込む（code が同じものは上書き）

    1行の例::

        {"code": "A-03", "status": "decided", "keys": ["で", "て"],
         "text": "「〜ないで」の「で」は接続助詞「て」とする",
         "examples": [{"ok": "出ないで〈…〉"}], "rule_ref": null, "corpus": null}

    keys のほかに when（当てはまる条件）を書ける。keys が空なら when だけで引く::

        {"code": "1.6-06", "keys": [], "when": {"pos_all": ["副詞", "形状詞"]},
         "text": "「〜の」が続く語で、副詞と形状詞の両方の候補があれば副詞"}
    """
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            g = s.scalar(select(m.Guideline).where(m.Guideline.code == d["code"])) or m.Guideline(code=d["code"])
            g.status = d.get("status", "decided")
            g.corpus = d.get("corpus")
            g.keys = d.get("keys", [])
            g.keys_text = m.search_text(g.keys)
            g.text = d["text"]
            g.examples = d.get("examples", [])
            g.rule_ref = d.get("rule_ref")
            g.when = d.get("when") or None
            s.add(g)
            n += 1
    s.commit()
    return n


def load_rules(s: Session, path: Path) -> int:
    """規程の条文を JSON Lines（version, code, title, text）から読み込む"""
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            r = s.scalar(select(m.Rule).where(m.Rule.version == d["version"], m.Rule.code == d["code"])) \
                or m.Rule(version=d["version"], code=d["code"])
            r.title, r.text = d.get("title", ""), d["text"]
            s.add(r)
            n += 1
    s.commit()
    return n
