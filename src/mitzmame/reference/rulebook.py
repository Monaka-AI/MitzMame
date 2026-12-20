"""規程集の PDF を、条ごとの項目（rule の JSON Lines）に分ける

対象は『現代日本語書き言葉均衡コーパス』形態論情報規程集（第4版、CV_LR-CCG-07-04）の版面。
OCR のテキスト（pdftotext -layout）を、次の見出しで区切る：

- 部：はじめに、第1章、各規程（文節認定規程 … 同語異語判別規程）、付加情報、資料 要注意語
- 節：第N、同語異語判別規程の細則N、要注意語の見出し（「一が〜」・助詞 など）
- 条：行頭の番号（1、1．1、2．3 …）と補則N。要注意語はページごと

項目の code は「部/節/条」（例：短単位認定規程/第1/1．1）。条の前の文は「前文」に入れる。
OCR の誤り（境界の記号「｜」が 1 や l になるなど）は直さない。本文の検索には足りるが、
用例の境界は版面で確かめること。
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

PARTS = ("文節認定規程", "長単位認定規程", "最小単位認定規程", "短単位認定規程", "付加情報", "同語異語判別規程")
RULE_PARTS = set(PARTS)
CAUTION_SECS = {"「一が〜」": "が", "「一の〜」": "の", "助詞": "助詞", "助動詞": "助動詞",
                "接頭的要素": "接頭的要素", "接尾的要素": "接尾的要素", "全体で1最小単位とするもの": "全体で1最小単位"}

RE_PART = re.compile(r"^(?!第)\S{1,3}\s+(" + "|".join(PARTS) + r")(\s|$)")
RE_CHAPTER = re.compile(r"^第\s*([0-9０-９])\s*章")
RE_SECTION = re.compile(r"^第\s*([0-9０-９]+)\s+(\S.*)$")
RE_SAISOKU = re.compile(r"^細則\s*([0-9０-９])\s+(\S.*)$")
# 1．1・補則4・補則4の1 は空白1つでも条とみなす。番号だけ（1、2）は空白2つ以上（表の行と取り違えないように）
RE_ARTICLE = re.compile(r"^((?:[0-9０-９]{1,2})(?:[．.][0-9０-９]{1,2})+|補則\s*[0-9０-９]+(?:の[0-9０-９]+)?)\s+(\S.*)$"
                        r"|^([0-9０-９]{1,2})\s{2,}(\S.*)$")
RE_FOLIO = re.compile(r"^\s*[一−\-－]?\s*([0-9０-９]{1,3})\s*[一−\-－]?\s*$")
RE_FOLIO_APPX = re.compile(r"^\s*[（(]([0-9０-９]{1,2})[）)]\s*$")


def pdf_pages(pdf: Path) -> list[str]:
    """PDF の各ページのテキスト（poppler の pdftotext -layout）"""
    out = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"],
                         check=True, capture_output=True, text=True).stdout
    return out.split("\f")


@dataclass
class _Item:
    part: str
    sec: str = ""
    sec_title: str = ""
    art: str = ""
    art_title: str = ""
    lines: list[str] = field(default_factory=list)
    pages: list[str] = field(default_factory=list)

    def code(self) -> str:
        return "/".join(x for x in (self.part, self.sec, self.art or ("前文" if self.sec else "")) if x)

    def title(self) -> str:
        head = " ".join(x for x in (self.part, self.sec, self.sec_title, self.art, self.art_title[:40]) if x)
        if self.pages:
            p = self.pages[0] if self.pages[0] == self.pages[-1] else f"{self.pages[0]}–{self.pages[-1]}"
            head += f"（p.{p}）"
        return head


def _folio(lines: list[str]) -> tuple[str | None, list[str]]:
    """ページの末尾のノンブル（63、（21） など）を取り出して、本文から除く"""
    body = [x for x in lines if x.strip()]
    if not body:
        return None, []
    for rx, fmt in ((RE_FOLIO, "{}"), (RE_FOLIO_APPX, "({})")):
        m = rx.match(body[-1])
        if m:
            return fmt.format(m.group(1)), body[:-1]
    return None, body


def _squeeze(line: str) -> str:
    return re.sub(r"\s{3,}", "  ", line.rstrip())


def split_rules(pages: list[str], version: str, first_page: int = 7, last_page: int | None = None) -> list[dict]:
    """ページのテキスト（PDF の1ページ目が pages[0]）を項目に分ける

    first_page / last_page は PDF のページ番号（1始まり）。表紙・目次などを除くのに使う。
    """
    items: list[_Item] = []
    cur: _Item | None = None

    def start(**kw) -> _Item:
        nonlocal cur
        cur = _Item(**kw)
        items.append(cur)
        return cur

    last_page = last_page or len(pages)
    for no in range(first_page, last_page + 1):
        page, lines = _folio(pages[no - 1].splitlines())
        if not lines:
            continue
        if cur is None:
            start(part="はじめに")
        if cur.part == "要注意語" and cur.sec:  # 要注意語はページごと
            start(part=cur.part, sec=cur.sec, sec_title=cur.sec_title, art=f"p{page or no}")
        for raw in lines:
            line = raw.rstrip()
            text = line.strip()
            m_ch, m_part = RE_CHAPTER.match(line), RE_PART.match(line)
            if m_part:
                start(part=m_part.group(1))
            elif m_ch:
                start(part=f"第{m_ch.group(1)}章")
            elif line.startswith("参考文献"):
                start(part="参考文献")
            elif re.match(r"^資料\s+要注意語", line):
                start(part="要注意語")
            elif cur.part == "要注意語" and text in CAUTION_SECS and not line.startswith(" " * 8):
                start(part="要注意語", sec=CAUTION_SECS[text], sec_title=text, art=f"p{page or no}")
            elif (m := RE_SECTION.match(line)) and cur.part != "要注意語":
                start(part=cur.part, sec=f"第{m.group(1)}", sec_title=m.group(2).strip()[:60])
            elif (m := RE_SAISOKU.match(line)) and cur.part == "同語異語判別規程":
                start(part=cur.part, sec=f"細則{m.group(1)}", sec_title=m.group(2).strip()[:60])
            elif (m := RE_ARTICLE.match(line)) and cur.part in RULE_PARTS and cur.sec:
                num, title = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
                art = re.sub(r"\s+", "", num).replace(".", "．")
                start(part=cur.part, sec=cur.sec, sec_title=cur.sec_title, art=art, art_title=title.strip())
            if page and (not cur.pages or cur.pages[-1] != page):
                cur.pages.append(page)
            cur.lines.append(_squeeze(line))

    out, seen = [], {}
    for it in items:
        text = "\n".join(it.lines).strip()
        if not text or it.part == "参考文献":
            continue
        code = it.code()
        seen[code] = seen.get(code, 0) + 1
        if seen[code] > 1:  # 同じ番号が節の中で2度出た（表の中の番号など）
            code = f"{code}#{seen[code]}"
        out.append({"version": version, "code": code, "title": it.title(), "text": text})
    return out


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
