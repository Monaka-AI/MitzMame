"""参照MCP（mitzmame-reference。MCP 設計書 5章）

作業用DBと UniDic の索引を引く、読み取り専用の MCP サーバー。

呼び出しの文脈（設計書 5.2）は、要求の ``_meta["mitzmame/context"]`` で受け取る。オーケストレーターの
ReferenceClient が付けるもので、LLM には見せない。サーバーは必ずこれを適用する。

起動::

    mitzmame-reference --db sqlite:///data/mitzmame.sqlite            # stdio
    mitzmame-reference --transport streamable-http --port 8200
"""

from __future__ import annotations

import re
import time
import uuid
from datetime import datetime
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from pydantic import BaseModel
from sqlalchemy import case, or_, select
from sqlalchemy.orm import Session, sessionmaker

from ..core import db as m
from .similar import MIN_SCORE, Query, pos_signature, similarity

META_KEY = "mitzmame/context"


class CallContext(BaseModel):
    """呼び出しの文脈（設計書 5.2）"""

    destination: str = "local"                # local|external
    exclude_sentence_ids: list[str] = []      # 評価する文そのもの
    exclude_documents: list[str] = []         # 試験用の文書（document の id）
    as_of: datetime | None = None             # この時点より後の判断を返さない
    rule_version: str | None = None
    run_id: str | None = None
    corpus: str | None = None                 # 判定の目安を絞るコーパス名


def _context(ctx: Context | None) -> CallContext:
    meta: Any = None
    try:
        meta = ctx.request_context.meta if ctx is not None else None
    except Exception:
        meta = None
    if meta is None:
        return CallContext()
    raw = meta.get(META_KEY) if hasattr(meta, "get") else getattr(meta, META_KEY, None)
    return CallContext.model_validate(raw or {})


def _uuids(xs: list[str]) -> list[uuid.UUID]:
    out = []
    for x in xs:
        try:
            out.append(uuid.UUID(str(x)))
        except ValueError:
            pass
    return out


def _like_any(col, words: list[str]):
    return or_(*[col.like(f"% {w} %") for w in words if w])


def _when_ok(when: dict | None, pos: list[list[str]] | None, diffs: list[str] | None) -> bool:
    """目安の条件（when）を満たすか。品詞・違いが渡されていなければ、その条件のある目安は返さない

    pos_all：どれかの候補に、それぞれの品詞（前方一致）が出る。pos_each：どの候補にも、その品詞が出る。
    diff_any：候補どうしの違いの類型のどれかがある。
    """
    if not when:
        return True
    flat = [p for c in pos or [] for p in c]
    need_pos = when.get("pos_all") or []
    if need_pos and not (flat and all(any(p.startswith(n) for p in flat) for n in need_pos)):
        return False
    each = when.get("pos_each") or []
    if each and not (pos and all(all(any(p.startswith(n) for p in c) for n in each) for c in pos)):
        return False
    need_diff = when.get("diff_any") or []
    if need_diff and not (diffs and set(need_diff) & set(diffs)):
        return False
    return True


def _code_order(code: str) -> tuple:
    """条の code を番号の順に並べるキー（2．10 は 2．9 の後、補則は番号の条の後、前文は先頭）"""
    last = code.rsplit("/", 1)[-1]
    if last == "前文":
        return (-1, (), last)
    nums = tuple(int(n) for n in re.findall(r"[0-9０-９]+", last))
    return (1 if last.startswith("補則") else 0, nums, last)


def build_server(sf: sessionmaker[Session]) -> MCPServer:
    mcp = MCPServer(
        "mitzmame-reference",
        instructions=(
            "MitzMame の参照MCP。短単位・長単位の判断に使う根拠（UniDic の語、規程、判定の目安、過去の判断）を引く。"
            "結果の各要素の id を、判断の根拠として引用すること。"
        ),
    )

    def log(tool: str, args: dict, cc: CallContext, ids: list[str], t0: float) -> None:
        with sf() as s:
            s.add(m.McpCall(run_id=cc.run_id, server="reference", tool=tool, arguments=args,
                            context=cc.model_dump(mode="json"), returned_ids=ids,
                            elapsed_ms=(time.perf_counter() - t0) * 1000))
            s.commit()

    @mcp.tool()
    def lookup_lexeme(surface: str | None = None, lemma: str | None = None, reading: str | None = None,
                      pos: str | None = None, limit: int = 20, ctx: Context | None = None) -> dict:
        """UniDic の語を、書字形・語彙素・語彙素読みのどれかで引く（品詞・活用型・語種を返す）

        Args:
            surface: 書字形（表層形）
            lemma: 語彙素
            reading: 語彙素読み（カタカナ）
            pos: 品詞の前方一致で絞る（例 "名詞" "助詞-格助詞"）
            limit: 最大件数
        """
        t0, cc = time.perf_counter(), _context(ctx)
        q = select(m.Lexeme)
        if surface:
            q = q.where(m.Lexeme.surface == surface)
        if lemma:
            q = q.where(m.Lexeme.lemma == lemma)
        if reading:
            q = q.where(m.Lexeme.lemma_reading == reading)
        if not (surface or lemma or reading):
            return {"items": [], "error": "surface, lemma, reading のどれかを指定してください"}
        if pos:
            q = q.where(m.Lexeme.pos.like(f"{pos}%"))
        with sf() as s:
            rows = s.scalars(q.limit(min(limit, 100))).all()
            items = [{"id": f"lexeme:{r.id}", "dic": r.dic, "surface": r.surface, "lemma": r.lemma,
                      "lemma_reading": r.lemma_reading, "pos": r.pos, "ctype": r.ctype, "goshu": r.goshu,
                      "orth_base": r.orth_base} for r in rows]
        log("lookup_lexeme", {"surface": surface, "lemma": lemma, "reading": reading, "pos": pos}, cc,
            [x["id"] for x in items], t0)
        return {"items": items}

    @mcp.tool()
    def search_guidelines(words: list[str], status: str | None = None, limit: int = 10,
                          pos: list[list[str]] | None = None, diffs: list[str] | None = None,
                          ctx: Context | None = None) -> dict:
        """判定の目安（これまでに決まっていること）を、語（表層形・語彙素）と、候補の品詞・違いの類型で探す

        目安に条件（when）があれば、それも満たすものだけ返す。語を持たない目安は条件だけで引く。

        Args:
            words: 表層形・語彙素の一覧（例 ["で", "て", "だ"]）
            status: decided（決定）/ under_revision（規程を修正中）/ open（未決）で絞る
            limit: 最大件数
            pos: 候補ごとの品詞の一覧（例 [["副詞"], ["形状詞-一般"]]）
            diffs: 候補どうしの違いの類型（境界・品詞（大分類）・品詞（細分類）・語彙素・読み・活用型・活用形・可能動詞）
        """
        t0, cc = time.perf_counter(), _context(ctx)
        q = select(m.Guideline).where(or_(_like_any(m.Guideline.keys_text, words), m.Guideline.keys_text == ""))
        if status:
            q = q.where(m.Guideline.status == status)
        q = q.where(or_(m.Guideline.corpus.is_(None), m.Guideline.corpus == cc.corpus)) if cc.corpus else \
            q.where(m.Guideline.corpus.is_(None))
        with sf() as s:
            # 語を持たない目安は、条件（when）があるときだけ引く（JSON の null は SQL の NULL にならないのでここで見る）
            rows = [r for r in s.scalars(q.order_by(m.Guideline.code))
                    if (r.keys or r.when) and _when_ok(r.when, pos, diffs)]
            items = [{"id": f"guideline:{r.code}", "status": r.status, "text": r.text, "examples": r.examples,
                      "rule_ref": r.rule_ref} for r in rows[: min(limit, 50)]]
        log("search_guidelines", {"words": words, "status": status, "pos": pos, "diffs": diffs}, cc,
            [x["id"] for x in items], t0)
        return {"items": items}

    @mcp.tool()
    def search_decisions(words: list[str], limit: int = 10, span: str | None = None,
                         analyses: list[str] | None = None, pos_sets: list[str] | None = None,
                         left: str | None = None, right: str | None = None,
                         left_word: str | None = None, right_word: str | None = None,
                         min_score: int | None = None, ctx: Context | None = None) -> dict:
        """過去の判断を探す。判定・正しい解析・理由・規程の版を返す

        words（候補の表層形・語彙素）のどれかを含む判断を集め、span か analyses があれば
        似ている度合い（同じ表層・同じ候補・同じ品詞の迷い・前後の文字や語）の点数で並べる。
        点数が min_score に届かない判断は返さない。どちらもなければ新しい順に返す。

        Args:
            words: 表層形・語彙素の一覧
            limit: 最大件数
            span: 判定する範囲の文字列
            analyses: 候補の解析（記法：表層〈語彙素【読み】品詞・活用形〉）
            pos_sets: 候補ごとの品詞の並び（例 「助詞-格助詞」「助動詞」）
            left: 範囲の直前の文字（数文字）
            right: 範囲の直後の文字（数文字）
            left_word: 前の短単位の表層
            right_word: 後の短単位の表層
            min_score: 返す判断の最低点（省略時 5）
        """
        t0, cc = time.perf_counter(), _context(ctx)
        ranked = bool(span or analyses)
        q = (select(m.Decision, m.Flag, m.Sentence, m.Document, m.Corpus, m.Proposal)
             .join(m.Flag, m.Decision.flag_id == m.Flag.id)
             .join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
             .join(m.Document, m.Sentence.document_id == m.Document.id)
             .join(m.Corpus, m.Document.corpus_id == m.Corpus.id)
             .outerjoin(m.Proposal, m.Decision.proposal_id == m.Proposal.id)
             .where(_like_any(m.Flag.search_text, words)))
        if cc.exclude_sentence_ids:
            q = q.where(m.Sentence.id.not_in(_uuids(cc.exclude_sentence_ids)))
        if cc.exclude_documents:
            q = q.where(m.Document.id.not_in(_uuids(cc.exclude_documents)))
        if cc.as_of is not None:
            q = q.where(m.Decision.at <= cc.as_of)
        if cc.destination == "external":
            # 外部へは「公開」の文書の判断だけ（仕様書 6章）。文書の区分が空ならコーパスの区分を使う
            q = q.where(or_(m.Document.classification == "public",
                            (m.Document.classification.is_(None)) & (m.Corpus.classification == "public")))
        if cc.rule_version:
            q = q.where(or_(m.Decision.rule_version.is_(None), m.Decision.rule_version == cc.rule_version))
        from ..core.notation import format_suws
        from ..core.models import Suw
        with sf() as s:
            rows = s.execute(q.order_by(m.Decision.at.desc()).limit(500 if ranked else min(limit, 50))).all()
            query = Query(span=span or "", analyses=analyses or [], pos_sets=pos_sets or [], left=left or "",
                          right=right or "", left_word=left_word, right_word=right_word)
            floor = MIN_SCORE if min_score is None else min_score
            scored = []
            for d, f, sent, _doc, _c, p in rows:
                cands = [format_suws([Suw(**x) for x in c]) for c in f.candidates]
                score, why = 0, []
                if ranked:
                    extra = f.extra or {}
                    other = Query(span=sent.text[f.start:f.end], analyses=cands,
                                  pos_sets=[pos_signature(c) for c in f.candidates],
                                  left=sent.text[max(0, f.start - 8):f.start], right=sent.text[f.end:f.end + 8],
                                  left_word=(extra.get("left") or {}).get("surface"),
                                  right_word=(extra.get("right") or {}).get("surface"))
                    score, why = similarity(query, other)
                    if score < floor:
                        continue
                scored.append((score, d, f, sent, p, cands, why))
            scored.sort(key=lambda t: -t[0])  # 同点は新しい順（rows の順）のまま
            items = []
            for score, d, f, sent, p, cands, why in scored[: min(limit, 50)]:
                chosen = None
                if p is not None and p.choice and 1 <= p.choice <= len(f.candidates):
                    chosen = cands[p.choice - 1]
                item = {
                    "id": f"decision:{d.id}",
                    "span_text": sent.text[f.start:f.end],
                    "context": sent.text[max(0, f.start - 12):f.start] + "［" + sent.text[f.start:f.end] + "］"
                               + sent.text[f.end:f.end + 12],
                    "candidates": cands,
                    "proposed": chosen,
                    "proposal_status": d.proposal_status, "current_status": d.current_status,
                    "correct_analysis": format_suws([Suw(**x) for x in d.correct_analysis]) if d.correct_analysis else None,
                    "acceptable": [format_suws([Suw(**x) for x in a]) for a in (d.acceptable or [])],
                    "memo": d.memo, "rule_version": d.rule_version,
                }
                if ranked:
                    item["similarity"] = score
                    item["similar_points"] = why
                items.append(item)
        log("search_decisions", {"words": words, "span": span, "analyses": analyses, "left": left, "right": right},
            cc, [x["id"] for x in items], t0)
        return {"items": items}

    @mcp.tool()
    def search_rules(query: str, version: str | None = None, limit: int = 10, in_title: bool = False,
                     ctx: Context | None = None) -> dict:
        """規程の条文を、文字列で探す。見出しに出る条を先に返す

        Args:
            query: 探す文字列（例 「で」、名詞と接辞、可能動詞）
            version: 規程の版（省略時は文脈の版）
            limit: 最大件数
            in_title: true なら条の見出しだけを探す
        """
        t0, cc = time.perf_counter(), _context(ctx)
        version = version or cc.rule_version
        cond = m.Rule.title.like(f"%{query}%")
        q = select(m.Rule).where(cond if in_title else or_(m.Rule.text.like(f"%{query}%"), cond))
        if version:
            q = q.where(m.Rule.version == version)
        with sf() as s:
            title_first = case((cond, 0), else_=1)  # 見出しに出る条を先に
            rows = s.scalars(q.order_by(title_first, m.Rule.code).limit(min(limit, 50))).all()
            items = [{"id": f"rule:{r.version}:{r.code}", "title": r.title, "excerpt": r.text[:300]} for r in rows]
        log("search_rules", {"query": query, "version": version, "in_title": in_title}, cc, [x["id"] for x in items], t0)
        return {"items": items}

    @mcp.tool()
    def list_rules(section: str, version: str | None = None, ctx: Context | None = None) -> dict:
        """節（例 同語異語判別規程/細則8）に含まれる条の見出しの一覧。本文は返さない

        Args:
            section: 節の code（条の code の「/」で区切った前の部分）
            version: 規程の版（省略時は文脈の版）
        """
        t0, cc = time.perf_counter(), _context(ctx)
        version = version or cc.rule_version
        q = select(m.Rule).where(m.Rule.code.like(f"{section}/%"))
        if version:
            q = q.where(m.Rule.version == version)
        with sf() as s:
            rows = sorted(s.scalars(q).all(), key=lambda r: _code_order(r.code))
            items = [{"id": f"rule:{r.version}:{r.code}", "code": r.code, "title": r.title, "chars": len(r.text)}
                     for r in rows if r.code.count("/") == section.count("/") + 1]
        log("list_rules", {"section": section, "version": version}, cc, [x["id"] for x in items], t0)
        return {"items": items}

    @mcp.tool()
    def get_rule(code: str, version: str | None = None, ctx: Context | None = None) -> dict:
        """規程の条文を1つ取り出す

        Args:
            code: 条の番号
            version: 規程の版（省略時は文脈の版、なければ最新）
        """
        t0, cc = time.perf_counter(), _context(ctx)
        version = version or cc.rule_version
        q = select(m.Rule).where(m.Rule.code == code)
        if version:
            q = q.where(m.Rule.version == version)
        with sf() as s:
            r = s.scalars(q.order_by(m.Rule.version.desc()).limit(1)).first()
            item = None if r is None else {"id": f"rule:{r.version}:{r.code}", "title": r.title, "text": r.text}
        log("get_rule", {"code": code, "version": version}, cc, [item["id"]] if item else [], t0)
        return {"item": item}

    return mcp


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(prog="mitzmame-reference", description="MitzMame 参照MCP")
    p.add_argument("--db", default=None, help="作業用DB（既定：環境変数 MITZMAME_DB）")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8200)
    a = p.parse_args(argv)
    engine = m.make_engine(a.db)
    m.init_db(engine)
    server = build_server(m.session_factory(engine))
    if a.transport == "stdio":
        server.run("stdio")
    else:
        import uvicorn
        uvicorn.run(server.streamable_http_app(host=a.host), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
