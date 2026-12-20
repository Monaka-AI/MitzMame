"""参照MCP（mitzmame-reference。MCP 設計書 5章）

作業用DBと UniDic の索引を引く、読み取り専用の MCP サーバー。

呼び出しの文脈（設計書 5.2）は、要求の ``_meta["mitzmame/context"]`` で受け取る。オーケストレーターの
ReferenceClient が付けるもので、LLM には見せない。サーバーは必ずこれを適用する。

起動::

    mitzmame-reference --db sqlite:///data/mitzmame.sqlite            # stdio
    mitzmame-reference --transport streamable-http --port 8200
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from pydantic import BaseModel
from sqlalchemy import case, or_, select
from sqlalchemy.orm import Session, sessionmaker

from ..core import db as m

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
                          ctx: Context | None = None) -> dict:
        """判定の目安（これまでに決まっていること）を、語（表層形・語彙素）で探す

        Args:
            words: 表層形・語彙素の一覧（例 ["で", "て", "だ"]）
            status: decided（決定）/ under_revision（規程を修正中）/ open（未決）で絞る
            limit: 最大件数
        """
        t0, cc = time.perf_counter(), _context(ctx)
        q = select(m.Guideline).where(_like_any(m.Guideline.keys_text, words))
        if status:
            q = q.where(m.Guideline.status == status)
        q = q.where(or_(m.Guideline.corpus.is_(None), m.Guideline.corpus == cc.corpus)) if cc.corpus else \
            q.where(m.Guideline.corpus.is_(None))
        with sf() as s:
            rows = s.scalars(q.order_by(m.Guideline.code).limit(min(limit, 50))).all()
            items = [{"id": f"guideline:{r.code}", "status": r.status, "text": r.text, "examples": r.examples,
                      "rule_ref": r.rule_ref} for r in rows]
        log("search_guidelines", {"words": words, "status": status}, cc, [x["id"] for x in items], t0)
        return {"items": items}

    @mcp.tool()
    def search_decisions(words: list[str], limit: int = 10, ctx: Context | None = None) -> dict:
        """過去の判断を、候補に含まれる語（表層形・語彙素）で探す。判定・正しい解析・理由・規程の版を返す

        Args:
            words: 表層形・語彙素の一覧
            limit: 最大件数
        """
        t0, cc = time.perf_counter(), _context(ctx)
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
            rows = s.execute(q.order_by(m.Decision.at.desc()).limit(min(limit, 50))).all()
            items = []
            for d, f, sent, _doc, _c, p in rows:
                chosen = None
                if p is not None and p.choice and 1 <= p.choice <= len(f.candidates):
                    chosen = format_suws([Suw(**x) for x in f.candidates[p.choice - 1]])
                items.append({
                    "id": f"decision:{d.id}",
                    "span_text": sent.text[f.start:f.end],
                    "candidates": [format_suws([Suw(**x) for x in c]) for c in f.candidates],
                    "proposed": chosen,
                    "proposal_status": d.proposal_status, "current_status": d.current_status,
                    "correct_analysis": format_suws([Suw(**x) for x in d.correct_analysis]) if d.correct_analysis else None,
                    "memo": d.memo, "rule_version": d.rule_version,
                })
        log("search_decisions", {"words": words}, cc, [x["id"] for x in items], t0)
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
