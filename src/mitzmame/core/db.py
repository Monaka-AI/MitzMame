"""作業用DB（最小。仕様書 7章のうち評価に要る表）

SQLite と PostgreSQL の両方で動くように、SQLAlchemy の汎用の型だけを使う（仕様書 8.2）。
スキーマの作成は当面 ``create_all``。画面を作る段階で Alembic に移す。
"""

from __future__ import annotations

import os
import secrets
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, Uuid,
                        UniqueConstraint, create_engine, event)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


def uuid7() -> uuid.UUID:
    """UUIDv7（先頭 48 bit がミリ秒の時刻）。Python 3.14 の uuid.uuid7 があればそれを使う"""
    f = getattr(uuid, "uuid7", None)
    if f is not None:
        return f()
    ms = time.time_ns() // 1_000_000
    rand = int.from_bytes(secrets.token_bytes(10), "big")
    value = (ms & ((1 << 48) - 1)) << 80
    value |= 0x7 << 76
    value |= ((rand >> 62) & 0xFFF) << 64
    value |= 0b10 << 62
    value |= rand & ((1 << 62) - 1)
    return uuid.UUID(int=value)


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


def _id() -> Mapped[uuid.UUID]:
    return mapped_column(Uuid, primary_key=True, default=uuid7)


class Corpus(Base):
    __tablename__ = "corpus"
    id: Mapped[uuid.UUID] = _id()
    name: Mapped[str] = mapped_column(String(200), unique=True)
    classification: Mapped[str] = mapped_column(String(20), default="internal")  # public|internal|restricted


class Document(Base):
    __tablename__ = "document"
    __table_args__ = (UniqueConstraint("corpus_id", "name"),)
    id: Mapped[uuid.UUID] = _id()
    corpus_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corpus.id"))
    name: Mapped[str] = mapped_column(String(300))
    classification: Mapped[str | None] = mapped_column(String(20))
    split: Mapped[str | None] = mapped_column(String(10))  # dev|test（作業計画 P4a）
    meta: Mapped[dict[str, Any] | None] = mapped_column()  # 元コーパス・レジスター・コアか など


class Sentence(Base):
    __tablename__ = "sentence"
    __table_args__ = (UniqueConstraint("document_id", "source_key"),)
    id: Mapped[uuid.UUID] = _id()
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("document.id"))
    seq: Mapped[int] = mapped_column(Integer, default=0)
    source_key: Mapped[str] = mapped_column(String(200))
    text: Mapped[str] = mapped_column(Text)
    context_before: Mapped[list[Any]] = mapped_column(default=list)
    context_after: Mapped[list[Any]] = mapped_column(default=list)
    gold: Mapped[list[Any] | None] = mapped_column()  # 文全体の正解の短単位（gold コーパスから。E1 の評価用）
    version: Mapped[int] = mapped_column(Integer, default=1)


class AnalysisRun(Base):
    """解析・見直しの実行（仕様書 3.6）"""

    __tablename__ = "analysis_run"
    id: Mapped[uuid.UUID] = _id()
    kind: Mapped[str] = mapped_column(String(30))  # import|review
    name: Mapped[str | None] = mapped_column(String(200))
    analyzer: Mapped[dict[str, Any]] = mapped_column(default=dict)
    model: Mapped[str | None] = mapped_column(String(200))
    prompt_version: Mapped[str | None] = mapped_column(String(100))
    settings: Mapped[dict[str, Any]] = mapped_column(default=dict)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AnalysisCache(Base):
    """解析器の出力のキャッシュ（MCP 設計書 3.2）"""

    __tablename__ = "analysis"
    __table_args__ = (UniqueConstraint("key"),)
    id: Mapped[uuid.UUID] = _id()
    key: Mapped[str] = mapped_column(String(64))  # sha256(文・ツール・引数・解析器の版)
    tool: Mapped[str] = mapped_column(String(50))
    result: Mapped[dict[str, Any]] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Flag(Base):
    """疑義（文字範囲と候補）"""

    __tablename__ = "flag"
    id: Mapped[uuid.UUID] = _id()
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analysis_run.id"))
    sentence_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sentence.id"))
    item_key: Mapped[str | None] = mapped_column(String(200))  # 評価の実績の元の番号
    start: Mapped[int] = mapped_column(Integer)
    end: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(30))  # replay|nbest_split|mismatch|...
    candidates: Mapped[list[Any]] = mapped_column(default=list)  # [[Suw の dict, ...], ...]。候補1は MeCab の1位
    search_text: Mapped[str] = mapped_column(Text, default="")  # 候補の表層・語彙素を空白で囲んで並べたもの（どの RDB でも LIKE で引ける）
    extra: Mapped[dict[str, Any]] = mapped_column(default=dict)


class Proposal(Base):
    __tablename__ = "proposal"
    id: Mapped[uuid.UUID] = _id()
    run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analysis_run.id"))
    flag_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("flag.id"))
    layer: Mapped[str] = mapped_column(String(20), default="llm")  # unknown|rule|llm
    model: Mapped[str | None] = mapped_column(String(200))
    prompt_version: Mapped[str | None] = mapped_column(String(100))
    choice: Mapped[int | None] = mapped_column(Integer)  # 1 始まりの候補番号
    abstain: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[str | None] = mapped_column(String(10))
    reason: Mapped[str | None] = mapped_column(Text)
    evidence: Mapped[list[Any]] = mapped_column(default=list)
    valid: Mapped[bool] = mapped_column(Boolean, default=True)
    error: Mapped[str | None] = mapped_column(Text)
    input_hash: Mapped[str | None] = mapped_column(String(64))  # 文・文脈・箇所・候補・プロンプトの版のハッシュ（根拠は入れない）
    stale: Mapped[bool | None] = mapped_column(Boolean, default=False)  # 入力が変わって古くなった
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AppUser(Base):
    """ログインするユーザー（アーキテクチャ検討 4章。操作は mitzmame/auth.py）"""

    __tablename__ = "app_user"
    id: Mapped[uuid.UUID] = _id()
    login_id: Mapped[str] = mapped_column(String(50), unique=True)
    display_name: Mapped[str] = mapped_column(String(100))
    password_hash: Mapped[str] = mapped_column(String(300))  # Argon2id
    roles: Mapped[list[Any]] = mapped_column(default=list)   # annotator|reviewer|lexicographer|admin
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class UserSession(Base):
    __tablename__ = "user_session"
    id: Mapped[uuid.UUID] = _id()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app_user.id"))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)  # Cookie のトークンの SHA-256
    csrf_token: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class CorpusMember(Base):
    """コーパスの担当者。1人でも決めたコーパスは、担当者と管理者だけに見える"""

    __tablename__ = "corpus_member"
    corpus_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corpus.id"), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app_user.id"), primary_key=True)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[uuid.UUID] = _id()
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("app_user.id"))
    action: Mapped[str] = mapped_column(String(50))
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict)
    ip: Mapped[str | None] = mapped_column(String(64))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ReviewJob(Base):
    """LLM の解析の待ち行列（docs/multi-llm-design.md 2.1）"""

    __tablename__ = "review_job"
    id: Mapped[uuid.UUID] = _id()
    flag_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("flag.id"))
    model: Mapped[str] = mapped_column(String(100))  # configs/models.toml の別名
    trigger: Mapped[str] = mapped_column(String(20))  # import|update|on_demand
    priority: Mapped[int] = mapped_column(Integer, default=0)  # 大きいほど先
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued|running|done|failed|refused
    input_hash: Mapped[str | None] = mapped_column(String(64))
    proposal_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("proposal.id"))
    requested_by: Mapped[str | None] = mapped_column(String(100))
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Decision(Base):
    """人の判定（仕様書 3.2）"""

    __tablename__ = "decision"
    id: Mapped[uuid.UUID] = _id()
    flag_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("flag.id"))
    proposal_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("proposal.id"))
    user: Mapped[str | None] = mapped_column(String(100))    # ログイン ID。取り込んだ判定は "import" など
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("app_user.id"))
    current_status: Mapped[str | None] = mapped_column(String(20))   # correct|incorrect|rule_diff|allowed|unsure
    proposal_status: Mapped[str | None] = mapped_column(String(20))  # correct|incorrect|allowed|unsure|na
    correct_analysis: Mapped[list[Any] | None] = mapped_column()
    acceptable: Mapped[list[Any] | None] = mapped_column()  # ほかに認める解析の一覧（どちらも可）
    rule_diff_item: Mapped[str | None] = mapped_column(String(100))
    memo: Mapped[str | None] = mapped_column(Text)
    rule_version: Mapped[str | None] = mapped_column(String(50))
    meta: Mapped[dict[str, Any] | None] = mapped_column()  # 判定のときの状況（選んだ候補を推していたモデル、記録した画面など）
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Guideline(Base):
    """判定の目安（仕様書 3.7）"""

    __tablename__ = "guideline"
    id: Mapped[uuid.UUID] = _id()
    code: Mapped[str] = mapped_column(String(50), unique=True)
    status: Mapped[str] = mapped_column(String(20), default="decided")  # decided|under_revision|open
    corpus: Mapped[str | None] = mapped_column(String(200))  # None は全コーパス
    keys: Mapped[list[Any]] = mapped_column(default=list)  # 引くための語（表層・語彙素）
    keys_text: Mapped[str] = mapped_column(Text, default="")  # keys を空白で囲んで並べたもの
    text: Mapped[str] = mapped_column(Text)
    examples: Mapped[list[Any]] = mapped_column(default=list)
    rule_ref: Mapped[str | None] = mapped_column(String(100))
    # 当てはまる条件（keys と AND）。{"pos_all": [候補にすべて出る品詞（前方一致）], "diff_any": [違いの類型のどれか]}
    # keys が空の目安は、この条件だけで引く
    when: Mapped[dict[str, Any] | None] = mapped_column()


class Rule(Base):
    __tablename__ = "rule"
    __table_args__ = (UniqueConstraint("version", "code"),)
    id: Mapped[uuid.UUID] = _id()
    version: Mapped[str] = mapped_column(String(50))
    code: Mapped[str] = mapped_column(String(50))
    title: Mapped[str] = mapped_column(String(300), default="")
    text: Mapped[str] = mapped_column(Text)


class Lexeme(Base):
    """UniDic の語（参照MCP の lookup_lexeme 用の索引）"""

    __tablename__ = "lexeme"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dic: Mapped[str] = mapped_column(String(100), index=True)
    surface: Mapped[str] = mapped_column(String(200), index=True)
    lemma: Mapped[str] = mapped_column(String(200), index=True)
    lemma_reading: Mapped[str] = mapped_column(String(200), index=True)
    pos: Mapped[str] = mapped_column(String(100))
    ctype: Mapped[str | None] = mapped_column(String(100))
    cform: Mapped[str | None] = mapped_column(String(100))
    goshu: Mapped[str | None] = mapped_column(String(20))
    orth_base: Mapped[str | None] = mapped_column(String(200))


class LlmCall(Base):
    __tablename__ = "llm_call"
    id: Mapped[uuid.UUID] = _id()
    run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("analysis_run.id"))
    flag_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("flag.id"))
    model_alias: Mapped[str] = mapped_column(String(100))
    model: Mapped[str] = mapped_column(String(200))
    destination: Mapped[str] = mapped_column(String(10))  # local|external
    request: Mapped[dict[str, Any]] = mapped_column()
    response: Mapped[dict[str, Any] | None] = mapped_column()
    error: Mapped[str | None] = mapped_column(Text)
    elapsed_ms: Mapped[float | None] = mapped_column(Float)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class McpCall(Base):
    """MCP の呼び出しの記録（MCP 設計書 5.3）"""

    __tablename__ = "mcp_call"
    id: Mapped[uuid.UUID] = _id()
    run_id: Mapped[str | None] = mapped_column(String(64))
    server: Mapped[str] = mapped_column(String(50))
    tool: Mapped[str] = mapped_column(String(100))
    arguments: Mapped[dict[str, Any]] = mapped_column(default=dict)
    context: Mapped[dict[str, Any]] = mapped_column(default=dict)
    returned_ids: Mapped[list[Any]] = mapped_column(default=list)
    elapsed_ms: Mapped[float | None] = mapped_column(Float)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


def search_text(words) -> str:
    """LIKE '% 語 %' で引けるように、語を空白で囲んで並べる"""
    uniq = sorted({w for w in words if w})
    return " " + " ".join(uniq) + " " if uniq else ""


def database_url(url: str | None = None) -> str:
    return url or os.environ.get("MITZMAME_DB", "sqlite:///data/mitzmame.sqlite")


def make_engine(url: str | None = None) -> Engine:
    url = database_url(url)
    if url.startswith("sqlite:///") and not url.startswith("sqlite:///:memory:"):
        path = url.removeprefix("sqlite:///")
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
    if url in ("sqlite://", "sqlite:///:memory:"):
        # メモリ上の SQLite は接続ごとに別の DB になるので、1つの接続を共有する（テスト用）
        from sqlalchemy.pool import StaticPool
        engine = create_engine(url, poolclass=StaticPool, connect_args={"check_same_thread": False})
    else:
        engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _pragmas(conn, _):  # 仕様書 8.3：WAL と busy_timeout、外部キー
            cur = conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            if url not in ("sqlite://", "sqlite:///:memory:"):
                cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.close()
    return engine


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)
    _add_missing_columns(engine)


def _add_missing_columns(engine: Engine) -> None:
    """既にある作業用DB に、後から足した列（NULL を許すものだけ）を足す。消す・型を変える更新はしない"""
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in have or not col.nullable:
                    continue
                ddl = col.type.compile(dialect=engine.dialect)
                conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {ddl}'))


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)
