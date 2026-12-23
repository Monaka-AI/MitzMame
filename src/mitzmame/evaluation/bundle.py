"""評価の持ち出し用のバンドル（別の環境で評価を流すため。docs/runbook-large-model.md）

作業用DB（SQLite）を写し、評価の実行の記録（review・service の実行、提案、LLM・MCP の呼び出し、待ち行列）を除く。
残るのは、データセット（文書・文・疑義・基準の提案・判定）、規程、判定の目安、辞書の情報だけ。

持ち出してよいかはバンドルの中身で決まるので、バンドルに入るコーパスと区分を manifest に書き出す。
データセットのコーパス以外が入っている DB からは作らない（取り違えて持ち出さないため）。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import delete, func, select, update

from ..core import db as m

KEEP_KINDS = ("import", "detect")


class BundleError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_bundle(src: Path, out: Path, dataset: str, force: bool = False) -> dict:
    """src の SQLite から、dataset の評価に要るものだけのバンドルを out に作り、manifest を返す（out と同じ場所に .json も書く）"""
    if not src.exists():
        raise BundleError(f"{src} がありません")
    if out.exists() and not force:
        raise BundleError(f"{out} がすでにあります（上書きするときは --force）")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    engine = m.make_engine(f"sqlite:///{out}")
    m.init_db(engine)  # 古い DB でも新しい列・表をそろえる
    sf = m.session_factory(engine)
    try:
        with sf() as s:
            src_run = s.scalar(select(m.AnalysisRun).where(m.AnalysisRun.kind.in_(KEEP_KINDS), m.AnalysisRun.name == dataset)
                               .order_by(m.AnalysisRun.started_at.desc()).limit(1))
            if src_run is None:
                raise BundleError(f"データセット {dataset} が {src} にありません")
            corpora = list(s.execute(
                select(m.Corpus.name, m.Corpus.classification).join(m.Document, m.Document.corpus_id == m.Corpus.id)
                .join(m.Sentence, m.Sentence.document_id == m.Document.id).join(m.Flag, m.Flag.sentence_id == m.Sentence.id)
                .where(m.Flag.run_id == src_run.id).distinct()))
            names = {c for c, _ in corpora}
            others = sorted(set(s.scalars(select(m.Corpus.name))) - names)
            if others:
                raise BundleError(f"データセットのコーパス（{sorted(names)}）以外のコーパスが入っています：{others}。"
                                  "データセットだけの DB から作ってください")
            drop = [r for r in s.scalars(select(m.AnalysisRun.id).where(m.AnalysisRun.kind.notin_(KEEP_KINDS)))]
            drop_props = select(m.Proposal.id).where(m.Proposal.run_id.in_(drop))
            s.execute(update(m.Decision).where(m.Decision.proposal_id.in_(drop_props)).values(proposal_id=None))
            # ユーザーの表（パスワードのハッシュ・セッション・監査ログ）は、決してバンドルに入れない
            s.execute(update(m.Decision).values(user_id=None))
            for t in (m.AuditLog, m.UserSession, m.CorpusMember, m.AppUser):
                s.execute(delete(t))
            s.execute(delete(m.ReviewJob))
            s.execute(delete(m.LlmCall).where((m.LlmCall.run_id.in_(drop)) | (m.LlmCall.run_id.is_(None))))
            s.execute(delete(m.McpCall))
            s.execute(delete(m.Proposal).where(m.Proposal.run_id.in_(drop)))
            s.execute(delete(m.AnalysisRun).where(m.AnalysisRun.id.in_(drop)))
            s.commit()
            counts = {
                "documents": s.scalar(select(func.count()).select_from(m.Document)),
                "sentences": s.scalar(select(func.count()).select_from(m.Sentence)),
                "flags": s.scalar(select(func.count()).select_from(m.Flag).where(m.Flag.run_id == src_run.id)),
                "decisions": s.scalar(select(func.count()).select_from(m.Decision)),
                "guidelines": s.scalar(select(func.count()).select_from(m.Guideline)),
                "rules": dict(Counter(s.scalars(select(m.Rule.version)))),
                "removed_runs": len(drop),
            }
        with engine.connect() as c:
            c.exec_driver_sql("VACUUM")
    finally:
        engine.dispose()
    manifest = {
        "dataset": dataset,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": src.name,
        "file": out.name,
        "sha256": sha256(out),
        "corpora": [{"name": n, "classification": c} for n, c in sorted(corpora)],
        "counts": counts,
        "note": "評価の実行の記録（提案・LLM の呼び出し）は除いてある。持ち出してよいかは corpora の区分と、データの持ち主の許可で決める",
    }
    out.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def _clone(obj):
    from sqlalchemy import inspect as sa_inspect
    cls = type(obj)
    return cls(**{a.key: getattr(obj, a.key) for a in sa_inspect(cls).column_attrs})


def merge_runs(src_url: str, dst_url: str, runs: list[str] | None = None) -> list[str]:
    """別の環境で流した評価の実行（review）を、バンドルの元の DB に取り込む（同じ箇所で比べるため）

    バンドルは元の DB の写しなので、疑義の ID が同じ。取り込むのは実行・提案・LLM と MCP の呼び出しだけ。
    runs を省略すると、取り込み先にない review の実行をすべて取り込む。取り込んだ実行の ID を返す。
    """
    src_e, dst_e = m.make_engine(src_url), m.make_engine(dst_url)
    m.init_db(dst_e)
    src_sf, dst_sf = m.session_factory(src_e), m.session_factory(dst_e)
    done: list[str] = []
    try:
        with src_sf() as a, dst_sf() as b:
            q = select(m.AnalysisRun).where(m.AnalysisRun.kind == "review")
            if runs:
                q = q.where(m.AnalysisRun.id.in_([uuid.UUID(r) for r in runs]))
            have = set(b.scalars(select(m.AnalysisRun.id)))
            flags = set(b.scalars(select(m.Flag.id)))
            for run in a.scalars(q.order_by(m.AnalysisRun.started_at)):
                if run.id in have:
                    continue
                props = a.scalars(select(m.Proposal).where(m.Proposal.run_id == run.id)).all()
                missing = {p.flag_id for p in props} - flags
                if missing:
                    raise BundleError(f"実行 {run.id} の疑義 {len(missing)} 件が取り込み先にありません（別のデータセットの DB）")
                b.add(_clone(run))
                b.flush()
                b.add_all(_clone(p) for p in props)
                b.add_all(_clone(c) for c in a.scalars(select(m.LlmCall).where(m.LlmCall.run_id == run.id)))
                b.add_all(_clone(c) for c in a.scalars(select(m.McpCall).where(m.McpCall.run_id == str(run.id))))
                done.append(str(run.id))
            b.commit()
    finally:
        src_e.dispose()
        dst_e.dispose()
    return done
