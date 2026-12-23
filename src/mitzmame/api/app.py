"""Web API（FastAPI。docs/api.md）

画面の ① 逐次修正の「LLM の推奨」欄と、③ ダッシュボードの待ち行列に要る口を作る
（docs/multi-llm-design.md 4章、モック mock/annotation-ui）。

- モデルの一覧（送り先・自動で解析するか・1日の上限と今日の呼び出し）と、待ち行列の件数
- データセットと疑義の一覧、疑義の詳細（文・前後の文脈・候補・モデルごとの推奨・まとめ・判定の履歴）
- その場で解析を頼む（待ち行列に優先して積む。外部のモデルに送れない区分なら断る）
- 判定を記録する（選んだ候補、どのモデルの推奨を採ったか、保留）
- 同じプロセスでワーカーを動かす（配布版の1プロセス構成。mitzmame serve --worker）

ログイン・権限は api/auth.py。health とログインのほかは、すべてログインが要る（ルーターの依存で一括して掛ける）。
見てよいコーパスの外の疑義・データセットは、ないものとして扱う（404）。
"""


import asyncio
import contextlib
import uuid
from collections import Counter
from typing import Annotated, Any, Callable, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from .. import __version__
from ..auth import ANNOTATOR, REVIEWER, AuthConfig, visible_corpora
from ..core import db as m
from ..core.models import Suw
from ..core.notation import format_suws
from ..reviewer.llm import DataClassificationError, ModelSpec, QueueConfig
from ..reviewer.queue import (OPEN, Recommendation, calls_today, dataset_flag_ids, enqueue, recommendations,
                              status_counts)
from .auth import Auth, Principal


# ---------------------------------------------------------------- 応答の形

class ModelInfo(BaseModel):
    alias: str
    model: str
    destination: Literal["local", "external"] | str
    auto: list[str]
    daily_limit: int | None
    calls_today: int
    queue: dict[str, int] = Field(description="状態（queued・running・done・failed・refused）ごとの依頼の数")


class DatasetInfo(BaseModel):
    name: str
    kind: str
    run_id: str
    flags: int
    decided: int
    started_at: str


class ProposalOut(BaseModel):
    model: str
    choice: int | None
    analysis: str | None
    reason: str | None
    evidence: list[str]
    valid: bool
    stale: bool
    error: str | None
    prompt_version: str | None
    created_at: str | None


class RecommendationOut(BaseModel):
    summary: Literal["agree", "split", "single", "none"] = Field(
        description="agree：2モデル以上が同じ候補、split：割れている、single：1モデルだけ、none：推奨なし")
    votes: dict[int, list[str]] = Field(description="候補番号 → その候補を推したモデル（古くない有効な提案だけ）")
    pick: int | None = Field(description="推奨が1つにまとまっているとき（agree・single）の候補番号")
    proposals: list[ProposalOut]
    pending: list[str] = Field(description="依頼が積まれている・流れているモデル")


class FlagSummary(BaseModel):
    id: str
    item_key: str | None
    document: str
    split: str | None
    span: str
    sentence: str
    start: int
    end: int
    candidates: int
    summary: str
    pick: int | None
    pending: list[str]
    decision: str | None = Field(description="最新の判定（confirmed・hold）。なければ null")


class FlagList(BaseModel):
    total: int
    items: list[FlagSummary]


class CandidateOut(BaseModel):
    number: int
    text: str
    suws: list[dict[str, Any]]


class DecisionOut(BaseModel):
    id: str
    user: str | None = Field(description="ログイン ID（取り込んだ判定は import など）")
    user_name: str | None = Field(description="画面に出す名前")
    status: str
    choice: int | None
    adopted_model: str | None
    followed: list[str] = Field(description="選んだ候補を推していたモデル")
    memo: str | None
    rule_version: str | None
    at: str


class FlagDetail(BaseModel):
    id: str
    item_key: str | None
    dataset: str | None
    corpus: str
    classification: str
    document: str
    split: str | None
    sentence: str
    context_before: list[str]
    context_after: list[str]
    start: int
    end: int
    span: str
    candidates: list[CandidateOut]
    recommendation: RecommendationOut
    decisions: list[DecisionOut]


class AnalyzeIn(BaseModel):
    models: list[str] = Field(min_length=1, description="models.toml の別名")
    force: bool = Field(False, description="入力が同じ提案があっても流し直す")


class AnalyzeOut(BaseModel):
    added: int
    already_queued: int
    up_to_date: int
    refused: int


class DecisionIn(BaseModel):
    status: Literal["confirmed", "hold"] = "confirmed"
    choice: int | None = Field(None, ge=1, description="選んだ候補の番号（confirmed のとき必須）")
    adopted_model: str | None = Field(None, description="推奨を採ったモデル（「採用」を押したとき）")
    memo: str | None = Field(None, description="確定した判定を変えるときは必須（変える理由）")
    rule_version: str | None = None


# ---------------------------------------------------------------- 組み立て

def _fmt(c: list[dict]) -> str:
    return format_suws([Suw(**x) for x in c])


def _iso(dt) -> str | None:
    return dt.isoformat() if dt else None


def _rec_out(r: Recommendation) -> RecommendationOut:
    pick = next(iter(r.votes)) if r.summary in ("agree", "single") else None
    return RecommendationOut(
        summary=r.summary, votes={int(k): v for k, v in r.votes.items()}, pick=pick, pending=r.pending,
        proposals=[ProposalOut(model=p.model, choice=p.choice, analysis=p.analysis, reason=p.reason, evidence=p.evidence,
                               valid=p.valid, stale=p.stale, error=p.error, prompt_version=p.prompt_version,
                               created_at=_iso(p.created_at)) for p in r.proposals])


def _decision_choice(flag: m.Flag, d: m.Decision) -> int | None:
    if not d.correct_analysis:
        return None
    for i, c in enumerate(flag.candidates, 1):
        if c == d.correct_analysis:
            return i
    return None


def _status(d: m.Decision) -> str:
    return "hold" if d.current_status == "unsure" else "confirmed"


def _check_change(p: Principal, last: m.Decision | None, memo: str | None) -> None:
    """判定を変えてよいか（アーキテクチャ検討 3.6・4.2）。変えても前の判定は履歴に残る"""
    if last is None:
        return
    if _status(last) == "hold":
        if last.user_id != p.id and not p.can(REVIEWER):
            raise HTTPException(403, "ほかの人が保留にした箇所の判断は、検討者が行います")
        return
    if not p.can(REVIEWER):
        raise HTTPException(403, "確定した判定は、検討者だけが変えられます")
    if not (memo or "").strip():
        raise HTTPException(422, "確定した判定を変えるときは、理由（memo）が要ります")


def _decision_out(s: Session, flag: m.Flag, d: m.Decision) -> DecisionOut:
    adopted = None
    if d.proposal_id:
        p = s.get(m.Proposal, d.proposal_id)
        adopted = p.model if p else None
    who = s.get(m.AppUser, d.user_id) if d.user_id else None
    return DecisionOut(id=str(d.id), user=d.user, user_name=who.display_name if who else d.user, status=_status(d),
                       choice=_decision_choice(flag, d), adopted_model=adopted,
                       followed=list((d.meta or {}).get("followed", [])), memo=d.memo,
                       rule_version=d.rule_version, at=_iso(d.at) or "")


def create_app(sf: sessionmaker[Session], specs: dict[str, ModelSpec], cfg: QueueConfig,
               worker_factory: Callable[[], Any] | None = None, auth: AuthConfig | None = None,
               secure_cookie: bool = False) -> FastAPI:
    """API を作る。worker_factory を渡すと、起動のときにワーカーを同じプロセスで動かす"""

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = None
        if worker_factory is not None:
            task = asyncio.create_task(worker_factory())
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(title="MitzMame API", version=__version__, lifespan=lifespan,
                  description="短単位・長単位のアノテーション支援。LLM の推奨・待ち行列・判定の記録")

    def db():
        with sf() as s:
            yield s

    @app.middleware("http")
    async def no_store(request, call_next):
        res = await call_next(request)
        if request.url.path.startswith("/api/"):
            res.headers["Cache-Control"] = "no-store"  # 本文をブラウザーやプロキシに残さない
        return res

    au = Auth(auth or AuthConfig(), db, secure_cookie)
    api = APIRouter(prefix="/api/v1", dependencies=[Depends(au.user)])
    P = Annotated[Principal, Depends(au.user)]
    Annotator = Annotated[Principal, Depends(au.role(ANNOTATOR))]
    S = Annotated[Session, Depends(db)]

    def get_flag(s: Session, p: Principal, flag_id: str) -> tuple[m.Flag, m.Sentence, m.Document, m.Corpus]:
        try:
            fid = uuid.UUID(flag_id)
        except ValueError:
            raise HTTPException(404, "疑義がありません")
        row = s.execute(select(m.Flag, m.Sentence, m.Document, m.Corpus)
                        .join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
                        .join(m.Document, m.Sentence.document_id == m.Document.id)
                        .join(m.Corpus, m.Document.corpus_id == m.Corpus.id).where(m.Flag.id == fid)).first()
        if row is None or row[3].id not in visible_corpora(s, p.user):
            raise HTTPException(404, "疑義がありません")
        return tuple(row)  # type: ignore[return-value]

    @app.get("/api/v1/health")
    def health(s: S) -> dict:
        s.execute(select(1))
        return {"status": "ok", "version": __version__}

    @api.get("/models", response_model=list[ModelInfo])
    def models(s: S) -> list[ModelInfo]:
        counts = status_counts(s)
        return [ModelInfo(alias=x.alias, model=x.model, destination=x.destination, auto=x.auto,
                          daily_limit=x.daily_limit, calls_today=calls_today(s, x.alias),
                          queue=dict(counts.get(x.alias, Counter()))) for x in specs.values()]

    @api.get("/queue")
    def queue(s: S) -> dict:
        counts = status_counts(s)
        total = Counter()
        for c in counts.values():
            total.update(c)
        return {"by_model": {k: dict(v) for k, v in counts.items()}, "total": dict(total),
                "pending": sum(v for k, v in total.items() if k in OPEN)}

    @api.get("/datasets", response_model=list[DatasetInfo])
    def datasets(s: S, p: P) -> list[DatasetInfo]:
        latest: dict[str, m.AnalysisRun] = {}
        for r in s.scalars(select(m.AnalysisRun).where(m.AnalysisRun.kind.in_(["import", "detect"]))
                           .order_by(m.AnalysisRun.started_at)):
            latest[r.name or ""] = r
        out = []
        seen = visible_corpora(s, p.user)
        for name, r in sorted(latest.items()):
            mine = (select(m.Flag.id).join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
                    .join(m.Document, m.Sentence.document_id == m.Document.id)
                    .where(m.Flag.run_id == r.id, m.Document.corpus_id.in_(seen)))
            n = s.scalar(select(func.count()).select_from(mine.subquery()))
            if not n:
                continue
            d = s.scalar(select(func.count(func.distinct(m.Decision.flag_id))).where(m.Decision.flag_id.in_(mine)))
            out.append(DatasetInfo(name=name, kind=r.kind, run_id=str(r.id), flags=n or 0, decided=d or 0,
                                   started_at=_iso(r.started_at) or ""))
        return out

    @api.get("/datasets/{name}/flags", response_model=FlagList)
    def dataset_flags(s: S, p: P, name: str,
                      split: Annotated[str | None, Query(description="dev か test")] = None,
                      summary: Annotated[str | None, Query(description="agree・split・single・none で絞る")] = None,
                      undecided: Annotated[bool, Query(description="判定のない疑義だけ")] = False,
                      offset: Annotated[int, Query(ge=0)] = 0,
                      limit: Annotated[int, Query(ge=1, le=500)] = 50) -> FlagList:
        try:
            ids = dataset_flag_ids(s, name)
        except ValueError:
            ids = []
        ids = list(s.scalars(select(m.Flag.id).join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
                             .join(m.Document, m.Sentence.document_id == m.Document.id)
                             .where(m.Flag.id.in_(ids), m.Document.corpus_id.in_(visible_corpora(s, p.user)))))
        if not ids:
            raise HTTPException(404, f"データセット {name} がありません")
        recs = recommendations(s, ids)
        last: dict[uuid.UUID, m.Decision] = {}
        for d in s.scalars(select(m.Decision).where(m.Decision.flag_id.in_(ids)).order_by(m.Decision.at)):
            last[d.flag_id] = d
        rows = {r[0].id: r for r in s.execute(
            select(m.Flag, m.Sentence, m.Document).join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
            .join(m.Document, m.Sentence.document_id == m.Document.id).where(m.Flag.id.in_(ids)))}
        items = []
        for r in recs:
            flag, sent, doc = rows[uuid.UUID(r.flag_id)]
            if split and doc.split != split:
                continue
            if summary and r.summary != summary:
                continue
            d = last.get(flag.id)
            if undecided and d is not None:
                continue
            ro = _rec_out(r)
            items.append(FlagSummary(id=r.flag_id, item_key=flag.item_key, document=doc.name, split=doc.split,
                                     span=r.span, sentence=sent.text, start=flag.start, end=flag.end,
                                     candidates=len(r.candidates), summary=r.summary, pick=ro.pick, pending=r.pending,
                                     decision=None if d is None else _status(d)))
        return FlagList(total=len(items), items=items[offset:offset + limit])

    def detail(s: Session, p: Principal, flag_id: str) -> FlagDetail:
        flag, sent, doc, corpus = get_flag(s, p, flag_id)
        rec = recommendations(s, [flag.id])[0]
        run = s.get(m.AnalysisRun, flag.run_id)
        decs = s.scalars(select(m.Decision).where(m.Decision.flag_id == flag.id).order_by(m.Decision.at)).all()
        return FlagDetail(
            id=str(flag.id), item_key=flag.item_key, dataset=run.name if run else None, corpus=corpus.name,
            classification=doc.classification or corpus.classification, document=doc.name, split=doc.split,
            sentence=sent.text, context_before=list(sent.context_before or []), context_after=list(sent.context_after or []),
            start=flag.start, end=flag.end, span=sent.text[flag.start:flag.end],
            candidates=[CandidateOut(number=i, text=_fmt(c), suws=c) for i, c in enumerate(flag.candidates, 1)],
            recommendation=_rec_out(rec), decisions=[_decision_out(s, flag, d) for d in decs])

    @api.get("/flags/{flag_id}", response_model=FlagDetail)
    def flag_detail(s: S, p: P, flag_id: str) -> FlagDetail:
        return detail(s, p, flag_id)

    @api.get("/flags/{flag_id}/recommendation", response_model=RecommendationOut)
    def flag_recommendation(s: S, p: P, flag_id: str) -> RecommendationOut:
        flag, *_ = get_flag(s, p, flag_id)
        return _rec_out(recommendations(s, [flag.id])[0])

    @api.post("/flags/{flag_id}/analyze", response_model=AnalyzeOut, status_code=202)
    def analyze(s: S, p: Annotator, flag_id: str, body: AnalyzeIn) -> AnalyzeOut:
        flag, *_ = get_flag(s, p, flag_id)
        unknown = [x for x in body.models if x not in specs]
        if unknown:
            raise HTTPException(422, f"登録されていないモデル：{unknown}")
        try:
            r = enqueue(s, [flag.id], [specs[x] for x in body.models], "on_demand", cfg.prompt,
                        priority=cfg.on_demand_priority, requested_by=p.user.login_id, force=body.force, strict=True)
        except DataClassificationError as e:
            raise HTTPException(403, str(e))
        return AnalyzeOut(**r.as_dict())

    @api.post("/flags/{flag_id}/decisions", response_model=DecisionOut, status_code=201)
    def decide(s: S, p: Annotator, flag_id: str, body: DecisionIn) -> DecisionOut:
        flag, *_ = get_flag(s, p, flag_id)
        n = len(flag.candidates)
        if body.status == "confirmed" and body.choice is None:
            raise HTTPException(422, "確定するときは choice（候補の番号）が要ります")
        if body.choice is not None and body.choice > n:
            raise HTTPException(422, f"choice は 1〜{n}")
        _check_change(p, s.scalar(select(m.Decision).where(m.Decision.flag_id == flag.id)
                                  .order_by(m.Decision.at.desc(), m.Decision.id.desc()).limit(1)), body.memo)
        rec = recommendations(s, [flag.id])[0]
        proposal_id = None
        if body.adopted_model:
            hit = next((x for x in s.scalars(select(m.Proposal).join(m.AnalysisRun, m.Proposal.run_id == m.AnalysisRun.id)
                                               .where(m.Proposal.flag_id == flag.id, m.Proposal.model == body.adopted_model,
                                                      m.AnalysisRun.kind == "service", m.Proposal.valid.is_(True))
                                               .order_by(m.Proposal.created_at.desc()))), None)
            if hit is None:
                raise HTTPException(422, f"{body.adopted_model} の推奨がありません")
            if body.choice is not None and hit.choice != body.choice:
                raise HTTPException(422, f"{body.adopted_model} の推奨は候補{hit.choice}です（choice {body.choice} と違う）")
            proposal_id = hit.id
        followed = rec.votes.get(body.choice, []) if body.choice else []
        d = m.Decision(flag_id=flag.id, proposal_id=proposal_id, user=p.user.login_id, user_id=p.id,
                       current_status="unsure" if body.status == "hold" else None,
                       proposal_status=None if proposal_id is None else "correct",
                       correct_analysis=flag.candidates[body.choice - 1] if body.choice else None,
                       memo=body.memo, rule_version=body.rule_version or cfg.rule_version,
                       meta={"followed": list(followed), "summary": rec.summary, "via": "api"})
        s.add(d)
        s.commit()
        return _decision_out(s, flag, d)

    for x in (*au.routers(), api):
        app.include_router(x)
    return app
