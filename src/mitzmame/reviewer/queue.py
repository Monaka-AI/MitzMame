"""LLM の解析の待ち行列・ワーカー・疑義ごとの複数の推奨（docs/multi-llm-design.md）

- 取り込み・更新のときに、自動で流すモデル（models.toml の auto）の依頼を積む
- 画面や CLI から、登録されているモデルの依頼をその場で積む（オンデマンド）
- ワーカーが優先度の高い順に流し、提案をモデル・プロンプトごとの常駐の実行（kind=service）に入れる
- 外部 API のモデルには、区分が公開の文書の疑義しか積まない・流さない
"""

from __future__ import annotations

import asyncio
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from ..core import db as m
from ..core.models import Suw
from ..core.notation import format_suws
from .llm import ChatLLM, DataClassificationError, ModelSpec, QueueConfig
from .run import Reviewer, ReviewSettings, input_hash

SERVICE = "service"
OPEN = ("queued", "running")


def classification(doc: m.Document, corpus: m.Corpus) -> str:
    return doc.classification or corpus.classification


def sendable(spec: ModelSpec, doc: m.Document, corpus: m.Corpus) -> bool:
    """外部の LLM へ送ってよいのは公開のデータだけ（llm.check_destination と同じ決まり）"""
    return spec.destination == "local" or classification(doc, corpus) == "public"


def auto_models(specs: dict[str, ModelSpec], trigger: str) -> list[ModelSpec]:
    return [x for x in specs.values() if trigger in x.auto]


def _rows(s: Session, flag_ids: Iterable[uuid.UUID]) -> list[tuple]:
    ids = list(flag_ids)
    if not ids:
        return []
    q = (select(m.Flag, m.Sentence, m.Document, m.Corpus)
         .join(m.Sentence, m.Flag.sentence_id == m.Sentence.id)
         .join(m.Document, m.Sentence.document_id == m.Document.id)
         .join(m.Corpus, m.Document.corpus_id == m.Corpus.id)
         .where(m.Flag.id.in_(ids)))
    return list(s.execute(q).all())


def dataset_flag_ids(s: Session, dataset: str | None = None) -> list[uuid.UUID]:
    """データセットの疑義（同じ名前の取り込み・抽出のうち最新のもの）。省略時はすべてのデータセット"""
    q = select(m.AnalysisRun).where(m.AnalysisRun.kind.in_(["import", "detect"])).order_by(m.AnalysisRun.started_at)
    if dataset:
        q = q.where(m.AnalysisRun.name == dataset)
    latest: dict[str | None, uuid.UUID] = {}
    for r in s.scalars(q):
        latest[r.name] = r.id
    if dataset and not latest:
        raise ValueError(f"データセット {dataset} がありません")
    return list(s.scalars(select(m.Flag.id).where(m.Flag.run_id.in_(list(latest.values()))).order_by(m.Flag.item_key)))


def flag_ids_for(s: Session, *, flags: Iterable[str] = (), sentences: Iterable[str] = (),
                 documents: Iterable[str] = (), datasets: Iterable[str] = ()) -> list[uuid.UUID]:
    """オンデマンドの対象（疑義・文・文書の名前・データセット）を疑義の id にする"""
    out: list[uuid.UUID] = [uuid.UUID(x) for x in flags]
    sids = [uuid.UUID(x) for x in sentences]
    if documents:
        sids += list(s.scalars(select(m.Sentence.id).join(m.Document, m.Sentence.document_id == m.Document.id)
                               .where(m.Document.name.in_(list(documents)))))
    if sids:
        # 文の疑義は、データセットの最新の取り込み・抽出のものだけ
        latest = set(dataset_flag_ids(s))
        out += [f for f in s.scalars(select(m.Flag.id).where(m.Flag.sentence_id.in_(sids))) if f in latest]
    for d in datasets:
        out += dataset_flag_ids(s, d)
    return list(dict.fromkeys(out))


@dataclass
class EnqueueResult:
    added: int = 0
    already_queued: int = 0      # 同じ疑義・モデルの依頼がまだ終わっていない
    up_to_date: int = 0          # 入力が同じ有効な提案がある
    refused: int = 0             # 外部のモデルに送れない区分

    def as_dict(self) -> dict:
        return asdict(self)


def _service_proposals(s: Session, flag_ids: list[uuid.UUID]):
    return (select(m.Proposal).join(m.AnalysisRun, m.Proposal.run_id == m.AnalysisRun.id)
            .where(m.AnalysisRun.kind == SERVICE, m.Proposal.flag_id.in_(flag_ids)))


def enqueue(s: Session, flag_ids: Iterable[uuid.UUID], models: list[ModelSpec], trigger: str, prompt: str,
            priority: int = 0, requested_by: str | None = None, force: bool = False,
            strict: bool = False) -> EnqueueResult:
    """依頼を積む。strict なら送れない区分があったとき止める（オンデマンド）、そうでなければ数えて飛ばす（自動）"""
    res = EnqueueResult()
    rows = _rows(s, flag_ids)
    if not rows or not models:
        return res
    ids = [r[0].id for r in rows]
    names = [x.alias for x in models]
    open_jobs = set(s.execute(select(m.ReviewJob.flag_id, m.ReviewJob.model)
                              .where(m.ReviewJob.flag_id.in_(ids), m.ReviewJob.model.in_(names),
                                     m.ReviewJob.status.in_(OPEN))).all())
    current = set(s.execute(_service_proposals(s, ids).with_only_columns(m.Proposal.flag_id, m.Proposal.model, m.Proposal.input_hash)
                            .where(m.Proposal.valid.is_(True), m.Proposal.stale.is_not(True))).all())
    if strict:
        bad = [(spec.alias, classification(doc, corpus)) for spec in models for _f, _s, doc, corpus in rows
               if not sendable(spec, doc, corpus)]
        if bad:
            alias, cls = bad[0]
            raise DataClassificationError(f"区分が {cls!r} のデータは、外部の LLM（{alias}）に送れません（{len(bad)} 件）")
    for flag, sent, doc, corpus in rows:
        h = input_hash(sent, flag, prompt)
        for spec in models:
            if not sendable(spec, doc, corpus):
                res.refused += 1
            elif (flag.id, spec.alias) in open_jobs:
                res.already_queued += 1
            elif not force and (flag.id, spec.alias, h) in current:
                res.up_to_date += 1
            else:
                s.add(m.ReviewJob(flag_id=flag.id, model=spec.alias, trigger=trigger, priority=priority,
                                  input_hash=h, requested_by=requested_by))
                res.added += 1
    s.commit()
    return res


def refresh(s: Session, specs: dict[str, ModelSpec], prompt: str, dataset: str | None = None) -> tuple[int, EnqueueResult]:
    """入力が変わった提案に古い印を付け、自動のモデル（auto に update）の依頼を積み直す。提案のない疑義にも積む"""
    ids = dataset_flag_ids(s, dataset)
    rows = {r[0].id: r for r in _rows(s, ids)}
    marked = 0
    for p in s.scalars(_service_proposals(s, list(rows)).where(m.Proposal.stale.is_not(True))):
        flag, sent, _d, _c = rows[p.flag_id]
        if p.input_hash != input_hash(sent, flag, p.prompt_version or prompt):
            p.stale = True
            marked += 1
    s.commit()
    return marked, enqueue(s, ids, auto_models(specs, "update"), "update", prompt)


def retry_failed(s: Session, model: str | None = None) -> int:
    q = update(m.ReviewJob).where(m.ReviewJob.status == "failed")
    if model:
        q = q.where(m.ReviewJob.model == model)
    n = s.execute(q.values(status="queued", error=None)).rowcount
    s.commit()
    return n


def status_counts(s: Session) -> dict[str, Counter]:
    out: dict[str, Counter] = defaultdict(Counter)
    for model, st, n in s.execute(select(m.ReviewJob.model, m.ReviewJob.status, func.count())
                                  .group_by(m.ReviewJob.model, m.ReviewJob.status)):
        out[model][st] = n
    return dict(out)


def _today_start() -> datetime:
    local = datetime.now().astimezone()
    return local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)


def calls_today(s: Session, alias: str) -> int:
    return s.scalar(select(func.count()).select_from(m.LlmCall)
                    .where(m.LlmCall.model_alias == alias, m.LlmCall.at >= _today_start())) or 0


class Worker:
    """待ち行列を流す。モデルごとに LLM（llm_factory）と Reviewer を1つずつ持つ"""

    def __init__(self, sf: sessionmaker[Session], specs: dict[str, ModelSpec], cfg: QueueConfig, reference: Any,
                 models: list[str] | None = None, llm_factory: Callable[[ModelSpec], ChatLLM] | None = None,
                 log: Callable[[str], None] = lambda _msg: None) -> None:
        if llm_factory is None:
            from .llm import LiteLLMChat
            llm_factory = LiteLLMChat
        unknown = [x for x in models or [] if x not in specs]
        if unknown:
            raise ValueError(f"models.toml にないモデル: {unknown}")
        self.sf, self.specs, self.cfg, self.ref = sf, specs, cfg, reference
        self.models = list(models or specs)
        self.factory, self.log = llm_factory, log
        self._reviewers: dict[str, Reviewer] = {}
        self._runs: dict[str, uuid.UUID] = {}

    def _reviewer(self, alias: str) -> Reviewer:
        if alias not in self._reviewers:
            st = ReviewSettings(dataset="", model_alias=alias, prompt=self.cfg.prompt, evidence=self.cfg.evidence,
                                rule_version=self.cfg.rule_version, max_rules=self.cfg.max_rules,
                                max_decisions=self.cfg.max_decisions, exclude_test_documents=False,
                                external_context=self.cfg.external_context)
            self._reviewers[alias] = Reviewer(self.sf, self.factory(self.specs[alias]), self.ref, st)
        return self._reviewers[alias]

    def _service_run(self, rv: Reviewer) -> uuid.UUID:
        """モデル・プロンプトごとの常駐の実行（なければ作る）"""
        spec = rv.llm.spec
        name = f"{spec.alias}/{rv.prompt.version}"
        if name not in self._runs:
            with self.sf() as s:
                run = s.scalar(select(m.AnalysisRun).where(m.AnalysisRun.kind == SERVICE, m.AnalysisRun.name == name))
                if run is None:
                    run = m.AnalysisRun(kind=SERVICE, name=name, model=spec.alias, prompt_version=rv.prompt.version,
                                        settings={"model": spec.model, "destination": spec.destination,
                                                  "evidence": rv.s.evidence, "rule_version": rv.s.rule_version,
                                                  "max_rules": rv.s.max_rules, "max_decisions": rv.s.max_decisions,
                                                  "similar_decisions": rv.s.similar_decisions,
                                                  "temperature": 0, "seed": 0})
                    s.add(run)
                    s.commit()
                self._runs[name] = run.id
        return self._runs[name]

    def _claimable_models(self, s: Session) -> list[str]:
        out = []
        for alias in self.models:
            lim = self.specs[alias].daily_limit
            if lim is not None and calls_today(s, alias) >= lim:
                continue
            out.append(alias)
        return out

    def claim(self) -> uuid.UUID | None:
        """優先度の高い順・古い順に1件取り、running にする（ほかのワーカーと取り合わない）"""
        with self.sf() as s:
            stuck = m.now() - timedelta(minutes=self.cfg.stuck_minutes)
            s.execute(update(m.ReviewJob).where(m.ReviewJob.status == "running", m.ReviewJob.started_at < stuck)
                      .values(status="queued"))
            s.commit()
            models = self._claimable_models(s)
            if not models:
                return None
            for job_id in s.scalars(select(m.ReviewJob.id).where(m.ReviewJob.status == "queued", m.ReviewJob.model.in_(models))
                                    .order_by(m.ReviewJob.priority.desc(), m.ReviewJob.created_at).limit(20)):
                n = s.execute(update(m.ReviewJob).where(m.ReviewJob.id == job_id, m.ReviewJob.status == "queued")
                              .values(status="running", started_at=m.now(), attempts=m.ReviewJob.attempts + 1)).rowcount
                s.commit()
                if n == 1:
                    return job_id
        return None

    async def process(self, job_id: uuid.UUID) -> str:
        with self.sf() as s:
            job = s.get(m.ReviewJob, job_id)
            alias = job.model
            row = _rows(s, [job.flag_id])
        status, err, pid = "done", None, None
        try:
            if not row:
                raise LookupError("疑義がありません")
            rv = self._reviewer(alias)
            p = await rv.review_flag(self._service_run(rv), *row[0])
            pid = p.id
            if not p.valid:
                status, err = "failed", p.error
        except DataClassificationError as e:
            status, err = "refused", str(e)
        except Exception as e:  # 1件の失敗で止めない
            status, err = "failed", f"{type(e).__name__}: {e}"
        with self.sf() as s:
            job = s.get(m.ReviewJob, job_id)
            job.status, job.error, job.proposal_id, job.finished_at = status, err, pid, m.now()
            s.commit()
        self.log(f"{alias}\t{status}\t{job_id}" + (f"\t{err}" if err else ""))
        return status

    async def run(self, once: bool = True, poll: float = 5.0, limit: int | None = None) -> Counter:
        """once なら積まれた分を流したら終わる。そうでなければ poll 秒ごとに待ち行列を見る"""
        done: Counter = Counter()
        while limit is None or sum(done.values()) < limit:
            job_id = self.claim()
            if job_id is None:
                if once:
                    break
                await asyncio.sleep(poll)
                continue
            done[await self.process(job_id)] += 1
        return done


# ---- 疑義ごとの複数の推奨 ----

@dataclass
class ModelProposal:
    model: str
    choice: int | None
    analysis: str | None
    reason: str | None
    evidence: list[str]
    valid: bool
    stale: bool
    error: str | None
    prompt_version: str | None
    created_at: datetime


@dataclass
class Recommendation:
    flag_id: str
    item_key: str | None
    span: str
    candidates: list[str]
    proposals: list[ModelProposal] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)   # 依頼が積まれている・流れているモデル
    summary: str = "none"                              # agree|split|single|none
    votes: dict[int, list[str]] = field(default_factory=dict)  # 候補番号 → 推したモデル

    def as_dict(self) -> dict:
        d = asdict(self)
        for p in d["proposals"]:
            p["created_at"] = p["created_at"].isoformat() if p["created_at"] else None
        return d


def recommendations(s: Session, flag_ids: Iterable[uuid.UUID]) -> list[Recommendation]:
    """疑義ごとに、モデルごとの最新の提案（常駐の実行のもの）と、一致・不一致のまとめ"""
    rows = _rows(s, flag_ids)
    ids = [r[0].id for r in rows]
    latest: dict[tuple, m.Proposal] = {}
    for p in s.scalars(_service_proposals(s, ids).order_by(m.Proposal.created_at)):
        latest[(p.flag_id, p.model)] = p
    pending: dict[uuid.UUID, list[str]] = defaultdict(list)
    for fid, model in s.execute(select(m.ReviewJob.flag_id, m.ReviewJob.model)
                                .where(m.ReviewJob.flag_id.in_(ids), m.ReviewJob.status.in_(OPEN))):
        pending[fid].append(model)
    by_flag: dict[uuid.UUID, list[m.Proposal]] = defaultdict(list)
    for (fid, _model), p in sorted(latest.items(), key=lambda kv: kv[0][1] or ""):
        by_flag[fid].append(p)

    out = []
    for flag, sent, _doc, _corpus in sorted(rows, key=lambda r: (r[0].item_key or "", str(r[0].id))):
        cands = [format_suws([Suw(**x) for x in c]) for c in flag.candidates]
        rec = Recommendation(flag_id=str(flag.id), item_key=flag.item_key, span=sent.text[flag.start:flag.end],
                             candidates=cands, pending=sorted(set(pending.get(flag.id, []))))
        for p in by_flag.get(flag.id, []):
            ok = 1 <= (p.choice or 0) <= len(cands)
            rec.proposals.append(ModelProposal(model=p.model, choice=p.choice, analysis=cands[p.choice - 1] if ok else None,
                                               reason=p.reason, evidence=list(p.evidence or []), valid=p.valid,
                                               stale=bool(p.stale), error=p.error, prompt_version=p.prompt_version,
                                               created_at=p.created_at))
            if p.valid and not p.stale and ok:
                rec.votes.setdefault(p.choice, []).append(p.model)
        n = sum(len(v) for v in rec.votes.values())
        rec.summary = "none" if n == 0 else "single" if n == 1 else "agree" if len(rec.votes) == 1 else "split"
        out.append(rec)
    return out
