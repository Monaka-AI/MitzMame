"""mitzmame queue・worker・proposals（docs/multi-llm-design.md 3章）"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer

from .cli import DbOpt, ModelsOpt, _sf, app, proposals_app, queue_app


@queue_app.command("add")
def queue_add(
    model: list[str] = typer.Option(..., help="models.toml のモデルの別名（繰り返し可）"),
    flag: list[str] = typer.Option([], help="疑義の id"), sentence: list[str] = typer.Option([], help="文の id"),
    document: list[str] = typer.Option([], help="文書の名前"), dataset: list[str] = typer.Option([], help="データセット名"),
    priority: Optional[int] = typer.Option(None, help="優先度（既定は [queue] の on_demand_priority）"),
    force: bool = typer.Option(False, help="入力が同じ提案があっても流し直す（判断がたまったあとなど）"),
    user: Optional[str] = typer.Option(None, help="頼んだ人"),
    models_file: Path = ModelsOpt, db: Optional[str] = DbOpt,
) -> None:
    """オンデマンドで解析を積む（疑義・文・文書・データセット）。外部のモデルに送れない区分があれば止める"""
    from .reviewer.llm import DataClassificationError, load_models, load_queue_config
    from .reviewer.queue import enqueue, flag_ids_for
    specs, cfg = load_models(models_file), load_queue_config(models_file)
    unknown = [x for x in model if x not in specs]
    if unknown:
        raise typer.BadParameter(f"{unknown} が {models_file} にありません: {sorted(specs)}")
    with _sf(db)() as s:
        ids = flag_ids_for(s, flags=flag, sentences=sentence, documents=document, datasets=dataset)
        if not ids:
            raise typer.BadParameter("対象の疑義がありません（--flag・--sentence・--document・--dataset）")
        try:
            r = enqueue(s, ids, [specs[x] for x in model], "on_demand", cfg.prompt,
                        priority=cfg.on_demand_priority if priority is None else priority,
                        requested_by=user, force=force, strict=True)
        except DataClassificationError as e:
            raise typer.BadParameter(str(e))
    typer.echo(f"疑義 {len(ids)} 件：" + json.dumps(r.as_dict(), ensure_ascii=False))


@queue_app.command("refresh")
def queue_refresh(dataset: Optional[str] = typer.Option(None, help="データセット名（省略時はすべて）"),
                  models_file: Path = ModelsOpt, db: Optional[str] = DbOpt) -> None:
    """文・候補が変わった提案に古い印を付け、自動のモデル（auto に update）の依頼を積み直す"""
    from .reviewer.llm import load_models, load_queue_config
    from .reviewer.queue import refresh
    with _sf(db)() as s:
        marked, r = refresh(s, load_models(models_file), load_queue_config(models_file).prompt, dataset)
    typer.echo(f"古くなった提案 {marked} 件。積んだ依頼：" + json.dumps(r.as_dict(), ensure_ascii=False))


@queue_app.command("status")
def queue_status(models_file: Path = ModelsOpt, db: Optional[str] = DbOpt) -> None:
    """モデル・状態ごとの依頼の数と、今日の呼び出し数"""
    from .reviewer.llm import load_models
    from .reviewer.queue import calls_today, status_counts
    specs = load_models(models_file) if models_file.exists() else {}
    with _sf(db)() as s:
        counts = status_counts(s)
        for alias in sorted(set(counts) | set(specs)):
            c = counts.get(alias, {})
            sp = specs.get(alias)
            lim = f"/{sp.daily_limit}" if sp and sp.daily_limit else ""
            dest = sp.destination if sp else "?"
            auto = ",".join(sp.auto) if sp and sp.auto else "-"
            states = "  ".join(f"{k} {c.get(k, 0)}" for k in ("queued", "running", "done", "failed", "refused"))
            typer.echo(f"{alias:32} {dest:8} auto={auto:14} {states}  今日の呼び出し {calls_today(s, alias)}{lim}")


@queue_app.command("retry")
def queue_retry(model: Optional[str] = typer.Option(None), db: Optional[str] = DbOpt) -> None:
    """失敗した依頼を積み直す"""
    from .reviewer.queue import retry_failed
    with _sf(db)() as s:
        typer.echo(f"{retry_failed(s, model)} 件を積み直しました")


@app.command("worker")
def worker(
    model: list[str] = typer.Option([], help="担当するモデル（省略時は models.toml のすべて）"),
    once: bool = typer.Option(False, help="積まれた分を流したら終わる"),
    poll: float = typer.Option(5.0, help="待ち行列を見る間隔（秒）"),
    limit: Optional[int] = typer.Option(None, help="N 件流したら終わる"),
    models_file: Path = ModelsOpt, db: Optional[str] = DbOpt,
) -> None:
    """待ち行列の依頼を、優先度の高い順に流す（提案はモデル・プロンプトごとの常駐の実行に入る）"""
    from .reference.client import ReferenceClient
    from .reference.server import build_server
    from .reviewer.llm import load_models, load_queue_config
    from .reviewer.queue import Worker

    sf = _sf(db)
    specs, cfg = load_models(models_file), load_queue_config(models_file)
    try:
        w = Worker(sf, specs, cfg, None, models=model or None, log=typer.echo)
    except ValueError as e:
        raise typer.BadParameter(str(e))

    async def go():
        async with ReferenceClient(build_server(sf)) as ref:
            w.ref = ref
            return await w.run(once=once, poll=poll, limit=limit)

    typer.echo(json.dumps(dict(asyncio.run(go())), ensure_ascii=False))


@proposals_app.command("show")
def proposals_show(
    flag: list[str] = typer.Option([], help="疑義の id"), dataset: Optional[str] = typer.Option(None),
    split_only: bool = typer.Option(False, "--split-only", help="モデルの答えが割れている疑義だけ"),
    limit: Optional[int] = typer.Option(None), fmt: str = typer.Option("md", "--format", help="md|json"),
    db: Optional[str] = DbOpt,
) -> None:
    """疑義ごとに、モデルごとの最新の推奨と一致・不一致を出す（画面・API と同じ中身）"""
    from .reviewer.queue import flag_ids_for, recommendations
    with _sf(db)() as s:
        ids = flag_ids_for(s, flags=flag, datasets=[dataset] if dataset else [])
        recs = recommendations(s, ids)
    if split_only:
        recs = [r for r in recs if r.summary == "split"]
    recs = recs[:limit] if limit else recs
    if fmt == "json":
        typer.echo(json.dumps([r.as_dict() for r in recs], ensure_ascii=False, indent=1))
        return
    label = {"agree": "一致", "split": "割れている", "single": "1モデルだけ", "none": "提案なし"}
    for r in recs:
        wait = f"　（待ち：{', '.join(r.pending)}）" if r.pending else ""
        typer.echo(f"## {r.item_key or r.flag_id}　「{r.span}」　{label[r.summary]}{wait}")
        for i, c in enumerate(r.candidates, 1):
            who = r.votes.get(i, [])
            typer.echo(f"  {i}. {c}" + (f"　← {', '.join(who)}" if who else ""))
        for p in r.proposals:
            mark = "（古い）" if p.stale else "" if p.valid else f"（無効：{p.error}）"
            typer.echo(f"  - {p.model}{mark}：候補{p.choice}　{p.reason or ''}")
        typer.echo("")
