"""mitzmame コマンド（作業計画 P1・P3・P4）

    mitzmame db init
    mitzmame import replay data/e0.jsonl --dataset E0
    mitzmame reference load-guidelines data/guidelines.jsonl
    mitzmame reference build-lexicon /path/to/lex.csv --dic gendai
    mitzmame import sentences data/e1.jsonl --corpus BCCWJ-core
    mitzmame review detect --corpus BCCWJ-core --name E1-detect
    mitzmame review run --dataset E0 --model reviewer-gemma4-31b
    mitzmame eval run <run_id>              # 基準（Claude）は import の実行 ID で採点
    mitzmame queue add --model reviewer-qwen35-9b-mlx --dataset E0   # オンデマンドで解析を積む
    mitzmame worker --once                                          # 待ち行列を流す
    mitzmame proposals show --dataset E0                            # 疑義ごとの複数の推奨
    mitzmame runs
    mitzmame analyze "外に出ないで待つ" --nbest 3

作業用DBは --db か環境変数 MITZMAME_DB（既定 sqlite:///data/mitzmame.sqlite）。
"""

from __future__ import annotations

import asyncio
import json
import shlex
import tomllib
import uuid
from pathlib import Path
from typing import Optional

import typer
from sqlalchemy import func, select

from .core import db as m

app = typer.Typer(help="MitzMame：短単位・長単位アノテーションの修正支援", no_args_is_help=True)
db_app = typer.Typer(help="作業用DB", no_args_is_help=True)
import_app = typer.Typer(help="取り込み", no_args_is_help=True)
ref_app = typer.Typer(help="参照MCP のデータ", no_args_is_help=True)
review_app = typer.Typer(help="文の評価検討", no_args_is_help=True)
eval_app = typer.Typer(help="採点", no_args_is_help=True)
app.add_typer(db_app, name="db")
app.add_typer(import_app, name="import")
app.add_typer(ref_app, name="reference")
app.add_typer(review_app, name="review")
app.add_typer(eval_app, name="eval")
queue_app = typer.Typer(help="LLM の解析の待ち行列（自動・オンデマンド）", no_args_is_help=True)
proposals_app = typer.Typer(help="疑義ごとの複数の LLM の推奨", no_args_is_help=True)
app.add_typer(queue_app, name="queue")
app.add_typer(proposals_app, name="proposals")

DbOpt = typer.Option(None, "--db", help="作業用DB の URL（既定：MITZMAME_DB）")
ModelsOpt = typer.Option(Path("configs/models.toml"), "--models-file", help="モデルの設定")
AutoOpt = typer.Option(True, help="できた疑義を、自動で流すモデル（models.toml の auto）の待ち行列に積む")


def _sf(db: str | None):
    engine = m.make_engine(db)
    m.init_db(engine)
    return m.session_factory(engine)


def _auto_enqueue(s, run_id: uuid.UUID, trigger: str, models_file: Path) -> None:
    """取り込み・抽出でできた疑義を、自動で流すモデルの待ち行列に積む"""
    from .reviewer.llm import load_models, load_queue_config
    from .reviewer.queue import auto_models, enqueue
    if not models_file.exists():
        return
    models = auto_models(load_models(models_file), trigger)
    if not models:
        return
    ids = list(s.scalars(select(m.Flag.id).where(m.Flag.run_id == run_id)))
    r = enqueue(s, ids, models, trigger, load_queue_config(models_file).prompt)
    typer.echo(f"待ち行列：{', '.join(x.alias for x in models)} に {r.added} 件（送れない区分で積まなかった {r.refused}）")


@db_app.command("init")
def db_init(db: Optional[str] = DbOpt) -> None:
    """表を作る（当面は create_all。Alembic は画面を作る段階で入れる）"""
    _sf(db)
    typer.echo(f"ok: {m.database_url(db)}")


@db_app.command("dump")
def db_dump(out: Path = typer.Option(..., help="SQL ダンプの出力先（.sql）"), db: Optional[str] = DbOpt) -> None:
    """SQLite の作業用DB を SQL ダンプ（sqlite3 の .dump と同じ形）に書き出す。sqlite3 DB.sqlite < out.sql で戻せる"""
    import sqlite3

    url = m.database_url(db)
    if not url.startswith("sqlite:///") or url.startswith("sqlite:///:memory:"):
        raise typer.BadParameter(f"ファイルの SQLite だけ書き出せます: {url}")
    con = sqlite3.connect(url.removeprefix("sqlite:///"))
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for line in con.iterdump():
            f.write(line + "\n")
            n += 1
    con.close()
    typer.echo(f"{n} 行 → {out}")


@import_app.command("replay")
def import_replay(path: Path, dataset: str = typer.Option(..., help="データセット名（例 E0）"), auto: bool = AutoOpt,
                  models_file: Path = ModelsOpt, db: Optional[str] = DbOpt) -> None:
    """評価の実績（Claude 基準セット）を取り込む"""
    from .reviewer.dataset import import_replay as do
    with _sf(db)() as s:
        run, n = do(s, path, dataset)
        typer.echo(f"{n} 件を取り込みました（データセット {dataset}、実行 {run.id}）")
        if auto and n:
            _auto_enqueue(s, run.id, "import", models_file)


@import_app.command("trial-xlsx")
def import_trial_xlsx(path: Path, dataset: str = typer.Option(..., help="データセット名（例 trial202611-core）"),
                      out: Optional[Path] = typer.Option(None, help="JSON Lines の出力先（既定：data/datasets/<データセット名>.jsonl）"),
                      classification: str = typer.Option("internal", help="public（外部の LLM に送ってよい）|internal|restricted"),
                      core: Optional[bool] = typer.Option(None, help="コアか（省略時はファイル名から）"),
                      load: bool = typer.Option(True, help="作業用DB にも取り込む"), auto: bool = AutoOpt,
                      models_file: Path = ModelsOpt, db: Optional[str] = DbOpt) -> None:
    """試行の判定用 Excel（食い違い一覧）を、評価検討のデータセットにする"""
    from collections import Counter

    from .reviewer.dataset import import_replay
    from .reviewer.trial_xlsx import convert_workbook
    from .reference.rulebook import write_jsonl
    rows, errors = convert_workbook(path, dataset, core=core, classification=classification)
    out = out or Path("data/datasets") / f"{dataset}.jsonl"
    write_jsonl(rows, out)
    typer.echo(f"{len(rows)} 箇所 → {out}（変換できなかった行 {len(errors)}）")
    for e in errors:
        typer.echo(f"  {e}", err=True)
    by = Counter((r["source"]["register"], r["meta"]["judgment_source"] or "未判定") for r in rows)
    for (reg, js), n in sorted(by.items()):
        typer.echo(f"  {reg}\t{js}\t{n}")
    if load:
        with _sf(db)() as s:
            run, n = import_replay(s, out, dataset)
            typer.echo(f"作業用DB に {n} 箇所（実行 {run.id}）")
            if auto and n:
                _auto_enqueue(s, run.id, "import", models_file)


@import_app.command("sentences")
def import_sentences(path: Path, corpus: str = typer.Option(..., help="コーパス名"),
                     classification: str = typer.Option("internal", help="public|internal|restricted"),
                     db: Optional[str] = DbOpt) -> None:
    """評価用の文（gold つきでもよい）を取り込む。疑義の抽出（review detect）の対象になる"""
    from .reviewer.detect import import_sentences as do
    with _sf(db)() as s:
        typer.echo(f"{do(s, path, corpus, classification)} 文")


@ref_app.command("load-guidelines")
def load_guidelines(path: Path, db: Optional[str] = DbOpt) -> None:
    from .reference.loaders import load_guidelines as do
    with _sf(db)() as s:
        typer.echo(f"{do(s, path)} 件")


@ref_app.command("load-rules")
def load_rules(path: Path, db: Optional[str] = DbOpt) -> None:
    from .reference.loaders import load_rules as do
    with _sf(db)() as s:
        typer.echo(f"{do(s, path)} 件")


@ref_app.command("import-rulebook")
def import_rulebook(pdf: Path, version: str = typer.Option(..., "--version", help="規程の版（例：第4版）"),
                    out: Optional[Path] = typer.Option(None, help="条ごとの JSON Lines の出力先（既定：PDF と同じ場所）"),
                    first_page: int = typer.Option(7, help="本文の最初の PDF ページ（表紙・目次を除く）"),
                    last_page: Optional[int] = typer.Option(None, help="本文の最後の PDF ページ"),
                    load: bool = typer.Option(True, help="作業用DB にも取り込む"), db: Optional[str] = DbOpt) -> None:
    """規程集の PDF を条ごとに分け、JSON Lines に書き出して作業用DB に取り込む（poppler の pdftotext が必要）"""
    from .reference.loaders import load_rules as do
    from .reference.rulebook import pdf_pages, split_rules, write_jsonl
    rows = split_rules(pdf_pages(pdf), version, first_page=first_page, last_page=last_page)
    out = out or pdf.with_suffix(".rules.jsonl")
    write_jsonl(rows, out)
    typer.echo(f"{len(rows)} 項目 → {out}")
    if load:
        with _sf(db)() as s:
            typer.echo(f"作業用DB に {do(s, out)} 件（版：{version}）")


@ref_app.command("build-lexicon")
def build_lexicon(lex_csv: Path, dic: str = typer.Option("gendai"), db: Optional[str] = DbOpt) -> None:
    """UniDic の lex.csv から lookup_lexeme の索引を作る"""
    from .reference.loaders import build_lexicon as do
    with _sf(db)() as s:
        typer.echo(f"{do(s, lex_csv, dic)} 語")


@review_app.command("run")
def review_run(
    dataset: str = typer.Option(..., help="取り込んだデータセット名"),
    model: str = typer.Option(..., help="configs/models.toml のモデルの別名"),
    prompt: str = typer.Option("choose_v2", help="プロンプトの名前、または .jinja のパス"),
    evidence: str = typer.Option("embed", help="embed（参照MCP の根拠を埋め込む）か none"),
    split: Optional[str] = typer.Option(None, help="dev か test に絞る"),
    concurrency: int = typer.Option(4),
    limit: Optional[int] = typer.Option(None, help="先頭から N 件だけ"),
    resume: Optional[str] = typer.Option(None, help="続きから流す実行 ID"),
    rule_version: Optional[str] = typer.Option(None),
    only_judged: bool = typer.Option(False, help="判定のある箇所だけ流す"),
    max_rules: int = typer.Option(3, help="根拠に入れる規程の条の数（0 なら規程を使わない）"),
    max_decisions: int = typer.Option(3, help="根拠に入れる過去の判断の数（0 なら使わない）"),
    similar_decisions: bool = typer.Option(True, help="過去の判断を似ている度合いで選ぶ（--no-similar-decisions で語が同じものを新しい順）"),
    models_file: Path = typer.Option(Path("configs/models.toml")),
    db: Optional[str] = DbOpt,
) -> None:
    """Claude 評価の再現モードで、モデルを替えて流す"""
    from .reference.client import ReferenceClient
    from .reference.server import build_server
    from .reviewer.llm import LiteLLMChat, load_models
    from .reviewer.run import Reviewer, ReviewSettings

    sf = _sf(db)
    specs = load_models(models_file)
    if model not in specs:
        raise typer.BadParameter(f"{model} が {models_file} にありません: {sorted(specs)}")
    settings = ReviewSettings(dataset=dataset, model_alias=model, prompt=prompt, evidence=evidence, split=split,
                              concurrency=concurrency, limit=limit, rule_version=rule_version,
                              only_judged=only_judged, max_rules=max_rules,
                              max_decisions=max_decisions, similar_decisions=similar_decisions)

    async def go():
        async with ReferenceClient(build_server(sf)) as ref:
            rv = Reviewer(sf, LiteLLMChat(specs[model]), ref, settings)
            return await rv.run(uuid.UUID(resume) if resume else None,
                                progress=lambda d, n: typer.echo(f"\r{d}/{n}", nl=False, err=True))

    run = asyncio.run(go())
    typer.echo(f"\n実行 {run.id}")


@review_app.command("detect")
def review_detect(
    corpus: str = typer.Option(..., help="取り込んだコーパス名"),
    name: str = typer.Option(..., help="できた疑義の集まりの名前（review run の --dataset に渡す）"),
    split: Optional[str] = typer.Option(None), limit: Optional[int] = typer.Option(None),
    nbest: int = typer.Option(5), cost_margin: int = typer.Option(1500), marginal: float = typer.Option(0.8),
    max_candidates: int = typer.Option(6),
    include_mismatch: bool = typer.Option(False, help="gold との違いも疑義にする（抽出の評価では使わない）"),
    no_guidelines: bool = typer.Option(False, help="判定の目安の語による疑義を出さない"),
    config: Path = typer.Option(Path("configs/mitzmame.toml")), auto: bool = AutoOpt,
    models_file: Path = ModelsOpt, db: Optional[str] = DbOpt,
) -> None:
    """Monaka MCP で文を解析し、疑義を抽出して候補をつける（MCP 設計書 6.2・6.3）"""
    from .analyzer.client import DbCache, MonakaAnalyzer
    from .reviewer.detect import DetectSettings, detect

    sf = _sf(db)
    st = DetectSettings(nbest_n=nbest, cost_margin=cost_margin, marginal_threshold=marginal,
                        max_candidates=max_candidates, include_mismatch=include_mismatch)

    async def go():
        async with MonakaAnalyzer(config=_monaka_config(config), cache=DbCache(sf)) as an:
            return await detect(sf, an, name, corpus, st, split=split, limit=limit, use_guidelines=not no_guidelines,
                                progress=lambda d, n: typer.echo(f"\r{d}/{n}", nl=False, err=True))

    run, stats = asyncio.run(go())
    typer.echo(f"\n実行 {run.id}")
    typer.echo(json.dumps(stats.as_dict(), ensure_ascii=False, indent=1))
    if auto:
        with sf() as s:
            _auto_enqueue(s, run.id, "import", models_file)


@review_app.command("show")
def review_show(run_id: str, item: str = typer.Option(..., help="元の番号（item_id）"), db: Optional[str] = DbOpt) -> None:
    """1件の候補・LLM への入力と応答を表示する"""
    with _sf(db)() as s:
        q = (select(m.Proposal, m.Flag).join(m.Flag, m.Proposal.flag_id == m.Flag.id)
             .where(m.Proposal.run_id == uuid.UUID(run_id), m.Flag.item_key == item))
        row = s.execute(q).first()
        if row is None:
            raise typer.BadParameter("見つかりません")
        p, f = row
        call = s.scalar(select(m.LlmCall).where(m.LlmCall.run_id == p.run_id, m.LlmCall.flag_id == f.id))
        typer.echo(json.dumps({"choice": p.choice, "confidence": p.confidence, "reason": p.reason,
                               "evidence": p.evidence, "valid": p.valid, "error": p.error}, ensure_ascii=False, indent=1))
        if call:
            for msg in call.request["messages"]:
                typer.echo(f"--- {msg['role']}\n{msg['content']}")


@app.command("runs")
def runs(db: Optional[str] = DbOpt) -> None:
    """実行の一覧"""
    with _sf(db)() as s:
        for r in s.scalars(select(m.AnalysisRun).order_by(m.AnalysisRun.started_at)):
            n = s.scalar(select(func.count()).select_from(m.Proposal).where(m.Proposal.run_id == r.id))
            typer.echo(f"{r.id}  {r.kind:7}  {r.name or '':12}  {r.model or '':28}  {r.prompt_version or '':12}  {n} 件")


@eval_app.command("run")
def eval_run(run_id: str, dataset: Optional[str] = typer.Option(None), out: Optional[Path] = typer.Option(None),
             db: Optional[str] = DbOpt) -> None:
    """実行を採点する。import の実行 ID を渡すと、基準（Claude）を採点する"""
    from .evaluation.score import score_run
    with _sf(db)() as s:
        rep = score_run(s, uuid.UUID(run_id), dataset).as_dict()
    text = json.dumps(rep, ensure_ascii=False, indent=1)
    if out:
        out.write_text(text, encoding="utf-8")
    typer.echo(text)


@eval_app.command("bundle")
def eval_bundle(
    dataset: str = typer.Option(..., help="データセット名"),
    src: Path = typer.Option(..., help="元の作業用DB（SQLite のファイル）。データセット・規程・目安を入れたもの"),
    out: Path = typer.Option(..., help="バンドルの出力先（.sqlite）。同じ場所に manifest（.json）も書く"),
    force: bool = typer.Option(False, help="出力先があれば上書きする"),
) -> None:
    """別の環境で評価を流すためのバンドルを作る（評価の実行の記録を除く。docs/runbook-large-model.md）"""
    from .evaluation.bundle import BundleError, make_bundle
    try:
        man = make_bundle(src, out, dataset, force=force)
    except BundleError as e:
        raise typer.BadParameter(str(e))
    typer.echo(json.dumps(man, ensure_ascii=False, indent=1))


@eval_app.command("merge-runs")
def eval_merge_runs(
    src: str = typer.Option(..., help="取り込む元の DB の URL（別の環境で評価を流したバンドル。例 sqlite:///data/runs/x/bundle.sqlite）"),
    run: list[str] = typer.Option(None, "--run", help="取り込む実行 ID（繰り返し可。省略時は取り込み先にないものすべて）"),
    db: Optional[str] = DbOpt,
) -> None:
    """別の環境で流した評価の実行を取り込む（同じ箇所で比べるため。docs/runbook-large-model.md）"""
    from .evaluation.bundle import BundleError, merge_runs
    try:
        done = merge_runs(src, m.database_url(db), run or None)
    except BundleError as e:
        raise typer.BadParameter(str(e))
    typer.echo("\n".join(done) or "取り込む実行はありません")


@eval_app.command("compare")
def eval_compare(
    dataset: str = typer.Option(..., help="データセット名"),
    run: list[str] = typer.Option(None, "--run", help="比べる review の実行 ID（繰り返し可。省略時はすべて）"),
    subset: list[str] = typer.Option(None, "--subset", help="部分集合「名前:項目=値」（例 人の判定:extra.judgment_source=human）"),
    by: list[str] = typer.Option(None, "--by", help="内訳の項目（extra.X・doc.X・split。例 doc.register）"),
    label: list[str] = typer.Option(None, "--label", help="表示名「実行 ID=名前」（rank1・baseline も可）"),
    pair: list[str] = typer.Option(None, "--pair", help="同じ箇所で比べる組「左:右」（実行 ID の先頭 8 文字以上、rank1、baseline）"),
    include_partial: bool = typer.Option(False, help="判定のある箇所を全部流していない実行も入れる"),
    fmt: str = typer.Option("md", "--format", help="md|json"),
    out: Optional[Path] = typer.Option(None, help="書き出し先"),
    db: Optional[str] = DbOpt,
) -> None:
    """実行どうしを、判定のある箇所で比べる（正解率・再現率・害・内訳・同じ箇所での比べ合い）"""
    from .evaluation.compare import build, to_dict, to_markdown

    def kv(xs: list[str] | None, sep: str) -> dict[str, str]:
        d = {}
        for x in xs or []:
            k, ok, v = x.partition(sep)
            if not ok:
                raise typer.BadParameter(f"「{sep}」で区切ってください: {x}")
            d[k] = v
        return d

    with _sf(db)() as s:
        c = build(s, dataset, runs=run or None, subsets=kv(subset, ":"), by=by or [], labels=kv(label, "="),
                  include_partial=include_partial, pairs=[(a, b) for x in pair for a, b in kv([x], ":").items()] if pair else None)
        text = to_markdown(c) if fmt == "md" else json.dumps(to_dict(c), ensure_ascii=False, indent=1, default=str)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        typer.echo(f"ok: {out}")
    else:
        typer.echo(text)


def _monaka_config(config: Path):
    from .analyzer.client import MonakaConfig
    if not config.exists():
        return MonakaConfig()
    with open(config, "rb") as f:
        a = tomllib.load(f).get("analyzer", {})
    if isinstance(a.get("args"), str):
        a["args"] = shlex.split(a["args"])
    return MonakaConfig(**a)


@app.command("analyze")
def analyze(text: str, nbest: int = typer.Option(0, help="N-best の件数（0 なら出さない）"),
            config: Path = typer.Option(Path("configs/mitzmame.toml")), db: Optional[str] = DbOpt) -> None:
    """Monaka MCP で1文を解析して、記法で表示する（接続の確かめ用）"""
    from .analyzer.client import DbCache, MonakaAnalyzer, MonakaConfig
    from .core.models import SentenceIn
    from .core.notation import format_suws

    cfg = _monaka_config(config)

    async def go():
        async with MonakaAnalyzer(config=cfg, cache=DbCache(_sf(db))) as an:
            typer.echo(f"tools: {sorted(an.tools)}  capabilities: {an.capabilities}")
            sent = SentenceIn(id="cli", text=text)
            a = (await an.analyze([sent]))[0]
            typer.echo(f"analyzer: {a.analyzer.model_dump(exclude_none=True)}")
            typer.echo("SUW: " + format_suws(a.suw))
            typer.echo("LUW: " + " | ".join(f"{l.surface}/{l.pos}" for l in a.luw))
            if nbest:
                for x in await an.nbest(sent, n=nbest):
                    typer.echo(f"{x.rank}: {format_suws(x.suw)}")

    asyncio.run(go())


from . import cli_queue  # noqa: E402,F401  queue・worker・proposals のコマンドを登録する
from . import cli_train  # noqa: E402,F401  train のコマンドを登録する
from . import cli_api  # noqa: E402,F401  serve のコマンドを登録する
from . import cli_user  # noqa: E402,F401  user のコマンドを登録する

if __name__ == "__main__":
    app()
