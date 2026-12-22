"""mitzmame train（学習データの書き出し・QLoRA の学習・推論サーバーへの載せ方。docs/runbook-qlora.md）"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer

from .cli import DbOpt, _sf, app

train_app = typer.Typer(help="オープンウェイトのモデルに LoRA／QLoRA で学習させる", no_args_is_help=True)
app.add_typer(train_app, name="train")


@train_app.command("export")
def train_export(
    dataset: list[str] = typer.Option(..., help="データセット名（繰り返し可）"),
    out: Path = typer.Option(..., help="書き出し先のフォルダ（data/ の中）"),
    prompt: str = typer.Option("choose_v3", help="プロンプト（評価と同じものにする）"),
    rule_version: Optional[str] = typer.Option(None, help="規程の版"),
    max_rules: int = typer.Option(3), max_decisions: int = typer.Option(3),
    evidence: str = typer.Option("embed", help="embed（参照MCP の根拠を入れる）か none"),
    split: list[str] = typer.Option(["dev"], help="学習に使う分け方（既定 dev。test は評価用）"),
    valid_ratio: float = typer.Option(0.1, help="検証に回す文書の割合（文書単位）"),
    reason: str = typer.Option("template", help="答えの reason：template（候補の表記）|memo（判定のメモ）|baseline（基準の理由）"),
    shuffle: bool = typer.Option(True, help="候補の順番を箇所ごとに入れ替える（--no-shuffle で元の順番）"),
    seed: int = typer.Option(0, help="入れ替えの種"),
    allow_test: bool = typer.Option(False, help="test の文書も学習に入れる（評価に使えなくなる）"),
    allow_outside_data: bool = typer.Option(False, help="data/ の外に書き出す（本文を含むので、ふつうは使わない）"),
    db: Optional[str] = DbOpt,
) -> None:
    """判定のある箇所から、評価と同じプロンプトの学習データを書き出す"""
    from .reference.client import ReferenceClient
    from .reference.server import build_server
    from .training.export import ExportError, ExportSettings, export

    sf = _sf(db)
    st = ExportSettings(datasets=dataset, out_dir=out, prompt=prompt, rule_version=rule_version, max_rules=max_rules,
                        max_decisions=max_decisions, splits=split, valid_ratio=valid_ratio, reason=reason,
                        shuffle=shuffle, seed=seed, allow_test=allow_test, allow_outside_data=allow_outside_data)

    async def go():
        if evidence == "none":
            return await export(sf, None, st)
        async with ReferenceClient(build_server(sf)) as ref:
            return await export(sf, ref, st)

    try:
        man = asyncio.run(go())
    except ExportError as e:
        raise typer.BadParameter(str(e))
    typer.echo(json.dumps(man, ensure_ascii=False, indent=1))


@train_app.command("run")
def train_run(config: Path = typer.Argument(..., help="学習の設定（configs/train/*.toml）"),
              dry_run: bool = typer.Option(False, help="出力先を用意してコマンドを表示するだけ"),
              length_check: bool = typer.Option(True, help="学習の前に、例のトークン数が max_seq_len に収まるか数える")) -> None:
    """設定に従って LoRA／QLoRA を学習させる（backend：hf は GPU 機、mlx はこの Mac）"""
    from .training.config import TrainConfig, TrainConfigError
    from .training.run import prepare, run
    try:
        cfg = TrainConfig.load(config)
        if dry_run:
            cmd, man = prepare(cfg, config, length_check)
            typer.echo(f"学習データ：学習 {man['lines']['train']}・検証 {man['lines']['valid']}"
                       + (f"、最長 {man['longest_tokens']} トークン" if "longest_tokens" in man else ""))
            typer.echo(" ".join(cmd))
            return
        code = run(cfg, config, echo=typer.echo, length_check=length_check)
    except TrainConfigError as e:
        raise typer.BadParameter(str(e))
    raise typer.Exit(code)


@train_app.command("serve")
def train_serve(config: Path = typer.Argument(..., help="学習の設定"), port: int = typer.Option(8200)) -> None:
    """学習した LoRA を推論サーバーに載せるコマンドと、models.toml に足す別名を表示する"""
    from .training.config import TrainConfig, serve_hint
    cfg = TrainConfig.load(config)
    if not cfg.adapter_dir.exists():
        typer.echo(f"注意：{cfg.adapter_dir} がまだありません（学習が終わっていない）", err=True)
    typer.echo(serve_hint(cfg, port))
