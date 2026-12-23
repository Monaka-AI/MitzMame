"""mitzmame serve（Web API。docs/api.md）"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from sqlalchemy import select

from .cli import DbOpt, ModelsOpt, _sf, app
from .core import db as m


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="待ち受けるアドレス。ほかの機械から使うときは TLS のリバースプロキシを前に置く"),
    port: int = typer.Option(8080),
    worker: bool = typer.Option(False, help="同じプロセスでワーカーを動かす（配布版の1プロセス構成）"),
    poll: float = typer.Option(5.0, help="ワーカーが待ち行列を見る間隔（秒）"),
    config: Path = typer.Option(Path("configs/mitzmame.toml"), help="[auth] を読む設定"),
    models_file: Path = ModelsOpt, db: Optional[str] = DbOpt,
) -> None:
    """Web API を起動する（/docs に API の説明）"""
    import uvicorn

    from . import auth as a
    from .api.app import create_app
    from .api.auth import LOOPBACK
    from .reference.client import ReferenceClient
    from .reference.server import build_server
    from .reviewer.llm import load_models, load_queue_config
    from .reviewer.queue import Worker

    try:
        auth = a.load_auth_config(config)
    except (TypeError, ValueError) as e:
        raise typer.BadParameter(f"{config}：{e}")
    local = host in LOOPBACK
    if auth.mode == "single_user" and not local:
        raise typer.BadParameter("[auth] mode = \"single_user\" は 127.0.0.1 でだけ使えます", param_hint="--host")
    if not local:
        typer.echo("注意：Cookie に Secure を付けるので、https でないとログインできません（TLS のリバースプロキシを前に置く）", err=True)
    sf = _sf(db)
    if auth.mode == "password":
        with sf() as s:
            if s.scalar(select(m.AppUser.id).limit(1)) is None:
                typer.echo("ユーザーがまだいません。mitzmame user create <ログイン ID> --admin で管理者を作ってください", err=True)
    specs, cfg = load_models(models_file), load_queue_config(models_file)

    async def run_worker():
        w = Worker(sf, specs, cfg, None, log=lambda x: typer.echo(f"[worker] {x}"))
        async with ReferenceClient(build_server(sf)) as ref:
            w.ref = ref
            await w.run(once=False, poll=poll)

    uvicorn.run(create_app(sf, specs, cfg, run_worker if worker else None, auth, secure_cookie=not local), host=host, port=port)
