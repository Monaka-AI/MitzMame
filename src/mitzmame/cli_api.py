"""mitzmame serve（Web API。docs/api.md）"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .cli import DbOpt, ModelsOpt, _sf, app


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", help="待ち受けるアドレス。ログインを入れるまでは 127.0.0.1 のまま使う"),
    port: int = typer.Option(8080),
    worker: bool = typer.Option(False, help="同じプロセスでワーカーを動かす（配布版の1プロセス構成）"),
    poll: float = typer.Option(5.0, help="ワーカーが待ち行列を見る間隔（秒）"),
    models_file: Path = ModelsOpt, db: Optional[str] = DbOpt,
) -> None:
    """Web API を起動する（/docs に API の説明）"""
    import uvicorn

    from .api.app import create_app
    from .reference.client import ReferenceClient
    from .reference.server import build_server
    from .reviewer.llm import load_models, load_queue_config
    from .reviewer.queue import Worker

    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo("注意：ログインがまだないので、127.0.0.1 以外で待ち受けると、誰でも判定を記録できます", err=True)
    sf = _sf(db)
    specs, cfg = load_models(models_file), load_queue_config(models_file)

    async def run_worker():
        w = Worker(sf, specs, cfg, None, log=lambda x: typer.echo(f"[worker] {x}"))
        async with ReferenceClient(build_server(sf)) as ref:
            w.ref = ref
            await w.run(once=False, poll=poll)

    uvicorn.run(create_app(sf, specs, cfg, run_worker if worker else None), host=host, port=port)
