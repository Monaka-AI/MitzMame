"""最後に流した review の実行で、提案がすべて有効だったか（docker/gpu.sh smoke が使う）

    python -m mitzmame.evaluation.last_run <SQLite のファイル>

1件でも無効か、提案がなければ終了コード 1。
"""

from __future__ import annotations

import sys

from sqlalchemy import select

from ..core import db as m


def last_run_ok(url: str, echo=print) -> bool:
    sf = m.session_factory(m.make_engine(url))
    with sf() as s:
        run = s.scalars(select(m.AnalysisRun).where(m.AnalysisRun.kind == "review")
                        .order_by(m.AnalysisRun.started_at.desc()).limit(1)).first()
        props = s.scalars(select(m.Proposal).where(m.Proposal.run_id == run.id)).all() if run else []
        ok = sum(1 for p in props if p.valid)
        echo(f"有効な提案 {ok}/{len(props)}")
        for p in props:
            if not p.valid:
                echo(f"  無効：{(p.error or '')[:300]}")
        return bool(props) and ok == len(props)


if __name__ == "__main__":
    raise SystemExit(0 if last_run_ok(f"sqlite:///{sys.argv[1]}") else 1)
