import pytest

from mitzmame.core import db as m


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def sf(tmp_path):
    # メモリ上の SQLite は1つの接続を共有するので、並列に流すテストではファイルの DB を使う
    engine = m.make_engine(f"sqlite:///{tmp_path}/test.sqlite")
    m.init_db(engine)
    return m.session_factory(engine)
