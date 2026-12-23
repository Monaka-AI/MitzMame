"""ログイン・権限（アーキテクチャ検討 4章、docs/api.md）"""

import re
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from typer.testing import CliRunner

from mitzmame import auth as a
from mitzmame.api.app import create_app
from mitzmame.api.auth import CSRF_COOKIE, CSRF_HEADER, SESSION_COOKIE
from mitzmame.core import db as m
from mitzmame.reviewer.dataset import import_replay
from mitzmame.reviewer.llm import QueueConfig

DATA = Path(__file__).parent / "data"
PW = "correct-horse-7"
API = "/api/v1"


@pytest.fixture
def app(sf):
    with sf() as s:
        import_replay(s, DATA / "replay_sample.jsonl", "E0")
        a.create_user(s, "boss", "管理者", ["admin"], PW)
        a.create_user(s, "sagyo", "作業者A", ["annotator"], PW)
        a.create_user(s, "sagyo2", "作業者B", ["annotator"], PW)
        a.create_user(s, "kento", "検討者", ["reviewer"], PW)
    return create_app(sf, {}, QueueConfig(prompt="choose_v3", rule_version="第4版"))


def login(app, who: str, pw: str = PW) -> TestClient:
    c = TestClient(app)
    r = c.post(f"{API}/auth/login", json={"login_id": who, "password": pw})
    assert r.status_code == 200, r.text
    c.headers[CSRF_HEADER] = r.json()["csrf_token"]
    return c


def attempt(app, who: str, pw: str):
    return TestClient(app).post(f"{API}/auth/login", json={"login_id": who, "password": pw})


def undecided_flag(sf) -> str:
    """見本の疑義は判定済みなので、1件の判定を消して使う"""
    with sf() as s:
        f = s.scalars(select(m.Flag).order_by(m.Flag.item_key)).first()
        for d in s.scalars(select(m.Decision).where(m.Decision.flag_id == f.id)):
            s.delete(d)
        s.commit()
        return str(f.id)


def test_every_route_needs_login(app):
    """health とログインのほかは、ログインなしでは何も返さない（口を足したときの掛け忘れを見つける）"""
    c = TestClient(app)
    open_ = {f"{API}/health", f"{API}/auth/login", f"{API}/auth/local"}
    seen = 0
    for path, ops in c.get("/openapi.json").json()["paths"].items():
        for method in ops:
            url = re.sub(r"\{[^}]+\}", "00000000-0000-0000-0000-000000000000", path)
            if path not in open_:
                assert c.request(method, url, json={}).status_code == 401, (method, path)
                seen += 1
    assert seen >= 15


def test_admin_routes_need_admin(app):
    for who in ("sagyo", "kento"):
        c = login(app, who)
        for path, ops in c.get("/openapi.json").json()["paths"].items():
            if path.startswith(f"{API}/admin"):
                url = re.sub(r"\{[^}]+\}", "00000000-0000-0000-0000-000000000000", path)
                assert all(c.request(x, url, json={}).status_code == 403 for x in ops), path


def test_login_logout_and_cookies(app, sf):
    c = TestClient(app)
    r = c.post(f"{API}/auth/login", json={"login_id": " SAGYO ", "password": PW})  # 空白と大文字は無視
    cookies = r.headers.get_list("set-cookie")
    ses = next(x for x in cookies if x.startswith(SESSION_COOKIE))
    csrf = next(x for x in cookies if x.startswith(CSRF_COOKIE))
    assert "HttpOnly" in ses and "samesite=lax" in ses.lower() and "HttpOnly" not in csrf
    me = c.get(f"{API}/me")
    assert me.json()["display_name"] == "作業者A" and me.json()["can"] == ["annotator"]
    assert me.headers["cache-control"] == "no-store"
    token = c.cookies[SESSION_COOKIE]
    with sf() as s:  # トークンもパスワードも、そのままでは DB にない
        assert s.scalars(select(m.UserSession)).one().token_hash != token
        assert all(u.password_hash.startswith("$argon2id$") for u in s.scalars(select(m.AppUser)))
    c.headers[CSRF_HEADER] = me.json()["csrf_token"]
    assert c.post(f"{API}/auth/logout").status_code == 204
    # 控えておいた Cookie も、サーバー側で切れている
    assert TestClient(app, cookies={SESSION_COOKIE: token}).get(f"{API}/me").status_code == 401


def test_secure_cookie(sf, app):
    x = create_app(sf, {}, QueueConfig(), secure_cookie=True)
    assert all("Secure" in h for h in attempt(x, "sagyo", PW).headers.get_list("set-cookie"))
    x = create_app(sf, {}, QueueConfig(), auth=a.AuthConfig(secure_cookie=True))
    assert all("Secure" in h for h in attempt(x, "sagyo", PW).headers.get_list("set-cookie"))


def test_csrf_and_cross_site(app, sf):
    c = login(app, "sagyo")
    url = f"{API}/flags/{undecided_flag(sf)}/decisions"
    for bad in ("", "x"):
        assert c.post(url, json={"status": "hold"}, headers={CSRF_HEADER: bad}).status_code == 403
    assert c.post(url, json={"status": "hold"}, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    r = TestClient(app).post(f"{API}/auth/login", json={"login_id": "sagyo", "password": PW},
                             headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert c.post(url, json={"status": "hold"}, headers={"Sec-Fetch-Site": "same-origin"}).status_code == 201


def test_lock(app, sf):
    bad = [attempt(app, "sagyo", "wrong-password") for _ in range(5)]
    locked, unknown = attempt(app, "sagyo", PW), attempt(app, "nobody", PW)
    # 違う・ロック中・いない は、外から区別できない
    assert {(r.status_code, r.text) for r in [*bad, locked, unknown]} == {(401, bad[0].text)}
    assert attempt(app, "kento", PW).status_code == 200  # ほかの人には影響しない
    with sf() as s:
        s.execute(update(m.AppUser).where(m.AppUser.login_id == "sagyo").values(locked_until=m.now() - timedelta(seconds=1)))
        s.commit()
    assert attempt(app, "sagyo", PW).status_code == 200
    log = login(app, "boss").get(f"{API}/admin/audit").json()
    assert {"login", "login_failed", "account_lock"} <= {x["action"] for x in log}
    assert PW not in str(log) and "wrong-password" not in str(log) and "nobody" not in str(log)


def test_idle_timeout(app, sf):
    c = login(app, "sagyo")
    past = m.now() - timedelta(hours=1)
    with sf() as s:
        s.execute(update(m.UserSession).values(last_seen_at=past, expires_at=past + timedelta(hours=8)))
        s.commit()
    assert c.get(f"{API}/me").status_code == 200  # 使うと期限が延びる
    with sf() as s:
        assert a.utc(s.scalars(select(m.UserSession)).one().expires_at) > m.now() + timedelta(hours=7, minutes=59)
        s.execute(update(m.UserSession).values(expires_at=m.now() - timedelta(seconds=1)))
        s.commit()
    assert c.get(f"{API}/me").status_code == 401


def test_admin_manages_users(app):
    boss = login(app, "boss")
    r = boss.post(f"{API}/admin/users", json={"login_id": "shin", "display_name": "新人", "roles": ["annotator"]})
    assert r.status_code == 201
    uid, temp = r.json()["user"]["id"], r.json()["temporary_password"]
    assert boss.post(f"{API}/admin/users", json={"login_id": "Shin"}).status_code == 422       # 重なり
    assert boss.post(f"{API}/admin/users", json={"login_id": "x1", "roles": ["root"]}).status_code == 422
    c = login(app, "shin", temp)
    # 仮のパスワードのうちは、変更しかできない
    assert c.get(f"{API}/me").json()["must_change_password"] and c.get(f"{API}/datasets").status_code == 403
    other = login(app, "shin", temp)
    for new in ("short", "shin-password", "aaaaaaaaaaaa", temp):
        assert c.post(f"{API}/auth/password", json={"current": temp, "new": new}).status_code == 422
    assert c.post(f"{API}/auth/password", json={"current": "x", "new": PW}).status_code == 403
    assert c.post(f"{API}/auth/password", json={"current": temp, "new": PW}).status_code == 204
    assert c.get(f"{API}/datasets").status_code == 200 and other.get(f"{API}/me").status_code == 401
    # ロールの変更はすぐ効き、無効にするとログイン中でも切れる
    assert boss.patch(f"{API}/admin/users/{uid}", json={"roles": ["reviewer", "lexicographer"]}).status_code == 200
    assert c.get(f"{API}/me").json()["can"] == ["annotator", "lexicographer", "reviewer"]
    assert boss.post(f"{API}/admin/users/{uid}/reset-password").json()["temporary_password"] not in (temp, PW)
    assert c.get(f"{API}/me").status_code == 401 and attempt(app, "shin", PW).status_code == 401
    assert boss.patch(f"{API}/admin/users/{uid}", json={"active": False}).json()["active"] is False
    # 最後の管理者は外せない
    bid = boss.get(f"{API}/me").json()["id"]
    assert boss.patch(f"{API}/admin/users/{bid}", json={"active": False}).status_code == 422
    assert boss.patch(f"{API}/admin/users/{bid}", json={"roles": ["annotator"]}).status_code == 422


def test_decision_rules(app, sf):
    """確定した判定を変えられるのは検討者だけで、理由が要る。保留は、本人か検討者が判断する"""
    url = f"{API}/flags/{undecided_flag(sf)}/decisions"
    w1, w2, rev = login(app, "sagyo"), login(app, "sagyo2"), login(app, "kento")
    assert w1.post(url, json={"status": "hold"}).status_code == 201
    assert w2.post(url, json={"choice": 1}).status_code == 403
    r = w1.post(url, json={"choice": 1})
    assert r.status_code == 201 and (r.json()["user"], r.json()["user_name"]) == ("sagyo", "作業者A")
    for c in (w1, w2):
        assert c.post(url, json={"choice": 2, "memo": "違う"}).status_code == 403
        assert c.post(url, json={"status": "hold"}).status_code == 403
    assert rev.post(url, json={"choice": 2, "memo": " "}).status_code == 422
    assert rev.post(url, json={"choice": 2, "memo": "規程に合わせる"}).status_code == 201
    hist = rev.get(url.removesuffix("/decisions")).json()["decisions"]
    assert [(x["user"], x["choice"]) for x in hist] == [("sagyo", None), ("sagyo", 1), ("kento", 2)]
    with sf() as s:
        assert s.scalars(select(m.Decision).where(m.Decision.user == "kento")).one().user_id == a.find_user(s, "kento").id


def test_corpus_members(app, sf):
    fid = undecided_flag(sf)
    boss, w1, w2 = login(app, "boss"), login(app, "sagyo"), login(app, "sagyo2")
    corpus = boss.get(f"{API}/admin/corpora").json()[0]
    uid = w1.get(f"{API}/me").json()["id"]

    def sees(c):
        got = {c.get(f"{API}/datasets/E0/flags").status_code, c.get(f"{API}/flags/{fid}").status_code,
               c.get(f"{API}/flags/{fid}/recommendation").status_code}
        assert len(got) == 1 and (got == {200}) == bool(c.get(f"{API}/datasets").json())
        if got == {404}:
            assert c.post(f"{API}/flags/{fid}/decisions", json={"status": "hold"}).status_code == 404
            assert c.post(f"{API}/flags/{fid}/analyze", json={"models": ["x"]}).status_code == 404
        return got == {200}

    assert sees(w1) and sees(w2)                       # 担当を決めなければ全員
    url = f"{API}/admin/corpora/{corpus['id']}/members"
    assert boss.put(url, json={"user_ids": [uid]}).json()["members"] == [uid]
    assert sees(w1) and not sees(w2) and sees(boss)
    boss.put(url, json={"user_ids": []})
    with sf() as s:
        s.execute(update(m.Corpus).values(classification="restricted"))
        s.commit()
    assert not sees(w1) and sees(boss)                 # 持ち出し禁止は、担当を決めるまで管理者だけ
    boss.put(url, json={"user_ids": [uid]})
    assert sees(w1) and not sees(w2)
    boss.put(url, json={"user_ids": []})
    with sf() as s:                                    # 文書だけが持ち出し禁止でも同じ
        s.execute(update(m.Corpus).values(classification="internal"))
        s.execute(update(m.Document).values(classification="restricted"))
        s.commit()
    assert not sees(w1)


def test_single_user(app, sf):
    x = create_app(sf, {}, QueueConfig(), auth=a.AuthConfig(mode="single_user"))
    c = TestClient(x, base_url="http://127.0.0.1:8080", client=("127.0.0.1", 5000))
    assert c.get(f"{API}/datasets").status_code == 401
    r = c.post(f"{API}/auth/local")
    assert r.status_code == 200 and "admin" in r.json()["can"]
    assert c.get(f"{API}/datasets").status_code == 200
    assert c.post(f"{API}/auth/login", json={"login_id": "boss", "password": PW}).status_code == 404
    # ほかの機械から、または別の名前（DNS リバインディング）では使えない
    assert TestClient(x, base_url="http://127.0.0.1", client=("10.0.0.5", 1)).post(f"{API}/auth/local").status_code == 403
    assert TestClient(x, base_url="http://evil.example", client=("127.0.0.1", 1)).post(f"{API}/auth/local").status_code == 403
    # 通常のログインに戻すと、このセッションもユーザーも使えない
    token = c.cookies[SESSION_COOKIE]
    assert TestClient(app, cookies={SESSION_COOKIE: token}).get(f"{API}/me").status_code == 401
    assert attempt(app, "local", "!").status_code == 401
    assert TestClient(app).post(f"{API}/auth/local").status_code == 404


def test_config(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[auth]\nmode = "none"\n')
    with pytest.raises(ValueError):
        a.load_auth_config(p)
    assert a.load_auth_config(tmp_path / "nothing.toml").mode == "password"
    assert a.load_auth_config(Path(__file__).parent.parent / "configs/mitzmame.toml") == a.AuthConfig()


def test_cli(tmp_path):
    from mitzmame.cli import app as cli
    db = ["--db", f"sqlite:///{tmp_path}/u.sqlite"]
    run = CliRunner().invoke
    r = run(cli, ["user", "create", "boss", "--admin", *db], input=f"{PW}\n{PW}\n")
    assert r.exit_code == 0 and PW not in r.output
    assert run(cli, ["user", "create", "boss2", "--generate", "--role", "reviewer", *db]).exit_code == 0
    assert run(cli, ["user", "update", "boss", "--disable", *db]).exit_code != 0  # 最後の管理者
    assert run(cli, ["user", "update", "boss2", "--role", "admin", *db]).exit_code == 0
    assert run(cli, ["user", "update", "boss", "--disable", *db]).exit_code == 0
    out = run(cli, ["user", "list", *db]).output
    assert "boss2\tboss2\tadmin\t有効" in out and "無効" in out


def test_bundle_has_no_users(app, sf, tmp_path):
    """別の環境へ持ち出すバンドルに、ユーザー・パスワードのハッシュ・セッションを入れない"""
    from mitzmame.evaluation.bundle import make_bundle
    url = f"{API}/flags/{undecided_flag(sf)}/decisions"
    assert login(app, "sagyo").post(url, json={"choice": 1}).status_code == 201
    src = Path(sf.kw["bind"].url.database)
    with sf.kw["bind"].connect() as c:
        c.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)")
    out = tmp_path / "b.sqlite"
    make_bundle(src, out, "E0")
    raw = out.read_bytes()
    assert b"argon2" not in raw and "作業者A".encode() not in raw
    with m.session_factory(m.make_engine(f"sqlite:///{out}"))() as s:
        for t in (m.AppUser, m.UserSession, m.CorpusMember, m.AuditLog):
            assert s.scalars(select(t)).first() is None
        assert all(d.user_id is None for d in s.scalars(select(m.Decision)))
