"""API のログイン・CSRF・権限と、ユーザー管理の口（docs/api.md）

- Cookie：mitzmame_session（HttpOnly）と mitzmame_csrf（画面の JavaScript が読む）。どちらも SameSite=Lax
- 状態を変える要求（GET・HEAD・OPTIONS 以外）は、mitzmame_csrf の値を X-CSRF-Token ヘッダーに入れる。
  Cookie との一致ではなく、サーバー側のセッションに持つ値と比べる
- 仮のパスワードのままのユーザーは、パスワードの変更とログアウトしかできない

注意：FastAPI が関数の中の型を読めるように、このモジュールでは from __future__ import annotations を使わない
"""

import hmac
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import auth as a
from ..core import db as m

SESSION_COOKIE, CSRF_COOKIE, CSRF_HEADER = "mitzmame_session", "mitzmame_csrf", "X-CSRF-Token"
SAFE = ("GET", "HEAD", "OPTIONS")
LOOPBACK = ("127.0.0.1", "::1", "localhost")


@dataclass
class Principal:
    """要求を出しているユーザー"""

    user: m.AppUser
    session: m.UserSession

    @property
    def id(self) -> uuid.UUID:
        return self.user.id

    def can(self, role: str) -> bool:
        return a.has_role(self.user, role)


class LoginIn(BaseModel):
    login_id: str = Field(max_length=200)
    password: str = Field(max_length=1000)


class PasswordIn(BaseModel):
    current: str = Field(max_length=1000)
    new: str = Field(max_length=1000)


class MeOut(BaseModel):
    id: str
    login_id: str
    display_name: str
    roles: list[str]
    can: list[str] = Field(description="ロールから決まる権限（含まれるものも展開したもの）。画面のボタンの出し分けに使う")
    must_change_password: bool
    csrf_token: str
    auth: str = Field(description="password か single_user")


class UserOut(BaseModel):
    id: str
    login_id: str
    display_name: str
    roles: list[str]
    active: bool
    must_change_password: bool
    locked: bool
    created_at: str


class UserIn(BaseModel):
    login_id: str
    display_name: str = ""
    roles: list[str] = [a.ANNOTATOR]


class UserPatch(BaseModel):
    display_name: str | None = None
    roles: list[str] | None = None
    active: bool | None = None


class UserCreated(BaseModel):
    user: UserOut
    temporary_password: str = Field(description="仮のパスワード。この応答でだけ返す。最初のログインで変更を求める")


class CorpusOut(BaseModel):
    id: str
    name: str
    classification: str
    members: list[str] = Field(description="担当者のユーザー ID。空なら全員が見られる（restricted は管理者だけ）")


class MembersIn(BaseModel):
    user_ids: list[uuid.UUID]


class AuditOut(BaseModel):
    at: str
    action: str
    user: str | None
    ip: str | None
    detail: dict[str, Any]


def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def _user_out(u: m.AppUser) -> UserOut:
    return UserOut(id=str(u.id), login_id=u.login_id, display_name=u.display_name, roles=list(u.roles), active=u.active,
                   must_change_password=u.must_change_password, locked=a._locked(u), created_at=u.created_at.isoformat())


def same_site(request: Request) -> None:
    """ほかのサイトのページから来た、状態を変える要求を断る（ログインにはまだ CSRF トークンがないため）"""
    if request.method not in SAFE and request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        raise HTTPException(403, "ほかのサイトからの要求は受け付けません")


class Auth:
    """create_app が使う依存（session・user・role）と、ルーター"""

    def __init__(self, cfg: a.AuthConfig, db: Callable, secure: bool = False) -> None:
        self.cfg, self.db = cfg, db
        self.secure = cfg.secure_cookie if cfg.secure_cookie is not None else secure

        def session(request: Request, s: Annotated[Session, Depends(db)]) -> Principal:
            same_site(request)
            if cfg.mode == "single_user":
                self._only_local(request)
            got = a.resume_session(s, request.cookies.get(SESSION_COOKIE), cfg)
            if got is None:
                raise HTTPException(401, "ログインしてください")
            if request.method not in SAFE:
                sent = request.headers.get(CSRF_HEADER, "")
                if not hmac.compare_digest(sent.encode(), got[1].csrf_token.encode()):
                    raise HTTPException(403, f"CSRF トークンがないか、違います（{CSRF_HEADER} ヘッダー）")
            return Principal(*got)

        def user(p: Annotated[Principal, Depends(session)]) -> Principal:
            if p.user.must_change_password:
                raise HTTPException(403, "先にパスワードを変更してください")
            return p

        self.session, self.user = session, user

    def role(self, role: str) -> Callable:
        def check(p: Annotated[Principal, Depends(self.user)]) -> Principal:
            if not p.can(role):
                raise HTTPException(403, f"権限がありません（{role} が要ります）")
            return p
        return check

    def _only_local(self, request: Request) -> None:
        # Host も見る：よそのドメインを 127.0.0.1 に向けたページ（DNS リバインディング）から読まれないように
        if client_ip(request) not in LOOPBACK or request.url.hostname not in LOOPBACK:
            raise HTTPException(403, "single_user は、この PC の中（127.0.0.1）からだけ使えます")

    def _open(self, s: Session, request: Request, response: Response, user: m.AppUser) -> MeOut:
        old = a.resume_session(s, request.cookies.get(SESSION_COOKIE), self.cfg)
        if old:
            s.delete(old[1])
        token, ses = a.start_session(s, user, self.cfg)
        kw: dict[str, Any] = {"secure": self.secure, "samesite": "lax", "path": "/"}
        response.set_cookie(SESSION_COOKIE, token, httponly=True, **kw)
        response.set_cookie(CSRF_COOKIE, ses.csrf_token, httponly=False, **kw)
        return self._me(Principal(user, ses))

    def _me(self, p: Principal) -> MeOut:
        u = p.user
        return MeOut(id=str(u.id), login_id=u.login_id, display_name=u.display_name, roles=list(u.roles),
                     can=sorted(a.effective_roles(u)), must_change_password=u.must_change_password,
                     csrf_token=p.session.csrf_token, auth=self.cfg.mode)

    def routers(self) -> list[APIRouter]:
        return [self._login_router(), self._admin_router()]

    def _login_router(self) -> APIRouter:
        r = APIRouter(prefix="/api/v1", tags=["ログイン"])
        S = Annotated[Session, Depends(self.db)]
        P = Annotated[Principal, Depends(self.session)]

        @r.post("/auth/login", response_model=MeOut, dependencies=[Depends(same_site)])
        def login(s: S, request: Request, response: Response, body: LoginIn) -> MeOut:
            if self.cfg.mode != "password":
                raise HTTPException(404, "single_user では /auth/local を使います")
            try:
                user = a.authenticate(s, body.login_id, body.password, self.cfg, client_ip(request))
            except a.AuthError as e:
                raise HTTPException(401, str(e))
            return self._open(s, request, response, user)

        @r.post("/auth/local", response_model=MeOut, dependencies=[Depends(same_site)])
        def local(s: S, request: Request, response: Response) -> MeOut:
            """1人で使うとき（auth.mode = "single_user"）のログイン"""
            if self.cfg.mode != "single_user":
                raise HTTPException(404, "ログイン ID とパスワードでログインしてください")
            self._only_local(request)
            return self._open(s, request, response, a.local_user(s, client_ip(request)))

        @r.post("/auth/logout", status_code=204)
        def logout(s: S, p: P, request: Request, response: Response) -> None:
            a.end_session(s, p.session, client_ip(request))
            response.delete_cookie(SESSION_COOKIE, path="/")
            response.delete_cookie(CSRF_COOKIE, path="/")

        @r.post("/auth/password", status_code=204)
        def password(s: S, p: P, request: Request, body: PasswordIn) -> None:
            try:
                a.change_password(s, p.user, body.current, body.new, self.cfg, client_ip(request), keep=p.session.id)
            except a.AuthError as e:
                raise HTTPException(403, str(e))
            except a.UserError as e:
                raise HTTPException(422, str(e))

        @r.get("/me", response_model=MeOut)
        def me(p: P) -> MeOut:
            return self._me(p)

        return r

    def _admin_router(self) -> APIRouter:
        admin = self.role(a.ADMIN)
        r = APIRouter(prefix="/api/v1/admin", tags=["管理"], dependencies=[Depends(admin)])
        S = Annotated[Session, Depends(self.db)]
        P = Annotated[Principal, Depends(admin)]

        def get(s: Session, model: type, key: uuid.UUID, what: str):
            x = s.get(model, key)
            if x is None:
                raise HTTPException(404, f"{what}がありません")
            return x

        @r.get("/users", response_model=list[UserOut])
        def users(s: S) -> list[UserOut]:
            return [_user_out(u) for u in s.scalars(select(m.AppUser).order_by(m.AppUser.login_id))]

        @r.post("/users", response_model=UserCreated, status_code=201)
        def create(s: S, p: P, request: Request, body: UserIn) -> UserCreated:
            try:
                u, temp = a.create_user(s, body.login_id, body.display_name, body.roles, by=p.id, ip=client_ip(request))
            except a.UserError as e:
                raise HTTPException(422, str(e))
            return UserCreated(user=_user_out(u), temporary_password=temp or "")

        @r.patch("/users/{user_id}", response_model=UserOut)
        def patch(s: S, p: P, request: Request, user_id: uuid.UUID, body: UserPatch) -> UserOut:
            try:
                return _user_out(a.update_user(s, get(s, m.AppUser, user_id, "ユーザー"), display_name=body.display_name,
                                               roles=body.roles, active=body.active, by=p.id, ip=client_ip(request)))
            except a.UserError as e:
                raise HTTPException(422, str(e))

        @r.post("/users/{user_id}/reset-password", response_model=UserCreated)
        def reset(s: S, p: P, request: Request, user_id: uuid.UUID) -> UserCreated:
            u = get(s, m.AppUser, user_id, "ユーザー")
            try:
                temp = a.reset_password(s, u, by=p.id, ip=client_ip(request))
            except a.UserError as e:
                raise HTTPException(422, str(e))
            return UserCreated(user=_user_out(u), temporary_password=temp)

        def corpus_out(s: Session, c: m.Corpus) -> CorpusOut:
            ids = s.scalars(select(m.CorpusMember.user_id).where(m.CorpusMember.corpus_id == c.id))
            return CorpusOut(id=str(c.id), name=c.name, classification=c.classification, members=sorted(map(str, ids)))

        @r.get("/corpora", response_model=list[CorpusOut])
        def corpora(s: S) -> list[CorpusOut]:
            return [corpus_out(s, c) for c in s.scalars(select(m.Corpus).order_by(m.Corpus.name)).all()]

        @r.put("/corpora/{corpus_id}/members", response_model=CorpusOut)
        def members(s: S, p: P, request: Request, corpus_id: uuid.UUID, body: MembersIn) -> CorpusOut:
            c = get(s, m.Corpus, corpus_id, "コーパス")
            try:
                a.set_members(s, c, body.user_ids, by=p.id, ip=client_ip(request))
            except a.UserError as e:
                raise HTTPException(422, str(e))
            return corpus_out(s, c)

        @r.get("/audit", response_model=list[AuditOut])
        def audit_log(s: S, action: str | None = None, offset: Annotated[int, Query(ge=0)] = 0,
                      limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[AuditOut]:
            q = select(m.AuditLog, m.AppUser.login_id).outerjoin(m.AppUser, m.AuditLog.user_id == m.AppUser.id)
            if action:
                q = q.where(m.AuditLog.action == action)
            q = q.order_by(m.AuditLog.at.desc(), m.AuditLog.id.desc()).offset(offset).limit(limit)
            return [AuditOut(at=x.at.isoformat(), action=x.action, user=lid, ip=x.ip, detail=x.detail)
                    for x, lid in s.execute(q)]

        return r
