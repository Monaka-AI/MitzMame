"""ログイン・ユーザー・権限（アーキテクチャ検討 4章）。Web の枠組みによらない部分

- パスワードは Argon2id。平文は保存も記録もしない
- セッションはサーバー側（user_session）。Cookie に渡すトークンは SHA-256 だけを保存する
- 続けて失敗したらロックする。ID がない・パスワードが違う・ロック中・無効は、外からは区別できない同じ答えにする
- ログイン、権限の変更、パスワードの再設定などは audit_log に残す

外部の認証基盤（LDAP・OIDC）を足すときは、authenticate を差し替える。
"""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import tomllib
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from .core import db as m

ANNOTATOR, REVIEWER, LEXICOGRAPHER, ADMIN = "annotator", "reviewer", "lexicographer", "admin"
ROLES = (ANNOTATOR, REVIEWER, LEXICOGRAPHER, ADMIN)
# 検討者・辞書担当は作業者の権限を含み、管理者はすべてを含む
IMPLIES = {ANNOTATOR: {ANNOTATOR}, REVIEWER: {REVIEWER, ANNOTATOR}, LEXICOGRAPHER: {LEXICOGRAPHER, ANNOTATOR},
           ADMIN: set(ROLES)}
MIN_PASSWORD, MAX_PASSWORD = 10, 128
NO_PASSWORD = "!"             # パスワードでログインできないユーザー（1人で使うとき）
LOCAL_USER = "local"
LOGIN_FAILED = "ログイン ID かパスワードが違うか、ロックされています"
_LOGIN_ID = re.compile(r"[a-z0-9][a-z0-9._-]{1,49}")


class AuthError(Exception):
    """ログインできない"""


class UserError(ValueError):
    """ユーザー管理の入力の誤り"""


@dataclass
class AuthConfig:
    """configs/mitzmame.toml の [auth]"""

    mode: str = "password"        # password|single_user（127.0.0.1 からだけ、1人で使う）
    idle_hours: float = 8         # 操作がなければ失効する時間
    max_failures: int = 5         # 続けて失敗したらロックする回数
    lock_minutes: int = 15
    secure_cookie: bool | None = None  # None：127.0.0.1 で待ち受けるときだけ Secure を外す。TLS のプロキシの後ろでは true

    def __post_init__(self) -> None:
        if self.mode not in ("password", "single_user"):
            raise ValueError(f"[auth] mode は password か single_user（{self.mode!r}）")
        if self.idle_hours <= 0 or self.max_failures < 1 or self.lock_minutes < 1:
            raise ValueError("[auth] idle_hours・max_failures・lock_minutes は正の数")


def load_auth_config(path: Path | str = "configs/mitzmame.toml") -> AuthConfig:
    if not Path(path).exists():
        return AuthConfig()
    with open(path, "rb") as f:
        return AuthConfig(**tomllib.load(f).get("auth", {}))


def utc(dt: datetime | None) -> datetime | None:
    """SQLite から読むと時間帯が落ちるので、UTC として扱う"""
    return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt


def audit(s: Session, action: str, user_id: uuid.UUID | None = None, ip: str | None = None, **detail: Any) -> None:
    s.add(m.AuditLog(action=action, user_id=user_id, ip=ip, detail=detail))


# ---------------------------------------------------------------- パスワード

# Argon2 は1回に 64MiB ほど使うので、同時に計算する数を抑える
_slots = threading.BoundedSemaphore(4)
_dummy: str | None = None


def hash_password(password: str) -> str:
    from argon2 import PasswordHasher
    with _slots:
        return PasswordHasher().hash(password)


def verify_password(stored: str, password: str) -> bool:
    from argon2 import PasswordHasher
    from argon2.exceptions import InvalidHashError, VerificationError
    if len(password) > MAX_PASSWORD:
        return False
    with _slots:
        try:
            return PasswordHasher().verify(stored, password)
        except (VerificationError, InvalidHashError):
            return False


def _burn(password: str) -> None:
    """ユーザーがないときも同じだけ計算し、かかる時間から ID の有無がわからないようにする"""
    global _dummy
    if _dummy is None:
        _dummy = hash_password(secrets.token_urlsafe(16))
    verify_password(_dummy, password)


def check_new_password(password: str, login_id: str) -> None:
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise UserError(f"パスワードは {MIN_PASSWORD}〜{MAX_PASSWORD} 文字")
    if login_id in password.lower() or len(set(password)) < 5:
        raise UserError("パスワードが簡単すぎます（ログイン ID を含めない、同じ文字ばかりにしない）")


# ---------------------------------------------------------------- 権限

def effective_roles(user: m.AppUser) -> set[str]:
    out: set[str] = set()
    for r in user.roles or []:
        out |= IMPLIES.get(r, set())
    return out


def has_role(user: m.AppUser, role: str) -> bool:
    return role in effective_roles(user)


def visible_corpora(s: Session, user: m.AppUser) -> set[uuid.UUID]:
    """見てよいコーパス。担当を決めたコーパスは担当者だけ、決めていなければ全員。
    ただし restricted（持ち出し禁止）は、担当を決めるまで管理者だけ"""
    rows = s.execute(select(m.Corpus.id, m.Corpus.classification)).all()
    if has_role(user, ADMIN):
        return {cid for cid, _ in rows}
    members: dict[uuid.UUID, set[uuid.UUID]] = {}
    for cid, uid in s.execute(select(m.CorpusMember.corpus_id, m.CorpusMember.user_id)):
        members.setdefault(cid, set()).add(uid)
    # 文書だけが restricted のコーパスも、同じ扱いにする
    strict = set(s.scalars(select(m.Document.corpus_id).where(m.Document.classification == "restricted").distinct()))
    out = set()
    for cid, cls in rows:
        if cid in members:
            if user.id in members[cid]:
                out.add(cid)
        elif cls != "restricted" and cid not in strict:
            out.add(cid)
    return out


# ---------------------------------------------------------------- ユーザー管理

def normalize_login_id(login_id: str) -> str:
    return unicodedata.normalize("NFKC", login_id).strip().lower()


def find_user(s: Session, login_id: str) -> m.AppUser | None:
    return s.scalar(select(m.AppUser).where(m.AppUser.login_id == normalize_login_id(login_id)))


def _roles(roles: Iterable[str]) -> list[str]:
    rs = set(roles)
    bad = rs - set(ROLES)
    if bad or not rs:
        raise UserError(f"ロールは {', '.join(ROLES)} から1つ以上（{sorted(bad) or 'なし'}）")
    return [r for r in ROLES if r in rs]


def create_user(s: Session, login_id: str, display_name: str, roles: Iterable[str], password: str | None = None,
                by: uuid.UUID | None = None, ip: str | None = None) -> tuple[m.AppUser, str | None]:
    """ユーザーを作る。password を省くと仮のパスワードを作って返し、最初のログインで変更を求める"""
    lid = normalize_login_id(login_id)
    if not _LOGIN_ID.fullmatch(lid) or lid == LOCAL_USER:
        raise UserError("ログイン ID は、英小文字・数字・._- の 2〜50 文字（local は使えない）")
    if find_user(s, lid):
        raise UserError(f"ログイン ID {lid} はすでにあります")
    temp = None
    if password is None:
        password = temp = secrets.token_urlsafe(12)
    else:
        check_new_password(password, lid)
    u = m.AppUser(login_id=lid, display_name=display_name.strip() or lid, roles=_roles(roles),
                  password_hash=hash_password(password), must_change_password=temp is not None)
    s.add(u)
    s.flush()
    audit(s, "user_create", by, ip, target=str(u.id), login_id=lid, roles=u.roles)
    s.commit()
    return u, temp


def _other_admins(s: Session, user: m.AppUser) -> int:
    return sum(1 for u in s.scalars(select(m.AppUser).where(m.AppUser.active.is_(True), m.AppUser.id != user.id,
                                                            m.AppUser.password_hash != NO_PASSWORD))
               if ADMIN in (u.roles or []))


def update_user(s: Session, user: m.AppUser, *, display_name: str | None = None, roles: Iterable[str] | None = None,
                active: bool | None = None, by: uuid.UUID | None = None, ip: str | None = None) -> m.AppUser:
    new_roles = _roles(roles) if roles is not None else list(user.roles)
    new_active = user.active if active is None else active
    if user.active and ADMIN in user.roles and not (new_active and ADMIN in new_roles) and not _other_admins(s, user):
        raise UserError("最後の管理者は、無効にしたり管理者から外したりできません")
    if display_name is not None:
        user.display_name = display_name.strip() or user.login_id
    if new_roles != list(user.roles):
        audit(s, "user_roles", by, ip, target=str(user.id), before=list(user.roles), after=new_roles)
        user.roles = new_roles
    if new_active != user.active:
        audit(s, "user_enable" if new_active else "user_disable", by, ip, target=str(user.id))
        user.active = new_active
        if not new_active:
            revoke_sessions(s, user)
    s.commit()
    return user


def reset_password(s: Session, user: m.AppUser, by: uuid.UUID | None = None, ip: str | None = None) -> str:
    """仮のパスワードに替えて返す。ログイン中のセッションは切り、次のログインで変更を求める"""
    if user.password_hash == NO_PASSWORD:
        raise UserError("このユーザーはパスワードを使いません")
    temp = secrets.token_urlsafe(12)
    user.password_hash, user.must_change_password = hash_password(temp), True
    user.failed_count, user.locked_until = 0, None
    revoke_sessions(s, user)
    audit(s, "password_reset", by, ip, target=str(user.id))
    s.commit()
    return temp


def set_members(s: Session, corpus: m.Corpus, user_ids: Iterable[uuid.UUID], by: uuid.UUID | None = None,
                ip: str | None = None) -> None:
    ids = set(user_ids)
    known = set(s.scalars(select(m.AppUser.id).where(m.AppUser.id.in_(ids)))) if ids else set()
    if ids - known:
        raise UserError("いないユーザーが入っています")
    before = set(s.scalars(select(m.CorpusMember.user_id).where(m.CorpusMember.corpus_id == corpus.id)))
    s.execute(delete(m.CorpusMember).where(m.CorpusMember.corpus_id == corpus.id))
    s.add_all(m.CorpusMember(corpus_id=corpus.id, user_id=i) for i in ids)
    audit(s, "corpus_members", by, ip, corpus=corpus.name, added=sorted(map(str, ids - before)),
          removed=sorted(map(str, before - ids)))
    s.commit()


# ---------------------------------------------------------------- ログイン

def _fail(s: Session, user: m.AppUser, cfg: AuthConfig, ip: str | None, action: str) -> None:
    # 同時に来た失敗も数え落とさないように、DB の側で足す
    s.execute(update(m.AppUser).where(m.AppUser.id == user.id).values(failed_count=m.AppUser.failed_count + 1))
    s.flush()
    s.refresh(user)
    audit(s, action, user.id, ip)
    if user.failed_count >= cfg.max_failures:
        user.locked_until, user.failed_count = m.now() + timedelta(minutes=cfg.lock_minutes), 0
        audit(s, "account_lock", user.id, ip, minutes=cfg.lock_minutes)
    s.commit()


def _locked(user: m.AppUser) -> bool:
    return user.locked_until is not None and utc(user.locked_until) > m.now()


def authenticate(s: Session, login_id: str, password: str, cfg: AuthConfig, ip: str | None = None) -> m.AppUser:
    user = find_user(s, login_id)
    if user is None:
        _burn(password)
        # 打ち間違えてパスワードを ID の欄に入れることがあるので、入力された ID は残さない
        audit(s, "login_failed", None, ip, reason="unknown_id")
        s.commit()
        raise AuthError(LOGIN_FAILED)
    if _locked(user):
        _burn(password)
        audit(s, "login_failed", user.id, ip, reason="locked")
        s.commit()
        raise AuthError(LOGIN_FAILED)
    if not verify_password(user.password_hash, password) or not user.active:
        _fail(s, user, cfg, ip, "login_failed")
        raise AuthError(LOGIN_FAILED)
    s.refresh(user)
    if _locked(user):  # 確かめている間に、並んだ要求の失敗でロックされた
        raise AuthError(LOGIN_FAILED)
    user.failed_count, user.locked_until = 0, None
    audit(s, "login", user.id, ip)
    s.commit()
    return user


def change_password(s: Session, user: m.AppUser, current: str, new: str, cfg: AuthConfig, ip: str | None = None,
                    keep: uuid.UUID | None = None) -> None:
    """本人のパスワード変更。keep のセッションだけ残し、ほかは切る"""
    if _locked(user) or not verify_password(user.password_hash, current):
        if not _locked(user):
            _fail(s, user, cfg, ip, "password_change_failed")
        raise AuthError("今のパスワードが違うか、ロックされています")
    if new == current:
        raise UserError("今と違うパスワードにしてください")
    check_new_password(new, user.login_id)
    user.password_hash, user.must_change_password, user.failed_count = hash_password(new), False, 0
    revoke_sessions(s, user, keep)
    audit(s, "password_change", user.id, ip)
    s.commit()


def local_user(s: Session, ip: str | None = None) -> m.AppUser:
    """1人で使うとき（single_user）のユーザー。パスワードではログインできない"""
    u = find_user(s, LOCAL_USER)
    if u is None:
        u = m.AppUser(login_id=LOCAL_USER, display_name="この PC の利用者", roles=[ADMIN], password_hash=NO_PASSWORD)
        s.add(u)
        s.flush()
    audit(s, "login", u.id, ip, mode="single_user")
    s.commit()
    return u


# ---------------------------------------------------------------- セッション

def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(s: Session, user: m.AppUser, cfg: AuthConfig) -> tuple[str, m.UserSession]:
    t = m.now()
    s.execute(delete(m.UserSession).where(m.UserSession.expires_at < t))
    token = secrets.token_urlsafe(32)
    ses = m.UserSession(user_id=user.id, token_hash=_digest(token), csrf_token=secrets.token_urlsafe(32),
                        last_seen_at=t, expires_at=t + timedelta(hours=cfg.idle_hours))
    s.add(ses)
    s.commit()
    return token, ses


def resume_session(s: Session, token: str | None, cfg: AuthConfig) -> tuple[m.AppUser, m.UserSession] | None:
    """Cookie のトークンからユーザーを引き、期限を延ばす。期限切れ・無効なユーザーなら None"""
    if not token:
        return None
    ses = s.scalar(select(m.UserSession).where(m.UserSession.token_hash == _digest(token)))
    t = m.now()
    if ses is None or utc(ses.expires_at) <= t:
        return None
    user = s.get(m.AppUser, ses.user_id)
    if user is None or not user.active or (user.password_hash == NO_PASSWORD) != (cfg.mode == "single_user"):
        return None
    if t - utc(ses.last_seen_at) > timedelta(minutes=1):  # 要求のたびに書き込まない
        s.execute(update(m.UserSession).where(m.UserSession.id == ses.id)
                  .values(last_seen_at=t, expires_at=t + timedelta(hours=cfg.idle_hours)))
        s.commit()
    return user, ses


def end_session(s: Session, ses: m.UserSession, ip: str | None = None) -> None:
    audit(s, "logout", ses.user_id, ip)
    s.execute(delete(m.UserSession).where(m.UserSession.id == ses.id))
    s.commit()


def revoke_sessions(s: Session, user: m.AppUser, keep: uuid.UUID | None = None) -> None:
    q = delete(m.UserSession).where(m.UserSession.user_id == user.id)
    s.execute(q.where(m.UserSession.id != keep) if keep else q)
