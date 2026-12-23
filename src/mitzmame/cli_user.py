"""mitzmame user（ログインするユーザーの管理。最初の管理者はここで作る。docs/api.md）"""

from __future__ import annotations

from typing import Optional

import typer
from sqlalchemy import select

from . import auth as a
from .cli import DbOpt, _sf, app
from .core import db as m

user_app = typer.Typer(help="ログインするユーザーと、コーパスの担当", no_args_is_help=True)
app.add_typer(user_app, name="user")


def _get(s, login_id: str) -> m.AppUser:
    u = a.find_user(s, login_id)
    if u is None:
        raise typer.BadParameter(f"ユーザー {login_id} がいません")
    return u


@user_app.command("create")
def user_create(login_id: str, name: str = typer.Option("", help="画面に出す名前"),
                admin: bool = typer.Option(False, help="管理者にする"),
                role: list[str] = typer.Option([], help=f"ロール（{'・'.join(a.ROLES)}。繰り返し可。既定 annotator）"),
                generate: bool = typer.Option(False, help="仮のパスワードを作って表示する（最初のログインで変更を求める）"),
                db: Optional[str] = DbOpt) -> None:
    """ユーザーを作る（パスワードは画面に出さずに尋ねる）"""
    roles = list(role) + ([a.ADMIN] if admin else []) or [a.ANNOTATOR]
    pw = None if generate else typer.prompt("パスワード", hide_input=True, confirmation_prompt="もう一度")
    with _sf(db)() as s:
        try:
            u, temp = a.create_user(s, login_id, name, roles, pw)
        except a.UserError as e:
            raise typer.BadParameter(str(e))
        typer.echo(f"作りました：{u.login_id}（{', '.join(u.roles)}）" + (f"\n仮のパスワード：{temp}" if temp else ""))


@user_app.command("list")
def user_list(db: Optional[str] = DbOpt) -> None:
    """ユーザーの一覧"""
    with _sf(db)() as s:
        for u in s.scalars(select(m.AppUser).order_by(m.AppUser.login_id)):
            typer.echo(f"{u.login_id}\t{u.display_name}\t{','.join(u.roles)}\t{'有効' if u.active else '無効'}"
                       + ("\tロック中" if a._locked(u) else ""))


@user_app.command("update")
def user_update(login_id: str, name: Optional[str] = typer.Option(None),
                role: list[str] = typer.Option([], help="付け直すロール（繰り返し可。今のロールと入れ替える）"),
                active: Optional[bool] = typer.Option(None, "--enable/--disable", help="有効・無効にする"),
                db: Optional[str] = DbOpt) -> None:
    """名前・ロール・有効かどうかを変える"""
    with _sf(db)() as s:
        try:
            u = a.update_user(s, _get(s, login_id), display_name=name, roles=role or None, active=active)
        except a.UserError as e:
            raise typer.BadParameter(str(e))
        typer.echo(f"{u.login_id}：{', '.join(u.roles)}、{'有効' if u.active else '無効'}")


@user_app.command("reset-password")
def user_reset(login_id: str, db: Optional[str] = DbOpt) -> None:
    """仮のパスワードに替えて表示する（ロックも解く。最初のログインで変更を求める）"""
    with _sf(db)() as s:
        try:
            temp = a.reset_password(s, _get(s, login_id))
        except a.UserError as e:
            raise typer.BadParameter(str(e))
        typer.echo(f"仮のパスワード：{temp}")


@user_app.command("members")
def user_members(corpus: str, login_id: Optional[list[str]] = typer.Argument(None, help="担当者のログイン ID（すべて挙げる）"),
                 clear: bool = typer.Option(False, help="担当をなくす"), db: Optional[str] = DbOpt) -> None:
    """コーパスの担当者を決める・見る。担当を決めたコーパスは、担当者と管理者だけに見える"""
    with _sf(db)() as s:
        c = s.scalar(select(m.Corpus).where(m.Corpus.name == corpus))
        if c is None:
            raise typer.BadParameter(f"コーパス {corpus} がありません")
        if login_id or clear:
            a.set_members(s, c, [] if clear else [_get(s, x).id for x in login_id or []])
        names = list(s.scalars(select(m.AppUser.login_id).join(m.CorpusMember, m.CorpusMember.user_id == m.AppUser.id)
                               .where(m.CorpusMember.corpus_id == c.id).order_by(m.AppUser.login_id)))
        nobody = "なし（管理者だけに見える）" if c.classification == "restricted" else "なし（全員に見える）"
        typer.echo(f"{c.name}（{c.classification}）の担当：{', '.join(names) or nobody}")
