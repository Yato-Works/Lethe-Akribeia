"""Auth service against the PostgreSQL dialect.

The runtime has no live PostgreSQL in CI, so these tests exercise the SQL the
service emits and the row conversions it performs with a scripted connection.
The scripted rows use ``datetime`` objects and a JSON string for scopes, which is
what psycopg's ``dict_row`` returns for TIMESTAMP/TEXT columns. SQLite returns
strings for the same columns; the service must accept both.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime

from artificial_memory.auth.models import UserRole
from artificial_memory.auth.service import AuthService


class FakeCursor:
    def __init__(self, row=None, rows=None, rowcount: int = 1):
        self._row = row
        self._rows = rows or []
        self.rowcount = rowcount

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._rows


class FakeConnection:
    def __init__(self, store: FakePostgresStore):
        self.store = store

    def execute(self, query: str, params: tuple = ()):
        self.store.statements.append((query, params))
        if "RETURNING id" in query:
            return FakeCursor(row={"id": self.store.next_id})
        if query.lstrip().upper().startswith("SELECT"):
            if self.store.select_rows is not None:
                return FakeCursor(rows=self.store.select_rows)
            return FakeCursor(row=self.store.select_row)
        return FakeCursor()


class FakePostgresStore:
    dialect = "postgres"

    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple]] = []
        self.next_id = 1
        self.select_row = None
        self.select_rows = None

    @contextmanager
    def _transaction(self):
        yield FakeConnection(self)


def make_service() -> tuple[AuthService, FakePostgresStore]:
    store = FakePostgresStore()
    return AuthService(store, jwt_secret="test-secret"), store


def test_init_uses_postgres_ddl() -> None:
    _, store = make_service()

    ddl = [sql for sql, _ in store.statements if "CREATE TABLE" in sql]
    assert len(ddl) == 3
    assert any("users" in sql and "BIGSERIAL PRIMARY KEY" in sql for sql in ddl)
    assert any("api_keys" in sql and "BIGSERIAL PRIMARY KEY" in sql for sql in ddl)
    assert all("AUTOINCREMENT" not in sql for sql in ddl)


def test_create_user_uses_returning_and_pg_placeholders() -> None:
    service, store = make_service()
    store.next_id = 42

    user = service.create_user("alice", "alice@example.com", "pw")

    assert user.id == 42
    insert = [(sql, params) for sql, params in store.statements if "INSERT INTO users" in sql]
    assert insert
    sql, params = insert[-1]
    assert "RETURNING id" in sql
    assert "?" not in sql
    assert params[:3] == ("alice", "alice@example.com", user.hashed_password)


def test_get_user_accepts_postgres_datetimes() -> None:
    service, store = make_service()
    store.select_row = {
        "id": 7,
        "username": "alice",
        "email": "alice@example.com",
        "hashed_password": "hash",
        "role": "admin",
        "is_active": True,
        "created_at": datetime(2026, 1, 2, 3, 4, 5),
        "updated_at": datetime(2026, 1, 3, 4, 5, 6),
        "last_login": datetime(2026, 1, 4, 5, 6, 7),
    }

    user = service.get_user(7)

    assert user is not None
    assert user.role is UserRole.ADMIN
    assert user.created_at == datetime(2026, 1, 2, 3, 4, 5)
    assert user.last_login == datetime(2026, 1, 4, 5, 6, 7)


def test_first_admin_uses_boolean_predicate() -> None:
    service, store = make_service()
    store.select_row = {
        "id": 1,
        "username": "root",
        "email": "root@example.com",
        "hashed_password": "hash",
        "role": "admin",
        "is_active": True,
        "created_at": datetime(2026, 1, 1),
        "updated_at": datetime(2026, 1, 1),
        "last_login": None,
    }

    admin = service.first_admin()

    assert admin is not None and admin.id == 1
    query = next(sql for sql, _ in store.statements if "FROM users WHERE role" in sql)
    assert "is_active = TRUE" in query
    assert "?" not in query


def test_get_session_accepts_postgres_datetimes() -> None:
    service, store = make_service()
    store.select_row = {
        "id": "session-1",
        "user_id": 1,
        "token": "tok",
        "expires_at": datetime(2026, 2, 1),
        "created_at": datetime(2026, 1, 1),
        "ip_address": None,
        "user_agent": None,
    }

    session = service.get_session("tok")

    assert session is not None
    assert session.expires_at == datetime(2026, 2, 1)


def test_get_api_key_decodes_scopes_and_datetimes() -> None:
    service, store = make_service()
    store.select_row = {
        "id": 3,
        "user_id": 1,
        "name": "cli",
        "key_hash": "hash",
        "key_prefix": "am_abc",
        "scopes": '["read"]',
        "is_active": True,
        "expires_at": datetime(2026, 3, 1),
        "created_at": datetime(2026, 1, 1),
        "last_used": None,
    }

    key = service.get_api_key(3)

    assert key is not None
    assert key.scopes == ["read"]
    assert key.expires_at == datetime(2026, 3, 1)
