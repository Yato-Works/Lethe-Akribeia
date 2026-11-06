"""Opt-in live PostgreSQL checks for auth and owner isolation.

The rest of the PostgreSQL surface is covered by scripted-SQL unit tests.
These tests actually execute the dialect-specific DDL/DML against a real
server, which is where placeholder, ``RETURNING``, boolean and timestamp
differences show up.

They are skipped unless:

* ``psycopg``, ``psycopg_pool`` and ``pgvector`` are installed, and
* ``LETHE_POSTGRES_TEST_DSN`` points at a disposable PostgreSQL database.

Each test creates a throwaway schema and drops it afterwards, so the DSN is
never touched outside that schema.
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")
pytest.importorskip("pgvector")

from psycopg.errors import UniqueViolation  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
from psycopg_pool import ConnectionPool  # noqa: E402

from artificial_memory.auth.models import UserRole  # noqa: E402
from artificial_memory.auth.service import AuthService  # noqa: E402
from artificial_memory.core.models import Project, Topic  # noqa: E402
from artificial_memory.storage.postgres_config import PostgresConfig  # noqa: E402
from artificial_memory.storage.postgres_store import PostgresMemoryStore  # noqa: E402

DSN = os.environ.get("LETHE_POSTGRES_TEST_DSN", "")

pytestmark = pytest.mark.skipif(
    not DSN,
    reason="set LETHE_POSTGRES_TEST_DSN to run live PostgreSQL tests",
)


class _LiveAuthStore:
    """Minimal store surface used by :class:`AuthService`."""

    dialect = "postgres"

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @contextmanager
    def _transaction(self):
        with self._pool.connection() as conn:
            with conn.transaction():
                yield conn


def _postgres_store(pool: ConnectionPool) -> PostgresMemoryStore:
    """A store whose project/topic methods use ``pool``.

    ``PostgresMemoryStore.__init__`` applies the full schema, which requires
    the ``vector`` extension. These tests only need the project/topic tables,
    so they install those explicitly and bypass the constructor.
    """
    store = object.__new__(PostgresMemoryStore)
    store._pool = pool
    store.config = PostgresConfig.from_url(DSN)
    return store


@pytest.fixture()
def live_db():
    schema = f"lethe_live_{uuid.uuid4().hex[:12]}"
    admin = ConnectionPool(
        DSN,
        min_size=1,
        max_size=2,
        kwargs={"autocommit": True},
        open=True,
    )
    admin.wait()
    with admin.connection() as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')

    pool = ConnectionPool(
        DSN,
        min_size=1,
        max_size=4,
        kwargs={"row_factory": dict_row, "options": f"-c search_path={schema}"},
        open=True,
    )
    pool.wait()
    try:
        yield SimpleNamespace(pool=pool)
    finally:
        pool.close()
        with admin.connection() as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        admin.close()


def test_auth_service_roundtrip_on_live_postgres(live_db) -> None:
    auth = AuthService(_LiveAuthStore(live_db.pool), jwt_secret="live-secret")

    assert auth.first_admin() is None

    alice = auth.create_user("alice", "alice@example.com", "pw")
    assert alice.id is not None and alice.id > 0
    assert alice.role is UserRole.USER
    assert auth.get_user(alice.id).username == "alice"
    assert auth.get_user_by_username("alice").id == alice.id
    assert auth.get_user_by_email("alice@example.com").id == alice.id

    assert auth.authenticate("alice", "wrong") is None
    logged_in = auth.authenticate("alice", "pw")
    assert logged_in is not None and logged_in.id == alice.id
    assert auth.get_user(alice.id).last_login is not None

    session = auth.create_session(alice.id, ip="127.0.0.1", user_agent="live")
    assert auth.get_session(session.token).user_id == alice.id
    assert auth.validate_session(session.token).id == session.id
    assert auth.revoke_session(session.token) is True
    assert auth.validate_session(session.token) is None

    key, raw_key = auth.create_api_key(alice.id, "live-key", scopes=["read"])
    assert auth.get_api_key(key.id).name == "live-key"
    validated = auth.validate_api_key(raw_key)
    assert validated is not None and validated.id == key.id
    assert auth.list_user_api_keys(alice.id)[0].last_used is not None
    assert auth.revoke_api_key(key.id) is True
    assert auth.validate_api_key(raw_key) is None

    bob = auth.create_user("bob", "bob@example.com", "pw")
    admin = auth.create_user("root", "root@example.com", "pw", UserRole.ADMIN)
    first = auth.first_admin()
    assert first is not None and first.id == admin.id

    bob.email = "bob2@example.com"
    auth.update_user(bob)
    assert auth.get_user(bob.id).email == "bob2@example.com"

    auth.create_session(bob.id)
    assert auth.revoke_user_sessions(bob.id) == 1

    carol = auth.create_user("carol", "carol@example.com", "pw")
    assert auth.delete_user(carol.id) is True
    assert auth.get_user(carol.id) is None


def test_owner_scoped_projects_and_topics_on_live_postgres(live_db) -> None:
    store = _postgres_store(live_db.pool)

    # Start from the pre-isolation schema so _migrate_schema is exercised.
    with store._transaction() as conn:
        conn.execute(
            """CREATE TABLE projects (
                id BIGSERIAL PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                display_name TEXT,
                description TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW(),
                is_active BOOLEAN DEFAULT TRUE
            )"""
        )
        conn.execute(
            """CREATE TABLE topics (
                id BIGSERIAL PRIMARY KEY,
                project_id BIGINT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                parent_id BIGINT REFERENCES topics(id) ON DELETE SET NULL,
                name TEXT NOT NULL,
                path TEXT NOT NULL UNIQUE,
                description TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            )"""
        )

    store._migrate_schema()

    unowned_project = store.create_project(Project(name="shared"))
    alice_project = store.create_project(Project(name="shared", owner_id=1))
    bob_project = store.create_project(Project(name="shared", owner_id=2))
    assert len({unowned_project.id, alice_project.id, bob_project.id}) == 3

    with pytest.raises(UniqueViolation):
        store.create_project(Project(name="shared", owner_id=1))

    assert [p.id for p in store.list_projects(owner_id=1)] == [alice_project.id]
    assert [p.id for p in store.list_projects(owner_id=2)] == [bob_project.id]
    assert {p.id for p in store.list_projects()} == {
        unowned_project.id,
        alice_project.id,
        bob_project.id,
    }

    # owner_id=None is "any owner", and unowned rows win ties.
    assert store.get_project_by_name("shared").id == unowned_project.id
    assert store.get_project_by_name("shared", owner_id=1).id == alice_project.id
    assert store.get_project(alice_project.id, owner_id=2) is None

    unowned_topic = store.create_topic(
        Topic(project_id=unowned_project.id, name="Work", path="Work")
    )
    alice_topic = store.create_topic(
        Topic(
            project_id=alice_project.id,
            owner_id=1,
            name="Work",
            path="Work",
        )
    )
    bob_topic = store.create_topic(
        Topic(
            project_id=bob_project.id,
            owner_id=2,
            name="Work",
            path="Work",
        )
    )

    with pytest.raises(UniqueViolation):
        store.create_topic(
            Topic(project_id=alice_project.id, owner_id=1, name="Work", path="Work")
        )

    assert [t.id for t in store.list_topics(owner_id=1)] == [alice_topic.id]
    assert store.get_topic_by_path("Work").id == unowned_topic.id
    assert store.get_topic_by_path("Work", owner_id=2).id == bob_topic.id
    assert store.get_topic(alice_topic.id, owner_id=2) is None

    # The "shared"/"Work" legacy rows conflict with owner 1 and stay unowned.
    conflict = store.claim_unowned_projects_and_topics(1)
    assert conflict.projects_claimed == 0
    assert conflict.topics_claimed == 0
    assert conflict.projects_skipped == 1
    assert conflict.topics_skipped == 1
    assert store.get_project(unowned_project.id).owner_id is None
    assert store.get_topic(unowned_topic.id).owner_id is None

    # Non-conflicting legacy rows are adopted by the admin.
    legacy_project = store.create_project(Project(name="legacy-project"))
    legacy_topic = store.create_topic(
        Topic(
            project_id=legacy_project.id,
            name="Notes",
            path="legacy-project/Notes",
        )
    )
    adopted = store.claim_unowned_projects_and_topics(1)
    assert adopted.projects_claimed == 1
    assert adopted.topics_claimed == 1
    assert adopted.projects_skipped == 1
    assert adopted.topics_skipped == 1
    assert store.get_project(legacy_project.id).owner_id == 1
    assert store.get_topic(legacy_topic.id).owner_id == 1
