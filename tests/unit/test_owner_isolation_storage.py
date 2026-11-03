"""Owner-scoped storage for projects and topics.

Per-user isolation starts at the schema: a project name and a topic path are
unique *per owner*, not globally, so two authenticated users can each keep a
``default`` project or a ``Work`` topic. Rows with ``owner_id IS NULL`` keep
the old single-namespace behaviour for the CLI and unauthenticated local use.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from artificial_memory.core.models import Project, Topic
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore

LEGACY_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    display_name TEXT,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT 1
);

CREATE TABLE topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    parent_id INTEGER REFERENCES topics(id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_topics_project ON topics(project_id);
CREATE INDEX idx_topics_path ON topics(path);
CREATE INDEX idx_topics_parent ON topics(parent_id);

CREATE TABLE conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    title TEXT,
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    ended_at TIMESTAMP,
    message_count INTEGER DEFAULT 0,
    token_count INTEGER DEFAULT 0,
    metadata_json TEXT,
    status TEXT DEFAULT 'active'
);

CREATE TABLE memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    memory_type TEXT NOT NULL,
    content TEXT NOT NULL,
    resolution INTEGER NOT NULL DEFAULT 0,
    importance REAL DEFAULT 0.5,
    confidence REAL DEFAULT 0.9,
    status TEXT DEFAULT 'active',
    valid_from TIMESTAMP,
    valid_until TIMESTAMP,
    is_current BOOLEAN DEFAULT 1,
    source_conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
    source_message_id INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_accessed TIMESTAMP,
    access_count INTEGER DEFAULT 0
);

CREATE TABLE memory_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    resolution INTEGER NOT NULL,
    content TEXT NOT NULL,
    compression_ratio REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    source TEXT
);

CREATE VIEW current_project_state AS
    SELECT p.name AS project, t.path AS topic
    FROM topics t JOIN projects p ON t.project_id = p.id;
"""


@pytest.fixture()
def store(tmp_path: Path) -> SQLiteMemoryStore:
    s = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        yield s
    finally:
        s.close()


def test_same_project_name_allowed_for_different_owners(store: SQLiteMemoryStore) -> None:
    first = store.create_project(Project(name="default", owner_id=1))
    second = store.create_project(Project(name="default", owner_id=2))

    assert first.id != second.id
    assert store.get_project_by_name("default", owner_id=1).id == first.id
    assert store.get_project_by_name("default", owner_id=2).id == second.id


def test_same_topic_path_allowed_for_different_owners(store: SQLiteMemoryStore) -> None:
    project_a = store.create_project(Project(name="default", owner_id=1))
    project_b = store.create_project(Project(name="default", owner_id=2))

    topic_a = store.create_topic(
        Topic(project_id=project_a.id, name="Work", path="default/Work", owner_id=1)
    )
    topic_b = store.create_topic(
        Topic(project_id=project_b.id, name="Work", path="default/Work", owner_id=2)
    )

    assert topic_a.id != topic_b.id
    assert store.get_topic_by_path("default/Work", owner_id=1).id == topic_a.id
    assert store.get_topic_by_path("default/Work", owner_id=2).id == topic_b.id


def test_unowned_namespace_stays_unique(store: SQLiteMemoryStore) -> None:
    first = store.create_project(Project(name="default"))
    topic = store.create_topic(
        Topic(project_id=first.id, name="Work", path="default/Work")
    )

    with pytest.raises(sqlite3.IntegrityError):
        store.create_project(Project(name="default"))
    with pytest.raises(sqlite3.IntegrityError):
        store.create_topic(
            Topic(project_id=first.id, name="Work", path="default/Work")
        )

    assert topic.owner_id is None


def test_owner_filters_hide_other_owners(store: SQLiteMemoryStore) -> None:
    store.create_project(Project(name="alpha", owner_id=1))
    store.create_project(Project(name="beta", owner_id=2))

    assert [p.name for p in store.list_projects(owner_id=1)] == ["alpha"]
    assert [p.name for p in store.list_projects(owner_id=2)] == ["beta"]
    assert {p.name for p in store.list_projects()} == {"alpha", "beta"}


def _create_legacy_database(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(LEGACY_SCHEMA)
        conn.execute("INSERT INTO projects (name) VALUES ('default')")
        conn.execute(
            "INSERT INTO topics (project_id, name, path) VALUES (1, 'Work', 'default/Work')"
        )
        conn.execute("INSERT INTO conversations (topic_id, title) VALUES (1, 'legacy')")
        conn.execute(
            "INSERT INTO memories (topic_id, memory_type, content) VALUES (1, 'semantic', 'kept')"
        )
        conn.commit()
    finally:
        conn.close()


def test_legacy_database_is_migrated_in_place(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_legacy_database(db_path)

    store = SQLiteMemoryStore(db_path)
    try:
        project = store.get_project(1)
        topic = store.get_topic_by_path("default/Work")
        assert project is not None and project.owner_id is None
        assert topic is not None and topic.owner_id is None
        assert store.get_conversation(1).title == "legacy"
        assert [m.content for m in store.get_memories(topic.id)] == ["kept"]
        assert store._conn.execute("PRAGMA foreign_key_check").fetchall() == []

        # The old inline UNIQUE constraints are gone: the same name/path is
        # accepted once per owner, while the unowned scope stays unique.
        store.create_project(Project(name="default", owner_id=1))
        store.create_project(Project(name="default", owner_id=2))
        with pytest.raises(sqlite3.IntegrityError):
            store.create_project(Project(name="default"))

        views = {
            row["name"]
            for row in store._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view'"
            )
        }
        assert "current_project_state" in views
    finally:
        store.close()


def test_migration_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_legacy_database(db_path)

    first = SQLiteMemoryStore(db_path)
    first.create_project(Project(name="default", owner_id=1))
    first.close()

    second = SQLiteMemoryStore(db_path)
    try:
        assert second.get_project_by_name("default", owner_id=1) is not None
        assert second.get_topic_by_path("default/Work") is not None
        assert second._conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        second.close()
