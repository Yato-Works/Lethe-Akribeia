"""The vector query must scope by owner before applying LIMIT.

The API filters results again, but post-filtering alone under-fills ``k`` and
lets another owner's rows influence ranking. These tests pin the SQL that the
PostgreSQL store emits. They run against a scripted cursor, so they do not prove
the query against a live server; the opt-in PostgreSQL suite covers the schema.
"""

from __future__ import annotations

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("pgvector")

from artificial_memory.storage.postgres_store import (  # noqa: E402
    PostgresMemoryStore,
)


class _Cursor:
    def __init__(self, rows: list | None = None) -> None:
        self._rows = rows or []

    def fetchall(self) -> list:
        return self._rows


class _Recorder:
    """Minimal stand-in for a PostgresMemoryStore bound to a scripted cursor."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple]] = []

    def _execute(self, query: str, params: tuple = ()) -> _Cursor:
        self.statements.append((query, params))
        return _Cursor()


def _store() -> tuple[PostgresMemoryStore, _Recorder]:
    recorder = _Recorder()
    # Skip __init__: it would open a real connection pool and run DDL.
    store = object.__new__(PostgresMemoryStore)
    store._execute = recorder._execute  # type: ignore[method-assign]
    return store, recorder


def test_vector_search_without_owner_keeps_the_legacy_query() -> None:
    store, recorder = _store()

    assert store.vector_search([0.1, 0.2], k=7) == []

    query, params = recorder.statements[-1]
    assert "topics" not in query
    assert "owner_id" not in query
    # embedding (select), embedding (distance), threshold, limit
    assert params == ([0.1, 0.2], [0.1, 0.2], 0.0, 7)


def test_vector_search_scopes_to_owner_before_limit() -> None:
    store, recorder = _store()

    assert store.vector_search([0.1, 0.2], k=7, owner_id=42) == []

    query, params = recorder.statements[-1]
    owner_clause = "AND m.topic_id IN (SELECT id FROM topics WHERE owner_id = %s)"
    assert owner_clause in query
    # The owner predicate and LIMIT must be ordered so LIMIT applies after the
    # namespace filter.
    assert query.index(owner_clause) < query.index("ORDER BY similarity DESC LIMIT")
    assert params == ([0.1, 0.2], [0.1, 0.2], 0.0, 42, 7)


def test_vector_search_combines_topic_type_and_owner_filters() -> None:
    store, recorder = _store()

    store.vector_search(
        [0.5], topic_id=3, memory_type="semantic", k=5, threshold=0.25, owner_id=9
    )

    query, params = recorder.statements[-1]
    assert query.index("m.topic_id = %s") < query.index(
        "AND m.topic_id IN (SELECT id FROM topics WHERE owner_id = %s)"
    )
    assert "m.memory_type = %s" in query
    assert params == ([0.5], [0.5], 0.25, 3, "semantic", 9, 5)
