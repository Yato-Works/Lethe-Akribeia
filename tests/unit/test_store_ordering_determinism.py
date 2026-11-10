"""Deterministic ordering for paged memory reads.

``touch()`` stamps every memory selected by one recall with ``datetime.now()``.
On coarse clocks (Windows ~1ms) a whole recall batch shares one timestamp, so
``ORDER BY updated_at DESC`` alone returns that tie group in an unspecified
order.  Paged reads then disagree between processes and borderline budget
allocations flip by a token (measured on the 520-memory arena: 8 tie groups,
largest 39 rows).  The store must break ties deterministically by ``id DESC``.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from artificial_memory.core.models import (
    Memory,
    MemoryType,
    Project,
    Topic,
    monotonic_now,
)
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


@pytest.fixture()
def store(tmp_path: Path) -> SQLiteMemoryStore:
    s = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        yield s
    finally:
        s.close()


def _topic(store: SQLiteMemoryStore) -> int:
    project = store.create_project(Project(name="default"))
    topic = store.create_topic(
        Topic(project_id=project.id, name="Work", path="default/Work")
    )
    return topic.id


def test_monotonic_now_is_strictly_increasing() -> None:
    stamps = [monotonic_now() for _ in range(2000)]
    assert all(b > a for a, b in zip(stamps, stamps[1:]))


def test_touch_stamps_strictly_increase_under_a_coarse_clock() -> None:
    memory = Memory(
        topic_id=1,
        memory_type=MemoryType.SEMANTIC,
        content="fact",
    )
    stamps = []
    for _ in range(500):
        memory.touch()
        stamps.append(memory.updated_at)
    assert all(b > a for a, b in zip(stamps, stamps[1:]))


def test_tied_updated_at_is_ordered_by_id_desc(store: SQLiteMemoryStore) -> None:
    topic_id = _topic(store)
    stamp = datetime(2026, 1, 5, 9, 0, 0)
    ids = []
    for index in range(6):
        memory = store.create_memory(
            Memory(
                topic_id=topic_id,
                memory_type=MemoryType.SEMANTIC,
                content=f"fact {index}",
                # Identical timestamps force the tie group the clock creates.
                created_at=stamp,
                updated_at=stamp,
            )
        )
        ids.append(memory.id)

    page = store.get_memories(topic_id=topic_id, limit=100)

    assert [m.id for m in page] == sorted(ids, reverse=True)


def test_paged_reads_are_repeatable_and_cover_every_row(
    store: SQLiteMemoryStore,
) -> None:
    topic_id = _topic(store)
    stamp = datetime(2026, 1, 5, 9, 0, 0)
    ids = []
    for index in range(10):
        memory = store.create_memory(
            Memory(
                topic_id=topic_id,
                memory_type=MemoryType.SEMANTIC,
                content=f"fact {index}",
                created_at=stamp,
                updated_at=stamp,
            )
        )
        ids.append(memory.id)

    def paged() -> list[int]:
        out: list[int] = []
        offset = 0
        while True:
            batch = store.get_memories(topic_id=topic_id, limit=3, offset=offset)
            if not batch:
                break
            out.extend(m.id for m in batch)
            offset += len(batch)
        return out

    first = paged()
    second = paged()

    assert first == second
    # Every row appears exactly once; no row is skipped or duplicated at a
    # page boundary inside the tie group.
    assert sorted(first) == sorted(ids)
    assert first == sorted(ids, reverse=True)
