"""Owner-scoped memory retrieval (slice 6).

Before this, a topic-less recall scanned every topic in the store. The API
refused such requests while auth was on, which was safe but made cross-topic
retrieval impossible. ``get_memories(owner_id=...)`` now pushes the owner filter
into SQL so recall, human recall and context building can stay useful without
crossing user boundaries.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from artificial_memory.core.models import Memory, MemoryType, ResolutionLevel
from artificial_memory.recall.deepseek_engine import DeepSeekRecallEngine
from artificial_memory.recall.engine import BasicRecallEngine
from artificial_memory.recall.human_recall import HumanRecallEngine
from artificial_memory.storage.conversation_logger import ConversationManager
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


@pytest.fixture()
def owned_memories(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    manager = ConversationManager(store)
    alice_topic = manager.start_conversation("Work", owner_id=1).topic_id
    bob_topic = manager.start_conversation("Work", owner_id=2).topic_id
    unowned_topic = manager.start_conversation("Work").topic_id

    alice = store.create_memory(
        Memory(
            topic_id=alice_topic,
            memory_type=MemoryType.EPISODE,
            resolution=ResolutionLevel.EPISODE,
            content="alice secret",
        )
    )
    bob = store.create_memory(
        Memory(
            topic_id=bob_topic,
            memory_type=MemoryType.EPISODE,
            resolution=ResolutionLevel.EPISODE,
            content="bob secret",
        )
    )
    unowned = store.create_memory(
        Memory(
            topic_id=unowned_topic,
            memory_type=MemoryType.EPISODE,
            resolution=ResolutionLevel.EPISODE,
            content="unowned secret",
        )
    )
    try:
        yield store, alice, bob, unowned, alice_topic, bob_topic
    finally:
        store.close()


def test_get_memories_filters_by_owner(owned_memories) -> None:
    store, alice, bob, unowned, _, _ = owned_memories

    alice_rows = store.get_memories(owner_id=1)
    bob_rows = store.get_memories(owner_id=2)
    unowned_rows = store.get_memories(owner_id=None)

    assert [m.id for m in alice_rows] == [alice.id]
    assert [m.id for m in bob_rows] == [bob.id]
    assert {m.id for m in unowned_rows} == {alice.id, bob.id, unowned.id}


def test_topic_and_owner_filters_compose(owned_memories) -> None:
    store, alice, _, _, alice_topic, bob_topic = owned_memories

    assert [m.id for m in store.get_memories(topic_id=alice_topic, owner_id=1)] == [
        alice.id
    ]
    # A topic id from another owner cannot be read by pairing it with this owner.
    assert store.get_memories(topic_id=bob_topic, owner_id=1) == []


def test_recall_without_topic_is_owner_scoped(owned_memories) -> None:
    store, alice, _, _, _, _ = owned_memories
    engine = BasicRecallEngine(store)

    memories, _ = engine.recall("secret", topic_id=None, owner_id=1)

    assert [m.id for m in memories] == [alice.id]


def test_human_recall_without_topic_is_owner_scoped(owned_memories) -> None:
    store, alice, _, _, _, _ = owned_memories
    base = BasicRecallEngine(store)
    engine = HumanRecallEngine(store, base)

    result = engine.recall("secret", topic_id=None, owner_id=1)

    assert [m.id for m in result.memories] == [alice.id]


def test_unowned_namespace_is_still_available_without_owner(owned_memories) -> None:
    store, alice, bob, unowned, _, _ = owned_memories
    engine = BasicRecallEngine(store)

    memories, _ = engine.recall("secret", topic_id=None, owner_id=None)

    assert {m.id for m in memories} == {alice.id, bob.id, unowned.id}


def test_deepseek_plan_cache_does_not_cross_owners(owned_memories) -> None:
    store, alice, bob, _, _, _ = owned_memories
    engine = DeepSeekRecallEngine(store)

    alice_memories, _ = engine.recall("secret", owner_id=1)
    bob_memories, _ = engine.recall("secret", owner_id=2)

    assert [m.id for m in alice_memories] == [alice.id]
    assert [m.id for m in bob_memories] == [bob.id]
