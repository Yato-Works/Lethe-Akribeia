"""The session gate's corpus statistics must be owner-scoped.

Candidates were already filtered by owner, but the gate computed IDF from a
full-store snapshot.  That let one user's term frequencies influence another
user's ranking.  These tests pin the owner argument and the cache invalidation
when the owner changes.
"""

from __future__ import annotations

from types import SimpleNamespace

from artificial_memory.core.models import Memory, MemoryType, RecallLevel
from artificial_memory.recall.deepseek_engine import DeepSeekRecallEngine
from artificial_memory.recall.retrieval_cache import SessionGate
from artificial_memory.runtime.facade import ArtificialMemoryRuntime


def _memory(memory_id: int, content: str) -> Memory:
    return Memory(
        id=memory_id,
        topic_id=1,
        memory_type=MemoryType.EPISODE,
        content=content,
    )


def test_session_gate_rebuilds_the_corpus_when_the_owner_changes() -> None:
    seen: list[int | None] = []

    def provider(owner_id: int | None) -> list[Memory]:
        seen.append(owner_id)
        return [_memory(owner_id or 0, "owner-specific words")]

    gate = SessionGate(pool_size=10, corpus_provider=provider)
    pool = [_memory(99, "query candidate")]

    gate.filter("owner-specific", pool, owner_id=1)
    assert set(gate._doc_tokens) == {1}

    # Same corpus size, different owner: the cache must not be reused.
    gate.filter("owner-specific", pool, owner_id=2)
    assert set(gate._doc_tokens) == {2}

    assert seen == [1, 2]


def test_session_gate_without_a_provider_uses_the_pool() -> None:
    gate = SessionGate(pool_size=10)
    pool = [_memory(1, "alpha"), _memory(2, "beta")]

    assert gate.filter("alpha", pool, owner_id=7) == pool


def test_deepseek_engine_forwards_owner_to_the_gate() -> None:
    captured: list[int | None] = []

    class RecordingGate:
        def filter(self, query, memories, owner_id=None):
            captured.append(owner_id)
            return memories

    memory = _memory(1, "content")
    store = SimpleNamespace(get_memories=lambda **kwargs: [memory])
    engine = DeepSeekRecallEngine(store, gate=RecordingGate(), candidate_window=5)

    engine._get_candidates("q", None, RecallLevel.CURRENT_ONLY, owner_id=7)

    assert captured == [7]


def test_store_snapshot_forwards_owner() -> None:
    captured: dict[str, object] = {}

    def get_memories(**kwargs):
        captured.update(kwargs)
        return []

    facade = object.__new__(ArtificialMemoryRuntime)
    facade.store = SimpleNamespace(get_memories=get_memories)

    facade._store_snapshot(owner_id=3)
    assert captured == {"owner_id": 3, "limit": 100000}

    captured.clear()
    facade._store_snapshot()
    assert captured == {"owner_id": None, "limit": 100000}
