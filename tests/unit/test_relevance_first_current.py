"""Relevance-first current allocation (Phase 4 / M16).

The current-state pool arrives newest-first.  When the query names an older
fact, a fixed tier budget drops it purely because of its recency position --
the reflection evidence lottery (oldest of three observations missing 10/20).
``relevance_first_current`` reorders the same pool by query relevance before
allocation.  These tests pin the two arms and the default-off byte identity.
"""

from __future__ import annotations

from artificial_memory.context.builder import EnhancedContextBuilder
from artificial_memory.core.models import Memory, MemoryType


class _RecallEngine:
    """Stub engine: no recall levels, but a relevance order for the pool."""

    def __init__(self) -> None:
        self.rank_calls = 0

    def recall(self, query, topic_id, level, max_tokens=4000, owner_id=None):
        return [], 0

    def rank_for_query(self, query, memories):
        self.rank_calls += 1
        # The query names "atlas"; put that memory first, keep the rest stable.
        return sorted(
            memories,
            key=lambda m: ("atlas" not in m.content.lower(), m.id or 0),
        )


def _memory(memory_id: int, content: str) -> Memory:
    return Memory(
        id=memory_id,
        topic_id=1,
        memory_type=MemoryType.SEMANTIC,
        content=content,
        importance=0.7,
        confidence=0.8,
    )


def _pool() -> list[Memory]:
    # Newest-first, exactly as the store returns them: the relevant fact is
    # the OLDEST, so a recency-order allocation sees it last.
    return [
        _memory(5, "unrelated note about cinder"),
        _memory(4, "unrelated note about beacon"),
        _memory(3, "unrelated note about ember"),
        _memory(2, "unrelated note about fjord"),
        _memory(1, "For project atlas, the user benchmarks before every change."),
    ]


def test_default_off_keeps_recency_order_and_does_not_rank() -> None:
    engine = _RecallEngine()
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("atlas", 1, 8000, _pool())

    assert engine.rank_calls == 0
    # Allocation order is the caller's order; the relevant fact is last.
    assert [p.memory_id for p in parts] == [5, 4, 3, 2, 1]


def test_knob_on_allocates_the_query_relevant_oldest_first() -> None:
    engine = _RecallEngine()
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,
        relevance_first_current=True,
    )

    parts, _, _ = builder._build_context_parts("atlas", 1, 8000, _pool())

    assert engine.rank_calls == 1
    assert parts[0].memory_id == 1
    # Membership is unchanged: reordering must not drop or duplicate rows.
    assert sorted(p.memory_id for p in parts) == [1, 2, 3, 4, 5]


def test_knob_on_is_inert_without_current_memories() -> None:
    engine = _RecallEngine()
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,
        relevance_first_current=True,
    )

    parts, _, _ = builder._build_context_parts("atlas", 1, 8000, None)

    assert parts == []
    assert engine.rank_calls == 0
