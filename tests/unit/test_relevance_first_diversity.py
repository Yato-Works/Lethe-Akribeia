"""MMR guard for relevance-first allocation (Phase 4 / M16 follow-up).

``relevance_first_diversity`` is opt-in and defaults to 0.0, which must stay
byte-identical to the plain relevance arm.  When on, it only re-orders the
ranked head: membership and the un-diversified tail are unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

from artificial_memory.context.builder import EnhancedContextBuilder
from artificial_memory.core.models import Memory, MemoryType
from artificial_memory.recall.engine import BasicRecallEngine

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "benchmarks"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


def _memory(memory_id: int, content: str) -> Memory:
    return Memory(
        id=memory_id,
        topic_id=1,
        memory_type=MemoryType.SEMANTIC,
        content=content,
        importance=0.5,
        confidence=0.8,
    )


def _template(project: str, value: str) -> str:
    return (
        f"For project {project}, the user migrated the primary database "
        f"from OldDB to {value}."
    )


def _pool() -> list[Memory]:
    return [
        _memory(1, _template("nectar", "RavenDB")),
        _memory(2, _template("onyx", "ScyllaDB")),
        _memory(3, _template("prism", "SQLite")),
        _memory(4, _template("quartz", "DuckDB")),
        _memory(5, _template("reef", "Postgres")),
        _memory(6, "The user prefers dark mode in every editor."),
    ]


QUERY = "What is the user's primary database for project nectar now?"


def test_diversity_default_keeps_the_plain_relevance_order() -> None:
    engine = BasicRecallEngine(store=object())  # type: ignore[arg-type]

    ranked = engine.rank_for_query(QUERY, _pool())
    defaulted = engine.rank_for_query(QUERY, _pool(), diversity=0.0)

    assert [m.id for m in defaulted] == [m.id for m in ranked]


def test_diversity_is_a_permutation_and_promotes_a_distinct_memory() -> None:
    engine = BasicRecallEngine(store=object())  # type: ignore[arg-type]

    ranked = engine.rank_for_query(QUERY, _pool())
    guarded = engine.rank_for_query(QUERY, _pool(), diversity=1.0)

    assert sorted(m.id for m in guarded) == sorted(m.id for m in ranked)
    # The top-ranked template still leads: the guard may not bury the answer.
    assert guarded[0].id == ranked[0].id == 1
    # The one non-template line was last in the plain order; redundancy
    # penalty pulls it ahead of the duplicate tail.
    assert ranked.index(next(m for m in ranked if m.id == 6)) > \
        guarded.index(next(m for m in guarded if m.id == 6))


def test_diversity_is_deterministic() -> None:
    engine = BasicRecallEngine(store=object())  # type: ignore[arg-type]

    first = engine.rank_for_query(QUERY, _pool(), diversity=1.0)
    second = engine.rank_for_query(QUERY, _pool(), diversity=1.0)

    assert [m.id for m in first] == [m.id for m in second]


class _StubEngine:
    def __init__(self) -> None:
        self.diversities: list[float] = []

    def recall(self, query, topic_id, level, max_tokens=4000, owner_id=None):
        return [], 0

    def rank_for_query(self, query, memories, diversity=0.0):
        self.diversities.append(diversity)
        return memories


def test_builder_passes_the_diversity_penalty_only_when_set() -> None:
    engine = _StubEngine()
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,  # type: ignore[arg-type]
        relevance_first_current=True,
        relevance_first_diversity=0.6,
    )

    builder._build_context_parts(QUERY, 1, 8000, _pool())

    assert engine.diversities == [0.6]


def test_builder_default_path_does_not_request_diversity() -> None:
    engine = _StubEngine()
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,  # type: ignore[arg-type]
        relevance_first_current=True,
    )

    builder._build_context_parts(QUERY, 1, 8000, _pool())

    assert engine.diversities == [0.0]


def test_runtime_config_reads_the_diversity_env(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.setenv("LETHE_RELEVANCE_FIRST_DIVERSITY", "0.6")
    config = RuntimeConfig.from_env()

    assert config.relevance_first_diversity == 0.6


def test_runtime_config_default_is_zero(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.delenv("LETHE_RELEVANCE_FIRST_DIVERSITY", raising=False)
    config = RuntimeConfig.from_env()

    assert config.relevance_first_diversity == 0.0


def test_arm_name_separates_the_guarded_arm() -> None:
    from am_current_player import AMRuntimeConflictPlayer

    plain = AMRuntimeConflictPlayer(
        {"relevance_first_current": True, "conflict_surfacing": False},
        answerer=None,
    )
    guarded = AMRuntimeConflictPlayer(
        {"relevance_first_current": True,
         "relevance_first_diversity": 0.6,
         "conflict_surfacing": False},
        answerer=None,
    )
    zero = AMRuntimeConflictPlayer(
        {"relevance_first_current": True,
         "relevance_first_diversity": 0.0,
         "conflict_surfacing": False},
        answerer=None,
    )

    assert plain.name == "AM runtime relevance"
    assert guarded.name == "AM runtime relevance diverse"
    assert zero.name == "AM runtime relevance"
