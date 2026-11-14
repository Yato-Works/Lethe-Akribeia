"""M16.1 entity/attribute binding for relevance-first allocation.

The guard is opt-in (``relevance_first_binding``, default off).  These tests pin
the parts that make it auditable without a reader:

* the query focus split (named entity after "project", attribute stems after
  structural words are removed),
* that binding promotes entity+attribute facts and leaves one-slot matches in
  recency order (the abstention failure shape),
* that it is a deterministic permutation and falls back to plain relevance when
  the question names no entity,
* the arena-3 regression: no abstention question promotes its near-miss
  debugger fact.
"""

from __future__ import annotations

import sys
from pathlib import Path

from artificial_memory.context.builder import EnhancedContextBuilder
from artificial_memory.core.models import Memory, MemoryType
from artificial_memory.recall.engine import BasicRecallEngine, query_focus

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


def _engine() -> BasicRecallEngine:
    return BasicRecallEngine(store=object())  # type: ignore[arg-type]


QUERY = "Which debugger did the user configure for project juniper?"


def _pool() -> list[Memory]:
    return [
        # The queried entity's OTHER-attribute fact (recency-first position 0).
        _memory(1, "For project juniper, the user pinned the file search tool to hg."),
        # The near-miss: same attribute on a different entity.
        _memory(2, "For project aurora, the user set the debugger to procs."),
        # The binding fact: same entity and same attribute.
        _memory(3, "For project juniper the user said their preferred editor "
                   "toolchain is hyperfine."),
        _memory(4, "For project juniper, the user only discussed scheduling and "
                   "never a debugger."),
        _memory(5, "The user prefers dark mode in every editor."),
    ]


def test_query_focus_reads_the_named_entity_and_drops_structural_words() -> None:
    entity, attribute = query_focus(QUERY)

    assert entity == {"juniper"}, entity
    assert "debugger" in attribute, attribute
    # Structural words every stored fact shares never count as attributes.
    assert "project" not in attribute
    assert "user" not in attribute


def test_query_focus_without_a_project_anchor_has_no_entity() -> None:
    entity, attribute = query_focus("What is the user's preferred editor?")

    assert entity == set()
    assert attribute  # still usable as an attribute-only filter


def test_binding_promotes_entity_plus_attribute_facts() -> None:
    engine = _engine()

    ranked = engine.rank_for_query(QUERY, _pool(), binding=True)

    ids = [memory.id for memory in ranked]
    # Tier A: same entity and the queried attribute -- the answer evidence
    # leads (this is the M16 gain the binding gate must not lose).
    assert ids[0] == 4, ids
    # Tier B: same entity, other attribute.  The file-search pin and the
    # editor-preference fact are still about the queried project, so they
    # outrank every fact about another project.
    assert set(ids[:3]) == {4, 1, 3}, ids
    # The attribute-only decoy never outranks same-subject context.
    assert ids.index(2) >= 3, ids


def test_binding_keeps_other_entity_facts_in_recency_order() -> None:
    engine = _engine()

    ranked = engine.rank_for_query(QUERY, _pool(), binding=True)

    others = [memory.id for memory in ranked if memory.id in {2, 5}]
    # The caller's order was 1, 2, 3, 4, 5; other-entity facts keep 2 then 5.
    assert others == [2, 5], others


def test_unvoiced_attribute_falls_back_to_entity_binding() -> None:
    """An abstraction query asks for a trait no fact states as a term."""
    engine = _engine()
    query = (
        "Considering everything the user said about project atlas, what "
        "recurring preference does the user consistently show?"
    )
    pool = [
        _memory(1, "For project atlas, the user copies files by hand."),
        _memory(2, "For project borealis, the user copies files by hand."),
    ]

    ranked = engine.rank_for_query(query, pool, binding=True)

    assert [memory.id for memory in ranked] == [1, 2]


def test_entity_slot_beats_a_shared_tool_name() -> None:
    """A tool named like the project must not fake the entity binding."""
    engine = _engine()
    pool = [
        _memory(1, "For project aurora, the user set the debugger to juniper."),
        _memory(2, "For project juniper, the user only discussed scheduling and "
                   "never a debugger."),
    ]

    ranked = engine.rank_for_query(QUERY, pool, binding=True)

    assert [memory.id for memory in ranked] == [2, 1]


def test_binding_is_a_deterministic_permutation() -> None:
    engine = _engine()

    first = engine.rank_for_query(QUERY, _pool(), binding=True)
    second = engine.rank_for_query(QUERY, _pool(), binding=True)

    assert [m.id for m in first] == [m.id for m in second]
    assert sorted(m.id for m in first) == [1, 2, 3, 4, 5]


def test_binding_without_an_entity_is_plain_relevance_order() -> None:
    engine = _engine()

    query = "What is the user's preferred editor?"
    plain = engine.rank_for_query(query, _pool())
    bound = engine.rank_for_query(query, _pool(), binding=True)

    assert [m.id for m in bound] == [m.id for m in plain]


class _StubEngine:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def recall(self, query, topic_id, level, max_tokens=4000, owner_id=None):
        return [], 0

    def rank_for_query(
        self, query, memories, diversity=0.0, binding=False, bridge=False
    ):
        self.calls.append(
            {"diversity": diversity, "binding": binding, "bridge": bridge}
        )
        return memories


def test_builder_requests_binding_only_when_enabled() -> None:
    engine = _StubEngine()
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,  # type: ignore[arg-type]
        relevance_first_current=True,
        relevance_first_binding=True,
    )

    builder._build_context_parts(QUERY, 1, 8000, _pool())

    assert engine.calls == [{"diversity": 0.0, "binding": True, "bridge": False}]


def test_builder_default_path_does_not_request_binding() -> None:
    engine = _StubEngine()
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,  # type: ignore[arg-type]
        relevance_first_current=True,
    )

    builder._build_context_parts(QUERY, 1, 8000, _pool())

    assert engine.calls == [{"diversity": 0.0, "binding": False, "bridge": False}]


def test_runtime_config_reads_the_binding_env(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.setenv("LETHE_RELEVANCE_FIRST_BINDING", "1")
    assert RuntimeConfig.from_env().relevance_first_binding is True

    monkeypatch.setenv("LETHE_RELEVANCE_FIRST_BINDING", "0")
    assert RuntimeConfig.from_env().relevance_first_binding is False


def test_runtime_config_default_is_off(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.delenv("LETHE_RELEVANCE_FIRST_BINDING", raising=False)
    assert RuntimeConfig.from_env().relevance_first_binding is False


def test_arm_name_separates_the_bound_arm() -> None:
    from am_current_player import AMRuntimeConflictPlayer

    bound = AMRuntimeConflictPlayer(
        {"relevance_first_current": True, "relevance_first_binding": True,
         "conflict_surfacing": False},
        answerer=None,
    )
    plain = AMRuntimeConflictPlayer(
        {"relevance_first_current": True, "conflict_surfacing": False},
        answerer=None,
    )

    assert bound.name == "AM runtime relevance bound"
    assert plain.name == "AM runtime relevance"


def test_arm_name_separates_the_bound_conflict_arm() -> None:
    """M17.1: binding + conflict surfacing must not reuse the plain conflict id."""
    from am_current_player import AMRuntimeConflictPlayer

    combined = AMRuntimeConflictPlayer(
        {"relevance_first_current": True, "relevance_first_binding": True,
         "conflict_surfacing": True},
        answerer=None,
    )
    conflict = AMRuntimeConflictPlayer(
        {"conflict_surfacing": True}, answerer=None,
    )
    relevance_conflict = AMRuntimeConflictPlayer(
        {"relevance_first_current": True, "conflict_surfacing": True},
        answerer=None,
    )

    assert combined.name == "AM runtime relevance bound conflict"
    assert relevance_conflict.name == "AM runtime relevance conflict"
    assert conflict.name == "AM runtime conflict"
    assert len({combined.name, relevance_conflict.name, conflict.name}) == 3


def test_arm_name_separates_the_temporal_and_provenance_arms() -> None:
    """M18: the control (provenance only) and the note arm must differ."""
    from am_current_player import AMRuntimeConflictPlayer

    base = {
        "relevance_first_current": True,
        "relevance_first_binding": True,
        "conflict_surfacing": False,
    }
    window = AMRuntimeConflictPlayer(
        {**base, "provenance_days": True, "temporal_window": True},
        answerer=None,
    )
    provenance = AMRuntimeConflictPlayer(
        {**base, "provenance_days": True}, answerer=None,
    )
    bound = AMRuntimeConflictPlayer(dict(base), answerer=None)

    assert window.name == "AM runtime relevance bound temporal"
    assert provenance.name == "AM runtime relevance bound provenance"
    assert bound.name == "AM runtime relevance bound"
    assert len({window.name, provenance.name, bound.name}) == 3


def test_abstention_near_miss_is_not_promoted() -> None:
    """Arena-3 regression: the decoy debugger never wins the queried entity.

    For every abstention question the near-miss fact is about an unqueried
    project, so binding must not promote it; the only promotable facts mention
    the queried entity.  This is the shape M16.1 exists to fix.
    """
    from artificial_memory.research.benchmarks.arena import (
        ArenaCategory,
        _plot_abstention,
        build_dataset,
    )

    engine = _engine()
    dataset = build_dataset()
    questions = dataset.by_category(ArenaCategory.ABSTENTION)
    assert len(questions) == 20

    failures = []
    for question in questions:
        index = int(question.question_id.rsplit("-", 1)[1])
        facts, _spec = _plot_abstention(index)
        pool = [_memory(1, facts[0].content), _memory(2, facts[1].content)]
        ranked = engine.rank_for_query(
            question.question, pool, binding=True
        )
        if ranked[0].id != 1:
            failures.append(question.question_id)

    assert not failures, failures
