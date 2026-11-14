"""M18 state-at-date note: deterministic resolution, opt-in, no lexicon.

The arena's temporal_reasoning plot asks for the state at a date while both
assertions -- and both dates -- are already in the context.  These tests pin
the resolver (which side of the window is in force), its inertness when the
data cannot order the candidates, and the builder wiring.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
if str(_REPO / "scripts" / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts" / "benchmarks"))

from artificial_memory.context.builder import EnhancedContextBuilder  # noqa: E402
from artificial_memory.core.models import (  # noqa: E402
    Memory,
    MemoryStatus,
    MemoryType,
    ResolutionLevel,
)
from artificial_memory.recall.engine import BasicRecallEngine  # noqa: E402
from artificial_memory.recall.temporal_window import (  # noqa: E402
    DatedAssertion,
    dated_assertions,
    note_line,
    query_date,
    state_at,
)
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore  # noqa: E402

KYOTO = (
    "For project atlas, the user was working from Kyoto until 2026-02-03."
)
TURKU = "For project atlas, the user relocated to Turku on 2026-02-03."
QUERY_BEFORE = (
    "Where was the user working on 2026-01-27 while project atlas was active?"
)
QUERY_AFTER = (
    "Where was the user working on 2026-02-11 while project atlas was active?"
)
QUERY_UNDATED = "What is the user's primary database for project atlas now?"


class _Mem:
    """Minimal duck-typed memory for the pure resolver functions."""

    def __init__(self, content: str, day: str) -> None:
        self.content = content
        self.valid_from = datetime.fromisoformat(day)
        self.created_at = self.valid_from


def _assertions() -> list[DatedAssertion]:
    return dated_assertions(QUERY_BEFORE, [
        _Mem(KYOTO, "2026-01-20"),
        _Mem(TURKU, "2026-02-03"),
        _Mem("For project atlas, the primary database was SQLite.", "2026-01-25"),
    ])


def test_query_date_reads_the_iso_date_it_names() -> None:
    assert query_date(QUERY_BEFORE) == date(2026, 1, 27)
    assert query_date(QUERY_UNDATED) is None
    assert query_date("no date here") is None


def test_candidates_are_entity_bound_and_carry_their_own_date() -> None:
    rows = _assertions()
    # the undated SQLite fact is excluded even though it is more recent than
    # the Kyoto assertion: only explicitly dated assertions form the timeline
    assert [row.content for row in rows] == [KYOTO, TURKU]


def test_before_the_boundary_resolves_to_the_earlier_assertion() -> None:
    active, following = state_at(_assertions(), date(2026, 1, 27))
    assert active.content == KYOTO
    assert following is not None and following.content == TURKU


def test_after_the_boundary_resolves_to_the_later_assertion() -> None:
    active, following = state_at(_assertions(), date(2026, 2, 11))
    assert active.content == TURKU
    assert following is None


def test_equal_reported_dates_decline_to_pick() -> None:
    rows = [
        DatedAssertion(date(2026, 1, 20), KYOTO),
        DatedAssertion(date(2026, 1, 20), TURKU),
    ]
    assert state_at(rows, date(2026, 1, 27)) is None


def test_nothing_reported_before_the_asked_date_declines_to_pick() -> None:
    assert state_at(_assertions(), date(2026, 1, 1)) is None


def test_candidates_do_not_depend_on_the_question_date() -> None:
    # filters an undated question at the builder, not here: the entity's
    # dated timeline is the same pool either way
    rows = dated_assertions(QUERY_UNDATED, [_Mem(TURKU, "2026-02-03")])
    assert [row.content for row in rows] == [TURKU]


def test_question_without_a_project_anchor_has_no_candidates() -> None:
    assert dated_assertions(
        "Where was the user working on 2026-01-27?", [_Mem(TURKU, "2026-02-03")]
    ) == []


def test_note_states_the_resolution_and_the_next_change() -> None:
    active, following = state_at(_assertions(), date(2026, 1, 27))
    text = note_line(active, following, date(2026, 1, 27))
    assert text.startswith("NOTE: state on 2026-01-27:")
    assert KYOTO in text
    assert "2026-01-20" in text
    assert "The next dated report is 2026-02-03." in text


@pytest.fixture()
def store(tmp_path):
    s = SQLiteMemoryStore(str(tmp_path / "test.db"))
    yield s
    s.close()


def _topic(store):
    from artificial_memory.core.models import Project, Topic

    project = store.create_project(
        Project(name="m18test", display_name="M18 Test"))
    topic = store.create_topic(
        Topic(project_id=project.id, name="M18", path="Projects/m18test/M18"))
    return topic.id


def _memory(store, topic_id: int, content: str, day: str) -> Memory:
    stamp = datetime.fromisoformat(day)
    mem = Memory(
        topic_id=topic_id,
        memory_type=MemoryType.CURRENT,
        content=content,
        resolution=ResolutionLevel.RAW,
        importance=0.9,
        confidence=0.95,
        is_current=True,
        status=MemoryStatus.ACTIVE,
        valid_from=stamp,
        created_at=stamp,
    )
    return store.create_memory(mem)


def _builder(store, on: bool) -> EnhancedContextBuilder:
    return EnhancedContextBuilder(
        store, BasicRecallEngine(store), temporal_window=on)


def _note(context: str) -> str | None:
    for line in context.splitlines():
        if line.startswith("NOTE: state on "):
            return line
    return None


def test_builder_surfaces_the_state_at_the_asked_date(store) -> None:
    topic_id = _topic(store)
    pool = [
        _memory(store, topic_id, KYOTO, "2026-01-20"),
        _memory(store, topic_id, TURKU, "2026-02-03"),
    ]
    context = _builder(store, on=True).build_context(
        QUERY_BEFORE, topic_id, 4000, current_memories=pool)
    note = _note(context)
    assert note is not None
    assert "Kyoto" in note and "Turku" not in note
    # the source lines still travel with the note
    assert KYOTO in context and TURKU in context


def test_builder_surfaces_the_later_state_after_the_boundary(store) -> None:
    topic_id = _topic(store)
    pool = [
        _memory(store, topic_id, KYOTO, "2026-01-20"),
        _memory(store, topic_id, TURKU, "2026-02-03"),
    ]
    context = _builder(store, on=True).build_context(
        QUERY_AFTER, topic_id, 4000, current_memories=pool)
    note = _note(context)
    assert note is not None
    assert "Turku" in note and "Kyoto" not in note


def test_builder_is_inert_without_a_date_in_the_question(store) -> None:
    topic_id = _topic(store)
    pool = [
        _memory(store, topic_id, KYOTO, "2026-01-20"),
        _memory(store, topic_id, TURKU, "2026-02-03"),
    ]
    context = _builder(store, on=True).build_context(
        QUERY_UNDATED, topic_id, 4000, current_memories=pool)
    assert _note(context) is None


def test_builder_is_inert_when_provenance_cannot_order_the_pair(store) -> None:
    topic_id = _topic(store)
    same = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    pool = [
        _memory(store, topic_id, KYOTO, same),
        _memory(store, topic_id, TURKU, same),
    ]
    context = _builder(store, on=True).build_context(
        QUERY_BEFORE, topic_id, 4000, current_memories=pool)
    assert _note(context) is None


def test_builder_flag_off_leaves_the_context_untouched(store) -> None:
    topic_id = _topic(store)
    pool = [
        _memory(store, topic_id, KYOTO, "2026-01-20"),
        _memory(store, topic_id, TURKU, "2026-02-03"),
    ]
    context = _builder(store, on=False).build_context(
        QUERY_BEFORE, topic_id, 4000, current_memories=pool)
    assert _note(context) is None


def test_runtime_config_reads_the_temporal_env(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.setenv("LETHE_TEMPORAL_WINDOW", "1")
    assert RuntimeConfig.from_env().temporal_window is True

    monkeypatch.setenv("LETHE_TEMPORAL_WINDOW", "0")
    assert RuntimeConfig.from_env().temporal_window is False


def test_runtime_config_temporal_default_is_off(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.delenv("LETHE_TEMPORAL_WINDOW", raising=False)
    assert RuntimeConfig.from_env().temporal_window is False
