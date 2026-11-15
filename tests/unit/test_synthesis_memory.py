"""M20 write-side synthesis: grouping, storage type, and the frozen-path guard.

V4_PROGRAM.md 4.39 measured the read path and concluded the lever is
write-side: every ingested turn is stored as ``MemoryType.SEMANTIC``, so no
synthesis memory exists for the reader to use.  These tests pin the write-side
contract -- the grouping is data-driven, the writer sees no question/category/
gold vocabulary, the new memory type is distinct, the facade is a no-op unless
opted in, and the builder's flag-off path is byte-identical.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from artificial_memory.core.models import (  # noqa: E402
    Memory,
    MemoryStatus,
    MemoryType,
    ResolutionLevel,
)
from artificial_memory.memory.synthesis import (  # noqa: E402
    MIN_OBSERVATIONS,
    SYNTHESIS_INSTRUCTION,
    SYNTHESIS_MAX_CHARS,
    SYNTHESIS_QUESTION,
    SynthesisGroup,
    group_by_subject,
    synthesize,
    synthesis_content,
    synthesis_memory,
)
from artificial_memory.recall.engine import BasicRecallEngine  # noqa: E402
from artificial_memory.research.benchmarks.arena import (  # noqa: E402
    THEME_MARKERS,
)
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore  # noqa: E402

OBSERVATIONS = (
    "For project atlas, the user always reverts the build configuration.",
    "For project atlas, the user copies files by hand.",
    "For project atlas, the user keeps an untouched backup.",
)
OTHER = "For project beacon, the user prefers bat."


def _memory(
    content: str,
    topic_id: int = 1,
    memory_type: MemoryType = MemoryType.SEMANTIC,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    is_current: bool = True,
) -> Memory:
    return Memory(
        topic_id=topic_id,
        memory_type=memory_type,
        content=content,
        resolution=ResolutionLevel.SEMANTIC,
        status=status,
        is_current=is_current,
    )


def test_synthesis_is_its_own_memory_type() -> None:
    assert MemoryType.SYNTHESIS.value == "synthesis"
    assert MemoryType.SYNTHESIS is not MemoryType.SEMANTIC


def test_group_by_subject_needs_three_observations() -> None:
    two = [_memory(text) for text in OBSERVATIONS[:2]]
    assert group_by_subject(two) == []
    three = [_memory(text) for text in OBSERVATIONS]
    groups = group_by_subject(three)
    assert len(groups) == 1
    assert groups[0].subject == "atlas"
    assert len(groups[0].members) == MIN_OBSERVATIONS


def test_group_by_subject_ignores_synthesis_and_inactive_records() -> None:
    memories = [_memory(text) for text in OBSERVATIONS]
    memories.append(_memory(
        "Across 3 recorded observations for project atlas: summary.",
        memory_type=MemoryType.SYNTHESIS))
    memories.append(_memory(OBSERVATIONS[0], status=MemoryStatus.DORMANT))
    memories.append(_memory(OBSERVATIONS[0], is_current=False))
    groups = group_by_subject(memories)
    assert len(groups) == 1
    assert len(groups[0].members) == MIN_OBSERVATIONS
    assert all(m.memory_type is not MemoryType.SYNTHESIS
               for m in groups[0].members)


def test_group_by_subject_keeps_subjects_apart() -> None:
    memories = [_memory(text) for text in OBSERVATIONS] + [_memory(OTHER)]
    groups = group_by_subject(memories)
    assert [group.subject for group in groups] == ["atlas"]


def test_empty_generation_is_dropped_and_long_text_is_capped() -> None:
    group = SynthesisGroup("atlas", tuple(_memory(t) for t in OBSERVATIONS))
    assert synthesize([group], lambda _text: "   ") == []
    capped = synthesize([group], lambda _text: "x" * (SYNTHESIS_MAX_CHARS + 80))
    assert len(capped) == 1
    assert len(capped[0][1]) == SYNTHESIS_MAX_CHARS


def test_synthesis_content_names_the_subject_and_the_count() -> None:
    group = SynthesisGroup("atlas", tuple(_memory(t) for t in OBSERVATIONS))
    content = synthesis_content(group, "The user is conservative.")
    assert content.startswith("Across 3 recorded observations for project atlas:")
    assert content.endswith("The user is conservative.")
    single = SynthesisGroup("atlas", (tuple(_memory(t) for t in OBSERVATIONS)[0],))
    assert "1 recorded observation for" in synthesis_content(single, "x")


def test_writer_prompts_carry_no_category_or_gold_marker_vocabulary() -> None:
    from artificial_memory.research.benchmarks.arena import ArenaCategory

    haystacks = (SYNTHESIS_QUESTION, SYNTHESIS_INSTRUCTION)
    markers = {marker for theme in THEME_MARKERS for marker in theme}
    for text in haystacks:
        lowered = text.lower()
        for marker in markers:
            assert marker not in lowered, marker
        for category in ArenaCategory:
            assert category.value.replace("_", " ") not in lowered
            assert category.value not in lowered
        # no benchmark file names / question shapes either
        assert "reflection" not in lowered
        assert "recurring preference" not in lowered


def test_synthesis_memory_is_light_and_lower_confidence() -> None:
    group = SynthesisGroup("atlas", tuple(_memory(t) for t in OBSERVATIONS))
    memory = synthesis_memory(group, "The user is conservative.", topic_id=7)
    assert memory.memory_type is MemoryType.SYNTHESIS
    assert memory.resolution is ResolutionLevel.LIGHT
    assert memory.confidence < 0.9
    assert memory.status is MemoryStatus.ACTIVE
    assert memory.is_current


# --------------------------------------------------------------------------
# Facade wiring
# --------------------------------------------------------------------------


@pytest.fixture()
def runtime():
    from artificial_memory.runtime import ArtificialMemoryRuntime, RuntimeConfig

    instance = ArtificialMemoryRuntime(RuntimeConfig(
        database_path=":memory:",
        memory_files_path=None,
        vector_index_path=None,
        synthesis_memory=True,
    ))
    yield instance
    instance.close()


def _remember_observations(runtime) -> None:
    for text in OBSERVATIONS:
        asyncio.run(runtime.remember(text, topic="Arena"))


def test_facade_off_by_default_writes_nothing() -> None:
    from artificial_memory.runtime import ArtificialMemoryRuntime, RuntimeConfig

    instance = ArtificialMemoryRuntime(RuntimeConfig(
        database_path=":memory:",
        memory_files_path=None,
        vector_index_path=None,
    ))
    try:
        assert instance.config.synthesis_memory is False
        _remember_observations(instance)
        calls = []
        written = instance.synthesize_topic(
            "Arena", lambda evidence: calls.append(evidence) or "summary")
        assert written == []
        assert calls == []
        topic = instance.conversation_manager.get_or_create_topic("Arena")
        stored = instance.store.get_memories(topic_id=topic.id)
        assert all(m.memory_type is not MemoryType.SYNTHESIS for m in stored)
    finally:
        instance.close()


def test_facade_writes_one_synthesis_line_per_subject(runtime) -> None:
    _remember_observations(runtime)
    seen = []

    def generate(evidence: str) -> str:
        seen.append(evidence)
        return "The user is conservative and keeps a known good state."

    written = runtime.synthesize_topic("Arena", generate)
    assert len(seen) == 1
    assert all(text in seen[0] for text in OBSERVATIONS)
    assert len(written) == 1
    assert written[0].startswith(
        "Across 3 recorded observations for project atlas:")

    topic = runtime.conversation_manager.get_or_create_topic("Arena")
    stored = runtime.store.get_memories(
        topic_id=topic.id, memory_type=MemoryType.SYNTHESIS)
    assert len(stored) == 1
    # A second pass cannot summarize a summary.
    assert runtime.synthesize_topic("Arena", generate) == []
    assert len(seen) == 1


def test_env_flag_enables_synthesis_memory(monkeypatch) -> None:
    from artificial_memory.runtime import RuntimeConfig

    monkeypatch.setenv("LETHE_SYNTHESIS_MEMORY", "1")
    assert RuntimeConfig.from_env().synthesis_memory is True
    monkeypatch.setenv("LETHE_SYNTHESIS_MEMORY", "0")
    assert RuntimeConfig.from_env().synthesis_memory is False


# --------------------------------------------------------------------------
# Reachability
# --------------------------------------------------------------------------


def test_synthesis_memory_arrives_first_in_the_current_pool(runtime) -> None:
    """The one line that states the pattern must be allocatable.

    The writer runs after ingest and the product current pool is newest-first,
    so no extra ordering knob is needed: the synthesis is the first candidate
    the builder sees.  Measured here rather than assumed, because 0-LLM
    reachability is the price of the whole mechanism.
    """
    _remember_observations(runtime)
    runtime.synthesize_topic("Arena", lambda _evidence: "The user is conservative.")
    topic = runtime.conversation_manager.get_or_create_topic("Arena")
    pool = runtime.store.get_memories(
        topic_id=topic.id, status="active", is_current=True, limit=500)
    assert pool[0].memory_type is MemoryType.SYNTHESIS
    assert pool[0].content.startswith("Across 3 recorded observations")
