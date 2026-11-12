"""M17 one-hop bridge for chained questions (opt-in, needs binding).

The measured failure: an indirect question is answered by a pair -- "project
atlas runs ripgrep" + "the workstation in Porto runs ripgrep" -- and the second
fact names no project, so the entity tiers never promote it.  On the product
path it sits at L96-L156 and the reader answers with the seed fact instead.

These tests pin the parts that make the bridge auditable without a reader: the
companion is admitted only through a distinctive shared literal (two-character
tool names included), it lands directly behind the fact it bridges from, and
the abstention shape is untouched (no companion exists there).
"""

from __future__ import annotations

from artificial_memory.context.builder import EnhancedContextBuilder
from artificial_memory.core.models import Memory, MemoryType
from artificial_memory.recall.engine import BasicRecallEngine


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


QUERY = (
    "In which city is the machine that runs the daily driver toolchain of "
    "project atlas located?"
)


def _pool() -> list[Memory]:
    return [
        # Tier A seed: the entity and the queried attribute.
        _memory(1, "For project atlas the user settled on ripgrep as the daily driver."),
        # The companion: no project subject, shares the distinctive tool name.
        _memory(2, "The workstation in Porto is the only machine with ripgrep installed."),
        # Another project, same template.
        _memory(3, "For project borealis the user settled on fd as the daily driver."),
        # Same entity, other attribute -> tier B.
        _memory(4, "For project atlas, the user pinned the file search tool to fd."),
    ]


def test_bridge_places_the_companion_behind_the_seed() -> None:
    engine = _engine()

    bound = engine.rank_for_query(QUERY, _pool(), binding=True)
    bridged = engine.rank_for_query(QUERY, _pool(), binding=True, bridge=True)

    assert [m.id for m in bound][:2] == [1, 4]
    assert [m.id for m in bridged][:2] == [1, 2]


def test_bridge_admits_a_two_character_tool_name() -> None:
    """`fd`/`sd`/`xh` are invisible to the stemmer, so the bridge tokenises raw."""
    engine = _engine()
    pool = [
        _memory(1, "For project atlas the user settled on fd as the daily driver."),
        _memory(2, "The workstation in Bergen is the only machine with fd installed."),
        _memory(3, "For project atlas, the user pinned the file search tool to lsd."),
    ]

    bridged = engine.rank_for_query(QUERY, pool, binding=True, bridge=True)

    assert [m.id for m in bridged] == [1, 2, 3]


def test_bridge_is_off_unless_asked() -> None:
    engine = _engine()

    plain = engine.rank_for_query(QUERY, _pool(), binding=True)
    bridged = engine.rank_for_query(QUERY, _pool(), binding=True, bridge=True)

    assert [m.id for m in plain] != [m.id for m in bridged]
    assert sorted(m.id for m in bridged) == [1, 2, 3, 4]


def test_bridge_without_binding_is_plain_relevance() -> None:
    engine = _engine()

    plain = engine.rank_for_query(QUERY, _pool())
    asked = engine.rank_for_query(QUERY, _pool(), bridge=True)

    assert [m.id for m in asked] == [m.id for m in plain]


def test_bridge_does_not_promote_another_entity() -> None:
    engine = _engine()

    bridged = engine.rank_for_query(QUERY, _pool(), binding=True, bridge=True)

    ids = [m.id for m in bridged]
    # borealis is another entity and shares only template terms.
    assert ids.index(3) > ids.index(4)


def test_abstention_shape_is_unchanged() -> None:
    """No companion exists for a 'never a debugger' abstention question."""
    from artificial_memory.research.benchmarks.arena import _plot_abstention

    engine = _engine()
    facts, _spec = _plot_abstention(0)
    pool = [_memory(1, facts[0].content), _memory(2, facts[1].content)]

    bound = engine.rank_for_query(
        "Which debugger did the user configure for project atlas?",
        pool,
        binding=True,
    )
    bridged = engine.rank_for_query(
        "Which debugger did the user configure for project atlas?",
        pool,
        binding=True,
        bridge=True,
    )

    assert [m.id for m in bridged] == [m.id for m in bound]
    assert bridged[0].id == 1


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


def test_builder_passes_the_bridge_flag() -> None:
    engine = _StubEngine()
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,  # type: ignore[arg-type]
        relevance_first_current=True,
        relevance_first_binding=True,
        relevance_first_bridge=True,
    )

    builder._build_context_parts(QUERY, 1, 8000, _pool())

    assert engine.calls == [{"diversity": 0.0, "binding": True, "bridge": True}]


def test_runtime_config_reads_the_bridge_env(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.setenv("LETHE_RELEVANCE_FIRST_BRIDGE", "1")
    assert RuntimeConfig.from_env().relevance_first_bridge is True

    monkeypatch.setenv("LETHE_RELEVANCE_FIRST_BRIDGE", "0")
    assert RuntimeConfig.from_env().relevance_first_bridge is False


def test_runtime_config_bridge_default_is_off(monkeypatch) -> None:
    from artificial_memory.runtime.facade import RuntimeConfig

    monkeypatch.delenv("LETHE_RELEVANCE_FIRST_BRIDGE", raising=False)
    assert RuntimeConfig.from_env().relevance_first_bridge is False


def test_arm_name_separates_the_bridge_arm() -> None:
    from am_current_player import AMRuntimeConflictPlayer

    bridge = AMRuntimeConflictPlayer(
        {
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "relevance_first_bridge": True,
            "conflict_surfacing": False,
        },
        answerer=None,
    )
    bound = AMRuntimeConflictPlayer(
        {
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "conflict_surfacing": False,
        },
        answerer=None,
    )

    assert bridge.name == "AM runtime relevance bridge"
    assert bound.name == "AM runtime relevance bound"
