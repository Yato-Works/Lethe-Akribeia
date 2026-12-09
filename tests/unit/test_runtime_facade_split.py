"""Structural guards for the RuntimeFacade split.

The facade used to be a 1,700-line module with 99 methods. It is now composed
from five mixins, and the concrete class keeps the public API unchanged. These
tests pin that arrangement so the monolith cannot quietly grow back.
"""

from __future__ import annotations

from pathlib import Path

import artificial_memory.runtime.facade as facade_module
from artificial_memory.runtime import ArtificialMemoryRuntime
from artificial_memory.runtime.facade import ArtificialMemoryRuntime as FacadeRuntime
from artificial_memory.runtime.facade_beliefs import BeliefFacadeMixin
from artificial_memory.runtime.facade_integrity import IntegrityFacadeMixin
from artificial_memory.runtime.facade_memory import MemoryFacadeMixin
from artificial_memory.runtime.facade_research import ResearchFacadeMixin
from artificial_memory.runtime.facade_temporal import TemporalFacadeMixin


def test_runtime_is_composed_of_mixins() -> None:
    assert FacadeRuntime is ArtificialMemoryRuntime
    mro = ArtificialMemoryRuntime.__mro__
    for mixin in (
        MemoryFacadeMixin,
        BeliefFacadeMixin,
        IntegrityFacadeMixin,
        TemporalFacadeMixin,
        ResearchFacadeMixin,
    ):
        assert mixin in mro


def test_representative_public_api_is_preserved() -> None:
    expected = {
        "chat",
        "remember",
        "recall",
        "expand",
        "trace",
        "timeline",
        "explain",
        "inspect",
        "revise_memory",
        "create_belief",
        "detect_contradictions",
        "adaptive_recall",
        "check_integrity",
        "auto_heal_memory",
        "trace_recall",
        "travel_to",
        "reconstruct_context_at",
        "run_benchmark",
        "run_experiment",
    }
    missing = sorted(name for name in expected if not hasattr(ArtificialMemoryRuntime, name))
    assert missing == []


def test_facade_module_stays_small() -> None:
    path = Path(facade_module.__file__)
    line_count = len(path.read_text(encoding="utf-8").splitlines())
    # 109 lines including blanks after the config extraction (down from
    # 1,733). Keep headroom but fail on regrowth.
    assert line_count < 200, f"facade.py grew to {line_count} lines; move code out"


def test_moved_methods_are_not_redefined_in_facade() -> None:
    source = Path(facade_module.__file__).read_text(encoding="utf-8")
    for method in ("async def recall(", "async def chat(", "async def travel_to("):
        assert method not in source
