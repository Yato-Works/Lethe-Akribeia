"""Structural guards for the runtime composition root.

``_initialize_components`` used to be a 200-line method on the facade. It is now
a sequence of phase functions in ``runtime/composition.py``. These tests pin the
phase order (which is load-bearing) and check that the facade only delegates.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import artificial_memory.runtime.composition as composition
import artificial_memory.runtime.facade as facade_module
from artificial_memory.runtime import ArtificialMemoryRuntime, RuntimeConfig

EXPECTED_PHASES = [
    "build_storage",
    "build_core",
    "build_retrieval",
    "build_belief",
    "build_integrity",
    "build_temporal",
    "build_governance",
    "build_llm",
]


def test_phase_order_is_stable() -> None:
    assert [phase.__name__ for phase in composition.PHASES] == EXPECTED_PHASES


def test_initialize_components_runs_every_phase_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def recorder(name: str) -> Callable[[object], None]:
        def phase(runtime: object) -> None:
            calls.append(name)

        return phase

    monkeypatch.setattr(
        composition,
        "PHASES",
        tuple(recorder(name) for name in EXPECTED_PHASES),
    )
    composition.initialize_components(object())
    assert calls == EXPECTED_PHASES


def test_facade_initialize_components_delegates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        facade_module, "initialize_components", lambda runtime: calls.append(runtime)
    )
    runtime = object.__new__(ArtificialMemoryRuntime)
    runtime._initialize_components()
    assert calls == [runtime]


def test_facade_does_not_own_component_wiring() -> None:
    source = Path(facade_module.__file__).read_text(encoding="utf-8")
    assert "initialize_components(self)" in source
    # A representative engine constructor must not creep back into the facade.
    assert "create_federated_memory_engine(" not in source
    assert "ConsolidationEngine(" not in source


def test_built_runtime_wires_the_core_phases(tmp_path: Path) -> None:
    runtime = ArtificialMemoryRuntime(
        RuntimeConfig(
            database_path=str(tmp_path / "memory.db"),
            vector_index_path=str(tmp_path / "vector_index"),
        )
    )
    try:
        assert runtime.store is not None
        assert runtime.conversation_manager is not None
        assert runtime.recall_engine is not None
        assert runtime.context_builder is not None
        assert runtime.pipeline_wrapper is not None
        assert runtime.belief_engine is not None
        assert runtime.dependency_graph is not None
        assert runtime.healer is not None
        assert runtime.debugger is not None
        assert runtime.time_travel_engine is not None
        assert runtime.impact_analyzer is not None
        assert runtime.governance_engine is not None
        assert runtime.retention_engine is not None
        assert runtime.metrics_collector is not None
        assert runtime.llm_manager is not None
        # Research stays lazy: constructing the runtime must not build it.
        assert runtime._research_platform is None
    finally:
        runtime.close()
