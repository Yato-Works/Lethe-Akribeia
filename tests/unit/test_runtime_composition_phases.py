"""Focused tests for the composition phases.

Each phase is called directly on a plain stub object, so these tests prove the
wiring works without constructing the facade or its mixins. Later phases are fed
by earlier ones in dependency order, matching ``composition.PHASES``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from artificial_memory.memory.null_search import NullVectorSearchEngine
from artificial_memory.recall.engine import BasicRecallEngine
from artificial_memory.runtime import composition
from artificial_memory.runtime.config import RuntimeConfig
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


class _RuntimeStub:
    """The minimum surface the composition phases rely on."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config

    def _store_snapshot(self, owner_id: int | None = None) -> list[Any]:
        return []


def _runtime(tmp_path: Path, **overrides: object) -> Any:
    config = RuntimeConfig(
        database_path=str(tmp_path / "memory.db"),
        vector_index_path=str(tmp_path / "vector_index"),
        **overrides,  # type: ignore[arg-type]
    )
    return _RuntimeStub(config)


def _stored_runtime(tmp_path: Path, **overrides: object) -> Any:
    runtime = _runtime(tmp_path, **overrides)
    composition.build_storage(runtime)
    return runtime


def test_build_storage_opens_sqlite(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    composition.build_storage(runtime)
    try:
        assert isinstance(runtime.store, SQLiteMemoryStore)
    finally:
        runtime.store.close()


def test_build_storage_does_not_build_engines(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    composition.build_storage(runtime)
    try:
        assert not hasattr(runtime, "recall_engine")
        assert not hasattr(runtime, "belief_engine")
    finally:
        runtime.store.close()


def test_build_storage_uses_postgres_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import artificial_memory.storage.postgres_store as postgres_store

    sentinel = object()
    urls: list[str] = []

    def fake_create(url: str) -> object:
        urls.append(url)
        return sentinel

    monkeypatch.setattr(postgres_store, "create_postgres_store", fake_create)
    runtime = _runtime(
        tmp_path,
        use_postgres=True,
        database_url="postgresql://example/lethe",
    )
    composition.build_storage(runtime)
    assert runtime.store is sentinel
    assert urls == ["postgresql://example/lethe"]


def test_build_core_selects_classic_recall(tmp_path: Path) -> None:
    runtime = _stored_runtime(
        tmp_path, lexical_recall=False, lexical_candidate_limit=7
    )
    try:
        composition.build_core(runtime)
        assert isinstance(runtime.recall_engine, BasicRecallEngine)
        assert runtime.recall_engine.lexical is False
        assert runtime.recall_engine.lexical_candidate_limit == 7
        assert runtime.context_builder is not None
        assert runtime.memory_compiler is not None
        assert runtime.pipeline_wrapper is not None
    finally:
        runtime.store.close()


def test_build_core_selects_deepseek(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import artificial_memory.recall.deepseek_engine as deepseek_engine

    sentinel = object()
    calls: list[tuple[object, dict[str, object]]] = []

    def fake_engine(store: object, **kwargs: object) -> object:
        calls.append((store, kwargs))
        return sentinel

    monkeypatch.setattr(deepseek_engine, "DeepSeekRecallEngine", fake_engine)
    runtime = _stored_runtime(tmp_path, retrieval_strategy="deepseek")
    try:
        composition.build_core(runtime)
        assert runtime.recall_engine is sentinel
        assert calls[0][0] is runtime.store
        assert calls[0][1] == {}
    finally:
        runtime.store.close()


def test_build_core_selects_deepseek_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import artificial_memory.recall.deepseek_engine as deepseek_engine
    import artificial_memory.recall.retrieval_cache as retrieval_cache

    sentinel = object()
    calls: list[dict[str, object]] = []

    class FakeGate:
        def __init__(self, pool_size: int, corpus_provider: object) -> None:
            self.pool_size = pool_size
            self.corpus_provider = corpus_provider

    def fake_engine(store: object, **kwargs: object) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(deepseek_engine, "DeepSeekRecallEngine", fake_engine)
    monkeypatch.setattr(retrieval_cache, "SessionGate", FakeGate)
    runtime = _stored_runtime(
        tmp_path,
        retrieval_strategy="deepseek_session",
        session_gate_pool=17,
        candidate_window=99,
    )
    try:
        composition.build_core(runtime)
        assert runtime.recall_engine is sentinel
        gate = calls[0]["gate"]
        assert isinstance(gate, FakeGate)
        assert gate.pool_size == 17
        assert gate.corpus_provider == runtime._store_snapshot
        assert calls[0]["candidate_window"] == 99
    finally:
        runtime.store.close()


def test_build_retrieval_falls_back_to_null_search(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import artificial_memory.memory.vector_search as vector_search

    class UnavailableVectorSearch:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("faiss is not installed")

    monkeypatch.setattr(
        vector_search, "VectorSearchEngine", UnavailableVectorSearch
    )
    runtime = _stored_runtime(tmp_path)
    try:
        composition.build_core(runtime)
        composition.build_retrieval(runtime)
        assert isinstance(runtime.vector_search_engine, NullVectorSearchEngine)
        assert runtime.ir_compiler is not None
        assert runtime.memory_ir_adapter is not None
    finally:
        runtime.store.close()


def test_belief_integrity_temporal_wire_on_a_plain_object(tmp_path: Path) -> None:
    runtime = _stored_runtime(tmp_path)
    try:
        composition.build_core(runtime)
        composition.build_belief(runtime)
        composition.build_integrity(runtime)
        composition.build_temporal(runtime)
        for name in (
            "consolidation_engine",
            "consolidation_scheduler",
            "evolution_engine",
            "belief_engine",
            "contradiction_detector",
            "dependency_graph",
            "counterfactual_engine",
            "integrity_metrics",
            "stale_detector",
            "compression_validator",
            "healer",
            "debugger",
            "time_travel_engine",
            "belief_history_engine",
            "context_reconstructor",
            "decision_tracer",
            "impact_analyzer",
        ):
            assert getattr(runtime, name) is not None, name
    finally:
        runtime.store.close()


def test_build_governance_wires_enterprise_engines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    runtime = _stored_runtime(tmp_path)
    try:
        composition.build_core(runtime)
        composition.build_belief(runtime)
        composition.build_governance(runtime)
        for name in (
            "federated_engine",
            "exchange_protocol",
            "trust_engine",
            "tenancy_manager",
            "governance_engine",
            "audit_logger",
            "retention_engine",
            "metrics_collector",
        ):
            assert getattr(runtime, name) is not None, name
    finally:
        runtime.store.close()


def test_build_llm_adds_ollama_only_by_default(tmp_path: Path) -> None:
    runtime = _stored_runtime(tmp_path)
    try:
        composition.build_core(runtime)
        composition.build_llm(runtime)
        assert set(runtime.llm_manager.providers) == {"ollama"}
        assert runtime.auth_service is None
        assert runtime._research_platform is None
    finally:
        runtime.store.close()


def test_build_llm_adds_openai_and_auth_when_configured(tmp_path: Path) -> None:
    runtime = _stored_runtime(
        tmp_path,
        enable_auth=True,
        jwt_secret="test-secret",
        openai_api_key="sk-test",
    )
    try:
        composition.build_core(runtime)
        composition.build_llm(runtime)
        assert set(runtime.llm_manager.providers) == {"ollama", "openai"}
        assert runtime.auth_service is not None
    finally:
        runtime.store.close()
