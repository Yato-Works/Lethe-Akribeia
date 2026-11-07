"""Vector engines must filter by owner during retrieval, not only afterwards.

The FAISS index and the pgvector table are global. These tests use scripted
engines, so they do not require FAISS, embeddings, or a database; they pin the
owner argument reaching the retrieval call and the FAISS allowed-id filter.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from artificial_memory.memory import vector_search as faiss_module
from artificial_memory.memory.vector_search import VectorSearchEngine


class _FakeIndex:
    def __init__(self, scores: list[float], indices: list[int]) -> None:
        self.ntotal = len(indices)
        self._scores = scores
        self._indices = indices
        self.requested_k: int | None = None

    def search(self, query_vector, k: int):
        self.requested_k = k
        return [self._scores], [self._indices]


def _faiss_engine(scores, indices, owned_ids):
    engine = object.__new__(VectorSearchEngine)
    engine.index = _FakeIndex(scores, indices)
    engine.id_to_memory_id = {idx: 100 + idx for idx in indices}
    engine._encode_text = lambda query: [0.0]
    engine.store = SimpleNamespace(
        get_memories=lambda owner_id=None, limit=100: [
            SimpleNamespace(id=memory_id) for memory_id in owned_ids
        ],
        get_memory=lambda memory_id: SimpleNamespace(
            topic_id=1, memory_type=SimpleNamespace(value="current")
        ),
    )
    return engine


def test_faiss_search_scans_the_whole_index_when_scoped_by_owner() -> None:
    engine = _faiss_engine([0.9, 0.8, 0.7], [0, 1, 2], owned_ids=[100, 102])

    results = engine.search("q", k=2, owner_id=7)

    assert [result.memory_id for result in results] == [100, 102]
    # A k*3 window could miss the caller's rows entirely; scoped searches scan
    # the whole index and filter.
    assert engine.index.requested_k == 3


def test_faiss_search_without_owner_keeps_the_narrow_window() -> None:
    engine = _faiss_engine(
        [0.9, 0.8, 0.7, 0.6, 0.5, 0.4], [0, 1, 2, 3, 4, 5], owned_ids=[]
    )

    results = engine.search("q", k=2)

    assert [result.memory_id for result in results] == [100, 101]
    assert engine.index.requested_k == 2 * 3


def test_pgvector_search_forwards_owner_to_the_store_and_keyword_scan() -> None:
    pytest.importorskip("psycopg")
    pytest.importorskip("pgvector")
    from artificial_memory.memory import pgvector_search as pg_module

    vector = SimpleNamespace(tolist=lambda: [0.1, 0.2])
    captured: dict[str, dict] = {}

    def fake_vector_search(**kwargs):
        captured["vector"] = kwargs
        return []

    def fake_get_memories(**kwargs):
        captured["keyword"] = kwargs
        return []

    engine = object.__new__(pg_module.PgVectorSearchEngine)
    engine._encode_text = lambda text: vector
    engine.store = SimpleNamespace(
        vector_search=fake_vector_search,
        get_memories=fake_get_memories,
    )

    assert engine.search("q", topic_id=3, k=4, owner_id=9) == []
    assert captured["vector"]["owner_id"] == 9
    assert captured["vector"]["topic_id"] == 3

    assert engine._keyword_search("q", topic_id=3, k=4, owner_id=9) == []
    assert captured["keyword"]["owner_id"] == 9


def test_engine_modules_are_importable_without_faiss() -> None:
    # Import must succeed whether or not FAISS is installed; the engine itself
    # only fails when used without it.
    assert hasattr(faiss_module, "FAISS_AVAILABLE")
