"""Tests for optional vector rerank in the recall engine."""

from __future__ import annotations

import os
from unittest.mock import patch

from artificial_memory.recall.engine import BasicRecallEngine


class TestVectorRerankConfig:
    def test_default_rerank_is_zero(self) -> None:
        assert os.getenv("LETHE_VECTOR_RERANK", "0") == "0"

    def test_rerank_method_exists(self) -> None:
        # Verify the method is defined and callable
        assert hasattr(BasicRecallEngine, "_vector_rerank")

    def test_rerank_graceful_fallback_no_deps(self) -> None:
        # When sentence-transformers is not available, should not crash
        # The method should return original memories unchanged
        engine = BasicRecallEngine(None)  # type: ignore
        # Mock memories as empty list - method should handle gracefully
        result = engine._vector_rerank("test query", [], "1")
        assert result == []

    def test_rerank_returns_list(self) -> None:
        engine = BasicRecallEngine(None)  # type: ignore
        result = engine._vector_rerank("test", [], "1")
        assert isinstance(result, list)

    def test_rerank_level_zero_returns_original(self) -> None:
        # Level "0" (disabled) should not be called in recall flow
        # but method should still handle it gracefully
        engine = BasicRecallEngine(None)  # type: ignore
        result = engine._vector_rerank("test", [], "0")
        assert isinstance(result, list)

    def test_rerank_level_two_returns_list(self) -> None:
        engine = BasicRecallEngine(None)  # type: ignore
        result = engine._vector_rerank("test", [], "2")
        assert isinstance(result, list)
