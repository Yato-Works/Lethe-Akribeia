"""End-to-end offline smoke test: the README quickstart path.

The point is not retrieval quality. It is that a fresh install with no
network and no optional extras can store and recall a memory, including the
tiktoken-unavailable fallback.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from artificial_memory.core import tokens
from artificial_memory.runtime import RuntimeConfig, create_runtime

pytestmark = pytest.mark.offline


def _fail_get_encoding(*args: object, **kwargs: object) -> None:
    raise RuntimeError("offline: BPE data unavailable")


@pytest.mark.asyncio
async def test_quickstart_runs_without_tiktoken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tokens, "_encoding", None)
    monkeypatch.setattr(tokens, "_encoding_unavailable", False)
    monkeypatch.setattr("tiktoken.get_encoding", _fail_get_encoding)

    config = RuntimeConfig(
        database_path=str(tmp_path / "memory.db"),
        memory_files_path=str(tmp_path / "memory_files"),
        vector_index_path=str(tmp_path / "vector_index"),
        enable_auth=False,
        enable_federation=False,
        enable_governance=False,
        enable_audit=False,
        enable_retention=False,
        enable_metrics=False,
    )
    runtime = create_runtime(config)
    try:
        topic = "Project/Akribeia"
        with pytest.warns(RuntimeWarning, match="falling back"):
            await runtime.remember(
                "The initial release is scheduled for 2026-09-30.",
                topic=topic,
            )
        await runtime.remember("Alice owns the release checklist.", topic=topic)

        result = await runtime.recall("When is the release?", topic=topic)
        contents = [memory.semantic_content.content for memory in result.memories]
        assert "The initial release is scheduled for 2026-09-30." in contents
    finally:
        runtime.close()
