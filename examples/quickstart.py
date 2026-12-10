"""Minimal offline Lethe Akribeia example.

No LLM, no network, no optional extras: SQLite plus the deterministic
retrieval/context path. Run from the repository root after
``pip install -e .``:

    python examples/quickstart.py
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from artificial_memory.runtime import RuntimeConfig, create_runtime


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = RuntimeConfig(
            database_path=os.path.join(tmp, "memory.db"),
            memory_files_path=os.path.join(tmp, "memory_files"),
            vector_index_path=os.path.join(tmp, "vector_index"),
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
            await runtime.remember(
                "The initial release is scheduled for 2026-09-30.",
                topic=topic,
            )
            await runtime.remember(
                "Alice owns the release checklist.",
                topic=topic,
            )

            result = await runtime.recall("When is the release?", topic=topic)
            print(f"retrieved {result.memories_retrieved} memories")
            for memory in result.memories:
                print(f"- {memory.semantic_content.content}")
        finally:
            await runtime.aclose()


if __name__ == "__main__":
    asyncio.run(main())
