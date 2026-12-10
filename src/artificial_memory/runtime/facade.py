from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from types import TracebackType

    from artificial_memory.runtime.research_platform import ResearchPlatform

from artificial_memory.core.ir import (
    BudgetAllocation,
    ContextIR,
)
from artificial_memory.core.models import (
    MemoryStatus,
)
from artificial_memory.runtime.composition import initialize_components
from artificial_memory.runtime.config import RuntimeConfig
from artificial_memory.runtime.facade_beliefs import BeliefFacadeMixin
from artificial_memory.runtime.facade_integrity import IntegrityFacadeMixin
from artificial_memory.runtime.facade_memory import MemoryFacadeMixin
from artificial_memory.runtime.facade_research import ResearchFacadeMixin
from artificial_memory.runtime.facade_state import RuntimeState
from artificial_memory.runtime.facade_temporal import TemporalFacadeMixin
from artificial_memory.runtime.results import (
    ChatResult,
    MemoryInspection,
    RecallExplanation,
    RecallResult,
    TimelineResult,
)

__all__ = [
    "ArtificialMemoryRuntime",
    "ChatResult",
    "MemoryInspection",
    "RecallExplanation",
    "RecallResult",
    "RuntimeConfig",
    "TimelineResult",
    "create_runtime",
]


class ArtificialMemoryRuntime(
    MemoryFacadeMixin,
    BeliefFacadeMixin,
    IntegrityFacadeMixin,
    TemporalFacadeMixin,
    ResearchFacadeMixin,
    RuntimeState,
):
    """Unified facade for Artificial Memory Cognitive Runtime."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()
        self._initialize_components()

    def _initialize_components(self) -> None:
        """Wire the runtime through the composition root."""
        initialize_components(self)

    @property
    def research(self) -> ResearchPlatform:
        """Return the lazily-built research platform.

        Importing ``artificial_memory.research`` here, rather than at module
        import or construction time, keeps benchmark code out of the production
        memory path and lets research-less installs run the core runtime.
        """
        if self._research_platform is None:
            from artificial_memory.runtime.research_platform import ResearchPlatform

            self._research_platform = ResearchPlatform(self)
        return self._research_platform

    def _store_snapshot(self, owner_id: int | None = None) -> list[Any]:
        """Owner-scoped snapshot for SessionGate corpus statistics.

        Called by the gate only when its cached corpus size or owner is stale,
        so the cost is one scan per store growth, not per recall.  Returning
        every owner's rows would let one user's term frequencies influence
        another user's IDF ranking.
        """
        return self.store.get_memories(owner_id=owner_id, limit=100000)

    def _build_context_ir(self, query: str, topic_id: int, max_tokens: int) -> ContextIR:
        """Build ContextIR from context builder."""
        current_memories = self.store.get_memories(
            topic_id=topic_id,
            is_current=True,
            status=MemoryStatus.ACTIVE
        )
        self.context_builder.build_context(
            query, topic_id, max_tokens, current_memories
        )
        stats = self.context_builder.get_context_stats()

        budget = BudgetAllocation(
            high=stats.budget_allocation.high if stats.budget_allocation else 0,
            medium=stats.budget_allocation.medium if stats.budget_allocation else 0,
            low=stats.budget_allocation.low if stats.budget_allocation else 0,
        )

        return ContextIR(
            query=query,
            budget=budget,
            parts=[],
            stats=stats,
            system_prompt=self.context_builder.build_system_prompt("General"),
        )

    def close(self) -> None:
        """Clean up resources.

        HTTP clients need an event loop to close. When no loop is running
        (CLI, ``with`` blocks, sync tests) we close them synchronously through
        :meth:`aclose`; inside a running loop the caller must ``await``
        :meth:`aclose` instead, so only the store is released here.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.aclose())
        else:
            self.store.close()

    async def aclose(self) -> None:
        """Asynchronously release the LLM HTTP clients and the store."""
        llm_manager = getattr(self, "llm_manager", None)
        if llm_manager is not None:
            await llm_manager.aclose()
        self.store.close()

    def __enter__(self) -> ArtificialMemoryRuntime:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

def create_runtime(config: RuntimeConfig | None = None) -> ArtificialMemoryRuntime:
    """Factory function to create runtime."""
    return ArtificialMemoryRuntime(config)
