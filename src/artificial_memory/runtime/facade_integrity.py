"""Mixin extracted from RuntimeFacade: Integrity checks, healing, and recall/context/compilation tracing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

from artificial_memory.core.models import (
    Memory,
    RecallLevel,
    ResolutionLevel,
)
from artificial_memory.memory.debugger import (
    CompilationTrace,
    ContextTrace,
    RecallTrace,
)

# Phase 3: Memory Evolution & Belief
# Phase 7: Multi-Agent & Enterprise
from artificial_memory.memory.healing import (
    HealingResult,
)

# Phase 4: Memory Integrity & Debugging
from artificial_memory.memory.integrity import (
    IntegrityReport,
)
from artificial_memory.memory.stale import StalenessAssessment
from artificial_memory.memory.validation import (
    CompressionValidationReport,
)
from artificial_memory.recall.adaptive import RecallBudget

# Phase 5: Temporal & Debugging Research
from artificial_memory.runtime.facade_state import RuntimeState


class IntegrityFacadeMixin(RuntimeState):
    """Integrity checks, healing, and recall/context/compilation tracing."""

    async def check_integrity(self, memory_id: int) -> IntegrityReport:
        """Run full integrity check on a memory."""
        memory = self.store.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")
        return self.integrity_metrics.compute_overall_integrity(memory)

    async def scan_integrity(self, topic_id: int, limit: int = 100) -> list[IntegrityReport]:
        """Scan all memories in a topic for integrity issues."""
        return self.integrity_metrics.scan_topic(topic_id, limit)

    async def validate_compression(
        self,
        memory_id: int,
        target_resolution: ResolutionLevel,
    ) -> CompressionValidationReport:
        """Validate compression quality for a specific resolution."""
        memory = self.store.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")
        return self.compression_validator.validate_compression(memory, target_resolution)

    async def validate_all_versions(self, memory_id: int) -> list[CompressionValidationReport]:
        """Validate all compressed versions of a memory."""
        memory = self.store.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")
        return self.compression_validator.validate_all_versions(memory)

    async def detect_stale_memories(
        self,
        topic_id: int,
        limit: int = 100,
    ) -> list[StalenessAssessment]:
        """Detect stale memories in a topic."""
        return self.stale_detector.scan_topic(topic_id, limit)

    async def get_stale_summary(self, topic_id: int) -> dict[str, Any]:
        """Get summary of stale memories in a topic."""
        return self.stale_detector.get_stale_summary(topic_id)

    async def auto_heal_memory(self, memory_id: int) -> list[HealingResult]:
        """Automatically diagnose and heal all issues for a memory."""
        memory = self.store.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")

        report = self.healer.diagnose(memory)
        if not report.has_critical and not report.has_warnings:
            return []

        plan = self.healer.create_healing_plan(report)
        return self.healer.execute_plan(plan)

    async def heal_topic(self, topic_id: int, max_issues: int = 50) -> list[HealingResult]:
        """Heal all issues in a topic."""
        return self.healer.heal_topic(topic_id, max_issues)

    async def trace_recall(
        self,
        query: str,
        topic: str | None = None,
        topic_id: int | None = None,
        level: RecallLevel = RecallLevel.CURRENT_ONLY,
        max_tokens: int = 4000,
    ) -> RecallTrace:
        """Execute recall with full debugging trace."""
        topic_id = topic_id
        if topic and not topic_id:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.debugger.trace_recall(query, topic_id, level, max_tokens)

    async def explain_recall_trace(self, trace: RecallTrace) -> dict[str, Any]:
        """Generate human-readable explanation from recall trace."""
        return self.debugger.explain_recall(trace)

    async def trace_context_build(
        self,
        query: str,
        topic_id: int | None = None,
        max_tokens: int = 8000,
        current_memories: list[Memory] | None = None,
    ) -> ContextTrace:
        """Execute context building with full tracing."""
        return self.debugger.trace_context_build(query, topic_id, max_tokens, current_memories)

    async def explain_context_trace(self, trace: ContextTrace) -> dict[str, Any]:
        """Explain why context was built this way."""
        return self.debugger.explain_context(trace)

    async def trace_compilation(
        self,
        conversation_id: int,
    ) -> CompilationTrace:
        """Execute memory compilation with full tracing."""
        conv = self.store.get_conversation(conversation_id)
        if not conv:
            raise ValueError(f"Conversation {conversation_id} not found")
        messages = self.store.get_messages(conversation_id)
        return self.debugger.trace_compilation(conv, messages)

    async def explain_compilation_trace(self, trace: CompilationTrace) -> dict[str, Any]:
        """Explain compilation decisions."""
        return self.debugger.explain_compilation(trace)

    async def inspect_memory(self, memory_id: int) -> dict[str, Any]:
        """Complete inspection of a memory with all diagnostics."""
        return self.debugger.inspect_memory(memory_id)

    async def get_debug_history(
        self,
        trace_type: str = "all",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Get recent debug traces."""
        return self.debugger.get_recent_traces(trace_type, limit)

    async def adaptive_recall_with_explanation(
        self,
        query: str,
        topic: str,
        max_tokens: int = 4000,
        weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Adaptive recall with full explanation of selection."""
        topic_obj = self.conversation_manager.get_or_create_topic(topic)
        budget = RecallBudget(max_tokens=max_tokens)
        if weights:
            budget.weights = weights

        selected, tokens, scored = self._adaptive_recall_engine.adaptive_recall(
            query, topic_obj.id, budget, max_tokens
        )

        explanation = self._adaptive_recall_engine.explain_selection(query, topic_obj.id, budget)

        return {
            "selected": [
                {"id": m.id, "type": m.memory_type.value, "content": m.content[:200]}
                for m in selected
            ],
            "tokens": tokens,
            "scored_count": len(scored),
            "explanation": explanation,
        }
