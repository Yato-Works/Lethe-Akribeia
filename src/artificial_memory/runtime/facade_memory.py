"""Mixin extracted from RuntimeFacade: Core memory API: ingest, recall, context, and memory mutation."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from artificial_memory.core.ir import (
    BudgetAllocation,
    ContextIR,
    MemoryIR,
)
from artificial_memory.core.ir import (
    ResolutionLevel as IRResolutionLevel,
)
from artificial_memory.core.models import (
    Memory,
    MemoryStatus,
    MemoryType,
    RecallLevel,
    ResolutionLevel,
)

# Phase 3: Memory Evolution & Belief
# Phase 7: Multi-Agent & Enterprise
# Phase 4: Memory Integrity & Debugging
from artificial_memory.memory.synthesis import (
    MIN_OBSERVATIONS,
    covered_subjects,
    group_by_subject,
    synthesis_memory,
    synthesize,
)

# Phase 5: Temporal & Debugging Research
from artificial_memory.runtime.facade_state import RuntimeState
from artificial_memory.runtime.results import (
    ChatResult,
    MemoryInspection,
    RecallExplanation,
    RecallResult,
    TimelineResult,
)


class MemoryFacadeMixin(RuntimeState):
    """Core memory API: ingest, recall, context, and memory mutation."""

    def forget(self, memory_id: int) -> bool:
        """Delete a derived memory and remove it from vector recall.

        Original conversation messages remain in storage.
        """
        if self.store.get_memory(memory_id) is None:
            return False
        if not self.store.delete_memory(memory_id):
            return False
        self.vector_search_engine.remove_memory(memory_id)
        return True

    async def chat(
        self,
        message: str,
        topic: str,
        conversation_id: int | None = None,
        provider: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4000,
        use_context: bool = True,
        recall_level: int = 2,
    ) -> ChatResult:
        """Chat with LLM using full Context Runtime."""
        result = await self.llm_manager.chat(
            user_message=message,
            topic_path=topic,
            conversation_id=conversation_id,
            provider_name=provider or self.config.default_provider,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
            use_context=use_context,
            recall_level=recall_level,
        )

        # Build ContextIR for inspection/debugging
        context_ir = None
        topic_id = result.get("topic_id")
        if use_context and topic_id:
            current_memories = self.store.get_memories(
                topic_id=topic_id,
                is_current=True,
                status=MemoryStatus.ACTIVE
            )
            self.context_builder.build_context(
                message, topic_id, self.config.max_context_tokens, current_memories
            )
            stats = self.context_builder.get_context_stats()
            budget = BudgetAllocation(
                high=stats.budget_allocation.high if stats.budget_allocation else 0,
                medium=stats.budget_allocation.medium if stats.budget_allocation else 0,
                low=stats.budget_allocation.low if stats.budget_allocation else 0,
            )
            system_prompt = self.context_builder.build_system_prompt(topic)
            context_ir = ContextIR(
                query=message,
                budget=budget,
                parts=[],  # Would be populated from builder internals
                stats=stats,
                system_prompt=system_prompt,
            )

        return ChatResult(
            response=result["response"],
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            total_tokens=result["total_tokens"],
            model=result["model"],
            context_used=result["context_used"],
            topic_id=result.get("topic_id"),
            context_ir=context_ir,
            deterministic=result.get("deterministic", False),
            deterministic_detail=result.get("deterministic_detail"),
            deterministic_source=result.get("deterministic_source"),
            deterministic_confidence=result.get("deterministic_confidence"),
        )

    async def remember(
        self,
        content: str,
        topic: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        resolution: ResolutionLevel = ResolutionLevel.SEMANTIC,
        importance: float = 0.7,
        confidence: float = 0.8,
        occurred_at: datetime | None = None,
    ) -> MemoryIR:
        """Explicitly store a memory.

        ``occurred_at`` (M15.2): when the caller knows when the content
        actually happened, it can state it, and ``valid_from`` carries it
        through -- the builder's provenance label then reflects the real
        time point instead of collapsing everything to the ingest date.
        Default ``None`` keeps every pre-existing call byte-identical
        (wall-clock ``now()``).
        """
        topic_obj = self.conversation_manager.get_or_create_topic(topic)

        memory = Memory(
            topic_id=topic_obj.id,
            memory_type=memory_type,
            content=content,
            resolution=resolution,
            importance=importance,
            confidence=confidence,
            status=MemoryStatus.ACTIVE,
            valid_from=occurred_at
            or __import__('datetime').datetime.now(),
            is_current=True,
        )
        memory = self.store.create_memory(memory)

        # Create compressed versions
        self.memory_compiler._create_compressed_versions(memory)

        # Convert to IR
        return self.memory_ir_adapter.to_ir(memory)

    def synthesize_topic(
        self,
        topic: str,
        generate: Callable[[str], str],
        *,
        min_observations: int = MIN_OBSERVATIONS,
        importance: float = 0.8,
        confidence: float = 0.6,
    ) -> list[str]:
        """Write one synthesis memory per project subject of a topic (M20).

        ``generate`` receives a group's evidence lines and returns one
        sentence; the caller owns the model, so this method has no LLM
        dependency and is testable with a pure function.  No-op returning
        ``[]`` unless ``RuntimeConfig.synthesis_memory`` is on, which keeps the
        frozen ingest path untouched.

        Returns the stored contents, in group order, so a harness can record
        exactly what the write side produced.
        """
        if not self.config.synthesis_memory:
            return []
        topic_obj = self.conversation_manager.get_or_create_topic(topic)
        memories = self.store.get_memories(
            topic_id=topic_obj.id,
            status=MemoryStatus.ACTIVE,
            is_current=True,
            limit=10000,
        )
        groups = group_by_subject(
            memories, min_observations, covered_subjects(memories))
        written: list[str] = []
        for group, text in synthesize(groups, generate):
            memory = synthesis_memory(
                group,
                text,
                topic_obj.id,
                importance=importance,
                confidence=confidence,
            )
            memory.valid_from = datetime.now()
            stored = self.store.create_memory(memory)
            written.append(stored.content)
        return written

    async def recall(
        self,
        query: str,
        topic: str,
        level: int = 2,
        max_tokens: int = 4000,
    ) -> RecallResult:
        """Recall memories with full provenance."""
        topic_obj = self.conversation_manager.get_or_create_topic(topic)
        recall_level = RecallLevel(level)

        memories, tokens = self.recall_engine.recall(
            query, topic_obj.id, recall_level, max_tokens
        )

        # Convert to IR
        memory_irs = self.memory_ir_adapter.batch_to_ir(memories)

        # Build context for provenance
        context_ir = self._build_context_ir(query, topic_obj.id, max_tokens)

        return RecallResult(
            query=query,
            level=recall_level,
            memories_retrieved=len(memories),
            tokens=tokens,
            memories=memory_irs,
            context_ir=context_ir,
        )

    async def expand(
        self,
        memory_id: int,
        target_resolution: ResolutionLevel,
    ) -> MemoryIR:
        """Expand memory to higher resolution (lower number)."""
        memory = self.store.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")

        expanded = self.recall_engine.expand_resolution(memory, target_resolution)
        if not expanded:
            raise ValueError(f"No version available at {target_resolution.name}")

        # Convert to IR with expanded content
        ir = self.memory_ir_adapter.to_ir(memory)
        ir.semantic_content.content = expanded.content
        ir.resolution = IRResolutionLevel(target_resolution.value)

        return ir

    async def trace(self, memory_id: int) -> MemoryInspection:
        """Full provenance trace for a memory."""
        memory = self.store.get_memory(memory_id)
        if not memory:
            raise ValueError(f"Memory {memory_id} not found")

        ir = self.memory_ir_adapter.to_ir(memory)
        provenance_chain = self.recall_engine.get_memory_provenance(memory)
        provenance_irs = [self.memory_ir_adapter.to_ir(m) for m in provenance_chain]

        full_prov = self.recall_engine.get_full_provenance(memory)

        return MemoryInspection(
            memory_id=memory_id,
            memory_ir=ir,
            provenance_chain=provenance_irs,
            source_conversation=full_prov.get("source_conversation"),
            source_messages=full_prov.get("source_messages", []),
            exact_source_message=full_prov.get("exact_source_message"),
        )

    async def timeline(self, topic: str, limit: int = 100) -> TimelineResult:
        """Get timeline for a topic."""
        topic_obj = self.conversation_manager.get_or_create_topic(topic)
        memories = self.store.get_memories(
            topic_id=topic_obj.id,
            memory_type=MemoryType.TIMELINE,
            status=MemoryStatus.ACTIVE
        )
        memories.sort(key=lambda m: m.valid_from or m.created_at)

        events = []
        for mem in memories[:limit]:
            date_str = (mem.valid_from or mem.created_at).strftime('%Y-%m-%d')
            events.append({
                "date": date_str,
                "content": mem.content,
                "memory_id": mem.id,
            })

        return TimelineResult(topic=topic, events=events)

    async def explain(self, query: str, topic: str) -> RecallExplanation:
        """Explain how recall would work for a query."""
        topic_obj = self.conversation_manager.get_or_create_topic(topic)
        explanation = self.human_recall_engine.get_recall_explanation(query, topic_obj.id)

        return RecallExplanation(
            query=explanation["query"],
            mode=explanation["mode"],
            resolution=explanation["resolution"],
            confidence=explanation["confidence"],
            memories_retrieved=explanation["memories_retrieved"],
            reasoning=explanation["reasoning"],
            adaptations=explanation["adaptations"],
        )

    def inspect(self, memory_id: int) -> MemoryInspection:
        """Debug inspection of a memory (sync version)."""
        import asyncio
        return asyncio.run(self.trace(memory_id))

    async def revise_memory(
        self,
        memory_id: int,
        new_evidence: str,
        evidence_source: str = "conversation",
        confidence: float = 0.8,
        supersede: bool = False,
    ) -> MemoryIR:
        """Revise a memory with new evidence."""
        memory = self.evolution_engine.revise_memory(
            memory_id, new_evidence, evidence_source, confidence, supersede
        )
        return self.memory_ir_adapter.to_ir(memory)

    async def merge_memories(
        self,
        memory_ids: list[int],
        strategy: str = "combine",
        new_type: MemoryType | None = None,
    ) -> MemoryIR:
        """Merge multiple memories into one."""
        merged = self.evolution_engine.merge_memories(memory_ids, strategy, new_type)
        return self.memory_ir_adapter.to_ir(merged)

    async def split_memory(
        self,
        memory_id: int,
        split_points: list[str],
    ) -> list[MemoryIR]:
        """Split a memory into multiple memories."""
        memories = self.evolution_engine.split_memory(memory_id, split_points)
        return [self.memory_ir_adapter.to_ir(m) for m in memories]

    async def reactivate_memory(self, memory_id: int) -> MemoryIR:
        """Reactivate an archived memory."""
        memory = self.evolution_engine.reactivate_memory(memory_id)
        return self.memory_ir_adapter.to_ir(memory)

    async def heal_memory(
        self,
        memory_id: int,
        issue_type: str,
        repair_action: str,
    ) -> MemoryIR:
        """Heal a memory from integrity issues."""
        memory = self.evolution_engine.heal_memory(memory_id, issue_type, repair_action)
        return self.memory_ir_adapter.to_ir(memory)
