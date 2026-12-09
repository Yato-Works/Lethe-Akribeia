from __future__ import annotations

from artificial_memory.compiler.pipeline import (
    BaseStage,
    CompilerContext,
    Diagnostic,
)
from artificial_memory.core.ir import LifecycleState, MemoryIR, MemoryType
from artificial_memory.recall.conflict_surface import iter_assertions, project_subject


class OptimizationStage(BaseStage):
    """Deduplicate, merge similar, assign final LifecycleState."""

    def __init__(self):
        super().__init__("optimization")

    def process(self, ctx: CompilerContext) -> CompilerContext:
        # Deduplicate memories with identical content or identical facts
        ctx.memory_ir_list = self._deduplicate(ctx.memory_ir_list)

        # Merge similar memories of same type
        ctx.memory_ir_list = self._merge_similar(ctx.memory_ir_list)

        # Assign final lifecycle state based on content and type
        for mem in ctx.memory_ir_list:
            mem.lifecycle_state = self._assign_lifecycle(mem)

        return ctx

    def _deduplicate(self, memories: list[MemoryIR]) -> list[MemoryIR]:
        """Drop redundant memories by normalized content and by fact triple.

        Content dedupe is scoped by memory type: a DECISION and a SEMANTIC
        summary of the same turn legitimately share the source text.  Triple
        dedupe mirrors ``artificial_memory_gen``'s ``evidence_fuser`` using the
        product's existing deterministic extractor
        (``recall.conflict_surface``), with three deliberate conservative
        differences:

        * the memory type is part of the key, so a DECISION and a SEMANTIC
          record of the same fact both survive;
        * a memory is dropped only when *all* of its extracted triples were
          already seen, so a multi-fact record is never discarded for one
          repeated assertion;
        * conversation-level summaries (``message_id is None``) are exempt,
          because they intentionally restate per-message facts.
        """
        if len(memories) <= 1:
            return memories

        unique = []
        seen_content: set[tuple[MemoryType, str]] = set()
        seen_triples: set[tuple[MemoryType, str, str, str]] = set()

        for mem in memories:
            content_key = (mem.type, self._normalize_content(mem.semantic_content.content))
            triple_keys = self._triple_keys(mem)
            if content_key in seen_content:
                continue
            if triple_keys and triple_keys <= seen_triples:
                continue
            seen_content.add(content_key)
            seen_triples.update(triple_keys)
            unique.append(mem)

        return unique

    @staticmethod
    def _normalize_content(content: str) -> str:
        """Case/whitespace-insensitive form used for exact-content dedupe."""
        return " ".join(content.lower().split())

    @staticmethod
    def _triple_keys(mem: MemoryIR) -> set[tuple[MemoryType, str, str, str]]:
        """``(type, entity, property, value)`` keys for a per-message memory.

        Reuses ``recall.conflict_surface`` so the write path and the conflict
        detector agree on what an assertion is.  Records with no project anchor
        fall back to content-only dedupe (the extractor is project-scoped).
        """
        if mem.source.source.message_id is None:
            return set()
        content = mem.semantic_content.content
        entities = project_subject(content)
        if not entities:
            return set()

        keys: set[tuple[MemoryType, str, str, str]] = set()
        for entity in entities:
            for prop, value in iter_assertions(content):
                normalized_value = value.lower().strip()
                if prop and normalized_value:
                    keys.add((mem.type, entity, prop, normalized_value))
        return keys

    def _merge_similar(self, memories: list[MemoryIR]) -> list[MemoryIR]:
        """Leave non-identical memories alone.

        Identical facts are already removed by :meth:`_deduplicate`.  Merging
        merely *similar* memories would have to combine provenance and content,
        which needs a semantic-similarity signal this deterministic stage does
        not have; deferring it avoids silently rewriting evidence.
        """
        return memories

    def _assign_lifecycle(self, mem: MemoryIR) -> LifecycleState:
        """Assign lifecycle state based on type, importance, age."""
        # A temporal supersession already retired this record; do not resurrect
        # it as HOT just because its type is DECISION.
        if mem.temporal_scope.valid_until is not None:
            return mem.lifecycle_state
        if mem.lifecycle_state in (LifecycleState.ARCHIVED, LifecycleState.DEEP_ARCHIVED):
            return mem.lifecycle_state

        # CURRENT memories are always HOT
        if mem.type.value == "current":
            return LifecycleState.HOT

        # DECISION memories start HOT, cool to WARM
        if mem.type.value == "decision":
            return LifecycleState.HOT

        # TIMELINE memories are WARM
        if mem.type.value == "timeline":
            return LifecycleState.WARM

        # SEMANTIC/EPISODE: base on importance
        if mem.importance >= 0.8:
            return LifecycleState.HOT
        elif mem.importance >= 0.5:
            return LifecycleState.WARM
        else:
            return LifecycleState.COLD

    def validate_output(self, ctx: CompilerContext) -> list[Diagnostic]:
        return []
