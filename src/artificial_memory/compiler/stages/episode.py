from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import datetime

from artificial_memory.compiler.pipeline import (
    BaseStage,
    CompilerContext,
    Diagnostic,
)
from artificial_memory.compression.compressor import RuleBasedCompressor
from artificial_memory.core.ir import (
    AccessRecord,
    ConfidenceProfile,
    LifecycleState,
    MemoryIdentity,
    MemoryIR,
    MemoryType,
    ProvenanceChain,
    ProvenanceLink,
    ResolutionLevel,
    SemanticContent,
    TemporalScope,
)


class EpisodeConstructionStage(BaseStage):
    """Create the conversation-level LIGHT/EPISODE/SEMANTIC summaries.

    The legacy batch compiler always wrote these three summaries; the stage
    pipeline used to write only LIGHT.  Producing all three here lets the stage
    pipeline become the authoritative write path without losing the summaries
    recall depends on.
    """

    def __init__(self):
        super().__init__("episode_construction")
        self.compressor = RuleBasedCompressor()

    def process(self, ctx: CompilerContext) -> CompilerContext:
        if not ctx.messages:
            return ctx

        full_content = '\n'.join(
            f"{m.role.value}: {m.content}" for m in ctx.messages
        )
        summaries: list[tuple[Callable[[str, dict], tuple[str, dict]],
                              ResolutionLevel, float, float]] = [
            (self.compressor.compress_light, ResolutionLevel.LIGHT, 0.70, 0.75),
            (self.compressor.compress_episode, ResolutionLevel.EPISODE, 0.75, 0.80),
            (self.compressor.compress_semantic, ResolutionLevel.SEMANTIC, 0.80, 0.85),
        ]
        for compress, resolution, importance, confidence in summaries:
            content, _meta = compress(full_content, {})
            ctx.memory_ir_list.append(self._create_summary_memory(
                ctx, content, resolution, importance, confidence
            ))

        return ctx

    def _create_summary_memory(
        self,
        ctx: CompilerContext,
        content: str,
        resolution: ResolutionLevel,
        importance: float,
        confidence: float,
    ) -> MemoryIR:
        now = datetime.now()
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

        return MemoryIR(
            identity=MemoryIdentity(memory_id=0, version=1, content_hash=content_hash),
            type=MemoryType.EPISODE if resolution != ResolutionLevel.SEMANTIC
            else MemoryType.SEMANTIC,
            resolution=resolution,
            semantic_content=SemanticContent(content=content),
            source=ProvenanceChain(
                source=ProvenanceLink(
                    conversation_id=ctx.conversation.id,
                    message_id=None,
                    timestamp=ctx.conversation.started_at,
                )
            ),
            temporal_scope=TemporalScope(
                valid_from=ctx.conversation.started_at,
                valid_until=None,
                created_at=now,
                updated_at=now,
            ),
            confidence=ConfidenceProfile(
                memory_confidence=confidence,
                retrieval_confidence=importance,
                temporal_confidence=1.0,
                source_confidence=0.9,
                overall=confidence,
            ),
            importance=importance,
            dependencies=[], relations=[], compression_history=[],
            access_history=AccessRecord(),
            lifecycle_state=LifecycleState.HOT,
        )

    def validate_output(self, ctx: CompilerContext) -> list[Diagnostic]:
        return []
