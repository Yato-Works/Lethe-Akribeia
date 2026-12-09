"""Content and fact-triple dedupe in ``OptimizationStage``.

``artificial_memory_gen``'s ``evidence_fuser`` removes facts that are identical
either by content or by canonical ``(entity, property, value)`` triple.  The
product ports that intent onto ``MemoryIR`` using its own deterministic
extractor (``recall.conflict_surface``), with deliberately narrower rules:

* the memory type is part of both keys;
* a record is dropped only when *all* of its triples were already seen;
* conversation-level summaries (``message_id is None``) are exempt.

These tests pin each of those boundaries so a later port cannot silently widen
the drop criteria and lose evidence.
"""

from __future__ import annotations

import hashlib
from datetime import datetime

from artificial_memory.compiler.pipeline import CompilerContext
from artificial_memory.compiler.stages.optimization import OptimizationStage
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
from artificial_memory.core.models import Conversation


def _memory(
    content: str,
    memory_type: MemoryType = MemoryType.SEMANTIC,
    message_id: int | None = 2,
    timestamp: datetime | None = None,
) -> MemoryIR:
    timestamp = timestamp or datetime(2026, 1, 1, 9, 0, 0)
    return MemoryIR(
        identity=MemoryIdentity(
            memory_id=0,
            version=1,
            content_hash=hashlib.sha256(content.encode()).hexdigest()[:16],
        ),
        type=memory_type,
        resolution=ResolutionLevel.SEMANTIC,
        semantic_content=SemanticContent(content=content),
        source=ProvenanceChain(
            source=ProvenanceLink(
                conversation_id=1,
                message_id=message_id,
                timestamp=timestamp,
            )
        ),
        temporal_scope=TemporalScope(
            valid_from=timestamp,
            valid_until=None,
            created_at=timestamp,
            updated_at=timestamp,
        ),
        confidence=ConfidenceProfile(
            memory_confidence=0.8,
            retrieval_confidence=0.8,
            temporal_confidence=1.0,
            source_confidence=0.9,
            overall=0.8,
        ),
        importance=0.5,
        access_history=AccessRecord(),
        lifecycle_state=LifecycleState.HOT,
    )


def _dedupe(*memories: MemoryIR) -> list[MemoryIR]:
    ctx = CompilerContext(
        conversation=Conversation(
            topic_id=1, title="dedupe", started_at=datetime(2026, 1, 1, 9, 0, 0)
        ),
        messages=[],
        memory_ir_list=list(memories),
    )
    return OptimizationStage().process(ctx).memory_ir_list


def test_identical_content_same_type_is_deduplicated() -> None:
    survivor = _memory("We decided to use PostgreSQL as the database.")
    duplicate = _memory("We decided to use PostgreSQL as the database.")

    result = _dedupe(survivor, duplicate)

    assert len(result) == 1
    assert result[0] is survivor


def test_case_and_whitespace_duplicate_same_type_is_deduplicated() -> None:
    survivor = _memory("We decided to use PostgreSQL as the database.")
    messy = _memory("  we DECIDED to use   PostgreSQL as the database.  ")

    result = _dedupe(survivor, messy)

    assert len(result) == 1
    assert result[0] is survivor


def test_same_content_different_type_is_kept() -> None:
    decision = _memory(
        "We decided to use PostgreSQL as the database.", MemoryType.DECISION
    )
    semantic = _memory(
        "We decided to use PostgreSQL as the database.", MemoryType.SEMANTIC
    )

    result = _dedupe(decision, semantic)

    assert len(result) == 2
    assert {mem.type for mem in result} == {MemoryType.DECISION, MemoryType.SEMANTIC}


def test_same_triple_different_prose_is_deduplicated() -> None:
    # Different surface text, same ``(project, cache layer, redis)`` assertion.
    first = _memory("The cache layer is on redis for project alpha.", message_id=2)
    restated = _memory("For project alpha, the cache layer is on redis.", message_id=3)

    result = _dedupe(first, restated)

    assert len(result) == 1
    assert result[0] is first


def test_same_triple_different_type_is_kept() -> None:
    decision = _memory(
        "The cache layer is on redis for project alpha.",
        MemoryType.DECISION,
        message_id=2,
    )
    semantic = _memory(
        "For project alpha, the cache layer is on redis.",
        MemoryType.SEMANTIC,
        message_id=3,
    )

    result = _dedupe(decision, semantic)

    assert len(result) == 2
    assert {mem.type for mem in result} == {MemoryType.DECISION, MemoryType.SEMANTIC}


def test_different_values_are_kept() -> None:
    redis = _memory("The cache layer is on redis for project alpha.", message_id=2)
    memcached = _memory(
        "The cache layer is on memcached for project alpha.", message_id=3
    )

    result = _dedupe(redis, memcached)

    assert len(result) == 2
    assert {mem.semantic_content.content for mem in result} == {
        "The cache layer is on redis for project alpha.",
        "The cache layer is on memcached for project alpha.",
    }


def test_conversation_summary_is_exempt_from_triple_dedupe() -> None:
    # Same extracted assertion, but these are conversation-level summaries that
    # intentionally restate per-message facts, so both must survive.
    first = _memory(
        "The cache layer is on redis for project alpha.", message_id=None
    )
    second = _memory(
        "For project alpha, the cache layer is on redis.", message_id=None
    )

    result = _dedupe(first, second)

    assert len(result) == 2


def test_multi_fact_record_is_kept_when_one_fact_repeats() -> None:
    single = _memory(
        "The cache layer is on redis for project alpha.", message_id=2
    )
    multi = _memory(
        "The cache layer is on redis for project alpha. "
        "The queue is on kafka for project alpha.",
        message_id=3,
    )

    result = _dedupe(single, multi)

    # ``multi`` shares one triple but also asserts a new one, so it is not a
    # subset of what was seen and must not be dropped.
    assert len(result) == 2
    assert multi in result


def test_record_without_project_anchor_falls_back_to_content_only() -> None:
    # The extractor is project-scoped; without ``for project <name>`` the same
    # assertion in different prose is not triple-deduped.
    first = _memory("The cache layer is on redis.", message_id=2)
    second = _memory("For the moment, the cache layer is on redis.", message_id=3)

    result = _dedupe(first, second)

    assert len(result) == 2


def test_merge_similar_leaves_distinct_records_alone() -> None:
    # ``_merge_similar`` must not remove or rewrite merely-similar evidence.
    redis = _memory("The cache layer is on redis for project alpha.", message_id=2)
    memcached = _memory(
        "The cache layer is on memcached for project alpha.", message_id=3
    )

    result = _dedupe(redis, memcached)

    assert result == [redis, memcached]
