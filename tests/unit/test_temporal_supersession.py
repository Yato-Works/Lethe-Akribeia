"""Deterministic temporal supersession in ``TemporalLinkingStage``.

``artificial_memory_gen`` groups records by an explicit ``(entity, property)``
pair, which ``MemoryIR`` does not carry.  The product stage therefore uses the
narrower gate documented in ``compiler/stages/temporal.py``: a later decision
must contain an explicit change cue *and* share a salient subject token with
the earlier one.  These tests pin both the positive chain and the conservative
non-supersession cases.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta

import pytest

from artificial_memory.compiler.pipeline import CompilerContext, provisional_memory_id
from artificial_memory.compiler.stages.temporal import TemporalLinkingStage
from artificial_memory.core.ir import (
    AccessRecord,
    AssociationType,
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
from artificial_memory.core.models import Conversation, Message, MessageRole
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


def _conversation(started_at: datetime) -> Conversation:
    return Conversation(topic_id=1, title="temporal", started_at=started_at)


def _decision(
    content: str,
    timestamp: datetime,
    conversation_id: int = 1,
    message_id: int | None = None,
) -> MemoryIR:
    return MemoryIR(
        identity=MemoryIdentity(
            memory_id=0,
            version=1,
            content_hash=hashlib.sha256(content.encode()).hexdigest()[:16],
        ),
        type=MemoryType.DECISION,
        resolution=ResolutionLevel.SEMANTIC,
        semantic_content=SemanticContent(content=content),
        source=ProvenanceChain(
            source=ProvenanceLink(
                conversation_id=conversation_id,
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
            retrieval_confidence=0.85,
            temporal_confidence=1.0,
            source_confidence=0.9,
            overall=0.8,
        ),
        importance=0.85,
        access_history=AccessRecord(),
        lifecycle_state=LifecycleState.HOT,
    )


def _run(*memories: MemoryIR) -> CompilerContext:
    start = datetime(2026, 1, 1, 9, 0, 0)
    ctx = CompilerContext(
        conversation=_conversation(start),
        messages=[],
        memory_ir_list=list(memories),
    )
    return TemporalLinkingStage().process(ctx)


def test_explicit_change_supersedes_shared_subject() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    t1 = t0 + timedelta(minutes=10)
    older = _decision("We decided to use PostgreSQL as the database.", t0)
    newer = _decision(
        "We decided to switch from PostgreSQL to SQLite for the database.", t1
    )

    ctx = _run(older, newer)

    assert ctx.memory_ir_list[0].temporal_scope.valid_until == t1
    assert ctx.memory_ir_list[0].lifecycle_state is LifecycleState.ARCHIVED
    assert ctx.memory_ir_list[1].temporal_scope.valid_until is None
    assert ctx.memory_ir_list[1].lifecycle_state is LifecycleState.HOT

    relations = ctx.memory_ir_list[1].relations
    assert len(relations) == 1
    assert relations[0].association_type is AssociationType.SUPERSEDES
    assert relations[0].target_memory_id == provisional_memory_id(0)
    assert relations[0].strength == pytest.approx(0.9)


def test_same_subject_without_change_cue_is_not_superseded() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    older = _decision("We decided to use PostgreSQL as the database.", t0)
    newer = _decision(
        "We decided to use PostgreSQL for the production database.",
        t0 + timedelta(minutes=10),
    )

    ctx = _run(older, newer)

    assert ctx.memory_ir_list[0].temporal_scope.valid_until is None
    assert ctx.memory_ir_list[0].lifecycle_state is LifecycleState.HOT
    assert ctx.memory_ir_list[1].relations == []


def test_unrelated_decision_is_not_superseded() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    older = _decision("We decided to use PostgreSQL for the database.", t0)
    newer = _decision(
        "We decided to switch the frontend to React.",
        t0 + timedelta(minutes=10),
    )

    ctx = _run(older, newer)

    assert ctx.memory_ir_list[0].temporal_scope.valid_until is None
    assert ctx.memory_ir_list[0].lifecycle_state is LifecycleState.HOT
    assert ctx.memory_ir_list[1].relations == []


def test_chain_links_each_decision_to_its_nearest_successor() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    first = _decision("We decided to use PostgreSQL for the database.", t0)
    second = _decision(
        "We decided to switch from PostgreSQL to SQLite for the database.",
        t0 + timedelta(minutes=5),
    )
    third = _decision(
        "We decided to switch from SQLite to MySQL for the database.",
        t0 + timedelta(minutes=10),
    )

    ctx = _run(first, second, third)
    a, b, c = ctx.memory_ir_list

    assert a.temporal_scope.valid_until == b.temporal_scope.valid_from
    assert b.temporal_scope.valid_until == c.temporal_scope.valid_from
    assert a.lifecycle_state is LifecycleState.ARCHIVED
    assert b.lifecycle_state is LifecycleState.ARCHIVED
    assert c.lifecycle_state is LifecycleState.HOT

    assert [r.target_memory_id for r in b.relations] == [provisional_memory_id(0)]
    assert [r.target_memory_id for r in c.relations] == [provisional_memory_id(1)]


def test_japanese_change_cue_supersedes_shared_subject() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    older = _decision("データベースはPostgreSQLを採用する。", t0)
    newer = _decision(
        "データベースをPostgreSQLからSQLiteへ切り替える。", t0 + timedelta(minutes=10)
    )

    ctx = _run(older, newer)

    assert ctx.memory_ir_list[0].temporal_scope.valid_until == newer.temporal_scope.valid_from
    assert ctx.memory_ir_list[0].lifecycle_state is LifecycleState.ARCHIVED
    assert ctx.memory_ir_list[1].relations[0].association_type is AssociationType.SUPERSEDES


def test_repeated_processing_does_not_duplicate_edges() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    older = _decision("We decided to use PostgreSQL as the database.", t0)
    newer = _decision(
        "We decided to switch from PostgreSQL to SQLite for the database.",
        t0 + timedelta(minutes=10),
    )
    ctx = CompilerContext(
        conversation=_conversation(t0), messages=[], memory_ir_list=[older, newer]
    )
    stage = TemporalLinkingStage()
    stage.process(ctx)
    stage.process(ctx)

    assert len(newer.relations) == 1


def test_supersession_retires_same_message_semantic_twin() -> None:
    t0 = datetime(2026, 1, 1, 9, 0, 0)
    t1 = t0 + timedelta(minutes=10)
    older = _decision("We decided to use PostgreSQL as the database.", t0, message_id=2)
    twin = _decision("We decided to use PostgreSQL as the database.", t0, message_id=2)
    twin.type = MemoryType.SEMANTIC
    newer = _decision(
        "We decided to switch from PostgreSQL to SQLite for the database.",
        t1,
        message_id=4,
    )

    ctx = _run(older, twin, newer)

    assert ctx.memory_ir_list[1].temporal_scope.valid_until == t1
    assert ctx.memory_ir_list[1].lifecycle_state is LifecycleState.ARCHIVED


def test_optimization_stage_keeps_superseded_decision_archived() -> None:
    from artificial_memory.compiler.stages.optimization import OptimizationStage

    t0 = datetime(2026, 1, 1, 9, 0, 0)
    older = _decision("We decided to use PostgreSQL as the database.", t0)
    newer = _decision(
        "We decided to switch from PostgreSQL to SQLite for the database.",
        t0 + timedelta(minutes=10),
    )
    ctx = _run(older, newer)
    OptimizationStage().process(ctx)

    assert ctx.memory_ir_list[0].lifecycle_state is LifecycleState.ARCHIVED
    assert ctx.memory_ir_list[0].temporal_scope.valid_until is not None
    assert ctx.memory_ir_list[1].lifecycle_state is LifecycleState.HOT


def test_optimization_stage_deduplicates_per_type_without_metadata() -> None:
    from artificial_memory.compiler.stages.optimization import OptimizationStage

    # Same content, same type -> one survivor; same content, different type ->
    # both survive (a DECISION and a SEMANTIC summary of one turn).
    first = _decision("We decided to use PostgreSQL.", datetime(2026, 1, 1, 9, 0, 0))
    duplicate = _decision("We decided to use PostgreSQL.", datetime(2026, 1, 1, 9, 0, 0))
    semantic = _decision("We decided to use PostgreSQL.", datetime(2026, 1, 1, 9, 0, 0))
    semantic.type = MemoryType.SEMANTIC

    ctx = CompilerContext(
        conversation=_conversation(datetime(2026, 1, 1, 9, 0, 0)),
        messages=[],
        memory_ir_list=[first, duplicate, semantic],
    )
    OptimizationStage().process(ctx)

    assert len(ctx.memory_ir_list) == 2
    assert {mem.type for mem in ctx.memory_ir_list} == {
        MemoryType.DECISION,
        MemoryType.SEMANTIC,
    }


def test_pipeline_optimization_stage_does_not_error() -> None:
    from artificial_memory.compiler import create_compiler_pipeline
    from artificial_memory.compiler.pipeline import DiagnosticSeverity

    start = datetime(2026, 1, 1, 9, 0, 0)
    conversation = _conversation(start)
    conversation.id = 1
    messages = [
        Message(
            conversation_id=1,
            role=MessageRole.USER,
            content="Which database should we use?",
            sequence_num=1,
            created_at=start,
        ),
        Message(
            conversation_id=1,
            role=MessageRole.ASSISTANT,
            content="We decided to use PostgreSQL as the database.",
            sequence_num=2,
            created_at=start + timedelta(minutes=1),
        ),
    ]
    _, diagnostics = create_compiler_pipeline().compile_with_diagnostics(
        conversation, messages
    )
    errors = [
        d for d in diagnostics
        if d.stage == "optimization" and d.severity is DiagnosticSeverity.ERROR
    ]
    assert errors == []


def test_wrapper_resolves_supersession_edge_to_stored_ids(tmp_path) -> None:
    from artificial_memory.compression.compressor import RuleBasedCompressor
    from artificial_memory.memory.compiler import CompilerPipelineWrapper
    from artificial_memory.topic.classifier import RuleBasedTopicClassifier
    from artificial_memory.core.models import Project, Topic

    store = SQLiteMemoryStore(tmp_path / "supersession.db")
    try:
        project = store.create_project(Project(name="temporal-project"))
        store.create_topic(
            Topic(project_id=project.id, name="Noise", path="Projects/temporal/Noise")
        )
        topic = store.create_topic(
            Topic(project_id=project.id, name="DB", path="Projects/temporal/DB")
        )
        conversation = store.create_conversation(
            Conversation(topic_id=topic.id, title="DB choice", started_at=datetime.now())
        )
        assert topic.id != conversation.id

        turns = [
            (MessageRole.USER, "Which database should we use for the project?"),
            (MessageRole.ASSISTANT, "We decided to use PostgreSQL as the database."),
            (MessageRole.USER, "Any change?"),
            (
                MessageRole.ASSISTANT,
                "We decided to switch from PostgreSQL to SQLite for the database.",
            ),
        ]
        for seq, (role, content) in enumerate(turns, start=1):
            store.add_message(Message(
                conversation_id=conversation.id,
                role=role,
                content=content,
                sequence_num=seq,
            ))

        wrapper = CompilerPipelineWrapper(
            store, RuleBasedCompressor(), RuleBasedTopicClassifier(store)
        )
        stored = wrapper.compile_conversation(conversation)

        older = next(m for m in stored if "use PostgreSQL" in m.content)
        newer = next(m for m in stored if "switch from PostgreSQL" in m.content)
        assert older.id is not None and newer.id is not None
        assert older.topic_id == topic.id
        assert newer.topic_id == topic.id

        # The edge is resolved from the provisional negative id to the real id.
        edges = store.get_associations(newer.id, AssociationType.SUPERSEDES)
        supersedes = [
            a for a in edges
            if a.source_memory_id == newer.id
            and a.target_memory_id == older.id
        ]
        assert len(supersedes) == 1

        old_row = store.get_memory(older.id)
        new_row = store.get_memory(newer.id)
        assert old_row is not None and new_row is not None
        assert old_row.is_current is False
        assert old_row.valid_until == new_row.valid_from
        assert new_row.is_current is True

        twin = next(
            m for m in stored
            if m.memory_type.value == "semantic" and "use PostgreSQL" in m.content
        )
        assert twin.is_current is False
    finally:
        store.close()
