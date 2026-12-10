"""Regression tests for the write-path / federation / tenancy audit fixes.

These pin the defects found in the deep audit:

* the API/CLI flow used to append a stage-pipeline batch on top of the
  incremental legacy rows, and recompiles appended again;
* a crashed compiler stage used to be hidden while partial IRs were written;
* federation exchange crashed whenever the source node was trusted, and the
  topic filter was a no-op;
* deleting a tenant used to delete every tenant's memories.
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from artificial_memory.compiler.pipeline import (
    CompilerPipeline,
    CompilerStageError,
)
from artificial_memory.compression.compressor import RuleBasedCompressor
from artificial_memory.core.models import (
    Conversation,
    Memory,
    MemoryType,
    Message,
    MessageRole,
    Project,
    Topic,
)
from artificial_memory.governance.tenancy import create_tenancy_manager
from artificial_memory.memory.compiler import CompilerPipelineWrapper
from artificial_memory.memory.federation import (
    ExchangeRequest,
    ExchangeStatus,
    FederationConfig,
    FederationPeer,
    FederationRole,
    TrustLevel,
    create_federated_memory_engine,
)
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore
from artificial_memory.topic.classifier import RuleBasedTopicClassifier


@pytest.fixture()
def store() -> SQLiteMemoryStore:
    return SQLiteMemoryStore(Path(tempfile.mkdtemp()) / "audit.db")


def _seed_conversation(
    store: SQLiteMemoryStore,
) -> tuple[Project, Topic, Conversation]:
    project = store.create_project(Project(name=f"p-{datetime.now().timestamp()}"))
    topic = store.create_topic(
        Topic(project_id=project.id, name="DB", path=f"P/{project.id}/DB")
    )
    conversation = store.create_conversation(
        Conversation(topic_id=topic.id, title="DB choice", started_at=datetime.now())
    )
    return project, topic, conversation


def _add_turns(store: SQLiteMemoryStore, conversation: Conversation) -> list[Message]:
    turns = [
        (MessageRole.USER, "Which database should we use?"),
        (MessageRole.ASSISTANT, "We decided to use PostgreSQL as the database."),
        (MessageRole.USER, "Any change?"),
        (
            MessageRole.ASSISTANT,
            "We decided to switch from PostgreSQL to SQLite for the database.",
        ),
        (MessageRole.ASSISTANT, "Important: the migration must finish before Friday."),
    ]
    messages = []
    for sequence, (role, content) in enumerate(turns, start=1):
        messages.append(
            store.add_message(
                Message(
                    conversation_id=conversation.id,
                    role=role,
                    content=content,
                    sequence_num=sequence,
                )
            )
        )
    return messages


def test_compile_conversation_replaces_incremental_rows_and_is_idempotent(
    store: SQLiteMemoryStore,
) -> None:
    """The API flow (per-message writes then batch compile) must not duplicate."""
    _, topic, conversation = _seed_conversation(store)
    wrapper = CompilerPipelineWrapper(
        store, RuleBasedCompressor(), RuleBasedTopicClassifier(store)
    )

    for message in _add_turns(store, conversation):
        if message.role == MessageRole.ASSISTANT:
            current = store.get_memories(
                topic_id=topic.id, is_current=True, limit=1000
            )
            wrapper.process_message(message, conversation, current)

    incremental = store.get_memories(topic_id=topic.id, limit=1000)
    assert len(incremental) == 3

    first_batch = wrapper.compile_conversation(conversation)
    after_first = store.get_memories(topic_id=topic.id, limit=1000)
    # The legacy per-message rows are replaced by exactly one pipeline batch.
    assert len(after_first) == len(first_batch)

    second_batch = wrapper.compile_conversation(conversation)
    after_second = store.get_memories(topic_id=topic.id, limit=1000)
    assert len(second_batch) == len(first_batch)
    assert len(after_second) == len(after_first)


class _BoomStage:
    """Minimal stage that always raises."""

    name = "boom"

    def process(self, ctx):  # noqa: ANN001 - test double
        raise RuntimeError("boom")

    def validate_output(self, ctx):  # noqa: ANN001 - test double
        return []


def test_crashed_stage_raises_instead_of_returning_partial_ir(
    store: SQLiteMemoryStore,
) -> None:
    _, _, conversation = _seed_conversation(store)
    messages = _add_turns(store, conversation)

    pipeline = CompilerPipeline([_BoomStage()])
    with pytest.raises(CompilerStageError) as excinfo:
        pipeline.compile(conversation, messages)
    assert "boom" in str(excinfo.value)

    # Diagnostics remain available for debugging.
    irs, diagnostics = pipeline.compile_with_diagnostics(conversation, messages)
    assert irs == []
    assert diagnostics[0].fatal is True


def test_write_path_does_not_persist_after_a_stage_crash(
    store: SQLiteMemoryStore,
) -> None:
    _, topic, conversation = _seed_conversation(store)
    _add_turns(store, conversation)
    wrapper = CompilerPipelineWrapper(
        store, RuleBasedCompressor(), RuleBasedTopicClassifier(store)
    )
    wrapper.pipeline = CompilerPipeline([_BoomStage()])

    with pytest.raises(CompilerStageError):
        wrapper.compile_conversation(conversation)

    assert store.get_memories(topic_id=topic.id, limit=1000) == []


def _memory(store: SQLiteMemoryStore, topic: Topic, content: str) -> Memory:
    return store.create_memory(
        Memory(topic_id=topic.id, memory_type=MemoryType.SEMANTIC, content=content)
    )


def test_federation_exchange_handles_trusted_source_and_topic_filter(
    store: SQLiteMemoryStore,
) -> None:
    _, topic, _ = _seed_conversation(store)
    memory = _memory(store, topic, "shared decision")

    engine = create_federated_memory_engine(
        store,
        FederationConfig(node_id="local", node_name="Local"),
        "local",
        "private-key",
        "public-key",
    )
    engine.register_peer(
        FederationPeer(
            node_id="peer",
            node_name="Peer",
            role=FederationRole.SOURCE,
            trust_level=TrustLevel.HIGH,
            endpoint="http://peer:8080",
            public_key="peer-key",
        )
    )

    matching = engine.process_exchange_request(
        ExchangeRequest(
            request_id="r1",
            source_node_id="peer",
            target_node_id="local",
            memory_ids=[memory.id, 999999],
            topic_filter=topic.path,
        )
    )
    assert matching.status is ExchangeStatus.APPROVED
    assert matching.approved_memory_ids == [memory.id]
    assert matching.rejected_memory_ids == [999999]

    non_matching = engine.process_exchange_request(
        ExchangeRequest(
            request_id="r2",
            source_node_id="peer",
            target_node_id="local",
            memory_ids=[memory.id],
            topic_filter="some/other/topic",
        )
    )
    assert non_matching.status is ExchangeStatus.REJECTED
    assert non_matching.approved_memory_ids == []
    assert non_matching.rejected_memory_ids == [memory.id]


def test_tenant_delete_and_assignment_stay_inside_the_tenant(
    store: SQLiteMemoryStore,
) -> None:
    manager = create_tenancy_manager(store)
    manager.create_tenant("tenant-1", "Tenant One", "Tenant One")

    other_project = store.create_project(Project(name="outside"))
    other_topic = store.create_topic(
        Topic(project_id=other_project.id, name="Outside", path="Outside/Topic")
    )
    outside_memory = _memory(store, other_topic, "do not delete me")
    tenant_memory = _memory(store, other_topic, "move me")

    assert manager.assign_memory_to_tenant(tenant_memory.id, "tenant-1") is True
    tenant_memories = manager.get_tenant_memories("tenant-1")
    assert [memory.id for memory in tenant_memories] == [tenant_memory.id]

    assert manager.delete_tenant("tenant-1") is True
    assert store.get_memory(tenant_memory.id) is None
    assert store.get_memory(outside_memory.id) is not None
