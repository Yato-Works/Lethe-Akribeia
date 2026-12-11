"""Regression tests for the write-path / federation / tenancy audit fixes.

These pin the defects found in the deep audit:

* the API/CLI flow used to append a stage-pipeline batch on top of the
  incremental legacy rows, and recompiles appended again;
* a crashed compiler stage used to be hidden while partial IRs were written;
* federation exchange crashed whenever the source node was trusted, and the
  topic filter was a no-op;
* deleting a tenant used to delete every tenant's memories.

The medium pass pins the unbounded `get_memories` default, batched id fetches,
closed LLM clients, constant-time password checks, deterministic style output,
metadata-parse guards, and invalid environment floats.

The low pass pins SQLite thread serialisation / `busy_timeout`, history
reconstruction using the requested query and topic, and retention deletes
checking the store result and leaving a content-free tombstone.
"""

from __future__ import annotations

import hashlib
import tempfile
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from artificial_memory.compiler.pipeline import (
    CompilerPipeline,
    CompilerStageError,
)
from artificial_memory.compression.compressor import RuleBasedCompressor
from artificial_memory.core.ir.context import (
    BudgetAllocation,
    ContextIR,
    ContextPart,
    ContextProvenance,
)
from artificial_memory.core.models import (
    Conversation,
    Memory,
    MemoryType,
    Message,
    MessageRole,
    Project,
    ResolutionLevel,
    RecallLevel,
    Topic,
)
from artificial_memory.auth.models import hash_password, verify_password
from artificial_memory.governance.retention import (
    RetentionAction,
    RetentionPolicyEngine,
    RetentionRule,
    RetentionTriggerType,
)
from artificial_memory.governance.tenancy import create_tenancy_manager
from artificial_memory.llm.manager import LLMManager, OllamaProvider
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
from artificial_memory.memory.style import ConversationStyle, StyleEngine
from artificial_memory.recall.adaptive import AdaptiveRecallEngine, RecallBudget
from artificial_memory.recall.deepseek_engine import DeepSeekRecallEngine
from artificial_memory.recall.engine import BasicRecallEngine
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore
from artificial_memory.temporal.context_reconstruction import ContextReconstructor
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


# ---------------------------------------------------------------------------
# Medium-severity audit regressions
# ---------------------------------------------------------------------------


def test_get_memories_default_is_unbounded_and_offset_still_pages(
    store: SQLiteMemoryStore,
) -> None:
    """An omitted limit used to silently truncate every full scan at 100."""
    _, topic, _ = _seed_conversation(store)
    ids = [_memory(store, topic, f"note {i}").id for i in range(120)]

    all_rows = store.get_memories(topic_id=topic.id)
    assert len(all_rows) == 120
    assert {memory.id for memory in all_rows} == set(ids)

    first_page = store.get_memories(topic_id=topic.id, limit=5, offset=0)
    second_page = store.get_memories(topic_id=topic.id, limit=5, offset=5)
    assert len(first_page) == 5
    assert len(second_page) == 5
    assert {m.id for m in first_page}.isdisjoint({m.id for m in second_page})


def test_get_memories_by_ids_preserves_order_and_skips_missing(
    store: SQLiteMemoryStore,
) -> None:
    _, topic, _ = _seed_conversation(store)
    a = _memory(store, topic, "a")
    b = _memory(store, topic, "b")
    c = _memory(store, topic, "c")

    fetched = store.get_memories_by_ids([c.id, a.id, 999999, b.id])
    assert [memory.id for memory in fetched] == [c.id, a.id, b.id]
    assert store.get_memories_by_ids([]) == []


def test_adaptive_recall_batches_memory_fetch(
    store: SQLiteMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selection and explanation must not loop ``get_memory`` per candidate."""
    _, topic, _ = _seed_conversation(store)
    for index in range(8):
        store.create_memory(
            Memory(
                topic_id=topic.id,
                memory_type=MemoryType.SEMANTIC,
                content=f"database configuration note {index}",
                resolution=ResolutionLevel.SEMANTIC,
            )
        )
    adaptive = AdaptiveRecallEngine(store, BasicRecallEngine(store))

    def _boom(_memory_id: int) -> None:
        raise AssertionError("N+1 get_memory call in adaptive recall")

    monkeypatch.setattr(store, "get_memory", _boom)

    selected, tokens, _ = adaptive.adaptive_recall(
        "database configuration", topic.id, max_tokens=1_000_000
    )
    assert selected
    assert tokens > 0

    explanation = adaptive.explain_selection(
        "database configuration",
        topic.id,
        RecallBudget(max_tokens=1_000_000),
    )
    assert explanation["selected_count"] >= 1


def test_deepseek_reuse_batches_plan_replay(
    store: SQLiteMemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REUSE must fetch the cached plan's ids in one batch, not per id."""
    _, topic, _ = _seed_conversation(store)
    for text in ("alpha report", "beta launch", "alpha summary"):
        _memory(store, topic, text)

    engine = DeepSeekRecallEngine(store)
    first, _ = engine.recall(
        "alpha report", topic_id=topic.id, level=RecallLevel.CURRENT_ONLY
    )
    assert first

    def _boom(_memory_id: int) -> None:
        raise AssertionError("N+1 get_memory call in DeepSeek replay")

    monkeypatch.setattr(store, "get_memory", _boom)
    second, _ = engine.recall(
        "alpha report", topic_id=topic.id, level=RecallLevel.CURRENT_ONLY
    )
    assert [memory.id for memory in second] == [memory.id for memory in first]


async def test_llm_manager_aclose_closes_provider_clients() -> None:
    manager = LLMManager(store=None, recall_engine=None, context_builder=None)
    provider = OllamaProvider()
    manager.add_provider("ollama", provider)

    assert provider.client.is_closed is False
    await manager.aclose()
    assert provider.client.is_closed is True


def test_verify_password_accepts_only_the_right_password() -> None:
    digest, salt = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", digest, salt) is True
    assert verify_password("wrong password", digest, salt) is False


def test_style_reconstruction_is_deterministic() -> None:
    engine = StyleEngine(None)
    target = ConversationStyle(fillers=["eh", "uh", "you know"])
    text = "One. Two. Three. Four. Five. Six. Seven. Eight."
    assert engine.reconstruct_style(text, target) == engine.reconstruct_style(
        text, target
    )


def test_unparseable_metadata_is_logged_not_fatal(
    store: SQLiteMemoryStore,
) -> None:
    _, _, conversation = _seed_conversation(store)
    message = store.add_message(
        Message(
            conversation_id=conversation.id,
            role=MessageRole.USER,
            content="hello",
            sequence_num=1,
        )
    )

    with store._transaction() as conn:
        conn.execute(
            "UPDATE conversations SET metadata_json = ? WHERE id = ?",
            ("{not: [valid yaml", conversation.id),
        )
        conn.execute(
            "UPDATE messages SET metadata_json = ? WHERE id = ?",
            ("{not json", message.id),
        )

    assert store.get_conversation(conversation.id).metadata == {}
    assert store.get_messages(conversation.id)[0].metadata == {}


def test_invalid_diversity_env_warns_and_keeps_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from artificial_memory.runtime.config import RuntimeConfig

    monkeypatch.setenv("LETHE_RELEVANCE_FIRST_DIVERSITY", "not-a-float")
    with pytest.warns(UserWarning):
        config = RuntimeConfig.from_env()
    assert config.relevance_first_diversity == 0.0


def test_sqlite_serialises_concurrent_writes_and_sets_busy_timeout(
    store: SQLiteMemoryStore,
) -> None:
    """One shared connection must not interleave transactions across threads."""
    assert store._execute("PRAGMA busy_timeout").fetchone()[0] == 5000

    _, topic, _ = _seed_conversation(store)
    errors: list[BaseException] = []

    def _worker(index: int) -> None:
        try:
            _memory(store, topic, f"concurrent note {index}")
        except BaseException as exc:  # noqa: BLE001 - collect for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(store.get_memories(topic_id=topic.id, limit=1000)) == 20


class _RecordingContextBuilder:
    """Minimal builder that records how the reconstructor calls it."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def build_context_ir(
        self,
        query: str,
        topic_id: int | None = None,
        max_tokens: int = 8000,
        current_memories: list[Memory] | None = None,
        owner_id: int | None = None,
    ) -> ContextIR:
        self.calls.append({"query": query, "topic_id": topic_id})
        return ContextIR(
            query=query,
            budget=BudgetAllocation(high=max_tokens),
            parts=[ContextPart(content="line", tokens=1, priority=1.0, source="note")],
            provenance=ContextProvenance(
                parts_provenance=[{"source": "note", "selected": True}]
            ),
        )


def test_context_evolution_uses_query_topic_and_real_reconstruction(
    store: SQLiteMemoryStore,
) -> None:
    """The history used to discard the result and hard-code ``topic_id=None``."""
    _, topic, _ = _seed_conversation(store)
    builder = _RecordingContextBuilder()
    reconstructor = ContextReconstructor(store, BasicRecallEngine(store), builder)

    start = datetime(2020, 1, 1)
    contexts = reconstructor.reconstruct_context_evolution(
        "database choice",
        topic_id=topic.id,
        start=start,
        end=start + timedelta(days=2),
        interval_days=1,
    )

    assert len(contexts) == 3
    assert all(ctx.query == "database choice" for ctx in contexts)
    assert all(ctx.context_ir is not None for ctx in contexts)
    assert all(ctx.text.startswith("Context Reconstruction") for ctx in contexts)
    assert [call["topic_id"] for call in builder.calls] == [topic.id] * 3

    comparison = reconstructor.compare_contexts(
        start, start + timedelta(days=1), "database choice", topic_id=topic.id
    )
    assert comparison["timestamp_a"] == start.isoformat()
    assert builder.calls[-2]["topic_id"] == topic.id
    assert builder.calls[-1]["topic_id"] == topic.id


def test_retention_delete_records_tombstone_and_checks_result(
    store: SQLiteMemoryStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hard deletes need an audit trail and must honour the store's result."""
    _, topic, _ = _seed_conversation(store)
    engine = RetentionPolicyEngine(store)
    rule = RetentionRule(
        rule_id="delete_now",
        name="Delete now",
        description="test rule",
        trigger_type=RetentionTriggerType.TIME_BASED,
        condition={},
        action=RetentionAction.DELETE,
    )

    memory = _memory(store, topic, "sensitive value")
    plan = engine.create_action_plan(memory, rule)
    result = engine.execute_action_plan(plan)

    assert result == {"success": True, "action": "deleted"}
    assert store.get_memory(memory.id) is None
    assert len(engine.execution_history) == 1
    tombstone = engine.execution_history[0]
    assert tombstone["memory_id"] == memory.id
    assert tombstone["content_sha256"] == hashlib.sha256(b"sensitive value").hexdigest()
    assert "sensitive value" not in str(tombstone)

    missing = _memory(store, topic, "already gone")
    failed_plan = engine.create_action_plan(missing, rule)
    monkeypatch.setattr(store, "delete_memory", lambda _memory_id: False)
    failed = engine.execute_action_plan(failed_plan)

    assert failed["success"] is False
    assert failed_plan.status == "failed"
