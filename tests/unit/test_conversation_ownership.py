"""Conversation logging is keyed by explicit ids, not a global "current" slot.

The old ``ConversationManager`` kept one ``_current_conversation``. Two API
requests (or two users) interleaving messages therefore wrote into whichever
conversation had been started last. These tests pin the id-based contract.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request

import artificial_memory.api.server as server
from artificial_memory.auth.models import Principal, UserRole
from artificial_memory.core.models import ConversationStatus, MessageRole
from artificial_memory.storage.conversation_logger import ConversationManager
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


def _request_with_owner(user_id: int | None) -> Request:
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    if user_id is not None:
        request.state.principal = Principal(user_id=user_id, role=UserRole.USER)
    return request


@pytest.fixture()
def manager(tmp_path: Path) -> ConversationManager:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        yield ConversationManager(store)
    finally:
        store.close()


def test_messages_are_isolated_between_open_conversations(
    manager: ConversationManager,
) -> None:
    first = manager.start_conversation("Work", owner_id=1)
    second = manager.start_conversation("Work", owner_id=2)

    manager.log_user("first-user", conversation_id=first.id)
    manager.log_user("second-user", conversation_id=second.id)
    manager.log_assistant("first-assistant", conversation_id=first.id)

    first_messages = manager.logger.get_conversation_history(first.id)
    second_messages = manager.logger.get_conversation_history(second.id)

    assert [m.content for m in first_messages] == ["first-user", "first-assistant"]
    assert [m.content for m in second_messages] == ["second-user"]
    assert [m.sequence_num for m in first_messages] == [1, 2]
    assert [m.sequence_num for m in second_messages] == [1]

    reloaded_first = manager.store.get_conversation(first.id)
    reloaded_second = manager.store.get_conversation(second.id)
    assert reloaded_first.message_count == 2
    assert reloaded_second.message_count == 1
    assert reloaded_first.token_count > 0
    assert reloaded_second.token_count > 0


def test_end_conversation_only_touches_target(manager: ConversationManager) -> None:
    first = manager.start_conversation("Work", owner_id=1)
    second = manager.start_conversation("Work", owner_id=2)

    ended = manager.end_conversation(first.id)

    assert ended.status == ConversationStatus.COMPLETED
    still_active = manager.store.get_conversation(second.id)
    assert still_active.status == ConversationStatus.ACTIVE


def test_system_messages_are_supported(manager: ConversationManager) -> None:
    conversation = manager.start_conversation("Work")

    message = manager.log_system("policy", conversation_id=conversation.id)

    assert message.role == MessageRole.SYSTEM
    assert manager.logger.get_conversation_history(conversation.id)[0].content == "policy"


def test_owner_gets_separate_project_and_topic(manager: ConversationManager) -> None:
    first = manager.start_conversation("Work", owner_id=1)
    second = manager.start_conversation("Work", owner_id=2)

    first_topic = manager.store.get_topic(first.topic_id)
    second_topic = manager.store.get_topic(second.topic_id)
    assert first_topic.id != second_topic.id
    assert first_topic.owner_id == 1
    assert second_topic.owner_id == 2
    assert first_topic.path == second_topic.path

    first_project = manager.store.get_project(first_topic.project_id)
    second_project = manager.store.get_project(second_topic.project_id)
    assert first_project.id != second_project.id
    assert first_project.owner_id == 1
    assert second_project.owner_id == 2
    assert first_project.name == second_project.name == "default"


def test_unowned_and_owned_topics_do_not_collide(manager: ConversationManager) -> None:
    unowned = manager.start_conversation("Work")
    owned = manager.start_conversation("Work", owner_id=1)

    unowned_topic = manager.store.get_topic(unowned.topic_id)
    owned_topic = manager.store.get_topic(owned.topic_id)

    assert unowned_topic.id != owned_topic.id
    assert unowned_topic.owner_id is None
    assert owned_topic.owner_id == 1


def test_unknown_conversation_is_rejected(manager: ConversationManager) -> None:
    with pytest.raises(ValueError):
        manager.log_user("hello", conversation_id=999)
    with pytest.raises(ValueError):
        manager.end_conversation(999)


async def test_api_message_route_uses_path_conversation(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        manager = ConversationManager(store)
        first = manager.start_conversation("Work", owner_id=1)
        second = manager.start_conversation("Work", owner_id=2)

        state = SimpleNamespace(
            store=store,
            conversation_manager=manager,
            memory_compiler=SimpleNamespace(process_message=lambda *args: []),
        )

        await server.add_message(
            second.id,
            server.MessageRequest(role="user", content="for-second"),
            _request_with_owner(2),
            state,
        )

        assert [m.content for m in store.get_messages(first.id)] == []
        assert [m.content for m in store.get_messages(second.id)] == ["for-second"]
    finally:
        store.close()
