from __future__ import annotations

from datetime import datetime
from typing import Any

from artificial_memory.core.interfaces import MemoryStore
from artificial_memory.core.models import (
    Conversation,
    ConversationStatus,
    Message,
    MessageRole,
    Project,
    Topic,
)
from artificial_memory.core.tokens import bpe_tokens


class ConversationLogger:
    """Handles logging conversations and messages to the memory store.

    Every operation takes an explicit ``conversation_id``. The logger keeps no
    "current conversation" state: that single global slot silently mixed
    messages between users (and between concurrent requests) once more than one
    conversation was open. Callers own the id they are working on.
    """

    def __init__(self, store: MemoryStore, encoding_name: str = "cl100k_base"):
        self.store = store
        self.encoding_name = encoding_name
        # Do not touch tiktoken here. Counting goes through
        # ``core.tokens.bpe_tokens``, which is lazy and offline-safe; this
        # attribute is kept only for callers that explicitly ask for it.
        self._encoding: Any = None

    @property
    def encoding(self) -> Any:
        """The tiktoken encoding, created on first explicit access."""
        if self._encoding is None:
            from artificial_memory.core.tokens import get_encoding

            self._encoding = get_encoding(self.encoding_name)
        return self._encoding

    def start_conversation(
        self,
        topic: Topic,
        title: str | None = None,
        metadata: dict[str, Any] | None = None
    ) -> Conversation:
        """Start a new conversation session."""
        conversation = Conversation(
            topic_id=topic.id,
            title=title or f"Conversation {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            started_at=datetime.now(),
            metadata=metadata or {},
            status=ConversationStatus.ACTIVE,
        )
        return self.store.create_conversation(conversation)

    def log_message(
        self,
        conversation_id: int,
        role: MessageRole,
        content: str,
        metadata: dict[str, Any] | None = None
    ) -> Message:
        """Append a message to ``conversation_id``."""
        conversation = self.store.get_conversation(conversation_id)
        if conversation is None:
            raise ValueError(f"Conversation {conversation_id} not found")

        tokens = bpe_tokens(content)
        sequence_num = self.store.get_message_count(conversation_id) + 1

        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            token_count=tokens,
            sequence_num=sequence_num,
            metadata=metadata or {},
        )
        saved_message = self.store.add_message(message)

        # ``add_message`` bumps message_count in the store; re-read so we do not
        # write back a stale count, then add this message's tokens.
        updated = self.store.get_conversation(conversation_id)
        if updated is not None:
            updated.token_count += tokens
            self.store.update_conversation(updated)

        return saved_message

    def log_user_message(
        self,
        conversation_id: int,
        content: str,
        metadata: dict[str, Any] | None = None
    ) -> Message:
        """Log a user message."""
        return self.log_message(conversation_id, MessageRole.USER, content, metadata)

    def log_assistant_message(
        self,
        conversation_id: int,
        content: str,
        metadata: dict[str, Any] | None = None
    ) -> Message:
        """Log an assistant message."""
        return self.log_message(conversation_id, MessageRole.ASSISTANT, content, metadata)

    def log_system_message(
        self,
        conversation_id: int,
        content: str,
        metadata: dict[str, Any] | None = None
    ) -> Message:
        """Log a system message."""
        return self.log_message(conversation_id, MessageRole.SYSTEM, content, metadata)

    def end_conversation(self, conversation_id: int) -> Conversation:
        """End ``conversation_id`` without touching any other conversation."""
        return self.store.end_conversation(conversation_id)

    def get_conversation_history(
        self,
        conversation_id: int,
        limit: int | None = None
    ) -> list[Message]:
        """Get messages from a specific conversation."""
        return self.store.get_messages(conversation_id, limit=limit)

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return bpe_tokens(text)


class ConversationManager:
    """Higher-level manager for conversations with topic handling.

    ``owner_id`` is optional so local/CLI callers keep the unowned namespace,
    while authenticated callers can pass a user id to get their own projects
    and topics.
    """

    def __init__(self, store: MemoryStore):
        self.store = store
        self.logger = ConversationLogger(store)

    def _ensure_project(self, project_name: str, owner_id: int | None) -> Project:
        project = self.store.get_project_by_name(project_name, owner_id=owner_id)
        # ``get_project_by_name(owner_id=None)`` means "any owner, unowned
        # first". For creation we need the exact namespace: an unowned caller
        # must not adopt another user's project just because no unowned row
        # exists yet.
        if project is not None and project.owner_id != owner_id:
            project = None
        if not project:
            project = Project(
                name=project_name,
                display_name=project_name,
                owner_id=owner_id,
            )
            project = self.store.create_project(project)
        return project

    def _get_topic(self, path: str, owner_id: int | None) -> Topic | None:
        topic = self.store.get_topic_by_path(path, owner_id=owner_id)
        if topic is not None and topic.owner_id != owner_id:
            return None
        return topic

    def get_or_create_topic(
        self,
        path: str,
        project_name: str = "default",
        owner_id: int | None = None,
    ) -> Topic:
        """Get an existing topic or create the hierarchy for ``path``.

        The same path may exist under different owners; lookups are scoped when
        ``owner_id`` is given and new rows carry that owner.
        """
        project = self._ensure_project(project_name, owner_id)

        topic = self._get_topic(path, owner_id)
        if topic:
            return topic

        # Create topic hierarchy
        parts = path.strip("/").split("/")
        parent_id = None
        current_path = ""

        for part in parts:
            current_path = f"{current_path}/{part}" if current_path else part
            topic = self._get_topic(current_path, owner_id)
            if not topic:
                topic = Topic(
                    project_id=project.id,
                    parent_id=parent_id,
                    name=part,
                    path=current_path,
                    owner_id=owner_id,
                )
                topic = self.store.create_topic(topic)
            parent_id = topic.id

        return topic

    def start_conversation(
        self,
        topic_path: str,
        project_name: str = "default",
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        owner_id: int | None = None,
    ) -> Conversation:
        topic = self.get_or_create_topic(topic_path, project_name, owner_id)
        return self.logger.start_conversation(topic, title, metadata)

    def log_user(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        *,
        conversation_id: int,
    ) -> Message:
        return self.logger.log_user_message(conversation_id, content, metadata)

    def log_assistant(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        *,
        conversation_id: int,
    ) -> Message:
        return self.logger.log_assistant_message(conversation_id, content, metadata)

    def log_system(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        *,
        conversation_id: int,
    ) -> Message:
        return self.logger.log_system_message(conversation_id, content, metadata)

    def end_conversation(self, conversation_id: int) -> Conversation:
        return self.logger.end_conversation(conversation_id)
