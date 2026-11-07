"""On-disk memory/conversation artifacts must not mix owners.

The database scopes project/topic paths per owner, but the file writers used
``topic.path`` (and the topic name) as the only directory/filename component.
Two accounts with a ``Work`` topic therefore wrote to the same directory. These
tests pin the owner directory and the per-conversation id suffix.
"""

from __future__ import annotations

from pathlib import Path

from artificial_memory.core.models import Memory, MemoryType
from artificial_memory.memory.file_writer import (
    ConversationFileWriter,
    MemoryFileWriter,
)
from artificial_memory.storage.conversation_logger import ConversationManager
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


def _add_current_memory(store: SQLiteMemoryStore, topic_id: int, content: str) -> None:
    store.create_memory(
        Memory(topic_id=topic_id, memory_type=MemoryType.CURRENT, content=content)
    )


def test_memory_files_are_separated_by_owner(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        manager = ConversationManager(store)
        alice_conv = manager.start_conversation("Work", owner_id=1)
        bob_conv = manager.start_conversation("Work", owner_id=2)
        alice_topic = store.get_topic(alice_conv.topic_id)
        bob_topic = store.get_topic(bob_conv.topic_id)
        assert alice_topic.path == bob_topic.path == "Work"

        _add_current_memory(store, alice_topic.id, "alice secret")
        _add_current_memory(store, bob_topic.id, "bob secret")

        writer = MemoryFileWriter(store, tmp_path / "topics")
        alice_files = writer.write_all(alice_topic)
        bob_files = writer.write_all(bob_topic)

        alice_dir = tmp_path / "topics" / "owner-1" / "Work"
        bob_dir = tmp_path / "topics" / "owner-2" / "Work"
        assert {path.parent for path in alice_files} == {alice_dir}
        assert {path.parent for path in bob_files} == {bob_dir}

        alice_text = (alice_dir / "current.md").read_text(encoding="utf-8")
        bob_text = (bob_dir / "current.md").read_text(encoding="utf-8")
        assert "alice secret" in alice_text
        assert "bob secret" not in alice_text
        assert "bob secret" in bob_text
        assert "alice secret" not in bob_text
    finally:
        store.close()


def test_unowned_memory_files_keep_the_legacy_layout(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        conversation = ConversationManager(store).start_conversation("Work")
        topic = store.get_topic(conversation.topic_id)

        writer = MemoryFileWriter(store, tmp_path / "topics")
        files = writer.write_all(topic)

        assert {path.parent for path in files} == {tmp_path / "topics" / "Work"}
    finally:
        store.close()


def test_conversation_files_are_owner_scoped_and_unique(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        manager = ConversationManager(store)
        alice_one = manager.start_conversation("Work", owner_id=1)
        alice_two = manager.start_conversation("Work", owner_id=1)
        bob = manager.start_conversation("Work", owner_id=2)
        manager.log_user("alice one", conversation_id=alice_one.id)
        manager.log_user("alice two", conversation_id=alice_two.id)
        manager.log_user("bob secret", conversation_id=bob.id)

        writer = ConversationFileWriter(store, tmp_path / "conversations")
        alice_one_path = writer.write_conversation(alice_one.id)
        alice_two_path = writer.write_conversation(alice_two.id)
        bob_path = writer.write_conversation(bob.id)

        assert alice_one_path.parent == tmp_path / "conversations" / "owner-1"
        assert alice_two_path.parent == tmp_path / "conversations" / "owner-1"
        assert bob_path.parent == tmp_path / "conversations" / "owner-2"
        assert alice_one_path != alice_two_path
        assert alice_one_path.name.endswith(f"_{alice_one.id}.md")
        assert alice_two_path.name.endswith(f"_{alice_two.id}.md")

        assert "alice one" in alice_one_path.read_text(encoding="utf-8")
        assert "alice two" not in alice_one_path.read_text(encoding="utf-8")
        assert "bob secret" in bob_path.read_text(encoding="utf-8")
        assert "bob secret" not in alice_one_path.read_text(encoding="utf-8")
    finally:
        store.close()


def test_unowned_conversation_files_keep_the_legacy_layout(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        conversation = ConversationManager(store).start_conversation("Work")
        manager = ConversationManager(store)
        manager.log_user("local note", conversation_id=conversation.id)

        writer = ConversationFileWriter(store, tmp_path / "conversations")
        path = writer.write_conversation(conversation.id)

        assert path.parent == tmp_path / "conversations"
        assert path.name.endswith(f"_{conversation.id}.md")
    finally:
        store.close()
