"""Cross-user isolation through the real HTTP stack (slice 5).

The unit tests exercise route functions directly. This file keeps the middleware
in the loop and proves that two authenticated users sharing one store cannot read
or write each other's conversations, memories or aggregate endpoints.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import artificial_memory.api.server as server
from artificial_memory.auth.models import UserRole
from artificial_memory.auth.service import AuthService
from artificial_memory.core.models import Memory, MemoryType, ResolutionLevel
from artificial_memory.recall.engine import BasicRecallEngine
from artificial_memory.storage.conversation_logger import ConversationManager
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


@pytest.fixture()
def cross_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    store = SQLiteMemoryStore(tmp_path / "memory.db")
    auth = AuthService(store, jwt_secret="test-secret")
    alice = auth.create_user("alice", "alice@example.com", "pw")
    bob = auth.create_user("bob", "bob@example.com", "pw")
    root = auth.create_user("root", "root@example.com", "pw", UserRole.ADMIN)

    alice_session = auth.create_session(alice.id)
    bob_session = auth.create_session(bob.id)
    root_session = auth.create_session(root.id)

    manager = ConversationManager(store)
    alice_conv = manager.start_conversation("Work", owner_id=alice.id)
    bob_conv = manager.start_conversation("Work", owner_id=bob.id)
    alice_memory = store.create_memory(
        Memory(
            topic_id=alice_conv.topic_id,
            memory_type=MemoryType.EPISODE,
            resolution=ResolutionLevel.EPISODE,
            content="alice secret",
        )
    )
    bob_memory = store.create_memory(
        Memory(
            topic_id=bob_conv.topic_id,
            memory_type=MemoryType.EPISODE,
            resolution=ResolutionLevel.EPISODE,
            content="bob secret",
        )
    )

    state = SimpleNamespace(
        runtime=SimpleNamespace(config=SimpleNamespace(enable_auth=True)),
        auth_service=auth,
        store=store,
        conversation_manager=manager,
        memory_compiler=SimpleNamespace(process_message=lambda *args: []),
        recall_engine=BasicRecallEngine(store),
        association_engine=SimpleNamespace(
            find_association_path=lambda *args: [],
            analyze_and_create_associations=lambda topic_id: [],
        ),
        confidence_engine=SimpleNamespace(
            compute_memory_confidence=lambda memory: 0.9
        ),
        metrics_collector=SimpleNamespace(
            get_summary=lambda: {},
            get_compression_stats=lambda: {},
            get_recall_stats=lambda: {},
            get_context_stats=lambda: {},
            export_all=lambda: {},
        ),
        consolidation_engine=SimpleNamespace(
            run_consolidation_cycle=lambda: {},
            consolidate_topic=lambda topic_id: {},
        ),
        consolidation_scheduler=SimpleNamespace(force_run=lambda: {}),
        vector_search_engine=SimpleNamespace(
            get_stats=lambda: {},
            _rebuild_index=lambda: None,
            # Simulate an engine that filters before returning: owner_id=None
            # means the unowned/local view and sees both rows.
            search=lambda query, topic_id=None, k=10, threshold=0.0, owner_id=None: [
                hit
                for owner, hit in (
                    (
                        alice.id,
                        SimpleNamespace(
                            memory_id=alice_memory.id,
                            score=0.9,
                            distance=0.1,
                            metadata={},
                        ),
                    ),
                    (
                        bob.id,
                        SimpleNamespace(
                            memory_id=bob_memory.id,
                            score=0.8,
                            distance=0.2,
                            metadata={},
                        ),
                    ),
                )
                if owner_id is None or owner_id == owner
            ],
            hybrid_search=lambda *args, **kwargs: [],
        ),
    )
    monkeypatch.setattr(server, "app_state", state)
    client = TestClient(server.app)

    try:
        yield SimpleNamespace(
            client=client,
            store=store,
            auth=auth,
            alice=alice,
            bob=bob,
            alice_session=alice_session,
            bob_session=bob_session,
            root_session=root_session,
            alice_conv=alice_conv,
            bob_conv=bob_conv,
            alice_memory=alice_memory,
            bob_memory=bob_memory,
        )
    finally:
        store.close()


def _headers(session) -> dict[str, str]:
    return {"Authorization": f"Bearer {session.token}"}


def test_authenticated_users_only_see_their_own_topic(cross_user) -> None:
    alice = cross_user.client.get(
        "/memory",
        params={"topic_path": "Work"},
        headers=_headers(cross_user.alice_session),
    )
    bob = cross_user.client.get(
        "/memory",
        params={"topic_path": "Work"},
        headers=_headers(cross_user.bob_session),
    )

    assert alice.status_code == 200
    assert bob.status_code == 200
    assert [m["preview"] for m in alice.json()["memories"]] == ["alice secret"]
    assert [m["preview"] for m in bob.json()["memories"]] == ["bob secret"]


def test_direct_id_memory_routes_reject_another_user(cross_user) -> None:
    bob_id = cross_user.bob_memory.id
    alice = _headers(cross_user.alice_session)

    for path in (f"/memory/{bob_id}", f"/confidence/memory/{bob_id}", f"/associations/{bob_id}"):
        response = cross_user.client.get(path, headers=alice)
        assert response.status_code == 404, path

    expand = cross_user.client.post(
        f"/memory/{bob_id}/expand",
        json={"target_resolution": 1},
        headers=alice,
    )
    assert expand.status_code == 404


def test_conversation_routes_reject_another_user(cross_user) -> None:
    bob_conv = cross_user.bob_conv
    alice = _headers(cross_user.alice_session)

    message = cross_user.client.post(
        f"/conversations/{bob_conv.id}/messages",
        json={"role": "user", "content": "intrusion"},
        headers=alice,
    )
    end = cross_user.client.post(
        f"/conversations/{bob_conv.id}/end", headers=alice
    )

    assert message.status_code == 404
    assert end.status_code == 404
    assert cross_user.store.get_messages(bob_conv.id) == []


def test_aggregate_retrieval_is_owner_scoped_without_a_topic(cross_user) -> None:
    response = cross_user.client.post(
        "/recall",
        json={"query": "secret"},
        headers=_headers(cross_user.alice_session),
    )

    assert response.status_code == 200
    assert [m["content"] for m in response.json()["memories"]] == ["alice secret"]


def test_vector_search_filters_other_users_hits(cross_user) -> None:
    response = cross_user.client.post(
        "/vector/search",
        json={"query": "secret"},
        headers=_headers(cross_user.alice_session),
    )

    assert response.status_code == 200
    assert [r["memory_id"] for r in response.json()["results"]] == [
        cross_user.alice_memory.id
    ]


def test_global_endpoints_reject_non_admins(cross_user) -> None:
    alice = _headers(cross_user.alice_session)
    root = _headers(cross_user.root_session)

    for path in ("/metrics", "/metrics/export", "/consolidation/status", "/vector/stats"):
        assert cross_user.client.get(path, headers=alice).status_code == 403, path
        assert cross_user.client.get(path, headers=root).status_code == 200, path

    assert (
        cross_user.client.post("/vector/rebuild", headers=alice).status_code
        == 403
    )
    assert (
        cross_user.client.post(
            "/consolidate", json={}, headers=alice
        ).status_code
        == 403
    )


def test_chat_rejects_another_users_conversation(cross_user) -> None:
    response = cross_user.client.post(
        "/chat",
        json={"message": "hello", "conversation_id": cross_user.bob_conv.id},
        headers=_headers(cross_user.alice_session),
    )

    assert response.status_code == 404


def test_api_key_revocation_is_owner_scoped(cross_user) -> None:
    bob_key, _ = cross_user.auth.create_api_key(cross_user.bob.id, "bob-key")

    response = cross_user.client.delete(
        f"/auth/api-keys/{bob_key.id}",
        headers=_headers(cross_user.alice_session),
    )

    assert response.status_code == 404
    still_active = cross_user.auth.get_api_key(bob_key.id)
    assert still_active is not None
    assert still_active.is_active is True


def test_auth_routes_read_the_authorization_header(cross_user) -> None:
    alice = _headers(cross_user.alice_session)

    me = cross_user.client.get("/auth/me", headers=alice)
    query_only = cross_user.client.get(
        "/auth/me", params={"authorization": alice["Authorization"]}
    )
    keys = cross_user.client.get("/auth/api-keys", headers=alice)

    assert me.status_code == 200
    assert me.json()["username"] == "alice"
    # Tokens in URLs leak into logs; only the header is accepted now.
    assert query_only.status_code == 401
    assert keys.status_code == 200


def test_anonymous_requests_are_rejected_when_auth_is_enabled(
    cross_user,
) -> None:
    assert cross_user.client.get("/memory", params={"topic_path": "Work"}).status_code == 401
    assert cross_user.client.get(f"/memory/{cross_user.alice_memory.id}").status_code == 401
