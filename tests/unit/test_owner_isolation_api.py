"""Request identity resolution and owner propagation (slice 3).

The storage layer can scope projects/topics by owner, but that is useless until
the API knows *which* user made the request. These tests pin the principal
resolution (session + API key, inactive users rejected), the middleware/request
helper contract, and that conversation/topic paths actually carry the owner.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import artificial_memory.api.server as server
from artificial_memory.auth.models import Principal, UserRole
from artificial_memory.auth.service import AuthService
from artificial_memory.core.models import Project, Topic
from artificial_memory.storage.conversation_logger import ConversationManager
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


@pytest.fixture()
def store(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        yield store
    finally:
        store.close()


@pytest.fixture()
def auth(store: SQLiteMemoryStore) -> AuthService:
    return AuthService(store, jwt_secret="test-secret")


def _request_with_owner(user_id: int | None) -> Request:
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    if user_id is not None:
        request.state.principal = Principal(user_id=user_id, role=UserRole.USER)
    return request


# ---------------------------------------------------------------------------
# Principal resolution
# ---------------------------------------------------------------------------

def test_session_token_resolves_to_principal(auth: AuthService) -> None:
    user = auth.create_user("alice", "alice@example.com", "pw", UserRole.ADMIN)
    session = auth.create_session(user.id)

    principal = server.resolve_principal(auth, f"Bearer {session.token}", None)

    assert principal == Principal(user_id=user.id, role=UserRole.ADMIN)


def test_api_key_resolves_from_header_or_bearer_slot(auth: AuthService) -> None:
    user = auth.create_user("bob", "bob@example.com", "pw")
    _, raw_key = auth.create_api_key(user.id, "test")

    assert server.resolve_principal(auth, None, raw_key) == Principal(
        user_id=user.id, role=UserRole.USER
    )
    assert server.resolve_principal(auth, f"Bearer {raw_key}", None) == Principal(
        user_id=user.id, role=UserRole.USER
    )


def test_inactive_user_is_not_resolved(auth: AuthService) -> None:
    user = auth.create_user("carol", "carol@example.com", "pw")
    session = auth.create_session(user.id)
    user.is_active = False
    auth.update_user(user)

    assert server.resolve_principal(auth, f"Bearer {session.token}", None) is None


def test_invalid_credentials_resolve_to_none(auth: AuthService) -> None:
    assert server.resolve_principal(auth, None, None) is None
    assert server.resolve_principal(auth, "Bearer nope", None) is None
    assert server.resolve_principal(auth, "Basic abc", None) is None
    assert server.resolve_principal(auth, None, "nope") is None


def test_websocket_principal_accepts_query_token(auth: AuthService) -> None:
    user = auth.create_user("dave", "dave@example.com", "pw")
    session = auth.create_session(user.id)

    principal = server.websocket_principal(auth, {}, {"token": session.token})

    assert principal is not None
    assert principal.user_id == user.id


def test_request_owner_id_is_none_without_principal() -> None:
    assert server.request_owner_id(_request_with_owner(None)) is None
    assert server.request_owner_id(_request_with_owner(42)) == 42


def test_first_admin_is_lowest_id_active_admin(auth: AuthService) -> None:
    auth.create_user("regular", "regular@example.com", "pw")
    first = auth.create_user("admin1", "admin1@example.com", "pw", UserRole.ADMIN)
    auth.create_user("admin2", "admin2@example.com", "pw", UserRole.ADMIN)

    admin = auth.first_admin()

    assert admin is not None
    assert admin.id == first.id


# ---------------------------------------------------------------------------
# Legacy owner claim
# ---------------------------------------------------------------------------

def test_unowned_rows_are_claimed_for_admin(store: SQLiteMemoryStore) -> None:
    project = store.create_project(Project(name="default", display_name="default"))
    topic = store.create_topic(
        Topic(project_id=project.id, name="Work", path="Work")
    )

    claim = store.claim_unowned_projects_and_topics(1)

    assert claim.projects_claimed == 1
    assert claim.topics_claimed == 1
    assert claim.projects_skipped == 0
    assert claim.topics_skipped == 0
    assert store.get_project(project.id).owner_id == 1
    assert store.get_topic(topic.id).owner_id == 1
    assert store.get_topic_by_path("Work", owner_id=1).id == topic.id

    # Idempotent: a second startup claims nothing.
    again = store.claim_unowned_projects_and_topics(1)
    assert again.projects_claimed == 0
    assert again.topics_claimed == 0


def test_conflicting_rows_stay_unowned(store: SQLiteMemoryStore) -> None:
    owned_project = store.create_project(
        Project(name="default", display_name="default", owner_id=1)
    )
    unowned_project = store.create_project(
        Project(name="default", display_name="default")
    )
    store.create_topic(
        Topic(project_id=owned_project.id, name="Work", path="Work", owner_id=1)
    )
    unowned_topic = store.create_topic(
        Topic(project_id=unowned_project.id, name="Work", path="Work")
    )

    claim = store.claim_unowned_projects_and_topics(1)

    assert claim.projects_skipped == 1
    assert claim.topics_skipped == 1
    assert store.get_project(unowned_project.id).owner_id is None
    assert store.get_topic(unowned_topic.id).owner_id is None


def test_appstate_claim_requires_an_admin(
    store: SQLiteMemoryStore, auth: AuthService
) -> None:
    unowned = store.create_project(Project(name="default", display_name="default"))
    fake_state = SimpleNamespace(
        runtime=SimpleNamespace(config=SimpleNamespace(enable_auth=True)),
        auth_service=auth,
        store=store,
    )

    assert server.AppState.claim_legacy_data(fake_state) is None
    assert store.get_project(unowned.id).owner_id is None

    admin = auth.create_user("admin", "admin@example.com", "pw", UserRole.ADMIN)
    claim = server.AppState.claim_legacy_data(fake_state)

    assert claim is not None
    assert claim.projects_claimed == 1
    assert store.get_project(unowned.id).owner_id == admin.id


def test_appstate_claim_is_skipped_when_auth_is_disabled(
    store: SQLiteMemoryStore, auth: AuthService
) -> None:
    unowned = store.create_project(Project(name="default", display_name="default"))
    auth.create_user("admin", "admin@example.com", "pw", UserRole.ADMIN)
    fake_state = SimpleNamespace(
        runtime=SimpleNamespace(config=SimpleNamespace(enable_auth=False)),
        auth_service=auth,
        store=store,
    )

    assert server.AppState.claim_legacy_data(fake_state) is None
    assert store.get_project(unowned.id).owner_id is None


# ---------------------------------------------------------------------------
# Route propagation
# ---------------------------------------------------------------------------

async def test_start_conversation_scopes_to_principal(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        state = SimpleNamespace(conversation_manager=ConversationManager(store))
        req = server.ConversationStart(topic_path="Work", project="default")

        first = await server.start_conversation(
            req, _request_with_owner(1), state
        )
        second = await server.start_conversation(
            req, _request_with_owner(2), state
        )

        first_topic = store.get_topic_by_path("Work", owner_id=1)
        second_topic = store.get_topic_by_path("Work", owner_id=2)
        assert first_topic is not None and second_topic is not None
        assert first_topic.id != second_topic.id
        assert first_topic.owner_id == 1
        assert second_topic.owner_id == 2
        assert first["conversation_id"] != second["conversation_id"]
        assert store.get_conversation(first["conversation_id"]).topic_id == first_topic.id
        assert store.get_conversation(second["conversation_id"]).topic_id == second_topic.id
    finally:
        store.close()


async def test_topic_lookup_route_is_owner_scoped(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        manager = ConversationManager(store)
        manager.start_conversation("Work", owner_id=1)
        state = SimpleNamespace(store=store)

        result = await server.get_memory("Work", _request_with_owner(1), state)
        assert result["topic"] == "Work"

        with pytest.raises(HTTPException) as exc_info:
            await server.get_memory("Work", _request_with_owner(2), state)
        assert exc_info.value.status_code == 404
    finally:
        store.close()


async def test_style_profile_without_topic_lists_only_owned_topics(
    tmp_path: Path,
) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        manager = ConversationManager(store)
        manager.start_conversation("One", owner_id=1)
        manager.start_conversation("Two", owner_id=2)

        engine = SimpleNamespace(
            build_topic_profile=lambda topic_id: {"topic_id": topic_id}
        )
        state = SimpleNamespace(store=store, style_engine=engine)

        result = await server.style_profile(
            server.StyleProfileRequest(), _request_with_owner(1), state
        )

        assert [profile["topic"] for profile in result["profiles"]] == ["One"]
    finally:
        store.close()


async def test_chat_passes_owner_to_llm_manager() -> None:
    captured: dict = {}

    async def fake_chat(**kwargs):
        captured.update(kwargs)
        return {
            "response": "ok",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "model": "fake",
            "context_used": False,
            "topic_id": None,
        }

    state = SimpleNamespace(llm_manager=SimpleNamespace(chat=fake_chat))
    req = server.ChatRequest(message="hello", topic_path="Work")

    response = await server.chat(req, _request_with_owner(7), state)

    assert response.response == "ok"
    assert captured["owner_id"] == 7


async def test_chat_uses_unowned_namespace_without_auth() -> None:
    captured: dict = {}

    async def fake_chat(**kwargs):
        captured.update(kwargs)
        return {
            "response": "ok",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "model": "fake",
            "context_used": False,
            "topic_id": None,
        }

    state = SimpleNamespace(llm_manager=SimpleNamespace(chat=fake_chat))
    req = server.ChatRequest(message="hello", topic_path="Work")

    await server.chat(req, _request_with_owner(None), state)

    assert captured["owner_id"] is None


async def test_registration_bootstraps_exactly_one_admin(auth: AuthService) -> None:
    claims: list[int] = []
    state = SimpleNamespace(
        auth_service=auth, claim_legacy_data=lambda: claims.append(1)
    )

    first = await server.register(
        server.UserRegister(
            username="root", email="root@example.com", password="pw", role="user"
        ),
        state,
    )
    second = await server.register(
        server.UserRegister(
            username="mallory", email="mallory@example.com", password="pw", role="admin"
        ),
        state,
    )

    assert first.role == "admin"
    assert second.role == "user"
    assert claims == [1]
    admin = auth.first_admin()
    assert admin is not None
    assert admin.id == first.id


def test_middleware_propagates_owner_into_route(
    monkeypatch, tmp_path: Path
) -> None:
    """End-to-end: bearer token -> principal -> owner-scoped topic lookup."""
    from fastapi.testclient import TestClient

    store = SQLiteMemoryStore(tmp_path / "memory.db")
    try:
        auth = AuthService(store, jwt_secret="test-secret")
        owner = auth.create_user("owner", "owner@example.com", "pw")
        intruder = auth.create_user("intruder", "intruder@example.com", "pw")
        owner_session = auth.create_session(owner.id)
        intruder_session = auth.create_session(intruder.id)
        ConversationManager(store).start_conversation("Work", owner_id=owner.id)

        state = SimpleNamespace(
            runtime=SimpleNamespace(config=SimpleNamespace(enable_auth=True)),
            auth_service=auth,
            store=store,
        )
        monkeypatch.setattr(server, "app_state", state)
        client = TestClient(server.app)

        allowed = client.get(
            "/memory",
            params={"topic_path": "Work"},
            headers={"Authorization": f"Bearer {owner_session.token}"},
        )
        denied = client.get(
            "/memory",
            params={"topic_path": "Work"},
            headers={"Authorization": f"Bearer {intruder_session.token}"},
        )
        anonymous = client.get("/memory", params={"topic_path": "Work"})

        assert allowed.status_code == 200
        assert denied.status_code == 404
        assert anonymous.status_code == 401
    finally:
        store.close()


