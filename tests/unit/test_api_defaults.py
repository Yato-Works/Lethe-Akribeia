"""Security defaults of the HTTP API.

The service used to ship ``allow_origins=["*"]`` together with
``allow_credentials=True``. That pair is rejected by browsers, and the wildcard
lets any page read a locally running instance. These tests pin the replacement.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import artificial_memory.api.server as server
from artificial_memory.api.server import (
    _cors_allow_credentials,
    _cors_origins,
    cors_configuration,
    credentials_valid,
    is_public_path,
    websocket_credentials_valid,
)
from artificial_memory.auth.models import UserRole


def _credential_service() -> MagicMock:
    """A fake auth service that resolves to user 7."""
    service = MagicMock()
    service.validate_session.side_effect = (
        lambda token: SimpleNamespace(user_id=7) if token == "session" else None
    )
    service.validate_api_key.side_effect = (
        lambda key: SimpleNamespace(user_id=7) if key == "key" else None
    )
    service.get_user.return_value = SimpleNamespace(
        id=7, role=UserRole.USER, is_active=True
    )
    return service


def test_default_cors_is_loopback_only() -> None:
    origins, credentials = cors_configuration("")

    assert "*" not in origins
    assert credentials is True
    assert all(
        "localhost" in origin or "127.0.0.1" in origin for origin in origins
    )


def test_wildcard_origin_disables_credentials() -> None:
    # A wildcard with credentials is invalid per the CORS spec; the pair must
    # never be emitted in that state.
    assert cors_configuration("*") == (["*"], False)


def test_explicit_origin_list_is_parsed_and_trimmed() -> None:
    origins, credentials = cors_configuration(
        "https://app.example.com, https://admin.example.com ,"
    )

    assert origins == ["https://app.example.com", "https://admin.example.com"]
    assert credentials is True


def test_middleware_configuration_is_coherent() -> None:
    assert not (_cors_allow_credentials and "*" in _cors_origins)
    assert _cors_origins  # never an empty allow-list


def test_public_paths_are_exempt_from_auth() -> None:
    for path in ("/", "/health", "/auth/login", "/docs", "/redoc", "/openapi.json"):
        assert is_public_path(path), path

    for path in ("/memory", "/recall", "/context", "/ws", "/ui", "/static/app.js"):
        assert not is_public_path(path), path


def test_ui_surface_is_not_served(monkeypatch) -> None:
    """SPEC says no Web UI ships; the former ``/ui`` route is gone for good.

    The route served a cwd-relative ``static/index.html`` that was absent from
    the wheel and sdist, sent no credentials (so every data call 401'd when auth
    was on), and hardcoded conversation id 1. Pinning the 404 keeps the
    documentation and the shipped surface from diverging again.
    """
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=False))
    monkeypatch.setattr(server, "rate_limiter", None)
    client = TestClient(server.app)

    assert client.get("/ui").status_code == 404


def test_credentials_accept_session_and_api_key() -> None:
    service = _credential_service()

    assert credentials_valid(service, "Bearer session", None)
    assert credentials_valid(service, None, "key")
    # API keys are accepted in the bearer slot too (matches /auth/me).
    assert credentials_valid(service, "Bearer key", None)


def test_credentials_reject_missing_or_invalid_values() -> None:
    service = _credential_service()
    service.validate_session.return_value = None
    service.validate_api_key.return_value = None

    assert not credentials_valid(service, None, None)
    assert not credentials_valid(service, "Bearer wrong", None)
    assert not credentials_valid(service, "Basic abc", None)
    assert not credentials_valid(service, "Bearer   ", None)
    assert not credentials_valid(service, None, "wrong")


def test_inactive_user_is_not_authenticated() -> None:
    service = _credential_service()
    service.get_user.return_value = SimpleNamespace(
        id=7, role=UserRole.USER, is_active=False
    )

    assert not credentials_valid(service, "Bearer session", None)


def _fake_state(enable_auth: bool) -> SimpleNamespace:
    return SimpleNamespace(
        runtime=SimpleNamespace(config=SimpleNamespace(enable_auth=enable_auth)),
        auth_service=_credential_service(),
    )


def test_middleware_rejects_requests_without_credentials(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=True))
    client = TestClient(server.app)

    response = client.get("/memory", params={"topic_path": "x"})

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing or invalid credentials"


def test_middleware_accepts_a_valid_session(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=True))
    client = TestClient(server.app)

    # The route itself does not exist; a 404 proves the request got past auth.
    response = client.get(
        "/definitely-not-a-route", headers={"Authorization": "Bearer session"}
    )

    assert response.status_code == 404


def test_middleware_is_pass_through_when_auth_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=False))
    client = TestClient(server.app)

    # Missing query parameters -> 422 from the route, not 401 from auth.
    response = client.get("/memory")

    assert response.status_code == 422


class TestRateLimiter:
    def test_rejects_non_positive_limit(self) -> None:
        with pytest.raises(ValueError, match="limit"):
            server.RateLimiter(0)
        with pytest.raises(ValueError, match="window_seconds"):
            server.RateLimiter(1, window_seconds=0)

    def test_allows_up_to_the_limit_then_blocks(self) -> None:
        limiter = server.RateLimiter(2)

        assert limiter.allow("client") == (True, 0.0)
        assert limiter.allow("client") == (True, 0.0)
        allowed, retry_after = limiter.allow("client")

        assert not allowed
        assert retry_after > 0

    def test_buckets_are_per_key(self) -> None:
        limiter = server.RateLimiter(1)

        assert limiter.allow("a")[0]
        assert not limiter.allow("a")[0]
        # A different client keeps its own budget.
        assert limiter.allow("b")[0]

    def test_reset_clears_all_buckets(self) -> None:
        limiter = server.RateLimiter(1)
        limiter.allow("client")

        limiter.reset()

        assert limiter.allow("client")[0]

    def test_does_not_over_admit_under_concurrent_calls(self) -> None:
        limiter = server.RateLimiter(5)
        workers = 32
        barrier = threading.Barrier(workers)

        def hit(_: int) -> bool:
            # Release every caller at once to maximise contention.
            barrier.wait()
            return limiter.allow("client")[0]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(hit, range(workers)))

        assert sum(results) == 5


class TestRateLimitConfiguration:
    def test_unset_or_empty_disables(self, monkeypatch) -> None:
        monkeypatch.delenv("LETHE_RATE_LIMIT", raising=False)
        assert server.rate_limit_configuration() == 0
        assert server.rate_limit_configuration("   ") == 0

    def test_explicit_zero_disables(self) -> None:
        assert server.rate_limit_configuration("0") == 0

    def test_positive_integer_is_parsed(self) -> None:
        assert server.rate_limit_configuration("120") == 120

    def test_non_integer_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="integer"):
            server.rate_limit_configuration("lots")

    def test_negative_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=">= 0"):
            server.rate_limit_configuration("-1")

    def test_reads_the_environment(self, monkeypatch) -> None:
        monkeypatch.setenv("LETHE_RATE_LIMIT", "42")
        assert server.rate_limit_configuration() == 42


class TestTlsConfiguration:
    def test_no_files_returns_empty(self, monkeypatch) -> None:
        monkeypatch.delenv("LETHE_SSL_CERTFILE", raising=False)
        monkeypatch.delenv("LETHE_SSL_KEYFILE", raising=False)

        assert server.tls_configuration() == {}

    def test_both_files_are_returned_as_uvicorn_kwargs(self, monkeypatch) -> None:
        monkeypatch.setenv("LETHE_SSL_CERTFILE", "cert.pem")
        monkeypatch.setenv("LETHE_SSL_KEYFILE", "key.pem")

        assert server.tls_configuration() == {
            "ssl_certfile": "cert.pem",
            "ssl_keyfile": "key.pem",
        }

    @pytest.mark.parametrize(
        ("cert", "key"),
        [("cert.pem", ""), ("", "key.pem")],
    )
    def test_half_configuration_is_rejected(self, monkeypatch, cert, key) -> None:
        monkeypatch.setenv("LETHE_SSL_CERTFILE", cert)
        monkeypatch.setenv("LETHE_SSL_KEYFILE", key)

        with pytest.raises(ValueError, match="must be set together"):
            server.tls_configuration()


def test_rate_limit_middleware_returns_429(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=False))
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(1))
    client = TestClient(server.app)

    first = client.get("/definitely-not-a-route")
    second = client.get("/definitely-not-a-route")

    assert first.status_code == 404
    assert second.status_code == 429
    assert second.headers["Retry-After"].isdigit()
    assert second.json()["detail"] == "Rate limit exceeded"


def test_rate_limit_middleware_exempts_health(monkeypatch) -> None:
    state = _fake_state(enable_auth=False)
    state.store = MagicMock(health_check=MagicMock(return_value=True))
    monkeypatch.setattr(server, "app_state", state)
    monkeypatch.setattr(server, "rate_limiter", server.RateLimiter(1))
    client = TestClient(server.app)

    for _ in range(3):
        assert client.get("/health").status_code == 200


def test_rate_limit_middleware_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=False))
    monkeypatch.setattr(server, "rate_limiter", None)
    client = TestClient(server.app)

    for _ in range(3):
        assert client.get("/definitely-not-a-route").status_code == 404


def test_websocket_credentials_accept_header_or_query() -> None:
    service = _credential_service()

    assert websocket_credentials_valid(service, {"authorization": "Bearer session"}, {})
    assert websocket_credentials_valid(service, {"x-api-key": "key"}, {})
    assert websocket_credentials_valid(service, {}, {"token": "session"})
    assert websocket_credentials_valid(service, {}, {"access_token": "session"})
    assert websocket_credentials_valid(service, {}, {"api_key": "key"})


def test_websocket_credentials_reject_missing_or_invalid() -> None:
    service = _credential_service()
    service.validate_session.return_value = None
    service.validate_api_key.return_value = None

    assert not websocket_credentials_valid(service, {}, {})
    assert not websocket_credentials_valid(service, {}, {"token": "bad"})
    assert not websocket_credentials_valid(service, {}, {"api_key": "bad"})


def test_websocket_rejects_missing_credentials_when_auth_is_enabled(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=True))
    client = TestClient(server.app)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws"):
            pass

    assert exc_info.value.code == 1008


def test_websocket_accepts_query_token_when_auth_is_enabled(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=True))
    client = TestClient(server.app)

    with client.websocket_connect("/ws?token=session") as websocket:
        websocket.send_json({"hello": "world"})
        message = websocket.receive_json()

    assert message["type"] == "echo"
    assert message["data"] == {"hello": "world"}


def test_websocket_rejects_invalid_query_token(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=True))
    client = TestClient(server.app)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws?token=bad"):
            pass

    assert exc_info.value.code == 1008


def test_websocket_is_pass_through_when_auth_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_state(enable_auth=False))
    client = TestClient(server.app)

    with client.websocket_connect("/ws") as websocket:
        websocket.send_json({"ping": 1})
        message = websocket.receive_json()

    assert message["type"] == "echo"
    assert message["data"] == {"ping": 1}


def _fake_chat_state() -> SimpleNamespace:
    """Minimal AppState for the /chat validation tests."""
    llm = MagicMock()
    llm.chat = AsyncMock(
        return_value={
            "response": "ok",
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "model": "fake",
            "context_used": False,
            "topic_id": None,
        }
    )
    return SimpleNamespace(
        runtime=SimpleNamespace(config=SimpleNamespace(enable_auth=False)),
        auth_service=MagicMock(),
        llm_manager=llm,
    )


def test_chat_rejects_whitespace_only_message(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_chat_state())
    client = TestClient(server.app)

    response = client.post("/chat", json={"message": "   \n\t "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Empty message not allowed"


def test_chat_rejects_oversized_message(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_chat_state())
    client = TestClient(server.app)

    response = client.post(
        "/chat", json={"message": "a" * (server.MAX_CHAT_MESSAGE_LENGTH + 1)}
    )

    assert response.status_code == 400
    assert "Message too long" in response.json()["detail"]


def test_chat_passes_angle_brackets_through_unchanged(monkeypatch) -> None:
    """The removed regex "sanitizer" corrupted legitimate code snippets.

    A JSON API must not rewrite user text with an HTML-tag regex; escaping is
    the consumer's responsibility. This pins that the message reaches the LLM
    exactly as sent.
    """
    state = _fake_chat_state()
    monkeypatch.setattr(server, "app_state", state)
    client = TestClient(server.app)

    snippet = "if a < b > c: print(a)"
    response = client.post("/chat", json={"message": snippet})

    assert response.status_code == 200
    assert state.llm_manager.chat.await_args.kwargs["user_message"] == snippet


def test_cli_execute_validates_command_size(monkeypatch) -> None:
    monkeypatch.setattr(server, "app_state", _fake_chat_state())
    client = TestClient(server.app)

    assert client.post("/cli/execute", json={"command": "  "}).status_code == 400
    assert (
        client.post(
            "/cli/execute",
            json={"command": "x" * (server.MAX_CLI_COMMAND_LENGTH + 1)},
        ).status_code
        == 400
    )
