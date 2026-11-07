from __future__ import annotations

import logging
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from threading import Lock
from typing import Any

import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from artificial_memory import __version__ as _PACKAGE_VERSION
from artificial_memory.auth.models import Principal, UserRole
from artificial_memory.core.models import (
    LegacyOwnerClaim,
    MemoryStatus,
    MessageRole,
    RecallLevel,
    ResolutionLevel,
)
from artificial_memory.runtime.facade import (
    ArtificialMemoryRuntime,
    RuntimeConfig,
)

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)


def cors_configuration(raw: str | None = None) -> tuple[list[str], bool]:
    """Return ``(allow_origins, allow_credentials)`` for the CORS middleware.

    The previous defaults were ``allow_origins=["*"]`` **and**
    ``allow_credentials=True``. That combination is invalid per the CORS spec
    (browsers reject it), and the wildcard means any website can read a locally
    running instance. The default is now loopback-only.

    ``LETHE_ALLOW_ORIGINS`` accepts a comma-separated list. Setting it to ``*``
    is still possible, but then credentials are disabled so the pair is coherent.
    """
    if raw is None:
        raw = os.environ.get("LETHE_ALLOW_ORIGINS", "")
    raw = raw.strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS), True

    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if "*" in origins:
        return ["*"], False
    return origins, True


class RateLimiter:
    """Small in-process sliding-window limiter.

    Deliberately dependency-free. It is per-worker, not distributed: running
    uvicorn with N workers gives each worker its own budget. That is documented
    as a deployment limitation, not hidden behind a "production ready" claim.
    """

    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)`` for one request."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.limit:
                retry_after = max(0.0, bucket[0] + self.window_seconds - now)
                return False, retry_after

            bucket.append(now)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def rate_limit_configuration(raw: str | None = None) -> int:
    """Parse ``LETHE_RATE_LIMIT`` as requests per minute (0 disables)."""
    if raw is None:
        raw = os.environ.get("LETHE_RATE_LIMIT", "")
    raw = raw.strip()
    if not raw:
        return 0
    try:
        limit = int(raw)
    except ValueError as exc:
        raise ValueError(f"LETHE_RATE_LIMIT must be an integer, got {raw!r}") from exc
    if limit < 0:
        raise ValueError(f"LETHE_RATE_LIMIT must be >= 0, got {limit}")
    return limit


def tls_configuration() -> dict[str, str]:
    """Return uvicorn TLS kwargs from the environment.

    Both ``LETHE_SSL_CERTFILE`` and ``LETHE_SSL_KEYFILE`` must be set together.
    With neither set, uvicorn serves plain HTTP (the default, loopback-only).
    """
    certfile = os.environ.get("LETHE_SSL_CERTFILE", "").strip()
    keyfile = os.environ.get("LETHE_SSL_KEYFILE", "").strip()
    if not certfile and not keyfile:
        return {}
    if not certfile or not keyfile:
        raise ValueError(
            "LETHE_SSL_CERTFILE and LETHE_SSL_KEYFILE must be set together"
        )
    return {"ssl_certfile": certfile, "ssl_keyfile": keyfile}


#: Routes that keep working without credentials even when auth is enabled.
PUBLIC_PATHS = frozenset({"/", "/health", "/ui", "/docs", "/redoc", "/openapi.json"})


def is_public_path(path: str) -> bool:
    """True for health, docs, login and static assets."""
    return path in PUBLIC_PATHS or path.startswith(("/auth/", "/static/"))


def credentials_valid(
    auth_service: Any,
    authorization: str | None,
    api_key: str | None,
) -> bool:
    """Validate a session bearer token or an ``X-API-Key`` header.

    ``enable_auth`` used to only configure the auth service; no route actually
    checked a credential, so setting ``ENABLE_AUTH=1`` protected nothing. This
    is the check the middleware now applies when the flag is on.
    """
    return resolve_principal(auth_service, authorization, api_key) is not None


def _principal_for_user(auth_service: Any, user_id: int) -> Principal | None:
    """Resolve ``user_id`` to an active principal, or ``None``."""
    user = auth_service.get_user(user_id)
    if user is None or not getattr(user, "is_active", True):
        return None

    role = getattr(user, "role", UserRole.USER)
    if not isinstance(role, UserRole):
        try:
            role = UserRole(role)
        except (TypeError, ValueError):
            role = UserRole.USER

    resolved_id = getattr(user, "id", None)
    return Principal(user_id=resolved_id if resolved_id is not None else user_id, role=role)


def resolve_principal(
    auth_service: Any,
    authorization: str | None,
    api_key: str | None,
) -> Principal | None:
    """Return the authenticated principal for a credential pair.

    Sessions and API keys are accepted in either the ``X-API-Key`` header or
    the bearer slot (matching the previous ``/auth/me`` behaviour). An
    inactive or deleted user is treated as unauthenticated even if its session
    row still exists.
    """
    if api_key:
        key = auth_service.validate_api_key(api_key)
        if key is not None:
            principal = _principal_for_user(auth_service, key.user_id)
            if principal is not None:
                return principal

    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        if not token:
            return None

        session = auth_service.validate_session(token)
        if session is not None:
            principal = _principal_for_user(auth_service, session.user_id)
            if principal is not None:
                return principal

        # API keys are also accepted as bearer tokens, as before in /auth/me.
        key = auth_service.validate_api_key(token)
        if key is not None:
            return _principal_for_user(auth_service, key.user_id)

    return None


def websocket_principal(
    auth_service: Any,
    headers: Any,
    query_params: Any,
) -> Principal | None:
    """Resolve a WebSocket handshake credential to a principal.

    Browsers cannot set custom headers on ``WebSocket`` connections, so the
    handshake also accepts ``?token=<session>`` / ``?access_token=<session>``
    and ``?api_key=<key>``. Non-browser clients can keep using the normal
    ``Authorization`` / ``X-API-Key`` headers. The same session/API-key
    validation as the HTTP middleware is used.
    """
    authorization = headers.get("authorization")
    api_key = headers.get("x-api-key")

    token = query_params.get("token") or query_params.get("access_token")
    if token and not authorization:
        authorization = f"Bearer {token}"
    if not api_key:
        api_key = query_params.get("api_key")

    return resolve_principal(auth_service, authorization, api_key)


def websocket_credentials_valid(
    auth_service: Any,
    headers: Any,
    query_params: Any,
) -> bool:
    """True when the WebSocket handshake carries a valid credential."""
    return websocket_principal(auth_service, headers, query_params) is not None


class AppState:
    def __init__(
        self,
        config: RuntimeConfig | None = None,
        db_path: str = "memory.db",
        memory_files_path: str = "memory_files",
    ):
        if config is None:
            use_postgres = os.environ.get("USE_POSTGRES", "").lower() in ("true", "1", "yes")
            enable_auth = os.environ.get(
                "LETHE_ENABLE_AUTH", os.environ.get("ENABLE_AUTH", "")
            ).lower() in ("true", "1", "yes")
            config = RuntimeConfig.from_env(
                database_path=os.environ.get("DATABASE_PATH", db_path),
                use_postgres=use_postgres,
                database_url=os.environ.get("DATABASE_URL"),
                memory_files_path=os.environ.get("MEMORY_FILES_PATH", memory_files_path),
                vector_index_path=os.environ.get("VECTOR_INDEX_PATH", "vector_index"),
                ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
                openai_api_key=os.environ.get("OPENAI_API_KEY"),
                jwt_secret=os.environ.get("JWT_SECRET"),
                enable_auth=enable_auth,
            )
        self.runtime = ArtificialMemoryRuntime(config)

        # Delegate sub-components to the runtime facade
        self.store = self.runtime.store
        self.conversation_manager = self.runtime.conversation_manager
        self.topic_classifier = self.runtime.topic_classifier
        self.compressor = self.runtime.compressor
        self.recall_engine = self.runtime.recall_engine
        self.context_builder = self.runtime.context_builder
        self.memory_compiler = self.runtime.memory_compiler
        self.association_engine = self.runtime.association_engine
        self.temporal_engine = self.runtime.temporal_engine
        self.confidence_engine = self.runtime.confidence_engine
        self.style_engine = self.runtime.style_engine
        self.human_recall_engine = self.runtime.human_recall_engine
        self.vector_search_engine = self.runtime.vector_search_engine
        self.llm_manager = self.runtime.llm_manager
        self.auth_service = self.runtime.auth_service
        self.ir_compiler = self.runtime.ir_compiler
        self.consolidation_engine = self.runtime.consolidation_engine
        self.consolidation_scheduler = self.runtime.consolidation_scheduler
        self.metrics_collector = self.runtime.metrics_collector
        self.active_websockets: set[WebSocket] = set()

        # Adopt pre-isolation (owner-less) data for the first admin. Auth
        # tables exist by now because AuthService creates them in its
        # constructor. With auth disabled nothing is claimed, preserving the
        # local/CLI unowned namespace.
        self.legacy_claim = self.claim_legacy_data()

    def claim_legacy_data(self) -> LegacyOwnerClaim | None:
        """Assign owner-less projects/topics to the first admin.

        Returns ``None`` when auth is disabled or no admin account exists yet,
        so a fresh install can call this again after the first admin registers.
        """
        if not self.runtime.config.enable_auth:
            return None
        if self.auth_service is None:
            return None

        admin = self.auth_service.first_admin()
        if admin is None or admin.id is None:
            return None

        claim = self.store.claim_unowned_projects_and_topics(admin.id)
        if claim.projects_skipped or claim.topics_skipped:
            logger.warning(
                "Left %d project(s) and %d topic(s) unowned: admin %s already "
                "has rows with the same name/path.",
                claim.projects_skipped,
                claim.topics_skipped,
                admin.id,
            )
        return claim

    def close(self) -> None:
        self.runtime.close()


app_state: AppState | None = None


def request_principal(request: Request) -> Principal | None:
    """The principal attached by the auth middleware, if any."""
    return getattr(request.state, "principal", None)


def request_owner_id(request: Request) -> int | None:
    """Owner namespace for this request.

    ``None`` means the legacy unowned namespace, which is what local/CLI use
    when auth is disabled. When auth is enabled every protected route has a
    principal, so the owner is the authenticated user id.
    """
    principal = request_principal(request)
    return None if principal is None else principal.user_id


def request_is_admin(request: Request) -> bool:
    """Whether the request carries an admin principal.

    With auth disabled there is no principal; local/CLI keeps access to the
    global maintenance endpoints so the single-user workflow still works.
    """
    principal = request_principal(request)
    return principal is None or principal.role == UserRole.ADMIN


def require_admin(request: Request) -> None:
    """Reject authenticated non-admins from global maintenance endpoints."""
    if not request_is_admin(request):
        raise HTTPException(status_code=403, detail="Admin role required")


def resource_owner_allowed(request: Request, owner_id: int | None) -> bool:
    """Whether this request may touch a resource owned by ``owner_id``.

    Unauthenticated/local callers (``request_owner_id`` is ``None``) keep the
    legacy unowned behaviour. Authenticated callers only see their own rows;
    owner-less rows are not readable while auth is on, which also covers rows
    the startup claim intentionally left unowned due to a name/path conflict.
    """
    caller = request_owner_id(request)
    if caller is None:
        return True
    return owner_id == caller


def require_resource_owner(request: Request, owner_id: int | None) -> None:
    """Raise 404 unless the request may touch the resource.

    404 rather than 403 so a caller cannot probe for the existence of another
    user's conversations or memories by id.
    """
    if not resource_owner_allowed(request, owner_id):
        raise HTTPException(status_code=404, detail="Not found")


def require_conversation_access(
    state: AppState, request: Request, conversation_id: int | None
) -> None:
    """Reject a chat request that names another owner's conversation."""
    if conversation_id is None:
        return
    conversation = state.store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    require_resource_owner(request, topic_owner_id(state, conversation.topic_id))


def topic_owner_id(state: AppState, topic_id: int | None) -> int | None:
    """Owner of a topic, or ``None`` when the topic does not exist."""
    if topic_id is None:
        return None
    topic = state.store.get_topic(topic_id)
    return None if topic is None else topic.owner_id


def memory_owner_id(state: AppState, memory: Any) -> int | None:
    """Owner of a memory, resolved through its topic."""
    return topic_owner_id(state, getattr(memory, "topic_id", None))


def filter_visible_memory_results(
    state: AppState, request: Request, results: list[Any]
) -> list[Any]:
    """Drop search hits that point at another owner's memory.

    Vector search is backed by one global index, so a topic-less query can rank
    every owner's memories. Filtering before serialisation keeps the response
    owner-scoped without rebuilding the index per user.
    """
    visible = []
    for result in results:
        memory = state.store.get_memory(result.memory_id)
        if memory is not None and resource_owner_allowed(
            request, memory_owner_id(state, memory)
        ):
            visible.append(result)
    return visible



@asynccontextmanager
async def lifespan(app: FastAPI):
    global app_state
    app_state = AppState()
    if not app_state.runtime.config.enable_auth:
        logger.warning(
            "API authentication is disabled (LETHE_ENABLE_AUTH=1 enables it). "
            "Requests are unauthenticated; bind to loopback unless you are "
            "behind your own gateway."
        )
    yield
    app_state.close()


app = FastAPI(
    title="Artificial Memory / Context Runtime",
    description="Cognitive Runtime for LLMs - HTTP API",
    version=_PACKAGE_VERSION,
    lifespan=lifespan,
)

_cors_origins, _cors_allow_credentials = cors_configuration()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def enforce_auth(request: Request, call_next):
    """Require a credential on every non-public route when auth is enabled.

    Off by default (``enable_auth=False``), in which case this is a pass-through;
    the startup warning in ``lifespan`` says so. OPTIONS is always allowed so
    CORS preflight keeps working.
    """
    state = app_state
    if (
        state is None
        or not state.runtime.config.enable_auth
        or request.method == "OPTIONS"
        or is_public_path(request.url.path)
    ):
        return await call_next(request)

    principal = resolve_principal(
        state.auth_service,
        request.headers.get("authorization"),
        request.headers.get("x-api-key"),
    )
    if principal is not None:
        request.state.principal = principal
        return await call_next(request)

    return JSONResponse(
        {"detail": "Missing or invalid credentials"},
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )


_rate_limit_per_minute = rate_limit_configuration()
rate_limiter: RateLimiter | None = (
    RateLimiter(_rate_limit_per_minute) if _rate_limit_per_minute > 0 else None
)


@app.middleware("http")
async def enforce_rate_limit(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Apply ``LETHE_RATE_LIMIT`` requests/minute per API key or client IP.

    Disabled when the variable is unset or 0. Health checks and CORS preflight
    are exempt so orchestration probes do not consume the budget.
    """
    if (
        rate_limiter is None
        or request.method == "OPTIONS"
        or request.url.path == "/health"
    ):
        return await call_next(request)

    key = request.headers.get("x-api-key")
    if not key and request.client is not None:
        key = request.client.host
    allowed, retry_after = rate_limiter.allow(key or "unknown")
    if not allowed:
        return JSONResponse(
            {"detail": "Rate limit exceeded"},
            status_code=429,
            headers={"Retry-After": str(max(1, int(retry_after)))},
        )
    return await call_next(request)


# Pydantic models for API
class ConversationStart(BaseModel):
    topic_path: str
    project: str = "default"
    title: str | None = None


class MessageRequest(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str
    metadata: dict | None = None


class RecallRequest(BaseModel):
    query: str
    topic_path: str | None = None
    level: int = Field(default=2, ge=0, le=4)
    max_tokens: int = 4000


class ContextRequest(BaseModel):
    query: str
    topic_path: str | None = None
    max_tokens: int = 8000


class ExpandRequest(BaseModel):
    target_resolution: int = Field(..., ge=0, le=5)


class ConsolidationRequest(BaseModel):
    topic_path: str | None = None


class AssociationRequest(BaseModel):
    topic_path: str


class ConfidenceRequest(BaseModel):
    query: str
    topic_path: str | None = None
    level: int = Field(default=2, ge=0, le=4)


class HumanRecallRequest(BaseModel):
    query: str
    topic_path: str | None = None
    max_tokens: int = 4000


class TemporalStateRequest(BaseModel):
    topic_path: str
    timestamp: str | None = None
    include_archived: bool = False


class TemporalChangesRequest(BaseModel):
    topic_path: str
    start: str
    end: str


class StyleProfileRequest(BaseModel):
    topic_path: str | None = None


class StyleReconstructRequest(BaseModel):
    memory_id: int
    target_style: str = Field(default="combined", pattern="^(user|assistant|combined)$")


# Dependency
def get_app_state() -> AppState:
    if app_state is None:
        raise HTTPException(status_code=503, detail="App not initialized")
    return app_state


# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)

    @staticmethod
    def _connection_owner(websocket: WebSocket) -> int | None:
        principal = getattr(websocket.state, "principal", None)
        return getattr(principal, "user_id", None)

    async def broadcast(self, message: dict, owner_id: int | None = None):
        """Send ``message`` only to connections in the same owner namespace.

        With auth disabled every connection has ``principal=None``, so unowned
        events still reach all local clients (preserving CLI/local behaviour).
        With auth enabled, an event from one account is not delivered to any
        other account, and unowned events are not leaked to authenticated
        users.
        """
        for connection in self.active_connections.copy():
            if self._connection_owner(connection) != owner_id:
                continue
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)


ws_manager = ConnectionManager()


# Routes
@app.get("/")
async def root():
    return {
        "name": "Artificial Memory / Context Runtime",
        "version": _PACKAGE_VERSION,
        "description": "Cognitive Runtime for LLMs",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health_check(state: AppState = Depends(get_app_state)):
    return {"status": "healthy", "db": state.store.health_check()}


# Conversation endpoints
@app.post("/conversations/start")
async def start_conversation(
    req: ConversationStart,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    owner_id = request_owner_id(request)
    conv = state.conversation_manager.start_conversation(
        req.topic_path, req.project, req.title, owner_id=owner_id
    )
    await ws_manager.broadcast(
        {"type": "conversation_started", "conversation_id": conv.id},
        owner_id=owner_id,
    )
    return {"conversation_id": conv.id, "topic": req.topic_path, "project": req.project}


@app.post("/conversations/{conversation_id}/messages")
async def add_message(conversation_id: int, req: MessageRequest, request: Request, state: AppState = Depends(get_app_state)):
    conv = state.store.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    owner_id = topic_owner_id(state, conv.topic_id)
    require_resource_owner(request, owner_id)

    role_map = {"user": MessageRole.USER, "assistant": MessageRole.ASSISTANT, "system": MessageRole.SYSTEM}
    role = role_map[req.role]

    if role == MessageRole.USER:
        msg = state.conversation_manager.log_user(
            req.content, req.metadata, conversation_id=conversation_id
        )
    elif role == MessageRole.ASSISTANT:
        msg = state.conversation_manager.log_assistant(
            req.content, req.metadata, conversation_id=conversation_id
        )
    else:
        msg = state.conversation_manager.log_system(
            req.content, req.metadata, conversation_id=conversation_id
        )

    # Incremental memory compilation
    current_memories = state.store.get_memories(
        topic_id=conv.topic_id,
        is_current=True,
        status=MemoryStatus.ACTIVE
    )
    new_memories = state.memory_compiler.process_message(msg, conv, current_memories)

    await ws_manager.broadcast({
        "type": "message_added",
        "conversation_id": conversation_id,
        "message_id": msg.id,
        "role": req.role,
        "new_memories": len(new_memories)
    }, owner_id=owner_id)

    return {"message_id": msg.id, "new_memories_created": len(new_memories)}


@app.post("/conversations/{conversation_id}/end")
async def end_conversation(conversation_id: int, request: Request, state: AppState = Depends(get_app_state)):
    conv = state.store.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    owner_id = topic_owner_id(state, conv.topic_id)
    require_resource_owner(request, owner_id)

    ended = state.conversation_manager.end_conversation(conversation_id)

    # Compile memories
    new_memories = state.memory_compiler.compile_conversation(ended)

    # Write files
    topic = state.store.get_topic(ended.topic_id)
    if topic:
        state.memory_writer.write_all(topic)
        state.conversation_writer.write_conversation(ended.id)

    # Run consolidation for this conversation's topic only. A regular user
    # ending their own conversation must not trigger a store-wide cycle over
    # every owner's memories; the global path stays on the admin-only
    # `/consolidate` endpoint.
    consolidation_stats = state.consolidation_engine.consolidate_topic(
        ended.topic_id
    )

    await ws_manager.broadcast({
        "type": "conversation_ended",
        "conversation_id": conversation_id,
        "memories_compiled": len(new_memories),
        "consolidation": consolidation_stats
    }, owner_id=owner_id)

    return {
        "conversation_id": conversation_id,
        "memories_compiled": len(new_memories),
        "consolidation": consolidation_stats
    }


# Memory endpoints
@app.get("/memory")
async def get_memory(
    topic_path: str,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    topic = state.store.get_topic_by_path(topic_path, owner_id=request_owner_id(request))
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found")

    memories = state.store.get_memories(topic_id=topic.id, is_current=True, status=MemoryStatus.ACTIVE)

    return {
        "topic": topic.path,
        "memories": [
            {
                "id": m.id,
                "type": m.memory_type.value,
                "resolution": m.resolution.name,
                "importance": m.importance,
                "confidence": m.confidence,
                "preview": m.content[:200] + ("..." if len(m.content) > 200 else "")
            }
            for m in memories
        ]
    }


@app.get("/memory/{memory_id}")
async def get_memory_detail(memory_id: int, request: Request, state: AppState = Depends(get_app_state)):
    memory = state.store.get_memory(memory_id)
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")
    require_resource_owner(request, memory_owner_id(state, memory))

    versions = state.store.get_memory_versions(memory_id)

    return {
        "id": memory.id,
        "topic_id": memory.topic_id,
        "type": memory.memory_type.value,
        "content": memory.content,
        "resolution": memory.resolution.name,
        "importance": memory.importance,
        "confidence": memory.confidence,
        "status": memory.status.value,
        "versions": [
            {"resolution": v.resolution.name, "compression_ratio": v.compression_ratio}
            for v in versions
        ]
    }


@app.post("/memory/{memory_id}/expand")
async def expand_memory(memory_id: int, req: ExpandRequest, request: Request, state: AppState = Depends(get_app_state)):
    memory = state.store.get_memory(memory_id)
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")
    require_resource_owner(request, memory_owner_id(state, memory))

    target_res = ResolutionLevel(req.target_resolution)
    expanded = state.recall_engine.expand_resolution(memory, target_res)

    if not expanded:
        raise HTTPException(status_code=400, detail=f"No version available at {target_res.name}")

    return {
        "memory_id": memory_id,
        "target_resolution": target_res.name,
        "content": expanded.content
    }


# Recall endpoints
@app.post("/recall")
async def recall(
    req: RecallRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    owner_id = request_owner_id(request)
    topic_id = None
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=owner_id
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topic_id = topic.id

    recall_level = RecallLevel(req.level)
    memories, tokens = state.recall_engine.recall(
        req.query, topic_id, recall_level, req.max_tokens, owner_id=owner_id
    )

    return {
        "query": req.query,
        "level": recall_level.name,
        "memories_retrieved": len(memories),
        "tokens": tokens,
        "memories": [
            {
                "id": m.id,
                "type": m.memory_type.value,
                "resolution": m.resolution.name,
                "importance": m.importance,
                "confidence": m.confidence,
                "content": m.content
            }
            for m in memories
        ]
    }


@app.post("/recall/human")
async def human_recall(
    req: HumanRecallRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    owner_id = request_owner_id(request)
    topic_id = None
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=owner_id
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topic_id = topic.id

    response = state.human_recall_engine.simulate_human_recall(
        req.query, topic_id, req.max_tokens, owner_id=owner_id
    )
    return {"query": req.query, "response": response}


@app.get("/recall/explain")
async def recall_explain(
    request: Request,
    query: str,
    topic_path: str | None = None,
    state: AppState = Depends(get_app_state),
):
    owner_id = request_owner_id(request)
    topic_id = None
    if topic_path:
        topic = state.store.get_topic_by_path(
            topic_path, owner_id=owner_id
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topic_id = topic.id

    explanation = state.human_recall_engine.get_recall_explanation(
        query, topic_id, owner_id=owner_id
    )
    return explanation


# Context endpoints
@app.post("/context")
async def build_context(
    req: ContextRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    owner_id = request_owner_id(request)
    topic_id = None
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=owner_id
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topic_id = topic.id

    current_memories = state.store.get_memories(
        topic_id=topic_id,
        is_current=True,
        status=MemoryStatus.ACTIVE,
        owner_id=owner_id,
    ) if topic_id else None

    context = state.context_builder.build_context(
        req.query, topic_id, req.max_tokens, current_memories, owner_id=owner_id
    )
    stats = state.context_builder.get_context_stats()

    return {
        "context": context,
        "stats": stats
    }


# Consolidation endpoints
@app.post("/consolidate")
async def consolidate(
    req: ConsolidationRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=request_owner_id(request)
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        stats = state.consolidation_engine.consolidate_topic(topic.id)
    else:
        # Topic-less consolidation runs across every owner's data.
        require_admin(request)
        stats = state.consolidation_scheduler.force_run()

    return stats


@app.get("/consolidation/status")
async def consolidation_status(request: Request, state: AppState = Depends(get_app_state)):
    require_admin(request)
    stats = state.consolidation_engine.run_consolidation_cycle()
    return stats


# Association endpoints
@app.post("/associations/analyze")
async def analyze_associations(
    req: AssociationRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    topic = state.store.get_topic_by_path(
        req.topic_path, owner_id=request_owner_id(request)
    )
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found")

    associations = state.association_engine.analyze_and_create_associations(topic.id)
    return {"created": len(associations)}


@app.get("/associations/{memory_id}")
async def get_associations(memory_id: int, request: Request, min_strength: float = 0.3, depth: int = 2, state: AppState = Depends(get_app_state)):
    memory = state.store.get_memory(memory_id)
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")
    require_resource_owner(request, memory_owner_id(state, memory))

    def visible(mem: Any) -> bool:
        return resource_owner_allowed(request, memory_owner_id(state, mem))

    # Direct associations
    related = [
        (mem, assoc)
        for mem, assoc in state.store.get_related_memories(memory_id, min_strength)
        if visible(mem)
    ]

    result = {
        "memory_id": memory_id,
        "direct": [
            {
                "target_id": m.id,
                "type": assoc.association_type.value,
                "strength": assoc.strength,
                "preview": m.content[:200] + ("..." if len(m.content) > 200 else "")
            }
            for m, assoc in related
        ]
    }

    # Multi-depth exploration
    if depth > 1:
        visited = {memory_id}
        current_level = [(memory_id, 0)]
        all_paths = []

        for d in range(1, depth + 1):
            next_level = []
            for mem_id, _ in current_level:
                related = state.store.get_related_memories(mem_id, min_strength)
                for mem, assoc in related:
                    if mem.id not in visited and visible(mem):
                        visited.add(mem.id)
                        next_level.append((mem.id, assoc.strength))
                        all_paths.append({
                            "depth": d,
                            "memory_id": mem.id,
                            "strength": assoc.strength,
                            "preview": mem.content[:100] + "..."
                        })

            current_level = next_level
            if not current_level:
                break

        result["multi_depth"] = all_paths

    return result


@app.get("/associations/path/{source_id}/{target_id}")
async def find_assoc_path(source_id: int, target_id: int, request: Request, max_depth: int = 3, state: AppState = Depends(get_app_state)):
    source = state.store.get_memory(source_id)
    target = state.store.get_memory(target_id)
    if not source or not target:
        raise HTTPException(status_code=404, detail="Memory not found")
    require_resource_owner(request, memory_owner_id(state, source))
    require_resource_owner(request, memory_owner_id(state, target))

    path = state.association_engine.find_association_path(source_id, target_id, max_depth)

    if path:
        # Every hop may pass through a memory owned by someone else.
        for hop in path:
            for hop_id in (hop.source_memory_id, hop.target_memory_id):
                hop_memory = state.store.get_memory(hop_id)
                if hop_memory is None:
                    raise HTTPException(status_code=404, detail="Memory not found")
                require_resource_owner(request, memory_owner_id(state, hop_memory))
        return {
            "found": True,
            "length": len(path),
            "path": [
                {
                    "source_id": a.source_memory_id,
                    "target_id": a.target_memory_id,
                    "type": a.association_type.value,
                    "strength": a.strength
                }
                for a in path
            ]
        }
    else:
        return {"found": False, "message": f"No path found within depth {max_depth}"}


# Confidence endpoints
@app.post("/confidence")
async def compute_confidence(
    req: ConfidenceRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    owner_id = request_owner_id(request)
    topic_id = None
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=owner_id
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topic_id = topic.id

    recall_level = RecallLevel(req.level)
    memories, _ = state.recall_engine.recall(
        req.query, topic_id, recall_level, max_tokens=4000, owner_id=owner_id
    )

    if not memories:
        return {"query": req.query, "confidence": 0.0, "level": "vague", "message": "No memories found"}

    confidence = state.confidence_engine.compute_overall_confidence(req.query, memories, recall_level)

    return {
        "query": req.query,
        "recall_level": recall_level.name,
        "memories_found": len(memories),
        "overall_confidence": confidence.overall,
        "level": confidence.level.value,
        "natural_language": confidence.to_natural_language(),
        "breakdown": {
            "memory": confidence.memory_confidence,
            "retrieval": confidence.retrieval_confidence,
            "temporal": confidence.temporal_confidence,
            "source": confidence.source_confidence,
        }
    }


@app.get("/confidence/memory/{memory_id}")
async def memory_confidence(memory_id: int, request: Request, state: AppState = Depends(get_app_state)):
    memory = state.store.get_memory(memory_id)
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")
    require_resource_owner(request, memory_owner_id(state, memory))

    conf = state.confidence_engine.compute_memory_confidence(memory)

    return {
        "memory_id": memory_id,
        "type": memory.memory_type.value,
        "resolution": memory.resolution.name,
        "status": memory.status.value,
        "base_confidence": memory.confidence,
        "computed_confidence": conf,
        "factors": {
            "base": memory.confidence,
            "status": 1.0 if memory.status == MemoryStatus.ACTIVE else 0.9,
            "resolution": 1.0 - memory.resolution.value * 0.05,
            "age": max(0.5, 1.0 - (datetime.now() - memory.created_at).days / 365 * 0.3),
            "access": min(1.0, 1.0 + memory.access_count * 0.02),
        }
    }


# Temporal endpoints
@app.post("/temporal/state")
async def temporal_state(
    req: TemporalStateRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    from datetime import datetime
    topic = state.store.get_topic_by_path(
        req.topic_path, owner_id=request_owner_id(request)
    )
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found")

    timestamp = datetime.fromisoformat(req.timestamp) if req.timestamp else datetime.now()
    t_state = state.temporal_engine.get_state_at(timestamp, topic.id, req.include_archived)

    return {
        "timestamp": t_state.timestamp.isoformat(),
        "active_memories": len(t_state.active_memories),
        "active_decisions": len(t_state.active_decisions),
        "memories": [
            {
                "id": m.id,
                "type": m.memory_type.value,
                "resolution": m.resolution.name,
                "status": m.status.value,
                "preview": m.content[:200] + "..."
            }
            for m in t_state.active_memories[:50]
        ]
    }


@app.post("/temporal/changes")
async def temporal_changes(
    req: TemporalChangesRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    from datetime import datetime
    topic = state.store.get_topic_by_path(
        req.topic_path, owner_id=request_owner_id(request)
    )
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found")

    start_ts = datetime.fromisoformat(req.start)
    end_ts = datetime.fromisoformat(req.end)

    changes = state.temporal_engine.get_changes_between(start_ts, end_ts, topic.id)

    return {
        "period": {"start": req.start, "end": req.end},
        "added": len(changes["added"]),
        "removed": len(changes["removed"]),
        "modified": len(changes["modified"]),
        "details": {
            "added": [{"id": m["id"], "type": m["type"], "preview": m["preview"]} for m in changes["added"]],
            "removed": [{"id": m["id"], "type": m["type"], "preview": m["preview"]} for m in changes["removed"]],
            "modified": changes["modified"][:20]
        }
    }


@app.post("/temporal/timeline")
async def temporal_timeline(
    req: TemporalChangesRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    from datetime import datetime
    topic = state.store.get_topic_by_path(
        req.topic_path, owner_id=request_owner_id(request)
    )
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found")

    start_ts = datetime.fromisoformat(req.start) if req.start else None
    end_ts = datetime.fromisoformat(req.end) if req.end else None

    timeline = state.temporal_engine.get_timeline_for_topic(topic.id, start_ts, end_ts)

    return {
        "topic": req.topic_path,
        "events": timeline[:100]
    }


# Style endpoints
@app.post("/style/profile")
async def style_profile(
    req: StyleProfileRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=request_owner_id(request)
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topics = [topic]
    else:
        topics = state.store.list_topics(owner_id=request_owner_id(request))

    profiles = []
    for topic in topics:
        profile = state.style_engine.build_topic_profile(topic.id)
        profiles.append({
            "topic": topic.path,
            "profile": profile
        })

    return {"profiles": profiles}


@app.post("/style/reconstruct")
async def reconstruct_style(req: StyleReconstructRequest, request: Request, state: AppState = Depends(get_app_state)):
    memory = state.store.get_memory(req.memory_id)
    if not memory:
        raise HTTPException(status_code=404, detail="Memory not found")
    require_resource_owner(request, memory_owner_id(state, memory))

    profile = state.style_engine.build_topic_profile(memory.topic_id)

    if req.target_style == "user":
        target = profile["user_style"]
    elif req.target_style == "assistant":
        target = profile["assistant_style"]
    else:
        target = profile["combined_style"]

    from artificial_memory.memory.style import ConversationStyle
    target_style = ConversationStyle.from_dict(target)

    reconstructed_text = state.style_engine.reconstruct_style(memory.content, target_style)

    return {
        "memory_id": req.memory_id,
        "original": memory.content[:500],
        "reconstructed": reconstructed_text[:500],
        "target_style": req.target_style,
        "style_diff": {
            "tone": target_style.tone,
            "formality": target_style.formality,
            "fillers_added": target_style.fillers[:5]
        }
    }


# Metrics endpoints
@app.get("/metrics")
async def get_metrics(request: Request, state: AppState = Depends(get_app_state)):
    # Metrics are aggregated across all owners.
    require_admin(request)
    return {
        "summary": state.metrics_collector.get_summary(),
        "compression": state.metrics_collector.get_compression_stats(),
        "recall": state.metrics_collector.get_recall_stats(),
        "context": state.metrics_collector.get_context_stats(),
    }


@app.get("/metrics/export")
async def export_metrics(request: Request, state: AppState = Depends(get_app_state)):
    require_admin(request)
    return state.metrics_collector.export_all()


# WebSocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, state: AppState = Depends(get_app_state)):
    principal: Principal | None = None
    if state.runtime.config.enable_auth:
        principal = websocket_principal(
            state.auth_service,
            websocket.headers,
            websocket.query_params,
        )
        if principal is None:
            # 1008 = policy violation. Reject before accept so the handshake
            # fails instead of opening an unauthenticated channel.
            await websocket.close(code=1008)
            return

    # Mirror the HTTP middleware so socket handlers can scope by owner.
    websocket.state.principal = principal

    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            # Echo back with server timestamp
            await websocket.send_json({
                "type": "echo",
                "data": data,
                "timestamp": datetime.now().isoformat()
            })
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


# Vector Search endpoints
class VectorSearchRequest(BaseModel):
    query: str
    topic_path: str | None = None
    k: int = 10
    threshold: float = 0.0


class HybridSearchRequest(BaseModel):
    query: str
    topic_path: str | None = None
    k: int = 10
    vector_weight: float = 0.7
    keyword_weight: float = 0.3


@app.post("/vector/search")
async def vector_search(
    req: VectorSearchRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    """Search memories using vector similarity."""
    topic_id = None
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=request_owner_id(request)
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topic_id = topic.id

    results = state.vector_search_engine.search(
        req.query,
        topic_id=topic_id,
        k=req.k,
        threshold=req.threshold,
        owner_id=request_owner_id(request),
    )
    results = filter_visible_memory_results(state, request, results)

    return {
        "query": req.query,
        "results": [
            {
                "memory_id": r.memory_id,
                "score": r.score,
                "distance": r.distance,
                "metadata": r.metadata,
            }
            for r in results
        ]
    }


@app.post("/vector/hybrid")
async def hybrid_search(
    req: HybridSearchRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    """Hybrid vector + keyword search."""
    topic_id = None
    if req.topic_path:
        topic = state.store.get_topic_by_path(
            req.topic_path, owner_id=request_owner_id(request)
        )
        if not topic:
            raise HTTPException(status_code=404, detail="Topic not found")
        topic_id = topic.id

    results = state.vector_search_engine.hybrid_search(
        req.query, topic_id=topic_id, k=req.k,
        vector_weight=req.vector_weight, keyword_weight=req.keyword_weight,
        owner_id=request_owner_id(request),
    )
    results = filter_visible_memory_results(state, request, results)

    return {
        "query": req.query,
        "results": [
            {
                "memory_id": r.memory_id,
                "score": r.score,
                "distance": r.distance,
                "metadata": r.metadata,
            }
            for r in results
        ]
    }


@app.get("/vector/stats")
async def vector_stats(request: Request, state: AppState = Depends(get_app_state)):
    """Get vector index statistics (global index, admin only)."""
    require_admin(request)
    stats = state.vector_search_engine.get_stats()
    return stats


@app.post("/vector/rebuild")
async def vector_rebuild(request: Request, state: AppState = Depends(get_app_state)):
    """Rebuild vector index from all memories (global index, admin only)."""
    require_admin(request)
    state.vector_search_engine._rebuild_index()
    stats = state.vector_search_engine.get_stats()
    return {"message": "Index rebuilt", "stats": stats}


# Auth endpoints
class UserRegister(BaseModel):
    username: str
    email: str
    password: str
    # Kept for backwards compatibility, but self-service role selection is
    # ignored: the first account bootstraps as admin, later accounts are users.
    role: str = "user"


class UserLogin(BaseModel):
    username: str
    password: str


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    role: str
    is_active: bool


class APIKeyCreate(BaseModel):
    name: str
    scopes: list[str] = []
    expires_days: int = 365


class APIKeyResponse(BaseModel):
    id: int
    name: str
    key_prefix: str
    scopes: list[str]
    is_active: bool
    expires_at: str | None


class APIKeyCreateResponse(BaseModel):
    api_key: APIKeyResponse
    raw_key: str


@app.post("/auth/register", response_model=UserResponse)
async def register(req: UserRegister, state: AppState = Depends(get_app_state)):
    """Register a new user.

    Self-service role selection is deliberately not honoured. Allowing any
    caller to register as ``admin`` would let them inherit owner-less legacy
    data through the first-admin claim. Instead the first account bootstraps as
    admin and every later registration is a regular user.
    """
    auth_service = state.auth_service
    if auth_service is None:
        raise HTTPException(status_code=503, detail="Authentication is not configured")
    if auth_service.get_user_by_username(req.username):
        raise HTTPException(status_code=400, detail="Username already exists")
    if auth_service.get_user_by_email(req.email):
        raise HTTPException(status_code=400, detail="Email already exists")

    role = (
        UserRole.USER
        if auth_service.first_admin() is not None
        else UserRole.ADMIN
    )
    user = auth_service.create_user(req.username, req.email, req.password, role)
    if role == UserRole.ADMIN:
        # Fresh installations have no admin at startup, so the legacy-data
        # claim is retried as soon as the first admin exists.
        state.claim_legacy_data()
    return UserResponse(id=user.id, username=user.username, email=user.email, role=user.role.value, is_active=user.is_active)


@app.post("/auth/login")
async def login(req: UserLogin, state: AppState = Depends(get_app_state)):
    """Login and get session token."""
    user = state.auth_service.authenticate(req.username, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    session = state.auth_service.create_session(user.id)
    return {"token": session.token, "expires_at": session.expires_at.isoformat(), "user": UserResponse(id=user.id, username=user.username, email=user.email, role=user.role.value, is_active=user.is_active)}


@app.get("/auth/me", response_model=UserResponse)
async def get_current_user(authorization: str | None = Header(default=None), state: AppState = Depends(get_app_state)):
    """Get current user info."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid token")

    token = authorization[7:]
    session = state.auth_service.validate_session(token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user = state.auth_service.get_user(session.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    return UserResponse(id=user.id, username=user.username, email=user.email, role=user.role.value, is_active=user.is_active)


@app.post("/auth/api-keys", response_model=APIKeyCreateResponse)
async def create_api_key(req: APIKeyCreate, authorization: str | None = Header(default=None), state: AppState = Depends(get_app_state)):
    """Create an API key."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid token")

    token = authorization[7:]
    session = state.auth_service.validate_session(token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    api_key, raw_key = state.auth_service.create_api_key(
        session.user_id, req.name, req.scopes, req.expires_days
    )

    return APIKeyCreateResponse(
        api_key=APIKeyResponse(
            id=api_key.id,
            name=api_key.name,
            key_prefix=api_key.key_prefix,
            scopes=api_key.scopes,
            is_active=api_key.is_active,
            expires_at=api_key.expires_at.isoformat() if api_key.expires_at else None,
        ),
        raw_key=raw_key,
    )


@app.get("/auth/api-keys")
async def list_api_keys(authorization: str | None = Header(default=None), state: AppState = Depends(get_app_state)):
    """List user's API keys."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid token")

    token = authorization[7:]
    session = state.auth_service.validate_session(token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    api_keys = state.auth_service.list_user_api_keys(session.user_id)
    return [APIKeyResponse(
        id=k.id, name=k.name, key_prefix=k.key_prefix,
        scopes=k.scopes, is_active=k.is_active,
        expires_at=k.expires_at.isoformat() if k.expires_at else None
    ) for k in api_keys]


@app.delete("/auth/api-keys/{key_id}")
async def revoke_api_key(key_id: int, authorization: str | None = Header(default=None), state: AppState = Depends(get_app_state)):
    """Revoke an API key."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid token")

    token = authorization[7:]
    session = state.auth_service.validate_session(token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    # A key id belongs to exactly one user; do not let another session revoke it.
    api_key = state.auth_service.get_api_key(key_id)
    if api_key is None or api_key.user_id != session.user_id:
        raise HTTPException(status_code=404, detail="API key not found")

    success = state.auth_service.revoke_api_key(key_id)
    return {"success": success}


# Chat endpoints

#: Reject oversized chat payloads before they reach the LLM provider. This is a
#: request-size guard, not a security boundary; deployments are expected to put
#: the service behind their own gateway.
MAX_CHAT_MESSAGE_LENGTH = 10_000

#: Reject oversized CLI command strings before they reach the (currently
#: stubbed) execution path.
MAX_CLI_COMMAND_LENGTH = 1_000


class ChatRequest(BaseModel):
    message: str
    topic_path: str | None = None
    conversation_id: int | None = None
    provider: str | None = None
    temperature: float = 0.7
    max_tokens: int = 4000
    stream: bool = False
    use_context: bool = True


def _validate_chat_request(req: ChatRequest) -> None:
    """Reject empty or oversized chat payloads with a 400 response.

    Whitespace-only messages are rejected here rather than in the model so the
    caller gets an actionable 400 instead of a generic validation error.
    """
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Empty message not allowed")

    if len(req.message) > MAX_CHAT_MESSAGE_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Message too long: {len(req.message)} characters "
                f"(max {MAX_CHAT_MESSAGE_LENGTH})"
            ),
        )


class ChatResponse(BaseModel):
    response: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str
    context_used: bool
    topic_id: int | None


@app.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    """Chat with LLM using Context Runtime."""
    _validate_chat_request(req)

    # No HTML/script stripping here: this is a JSON API, so output escaping
    # belongs to the consumer. A regex tag-stripper corrupts legitimate code
    # snippets (for example "if a < b > c") and is not an XSS control.

    require_conversation_access(state, request, req.conversation_id)

    result = await state.llm_manager.chat(
        user_message=req.message,
        topic_path=req.topic_path,
        conversation_id=req.conversation_id,
        provider_name=req.provider,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        stream=req.stream,
        use_context=req.use_context,
        owner_id=request_owner_id(request),
    )

    if req.stream:
        # For streaming, we return a different format
        raise HTTPException(status_code=501, detail="Streaming not yet implemented in this endpoint")

    return ChatResponse(**result)


@app.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    state: AppState = Depends(get_app_state),
):
    """Stream chat response."""
    _validate_chat_request(req)
    require_conversation_access(state, request, req.conversation_id)

    # For streaming, we use Server-Sent Events
    from fastapi.responses import StreamingResponse

    async def stream_response():
        async for chunk in state.llm_manager.chat_stream(
            user_message=req.message,
            topic_path=req.topic_path,
            conversation_id=req.conversation_id,
            provider_name=req.provider,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            use_context=req.use_context,
            owner_id=request_owner_id(request),
        ):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream_response(), media_type="text/event-stream")


# Static files and UI


@app.get("/ui", response_class=HTMLResponse)
async def ui():
    return FileResponse("static/index.html")


# CLI integration - allow running CLI commands via API
class CLICommandRequest(BaseModel):
    command: str
    args: list[str] = []


@app.post("/cli/execute")
async def execute_cli(req: CLICommandRequest, state: AppState = Depends(get_app_state)):
    # This endpoint is still a catalogue rather than an executor, so there is
    # nothing to sanitise yet. When execution is wired up, use an explicit
    # allowlist of command names instead of shell-metacharacter stripping.
    if not req.command or not req.command.strip():
        raise HTTPException(status_code=400, detail="Empty command not allowed")

    if len(req.command) > MAX_CLI_COMMAND_LENGTH:
        raise HTTPException(status_code=400, detail="Command too long")

    # This would integrate with the CLI - for now return available commands
    return {
        "available_commands": [
            "start", "user", "assistant", "end", "memory", "context",
            "recall", "expand", "timeline", "trace", "dump_ir",
            "stats", "compress", "consolidation_status", "consolidate_topic",
            "associate", "associations", "assoc_path",
            "confidence", "mem_confidence",
            "temporal_state", "temporal_changes", "temporal_timeline",
            "style_profile", "reconstruct_style",
            "human_recall", "recall_explain",
            "vector_search", "hybrid_search", "vector_stats", "vector_rebuild"
        ]
    }


if __name__ == '__main__':
    # Loopback by default: the service has no request authentication unless
    # LETHE_ENABLE_AUTH=1, so binding 0.0.0.0 by default would expose an
    # unauthenticated memory store to the local network.
    host = os.environ.get("LETHE_API_HOST", "127.0.0.1")
    port = int(os.environ.get("LETHE_API_PORT", "8000"))
    if host not in ("127.0.0.1", "localhost", "::1"):
        auth_enabled = os.environ.get(
            "LETHE_ENABLE_AUTH", os.environ.get("ENABLE_AUTH", "")
        ).lower() in ("true", "1", "yes")
        logger.warning(
            "Binding the API to %s while authentication is %s. Set "
            "LETHE_ENABLE_AUTH=1 or put the service behind a gateway.",
            host,
            "enabled" if auth_enabled else "disabled",
        )
    tls = tls_configuration()
    uvicorn.run(
        app,
        host=host,
        port=port,
        ssl_certfile=tls.get("ssl_certfile"),
        ssl_keyfile=tls.get("ssl_keyfile"),
    )
