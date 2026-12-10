"""Runtime configuration for :class:`ArtificialMemoryRuntime`.

Kept in its own module so configuration defaults and environment parsing have a
single home, separate from runtime behaviour.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class RuntimeConfig:
    """Configuration for ArtificialMemoryRuntime.

    Security (P0-1): no secrets are hard-coded.jwt_secret, private_key and
    public_key must be provided via configuration or environment variables.
    If omitted, ephemeral values are generated at startup (fine for local
    development / research; NOT suitable for production or persistence
    across restarts).
    """
    database_path: str = "memory.db"
    use_postgres: bool = False
    database_url: str | None = None
    memory_files_path: str = "memory_files"
    vector_index_path: str = "vector_index"
    embedding_model: str = "all-MiniLM-L6-v2"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o"
    jwt_secret: str | None = None
    default_provider: str = "ollama"
    max_context_tokens: int = 8000
    enable_auth: bool = False
    enable_deterministic: bool = True

    # Phase 7: Multi-Agent & Enterprise
    node_id: str = "local"
    node_name: str = "local-node"
    private_key: str | None = None
    public_key: str | None = None
    enable_federation: bool = False
    enable_governance: bool = True
    enable_audit: bool = True
    enable_retention: bool = True
    enable_metrics: bool = True
    enable_multitenancy: bool = False
    audit_log_dir: str = "audit_logs"
    max_audit_file_mb: int = 100
    max_audit_files: int = 100
    metrics_output_dir: str = "metrics"

    # DeepSeek Raid: opt-in retrieval acceleration (default = frozen behavior)
    #   "classic"          frozen BasicRecallEngine (baseline)
    #   "deepseek"         CSA2 plan cache only
    #   "deepseek_session" plan cache + SessionGate + full-store window
    #                      (Phase 8.7: session-granular gate, 85% evidence
    #                      retention @ K=100 with no embedding pass)
    retrieval_strategy: str = "classic"
    # Lexical channel for the classic recall engine (ON by default).
    #
    # Measured on the controlled arena: with this channel off, the runtime answers
    # 11.5% of 200 planted-fact questions, because the candidate pool is
    # query-independent (40 episodes + 20 semantic out of 440 facts) and ranking is
    # unweighted word overlap.  An IDF-weighted lexical channel lifts the same
    # runtime to 53.0% (Simple RAG 51.0%) at ~3x read tokens.  Leaving the weaker
    # behaviour as the default was a product wiring error, not a measured choice;
    # see V4_PROGRAM.md 4.12-4.14.  Disable with LETHE_LEXICAL_RECALL=0 or
    # `--no-lexical` when the token budget matters more than recall.
    lexical_recall: bool = True
    lexical_candidate_limit: int = 1000
    # Conflict surfacing for the classic/lexical read path (off by default).
    #
    # Opt-in annotation in the assembled context: when the candidate
    # memories contain two DIFFERENT values asserted for the same
    # (entity, property) and the query names that key, a single NOTE line
    # surfaces both values with their provenance (V4_PROGRAM.md 4.24:
    # contradiction conversions 0/20 -> 12/20 in the arena, zero exclusive
    # losses; priced at 0 LLM before being built).  Purely additive: no
    # merge, no overwrite, no change to ranking or supersession.  It stays off
    # because the product-path transfer is still partial (4.27: 40.0 -> 42.0 on
    # a paired 50-question run, one contradiction converted out of five).
    conflict_surfacing: bool = False
    # M15.3 (V4_PROGRAM.md 4.30): when a conflict annotation fires, the
    # query-unrelated recency fill -- measured 92% of a contradiction
    # context -- is removed outside the reserved conflict part.  Fires
    # only where the note fires (0/180 elsewhere), so other categories
    # are structurally untouched.  Default off: frozen semantics.
    conflict_fill_ablation: bool = False
    # Phase 4 / M16 (V4_PROGRAM.md 4.32): allocate the current-state pool by
    # query relevance instead of newest-first.  Fixes the reflection evidence
    # lottery (oldest of three observations dropped 10/20) at 0 LLM with no
    # change to contradiction co-presence (20/20) or off-category note firing
    # (0/180).  Default off until a paired reader run confirms no answer
    # regressions; enable with LETHE_RELEVANCE_FIRST_CURRENT=1.
    relevance_first_current: bool = False
    # Guard for the above (Phase 4 / M16 follow-up): 0.0 keeps the plain
    # relevance order.  A positive value applies maximal marginal relevance
    # over the ranked head (see recall.engine), breaking up near-duplicate
    # template floods before they win the tier budget.  Membership is
    # unchanged; only order moves.  Enable with
    # LETHE_RELEVANCE_FIRST_DIVERSITY=0.6 (typical 0.5-1.0).
    relevance_first_diversity: float = 0.0
    # M16.1 entity/attribute binding for relevance-first allocation (default
    # off).  Promotes memories that carry the query's named entity (those that
    # also match an attribute term first); everything else keeps recency order.
    # Enable with LETHE_RELEVANCE_FIRST_BINDING=1; takes precedence over the
    # rejected diversity guard.
    relevance_first_binding: bool = False
    # M17 one-hop bridge for chained questions (default off; needs binding).
    # Inserts up to two project-less facts that share a distinctive term with
    # the entity+attribute binders.  Enable with LETHE_RELEVANCE_FIRST_BRIDGE=1.
    relevance_first_bridge: bool = False
    # M18 state-at-date note for date-bearing questions (default off).  When
    # the question names an ISO date, the entity's dated assertions are ordered
    # by when they were reported (``valid_from``) and the one in force at that
    # date is surfaced as one NOTE line.  Inert without a date in the question.
    # Enable with LETHE_TEMPORAL_WINDOW=1.
    temporal_window: bool = False
    # M20 write-side synthesis (default off, V4_PROGRAM.md 4.40).  M19 measured
    # that the read path cannot produce a pattern-level answer while a fluent
    # single-line memory competes with it, and that every ingested turn is
    # stored as SEMANTIC -- there is no synthesis memory to read.  With this on,
    # ``synthesize_topic`` writes ONE ``MemoryType.SYNTHESIS`` memory per
    # project subject (>= 3 active observations) using a fixed, question-free
    # instruction, and the builder allocates it first.
    # Enable with LETHE_SYNTHESIS_MEMORY=1.
    synthesis_memory: bool = False
    # Optional embedding-based dedupe in the context builder. Off by default:
    # it needs the [vector] extra (sentence-transformers/torch), and the
    # measured default path stays lexical-only. Enable with
    # LETHE_SEMANTIC_DEDUPE=1.
    semantic_dedupe: bool = False
    semantic_dedupe_threshold: float = 0.9
    # deepseek_session tuning (only used when retrieval_strategy="deepseek_session")
    session_gate_pool: int = 100     # post-gate candidate pool size (K=100 winner)
    candidate_window: int = 450      # pre-gate fetch window (450 >= S4 store size)

    def __post_init__(self) -> None:
        import secrets as _secrets
        import warnings as _warnings

        if self.jwt_secret is None:
            if self.enable_auth:
                _warnings.warn(
                    "RuntimeConfig.jwt_secret is not set while auth is enabled; "
                    "generating an ephemeral secret. Sessions will be invalidated "
                    "on restart. Set jwt_secret explicitly for production.",
                    stacklevel=2,
                )
            self.jwt_secret = _secrets.token_urlsafe(32)

        if self.private_key is None or self.public_key is None:
            if self.enable_federation:
                _warnings.warn(
                    "RuntimeConfig.private_key/public_key are not set while "
                    "federation is enabled; generating ephemeral keys. Set them "
                    "explicitly for production federation.",
                    stacklevel=2,
                )
            self.private_key = self.private_key or _secrets.token_urlsafe(32)
            self.public_key = self.public_key or _secrets.token_urlsafe(32)

    @classmethod
    def from_env(cls, **overrides: object) -> RuntimeConfig:
        """Build a config from environment variables.

        ``LETHE_LEXICAL_RECALL``, ``LETHE_CONFLICT_SURFACING``,
        ``LETHE_RELEVANCE_FIRST_CURRENT``, ``LETHE_RELEVANCE_FIRST_BINDING``,
        ``LETHE_RELEVANCE_FIRST_BRIDGE``, ``LETHE_TEMPORAL_WINDOW`` and
        ``LETHE_SEMANTIC_DEDUPE`` accept ``0/1``, ``true/false``, ``on/off``;
        ``LETHE_RELEVANCE_FIRST_DIVERSITY`` takes a float (unset/empty keeps the
        dataclass default). Unset (or empty) values keep the dataclass defaults,
        so the flags stay auditable in one place.
        """
        config = cls(**overrides)  # type: ignore[arg-type]
        for env_name, field_name in (
            ("LETHE_LEXICAL_RECALL", "lexical_recall"),
            ("LETHE_CONFLICT_SURFACING", "conflict_surfacing"),
            ("LETHE_RELEVANCE_FIRST_CURRENT", "relevance_first_current"),
            ("LETHE_RELEVANCE_FIRST_BINDING", "relevance_first_binding"),
            ("LETHE_RELEVANCE_FIRST_BRIDGE", "relevance_first_bridge"),
            ("LETHE_TEMPORAL_WINDOW", "temporal_window"),
            ("LETHE_SYNTHESIS_MEMORY", "synthesis_memory"),
            ("LETHE_SEMANTIC_DEDUPE", "semantic_dedupe"),
        ):
            raw = os.environ.get(env_name)
            if raw is None or not raw.strip():
                continue
            setattr(config, field_name, raw.strip().lower() not in {"0", "false", "no", "off"})
        raw_diversity = os.environ.get("LETHE_RELEVANCE_FIRST_DIVERSITY")
        if raw_diversity is not None and raw_diversity.strip():
            try:
                config.relevance_first_diversity = float(raw_diversity)
            except ValueError:
                import warnings as _warnings

                _warnings.warn(
                    "Ignoring invalid LETHE_RELEVANCE_FIRST_DIVERSITY="
                    f"{raw_diversity!r}; keeping "
                    f"{config.relevance_first_diversity}.",
                    stacklevel=2,
                )
        return config
