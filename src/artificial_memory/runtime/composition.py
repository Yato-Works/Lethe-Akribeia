"""Composition root for :class:`ArtificialMemoryRuntime`.

``_initialize_components`` used to be a 200-line method on the facade. It is now
split into ordered phase functions here, so the wiring can be read (and tested)
one dependency layer at a time. The order is load-bearing: later phases consume
engines built by earlier ones, and the tests pin that construction order.

Nothing in this module imports ``facade`` at runtime (that would be a cycle); the
runtime is only imported under ``TYPE_CHECKING`` for annotations.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from artificial_memory.runtime.facade import ArtificialMemoryRuntime

from artificial_memory.auth import AuthService
from artificial_memory.compression.compressor import RuleBasedCompressor
from artificial_memory.context.builder import EnhancedContextBuilder
from artificial_memory.context.ir_compiler import create_ir_compiler
from artificial_memory.core.adapters import create_memory_ir_adapter
from artificial_memory.core.ir import PriorityTier
from artificial_memory.governance.audit import create_audit_logger
from artificial_memory.governance.engine import create_governance_engine
from artificial_memory.governance.retention import create_retention_policy_engine
from artificial_memory.governance.tenancy import create_tenancy_manager
from artificial_memory.governance.trust import create_trust_policy_engine
from artificial_memory.llm.manager import LLMManager, OllamaProvider
from artificial_memory.memory.association import AssociationEngine
from artificial_memory.memory.belief import BeliefEngine
from artificial_memory.memory.compiler import (
    CompilerPipelineWrapper,
)
from artificial_memory.memory.confidence import ConfidenceEngine
from artificial_memory.memory.consolidation import (
    ConsolidationConfig,
    ConsolidationEngine,
    ConsolidationScheduler,
)
from artificial_memory.memory.contradiction import ContradictionDetector
from artificial_memory.memory.counterfactual import CounterfactualEngine
from artificial_memory.memory.debugger import MemoryDebugger
from artificial_memory.memory.dependency import DependencyGraph
from artificial_memory.memory.evolution import MemoryEvolutionEngine
from artificial_memory.memory.exchange import create_memory_exchange_protocol
from artificial_memory.memory.federation import (
    FederationConfig,
    create_federated_memory_engine,
)
from artificial_memory.memory.healing import MemoryHealer
from artificial_memory.memory.integrity import IntegrityMetrics
from artificial_memory.memory.stale import StaleMemoryDetector
from artificial_memory.memory.style import StyleEngine
from artificial_memory.memory.temporal import TemporalEngine
from artificial_memory.memory.validation import CompressionValidator
from artificial_memory.observability.metrics import create_metrics_collector
from artificial_memory.recall.adaptive import AdaptiveRecallEngine
from artificial_memory.recall.engine import BasicRecallEngine
from artificial_memory.recall.human_recall import HumanRecallEngine
from artificial_memory.storage.conversation_logger import ConversationManager
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore
from artificial_memory.temporal import (
    BeliefHistoryEngine,
    ContextReconstructor,
    DecisionTracer,
    ImpactAnalyzer,
    TimeTravelEngine,
)
from artificial_memory.topic.classifier import RuleBasedTopicClassifier

logger = logging.getLogger(__name__)


def build_storage(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 1: open the backing store."""
    if runtime.config.use_postgres:
        from artificial_memory.storage.postgres_store import create_postgres_store

        url = runtime.config.database_url or os.environ.get(
            "DATABASE_URL",
            "postgresql://postgres:postgres@localhost:5432/artificial_memory",
        )
        runtime.store = create_postgres_store(url)
    else:
        runtime.store = SQLiteMemoryStore(runtime.config.database_path)


def build_core(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 2: conversation, topic, compression, recall, and context."""
    runtime.conversation_manager = ConversationManager(runtime.store)
    runtime.topic_classifier = RuleBasedTopicClassifier(runtime.store)
    runtime.compressor = RuleBasedCompressor()

    if runtime.config.retrieval_strategy == "deepseek":
        # DeepSeek Raid: opt-in CSA2 plan cache + HSI gate.  Strictly
        # additive -- the frozen BasicRecallEngine path is unchanged for
        # "classic", so baselines and pre-raid tests keep their semantics.
        from artificial_memory.recall.deepseek_engine import DeepSeekRecallEngine

        runtime.recall_engine = DeepSeekRecallEngine(runtime.store)
    elif runtime.config.retrieval_strategy == "deepseek_session":
        # Phase 8.7 winner: CSA2 plan cache + session-granular gate.
        # The window opens to the full store (the Phase 8.5 funnel audit
        # showed the frozen recent-50 candidate window destroys 89% of
        # the evidence before any gate runs) and SessionGate narrows it
        # back down at session granularity, keeping evidence sessions
        # whole.  Still strictly opt-in and additive.
        from artificial_memory.recall.deepseek_engine import DeepSeekRecallEngine
        from artificial_memory.recall.retrieval_cache import SessionGate

        session_gate = SessionGate(
            pool_size=runtime.config.session_gate_pool,
            corpus_provider=runtime._store_snapshot,
        )
        runtime.recall_engine = DeepSeekRecallEngine(
            runtime.store,
            gate=session_gate,
            candidate_window=runtime.config.candidate_window,
        )
    else:
        runtime.recall_engine = BasicRecallEngine(
            runtime.store,
            lexical=runtime.config.lexical_recall,
            lexical_candidate_limit=runtime.config.lexical_candidate_limit,
        )

    runtime.context_builder = EnhancedContextBuilder(
        runtime.store,
        runtime.recall_engine,
        budget_ratios={
            PriorityTier.HIGH: 0.50,
            PriorityTier.MEDIUM: 0.35,
            PriorityTier.LOW: 0.15,
        },
        conflict_surfacing=runtime.config.conflict_surfacing,
        conflict_fill_ablation=runtime.config.conflict_fill_ablation,
        relevance_first_current=runtime.config.relevance_first_current,
        relevance_first_diversity=runtime.config.relevance_first_diversity,
        relevance_first_binding=runtime.config.relevance_first_binding,
        relevance_first_bridge=runtime.config.relevance_first_bridge,
        temporal_window=runtime.config.temporal_window,
        semantic_dedupe=runtime.config.semantic_dedupe,
        semantic_threshold=runtime.config.semantic_dedupe_threshold,
        embedding_model=runtime.config.embedding_model,
    )
    # One write compiler: the stage pipeline is authoritative, and the legacy
    # batch summaries are now produced by EpisodeConstructionStage. The same
    # object is exposed as `pipeline_wrapper` so healer/debugger share its pipeline.
    runtime.pipeline_wrapper = CompilerPipelineWrapper(
        runtime.store, runtime.compressor, runtime.topic_classifier
    )
    runtime.memory_compiler = runtime.pipeline_wrapper


def build_retrieval(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 3: recall-adjacent engines, vector search, and IR adapters."""
    runtime.association_engine = AssociationEngine(runtime.store)
    runtime.temporal_engine = TemporalEngine(runtime.store)
    runtime.confidence_engine = ConfidenceEngine(runtime.store, runtime.recall_engine)
    runtime.style_engine = StyleEngine(runtime.store)
    runtime.human_recall_engine = HumanRecallEngine(
        runtime.store, runtime.recall_engine
    )
    runtime.vector_search_engine = None  # type: ignore[assignment]
    if runtime.config.use_postgres:
        try:
            from artificial_memory.memory.pgvector_search import (
                create_pgvector_search_engine,
            )
            from artificial_memory.storage.postgres_store import PostgresMemoryStore

            if isinstance(runtime.store, PostgresMemoryStore):
                runtime.vector_search_engine = create_pgvector_search_engine(
                    runtime.store
                )
        except ImportError:
            logger.debug(
                "pgvector search is not installed; falling back to FAISS/null"
            )
        except Exception:
            logger.warning(
                "pgvector search failed to initialise; falling back to FAISS/null",
                exc_info=True,
            )

    if runtime.vector_search_engine is None:
        try:
            from artificial_memory.memory.vector_search import (
                VectorSearchEngine as FAISSVectorSearchEngine,
            )

            runtime.vector_search_engine = FAISSVectorSearchEngine(
                runtime.store,
                model_name=runtime.config.embedding_model,
                index_path=Path(runtime.config.vector_index_path),
            )
        except ImportError:
            logger.debug(
                "FAISS search is not installed; using NullVectorSearchEngine"
            )
            from artificial_memory.memory.null_search import NullVectorSearchEngine

            runtime.vector_search_engine = NullVectorSearchEngine(runtime.store)
        except Exception:
            logger.warning(
                "FAISS search failed to initialise; using NullVectorSearchEngine",
                exc_info=True,
            )
            from artificial_memory.memory.null_search import NullVectorSearchEngine

            runtime.vector_search_engine = NullVectorSearchEngine(runtime.store)

    runtime.ir_compiler = create_ir_compiler()
    runtime.memory_ir_adapter = create_memory_ir_adapter(runtime.store)


def build_belief(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 4: consolidation, evolution, beliefs, and dependency analysis."""
    runtime.consolidation_engine = ConsolidationEngine(
        runtime.store, runtime.compressor, ConsolidationConfig()
    )
    runtime.consolidation_scheduler = ConsolidationScheduler(
        runtime.consolidation_engine
    )

    runtime.evolution_engine = MemoryEvolutionEngine(runtime.store, runtime.compressor)
    runtime.belief_engine = BeliefEngine(runtime.store)
    runtime.contradiction_detector = ContradictionDetector(runtime.store)
    runtime.dependency_graph = DependencyGraph(runtime.store)
    runtime.counterfactual_engine = CounterfactualEngine(
        runtime.store,
        runtime.recall_engine,
        runtime.context_builder,
        runtime.evolution_engine,
    )


def build_integrity(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 5: integrity metrics, healing, adaptive recall, and debugger."""
    runtime.integrity_metrics = IntegrityMetrics(runtime.store, runtime.compressor)
    runtime.stale_detector = StaleMemoryDetector(runtime.store, runtime.recall_engine)
    runtime.compression_validator = CompressionValidator(
        runtime.store, runtime.compressor
    )
    runtime.healer = MemoryHealer(
        runtime.store,
        runtime.compressor,
        runtime.pipeline_wrapper.pipeline,
        runtime.belief_engine,
        runtime.evolution_engine,
        runtime.contradiction_detector,
    )

    # Adaptive Recall (needed for debugger)
    runtime._adaptive_recall_engine = AdaptiveRecallEngine(
        runtime.store, runtime.recall_engine
    )

    runtime.debugger = MemoryDebugger(
        runtime.store,
        runtime.recall_engine,
        runtime.context_builder,
        runtime.pipeline_wrapper.pipeline,
        runtime.evolution_engine,
        runtime.belief_engine,
        runtime.contradiction_detector,
        runtime.dependency_graph,
        runtime.counterfactual_engine,
        runtime._adaptive_recall_engine,
        runtime.integrity_metrics,
        runtime.stale_detector,
        runtime.healer,
    )


def build_temporal(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 6: time travel, history, reconstruction, and decision tracing."""
    runtime.time_travel_engine = TimeTravelEngine(
        runtime.store,
        runtime.belief_engine,
        runtime.recall_engine,
        runtime.context_builder,
    )
    runtime.belief_history_engine = BeliefHistoryEngine(
        runtime.store, runtime.belief_engine, runtime.time_travel_engine
    )
    runtime.context_reconstructor = ContextReconstructor(
        runtime.store, runtime.recall_engine, runtime.context_builder
    )
    runtime.decision_tracer = DecisionTracer(runtime.store, runtime.belief_engine)
    runtime.impact_analyzer = ImpactAnalyzer(
        runtime.store,
        runtime.dependency_graph,
        runtime.evolution_engine,
        runtime.belief_engine,
    )


def build_governance(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 7: federation, trust, governance, retention, and metrics."""
    federation_config = FederationConfig(
        node_id=runtime.config.node_id
        if hasattr(runtime.config, "node_id")
        else "local",
        node_name=runtime.config.node_name
        if hasattr(runtime.config, "node_name")
        else "local-node",
    )
    runtime.federated_engine = create_federated_memory_engine(
        runtime.store,
        federation_config,
        runtime.config.node_id,
        runtime.config.private_key or "",
        runtime.config.public_key or "",
    )
    runtime.exchange_protocol = create_memory_exchange_protocol(runtime.federated_engine)

    runtime.trust_engine = create_trust_policy_engine(runtime.store)
    runtime.tenancy_manager = create_tenancy_manager(runtime.store)
    runtime.governance_engine = create_governance_engine(
        runtime.store, runtime.trust_engine, runtime.tenancy_manager
    )
    runtime.audit_logger = create_audit_logger(runtime.store)
    runtime.retention_engine = create_retention_policy_engine(
        runtime.store, runtime.compressor, runtime.consolidation_engine
    )

    runtime.metrics_collector = create_metrics_collector()


def build_llm(runtime: ArtificialMemoryRuntime) -> None:
    """Phase 8: lazy research slot, optional auth, and the LLM manager."""
    # The research platform is built on first use (see the ``research``
    # property), so constructing the core runtime never imports the research
    # package.
    runtime._research_platform = None

    runtime.auth_service = (
        AuthService(runtime.store, jwt_secret=runtime.config.jwt_secret)
        if runtime.config.enable_auth
        else None
    )

    runtime.llm_manager = LLMManager(
        runtime.store,
        runtime.recall_engine,
        runtime.context_builder,
        enable_deterministic=runtime.config.enable_deterministic,
    )
    runtime.llm_manager.add_provider(
        "ollama",
        OllamaProvider(
            base_url=runtime.config.ollama_base_url,
            model=runtime.config.ollama_model,
        ),
    )
    if runtime.config.openai_api_key:
        from artificial_memory.llm.manager import OpenAIProvider

        runtime.llm_manager.add_provider(
            "openai",
            OpenAIProvider(
                api_key=runtime.config.openai_api_key,
                model=runtime.config.openai_model,
            ),
        )


PHASES = (
    build_storage,
    build_core,
    build_retrieval,
    build_belief,
    build_integrity,
    build_temporal,
    build_governance,
    build_llm,
)


def initialize_components(runtime: ArtificialMemoryRuntime) -> None:
    """Run every phase in dependency order.

    Order is load-bearing: retrieval consumes the store and recall engine,
    integrity consumes beliefs and evolution, temporal consumes the dependency
    graph, and governance consumes consolidation. Do not sort or parallelize.
    """
    for phase in PHASES:
        phase(runtime)
