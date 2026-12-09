"""Shared attribute declarations for the runtime facade mixins.

The concrete values are assigned in ``ArtificialMemoryRuntime._initialize_components``.
Types mirror the annotations the monolithic facade used to declare inline, so
the split does not weaken return-type checking in the mixins.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from artificial_memory.auth import AuthService
    from artificial_memory.compression.compressor import RuleBasedCompressor
    from artificial_memory.context.builder import EnhancedContextBuilder
    from artificial_memory.core.interfaces import (
        ContextIRCompiler,
        MemoryStore,
        VectorSearchEngine,
    )
    from artificial_memory.core.ir import ContextIR
    from artificial_memory.llm.manager import LLMManager
    from artificial_memory.memory.association import AssociationEngine
    from artificial_memory.memory.belief import BeliefEngine
    from artificial_memory.memory.compiler import (
        CompilerPipelineWrapper,
        IncrementalMemoryCompiler,
    )
    from artificial_memory.memory.confidence import ConfidenceEngine
    from artificial_memory.memory.consolidation import (
        ConsolidationEngine,
        ConsolidationScheduler,
    )
    from artificial_memory.memory.contradiction import ContradictionDetector
    from artificial_memory.memory.counterfactual import CounterfactualEngine
    from artificial_memory.memory.debugger import MemoryDebugger
    from artificial_memory.memory.dependency import DependencyGraph
    from artificial_memory.memory.evolution import MemoryEvolutionEngine
    from artificial_memory.memory.healing import MemoryHealer
    from artificial_memory.memory.integrity import IntegrityMetrics
    from artificial_memory.memory.stale import StaleMemoryDetector
    from artificial_memory.memory.style import StyleEngine
    from artificial_memory.memory.temporal import TemporalEngine
    from artificial_memory.memory.validation import CompressionValidator
    from artificial_memory.recall.adaptive import AdaptiveRecallEngine
    from artificial_memory.recall.engine import BasicRecallEngine
    from artificial_memory.recall.human_recall import HumanRecallEngine
    from artificial_memory.runtime.research_platform import ResearchPlatform
    from artificial_memory.storage.conversation_logger import ConversationManager
    from artificial_memory.temporal import (
        BeliefHistoryEngine,
        ContextReconstructor,
        DecisionTracer,
        ImpactAnalyzer,
        TimeTravelEngine,
    )
    from artificial_memory.topic.classifier import RuleBasedTopicClassifier


class RuntimeState:
    """Attributes every facade mixin may rely on."""

    config: Any
    store: MemoryStore
    conversation_manager: ConversationManager
    topic_classifier: RuleBasedTopicClassifier
    compressor: RuleBasedCompressor
    recall_engine: BasicRecallEngine
    context_builder: EnhancedContextBuilder
    memory_compiler: IncrementalMemoryCompiler | CompilerPipelineWrapper
    pipeline_wrapper: CompilerPipelineWrapper
    association_engine: AssociationEngine
    temporal_engine: TemporalEngine
    confidence_engine: ConfidenceEngine
    style_engine: StyleEngine
    human_recall_engine: HumanRecallEngine
    vector_search_engine: VectorSearchEngine
    ir_compiler: ContextIRCompiler
    memory_ir_adapter: Any
    consolidation_engine: ConsolidationEngine
    consolidation_scheduler: ConsolidationScheduler
    evolution_engine: MemoryEvolutionEngine
    belief_engine: BeliefEngine
    contradiction_detector: ContradictionDetector
    dependency_graph: DependencyGraph
    counterfactual_engine: CounterfactualEngine
    integrity_metrics: IntegrityMetrics
    stale_detector: StaleMemoryDetector
    compression_validator: CompressionValidator
    healer: MemoryHealer
    debugger: MemoryDebugger
    time_travel_engine: TimeTravelEngine
    belief_history_engine: BeliefHistoryEngine
    context_reconstructor: ContextReconstructor
    decision_tracer: DecisionTracer
    impact_analyzer: ImpactAnalyzer
    _adaptive_recall_engine: AdaptiveRecallEngine
    federated_engine: Any
    exchange_protocol: Any
    trust_engine: Any
    tenancy_manager: Any
    governance_engine: Any
    audit_logger: Any
    retention_engine: Any
    metrics_collector: Any
    auth_service: AuthService | None
    llm_manager: LLMManager
    _research_platform: ResearchPlatform | None

    @property
    def research(self) -> ResearchPlatform:
        """Implemented by ``ArtificialMemoryRuntime``; declared for the mixins."""
        raise NotImplementedError

    def _build_context_ir(self, query: str, topic_id: int, max_tokens: int) -> ContextIR:
        """Implemented by ``ArtificialMemoryRuntime``; declared for the mixins."""
        raise NotImplementedError

    def _store_snapshot(self, owner_id: int | None = None) -> list[Any]:
        """Implemented by ``ArtificialMemoryRuntime``; declared for composition."""
        raise NotImplementedError
