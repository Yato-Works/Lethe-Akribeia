"""Mixin extracted from RuntimeFacade: Beliefs, contradictions, dependencies, counterfactuals, adaptive recall."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

from artificial_memory.core.models import (
    Memory,
)
from artificial_memory.memory.belief import Belief, BeliefConflict
from artificial_memory.memory.contradiction import (
    ContradictionPair,
)
from artificial_memory.memory.counterfactual import (
    CounterfactualOperation,
    CounterfactualResult,
    CounterfactualScenario,
)
from artificial_memory.memory.dependency import (
    Dependency,
    DependencyType,
    ImpactAnalysis,
)

# Phase 3: Memory Evolution & Belief
# Phase 7: Multi-Agent & Enterprise
# Phase 4: Memory Integrity & Debugging
from artificial_memory.recall.adaptive import RecallBudget, UtilityScore

# Phase 5: Temporal & Debugging Research
from artificial_memory.runtime.facade_state import RuntimeState


class BeliefFacadeMixin(RuntimeState):
    """Beliefs, contradictions, dependencies, counterfactuals, adaptive recall."""

    async def create_belief(
        self,
        proposition: str,
        supporting_memory_ids: list[int],
        confidence: float | None = None,
    ) -> Belief:
        """Create or update a belief from evidence."""
        return self.belief_engine.create_or_update_belief(proposition, supporting_memory_ids, confidence)

    async def get_belief(self, belief_id: int) -> Belief | None:
        return self.belief_engine.get_belief(belief_id)

    async def get_beliefs_for_topic(self, topic_id: int) -> list[Belief]:
        return self.belief_engine.get_beliefs_by_topic(topic_id)

    async def get_belief_at(self, timestamp: datetime) -> list[Belief]:
        """Time travel: get beliefs at a specific timestamp."""
        return self.belief_engine.get_belief_at(timestamp)

    async def supersede_belief(
        self,
        old_belief_id: int,
        new_proposition: str,
        supporting_memory_ids: list[int],
    ) -> Belief:
        """Explicitly supersede a belief."""
        return self.belief_engine.supersede_belief(old_belief_id, new_proposition, supporting_memory_ids)

    async def detect_contradictions(self, memory_ids: list[int]) -> list[BeliefConflict]:
        return self.belief_engine.detect_contradictions(memory_ids)

    async def resolve_conflict(self, conflict_id: int, resolution: str) -> bool:
        return self.belief_engine.resolve_conflict(conflict_id, resolution)

    async def get_belief_provenance(self, belief_id: int) -> dict[str, Any]:
        return self.belief_engine.get_belief_provenance(belief_id)

    async def find_contradictions(self, new_memory_id: int) -> list[ContradictionPair]:
        """Find all contradictions for a new memory."""
        new_mem = self.store.get_memory(new_memory_id)
        if not new_mem:
            raise ValueError(f"Memory {new_memory_id} not found")

        existing = self.store.get_memories(topic_id=new_mem.topic_id, limit=100)
        return self.contradiction_detector.detect_contradictions(new_mem, existing)

    async def resolve_contradiction(self, contradiction: ContradictionPair, resolution: str) -> None:
        self.contradiction_detector.resolve_contradiction(contradiction, resolution)

    async def add_dependency(
        self,
        source_id: int,
        target_id: int,
        dep_type: DependencyType,
        strength: float = 0.5,
    ) -> Dependency:
        return self.dependency_graph.add_dependency(source_id, target_id, dep_type, strength)

    async def get_dependencies(self, memory_id: int) -> list[Dependency]:
        return self.dependency_graph.get_dependencies(memory_id)

    async def get_dependents(self, memory_id: int) -> list[Dependency]:
        return self.dependency_graph.get_dependents(memory_id)

    async def analyze_impact(self, memory_id: int) -> ImpactAnalysis:
        """Analyze what would be affected if this memory changed."""
        return self.dependency_graph.analyze_impact(memory_id)

    async def propagate_invalidation(self, memory_id: int, reason: str) -> list[int]:
        """Propagate invalidation from a memory to its dependents."""
        return self.dependency_graph.propagate_invalidation(memory_id, reason)

    async def check_consistency(self, memory_id: int) -> list[dict[str, Any]]:
        return self.dependency_graph.check_consistency(memory_id)

    async def evaluate_counterfactual(
        self,
        operation: CounterfactualOperation,
        target_memory_id: int,
        parameters: dict[str, Any] | None = None,
        query: str = "",
    ) -> CounterfactualResult:
        """Evaluate a counterfactual scenario."""
        scenario = CounterfactualScenario(
            id=f"cf_{operation.value}_{target_memory_id}_{datetime.now().timestamp()}",
            operation=operation,
            target_memory_id=target_memory_id,
            parameters=parameters or {},
            description=f"{operation.value} on memory {target_memory_id}",
        )
        return self.counterfactual_engine.evaluate_scenario(scenario)

    async def analyze_influence(
        self,
        query: str,
        topic_id: int,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Analyze memory influence scores for a query."""
        return self.counterfactual_engine.run_influence_analysis(query, topic_id, top_k)

    async def adaptive_recall(
        self,
        query: str,
        topic: str,
        max_tokens: int = 4000,
        weights: dict[str, float] | None = None,
    ) -> tuple[list[Memory], int, list[UtilityScore]]:
        """Utility-based adaptive recall."""
        topic_obj = self.conversation_manager.get_or_create_topic(topic)
        budget = RecallBudget(max_tokens=max_tokens)
        if weights:
            budget.weights = weights
        return self._adaptive_recall_engine.adaptive_recall(query, topic_obj.id, budget, max_tokens)

    async def explain_recall_selection(
        self,
        query: str,
        topic: str,
        max_tokens: int = 4000,
    ) -> dict[str, Any]:
        """Explain why certain memories were selected for recall."""
        topic_obj = self.conversation_manager.get_or_create_topic(topic)
        budget = RecallBudget(max_tokens=max_tokens)
        return self._adaptive_recall_engine.explain_selection(query, topic_obj.id, budget)
