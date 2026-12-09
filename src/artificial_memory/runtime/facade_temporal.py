"""Mixin extracted from RuntimeFacade: Time travel, context reconstruction, decision tracing, impact prediction."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass


# Phase 3: Memory Evolution & Belief

# Phase 7: Multi-Agent & Enterprise

# Phase 4: Memory Integrity & Debugging

# Phase 5: Temporal & Debugging Research
from artificial_memory.runtime.facade_state import RuntimeState
from artificial_memory.temporal import (
    BeliefEvolution,
    BeliefTimeline,
    ChangeSimulation,
    ContextReconstructionConfig,
    DecisionTraceReport,
    DependencyCycle,
    HistoricalBelief,
    ImpactPrediction,
    ReconstructedContext,
    TemporalQuery,
    TemporalQueryType,
    TemporalState,
    TimeTravelResult,
)


class TemporalFacadeMixin(RuntimeState):
    """Time travel, context reconstruction, decision tracing, impact prediction."""

    async def travel_to(
        self,
        query_type: TemporalQueryType,
        timestamp: datetime | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        topic: str | None = None,
        include_archived: bool = False,
    ) -> TimeTravelResult:
        """Execute a time travel query."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        query = TemporalQuery(
            query_type=query_type,
            timestamp=timestamp,
            start_time=start_time,
            end_time=end_time,
            topic_id=topic_id,
            include_archived=include_archived,
        )
        return self.time_travel_engine.travel_to(query)

    async def get_state_at(
        self,
        timestamp: datetime,
        topic: str | None = None,
        include_archived: bool = False,
    ) -> TemporalState:
        """Get memory state at a specific timestamp."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        query = TemporalQuery(
            query_type=TemporalQueryType.STATE_AT,
            timestamp=timestamp,
            topic_id=topic_id,
            include_archived=include_archived,
        )
        result = self.time_travel_engine.travel_to(query)
        return result.state

    async def get_beliefs_at(
        self,
        timestamp: datetime,
        topic: str | None = None,
    ) -> list[HistoricalBelief]:
        """Get beliefs as they existed at a specific timestamp (Time Travel)."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.belief_history_engine.get_beliefs_at(timestamp, topic_id)

    async def get_belief_evolution(
        self,
        belief_id: int,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> BeliefEvolution | None:
        """Get the full evolution history of a belief."""
        return self.belief_history_engine.get_belief_evolution(belief_id, start, end)

    async def get_belief_timeline(
        self,
        topic: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> BeliefTimeline:
        """Get timeline of all beliefs for a topic."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.belief_history_engine.get_belief_timeline(topic_id, start, end)

    async def compare_beliefs(
        self,
        timestamp_a: datetime,
        timestamp_b: datetime,
        topic: str | None = None,
    ) -> dict[str, Any]:
        """Compare beliefs at two different timestamps."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.belief_history_engine.compare_beliefs(timestamp_a, timestamp_b, topic_id)

    async def reconstruct_context_at(
        self,
        timestamp: datetime,
        query: str,
        topic: str | None = None,
        config: ContextReconstructionConfig | None = None,
    ) -> ReconstructedContext:
        """Reconstruct the context that would have been built at a timestamp."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.context_reconstructor.reconstruct_context_at(
            timestamp, query, topic_id, config
        )

    async def get_context_at_decision_point(
        self,
        decision_memory_id: int,
        query: str = "decision context",
    ) -> ReconstructedContext | None:
        """Get the context that existed when a decision was made."""
        return self.context_reconstructor.get_context_at_decision_point(
            decision_memory_id, query
        )

    async def compare_contexts(
        self,
        timestamp_a: datetime,
        timestamp_b: datetime,
        query: str,
        topic: str | None = None,
    ) -> dict[str, Any]:
        """Compare contexts at two different timestamps."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.context_reconstructor.compare_contexts(
            timestamp_a, timestamp_b, query, topic_id
        )

    async def trace_decision(self, decision_id: int) -> DecisionTraceReport:
        """Generate a complete trace report for a decision."""
        return self.decision_tracer.trace_decision(decision_id)

    async def get_all_decision_traces(self, topic: str | None = None) -> list[DecisionTraceReport]:
        """Get traces for all decisions in a topic."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.decision_tracer.get_all_decision_traces(topic_id)

    async def compare_decisions(
        self,
        decision_id_a: int,
        decision_id_b: int,
    ) -> dict[str, Any]:
        """Compare two decisions."""
        return self.decision_tracer.compare_decisions(decision_id_a, decision_id_b)

    async def predict_impact(
        self,
        change_type: str,
        target_memory_id: int,
        parameters: dict[str, Any] | None = None,
    ) -> ImpactPrediction:
        """Predict the impact of a proposed memory change."""
        simulation = ChangeSimulation(
            change_type=change_type,
            target_memory_id=target_memory_id,
            proposed_changes=parameters or {},
        )
        return self.impact_analyzer.predict_impact(simulation)

    async def detect_circular_dependencies(self) -> list[DependencyCycle]:
        """Detect all circular dependencies in the memory graph."""
        return self.impact_analyzer.detect_circular_dependencies()

    async def find_single_points_of_failure(self) -> list[dict[str, Any]]:
        """Find memories that are single points of failure."""
        return self.impact_analyzer.find_single_points_of_failure()

    async def get_safe_modification_strategy(self, memory_id: int) -> dict[str, Any]:
        """Get a safe strategy for modifying a memory."""
        return self.impact_analyzer.get_safe_modification_strategy(memory_id)

    async def simulate_scenario(
        self,
        change_type: str,
        target_memory_id: int,
        parameters: dict[str, Any] | None = None,
    ) -> ImpactPrediction:
        """Run a simulation of a proposed change."""
        return self.impact_analyzer.simulate_scenario(change_type, target_memory_id, parameters or {})
