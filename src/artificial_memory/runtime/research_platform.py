"""Composition root for the optional research and benchmark surface.

The runtime facade must not import ``artificial_memory.research`` at module
load or construction time: production installs may omit the research package,
and the core memory path must stay independent of benchmark code.  This module
is the only place that wires the research engines to a runtime, and the facade
imports it lazily from :attr:`ArtificialMemoryRuntime.research`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from artificial_memory.research.ablation.framework import AblationFramework
from artificial_memory.research.benchmarks.am_benchmarks import AMBenchmarkSuite
from artificial_memory.research.experiments.runner import ExperimentRunner
from artificial_memory.research.redteam.suite import RedTeamSuite

if TYPE_CHECKING:
    from artificial_memory.runtime.facade import ArtificialMemoryRuntime


class ResearchPlatform:
    """Holds the benchmark, ablation, red-team, and experiment engines."""

    def __init__(self, runtime: ArtificialMemoryRuntime) -> None:
        self.runtime = runtime
        self.am_benchmark_suite = AMBenchmarkSuite(
            runtime.store,
            runtime.recall_engine,
            runtime.context_builder,
            runtime.compressor,
            time_travel_engine=runtime.time_travel_engine,
            belief_engine=runtime.belief_engine,
            evolution_engine=runtime.evolution_engine,
            contradiction_detector=runtime.contradiction_detector,
            dependency_graph=runtime.dependency_graph,
            adaptive_recall=runtime._adaptive_recall_engine,
        )
        self.ablation_framework = AblationFramework(
            runtime.store,
            runtime.recall_engine,
            runtime.context_builder,
            runtime.compressor,
        )
        self.redteam_suite = RedTeamSuite(
            runtime.store,
            runtime.recall_engine,
            runtime.context_builder,
            runtime.compressor,
            belief_engine=runtime.belief_engine,
            evolution_engine=runtime.evolution_engine,
            contradiction_detector=runtime.contradiction_detector,
        )
        self.experiment_runner = ExperimentRunner()


__all__ = ["ResearchPlatform"]
