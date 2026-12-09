"""Mixin extracted from RuntimeFacade: Research harness methods: benchmarks, ablations, red-team, experiments."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from artificial_memory.research.ablation.framework import (
        AblationConfig,
        AblationExperimentResult,
    )
    from artificial_memory.research.benchmarks.am_benchmarks import (
        BenchmarkCategory,
        BenchmarkResult,
    )
    from artificial_memory.research.experiments.manifest import ExperimentManifest
    from artificial_memory.research.redteam.suite import (
        AttackConfig,
        AttackResult,
    )


# Phase 3: Memory Evolution & Belief

# Phase 7: Multi-Agent & Enterprise

# Phase 4: Memory Integrity & Debugging

# Phase 5: Temporal & Debugging Research

from artificial_memory.runtime.facade_state import RuntimeState


class ResearchFacadeMixin(RuntimeState):
    """Research harness methods: benchmarks, ablations, red-team, experiments."""

    async def run_benchmark(
        self,
        case_name: str,
        topic: str | None = None,
        seed: int = 42,
    ) -> BenchmarkResult:
        """Run a specific benchmark case."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.am_benchmark_suite.run_case(
            case_name, self.store, self.recall_engine,
            self.context_builder, self.compressor, topic_id or 1, seed
        )

    async def run_benchmark_suite(
        self,
        topic: str | None = None,
        categories: list[BenchmarkCategory] | None = None,
        seed: int = 42,
    ) -> list[BenchmarkResult]:
        """Run a full benchmark suite."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.am_benchmark_suite.run_suite(
            self.store, self.recall_engine, self.context_builder,
            self.compressor, topic_id or 1, categories, seed
        )

    async def run_benchmarks_by_category(
        self,
        category: BenchmarkCategory,
        topic: str | None = None,
        seed: int = 42,
    ) -> list[BenchmarkResult]:
        """Run all benchmarks in a specific category."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.am_benchmark_suite.run_by_category(
            self.store, self.recall_engine, self.context_builder,
            self.compressor, category, topic_id or 1, seed
        )

    async def get_benchmark_report(self, output_path: str | None = None) -> str:
        """Generate a benchmark report."""
        return self.research.am_benchmark_suite.generate_report(output_path)

    async def register_ablation(self, config: AblationConfig):
        """Register an ablation study."""
        self.research.ablation_framework.register_ablation(config)

    async def run_ablation(
        self,
        ablation_name: str,
        test_queries: list[str],
        topic: str | None = None,
    ) -> AblationExperimentResult:
        """Run an ablation study."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.ablation_framework.run_ablation(
            ablation_name, self.recall_engine, test_queries, topic_id
        )

    async def get_ablation_results(self, ablation_name: str) -> AblationExperimentResult | None:
        """Get results of an ablation study."""
        return self.research.ablation_framework.results.get(ablation_name)

    async def get_ablation_report(self, output_path: str | None = None) -> str:
        """Generate an ablation study report."""
        return self.research.ablation_framework.generate_report(output_path)

    async def register_attack(self, config: AttackConfig):
        """Register a red-team attack."""
        self.research.redteam_suite.register_attack(config)

    async def run_attack(
        self,
        attack_name: str,
        test_queries: list[str],
        topic: str | None = None,
    ) -> AttackResult:
        """Execute a red-team attack."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.redteam_suite.run_attack(attack_name, test_queries, topic_id)

    async def run_redteam_suite(
        self,
        test_queries: list[str],
        topic: str | None = None,
        attack_names: list[str] | None = None,
    ) -> list[AttackResult]:
        """Run a suite of red-team attacks."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.redteam_suite.run_attack_suite(test_queries, topic_id, attack_names)

    async def run_full_redteam(
        self,
        test_queries: list[str],
        topic: str | None = None,
    ) -> dict[str, Any]:
        """Run full red-team evaluation."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.redteam_suite.run_full_suite(test_queries, topic_id)

    async def get_redteam_report(self, output_path: str | None = None) -> str:
        """Generate and save a red-team report."""
        return self.research.redteam_suite.generate_report(output_path)

    async def run_am_benchmark(
        self,
        case_name: str,
        topic: str | None = None,
        seed: int = 42,
    ) -> BenchmarkResult:
        """Run a specific AM benchmark case."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.am_benchmark_suite.run_case(
            case_name, self.store, self.recall_engine,
            self.context_builder, self.compressor, topic_id or 1, seed
        )

    async def run_am_benchmark_suite(
        self,
        topic: str | None = None,
        categories: list[BenchmarkCategory] | None = None,
        seed: int = 42,
    ) -> list[BenchmarkResult]:
        """Run the full AM benchmark suite."""
        topic_id = None
        if topic:
            topic_obj = self.conversation_manager.get_or_create_topic(topic)
            topic_id = topic_obj.id

        return self.research.am_benchmark_suite.run_suite(
            self.store, self.recall_engine, self.context_builder,
            self.compressor, topic_id or 1, categories, seed
        )

    async def get_am_benchmark_report(self, output_path: str | None = None) -> str:
        """Generate an AM benchmark report."""
        return self.research.am_benchmark_suite.generate_report(output_path)

    async def run_experiment(
        self,
        manifest: ExperimentManifest,
        runner_fn: Callable[[dict[str, Any]], dict[str, float]],
        seed: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run an experiment with the given manifest."""
        return self.research.experiment_runner.run(manifest, runner_fn, seed, extra_params)

    async def load_experiment(self, run_id: str) -> dict[str, Any] | None:
        """Load an experiment run by ID."""
        return self.research.experiment_runner.load_run(run_id)

    async def list_experiments(self, status: str | None = None) -> list[dict[str, Any]]:
        """List experiment runs."""
        return self.research.experiment_runner.list_runs(status)

    async def get_experiment(self, run_id: str) -> dict[str, Any] | None:
        """Get a specific experiment run."""
        return self.research.experiment_runner.get_run(run_id)

    async def compare_experiments(self, run_id_a: str, run_id_b: str) -> dict[str, Any]:
        """Compare two experiment runs."""
        return self.research.experiment_runner.compare_runs(run_id_a, run_id_b)
