"""The production runtime must not depend on the research package.

The facade used to import benchmark, ablation, red-team, and experiment
engines at module load and instantiate them in ``__init__``.  That made every
production install carry the research stack and turned a layering violation
into a startup cost.  These tests pin the boundary in a fresh interpreter so
other tests cannot mask it by importing research first.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_RESEARCH_LOADED = (
    "any(m == 'artificial_memory.research' "
    "or m.startswith('artificial_memory.research.') for m in sys.modules)"
)


def _run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_importing_the_facade_does_not_load_research() -> None:
    out = _run(f"""
        import sys
        import artificial_memory.runtime.facade
        print({_RESEARCH_LOADED})
    """)
    assert out == "False"


def test_constructing_the_runtime_does_not_load_research() -> None:
    out = _run(f"""
        import sys
        from artificial_memory.runtime import ArtificialMemoryRuntime, RuntimeConfig
        runtime = ArtificialMemoryRuntime(RuntimeConfig(
            database_path=":memory:", memory_files_path=None, vector_index_path=None))
        print({_RESEARCH_LOADED})
        print(runtime._research_platform)
    """)
    assert out.splitlines() == ["False", "None"]


def test_research_is_built_only_when_requested() -> None:
    out = _run(f"""
        import sys
        from artificial_memory.runtime import ArtificialMemoryRuntime, RuntimeConfig
        runtime = ArtificialMemoryRuntime(RuntimeConfig(
            database_path=":memory:", memory_files_path=None, vector_index_path=None))
        platform = runtime.research
        print({_RESEARCH_LOADED})
        print(type(platform.am_benchmark_suite).__name__)
        print(type(platform.ablation_framework).__name__)
        print(type(platform.redteam_suite).__name__)
        print(type(platform.experiment_runner).__name__)
        print(platform is runtime.research)
    """)
    assert out.splitlines() == [
        "True",
        "AMBenchmarkSuite",
        "AblationFramework",
        "RedTeamSuite",
        "ExperimentRunner",
        "True",
    ]
