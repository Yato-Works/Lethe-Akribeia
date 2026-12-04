"""The repository-size budget must be enforced and must not purge evidence."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_repo_bloat.py"
BUDGET = ROOT / "benchmark_config" / "repo_budget.json"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_repo_bloat", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measure_reports_the_tracked_tree() -> None:
    module = _load_script()
    measurement = module.measure(ROOT)
    assert measurement["tracked_files"] > 0
    assert measurement["tracked_bytes"] > 0
    assert measurement["max_file"]["bytes"] > 0
    assert measurement["by_top_dir"]


def test_repository_fits_the_pre_registered_budget() -> None:
    module = _load_script()
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    violations = module.evaluate(module.measure(ROOT), budget["limits"])
    assert violations == []


def test_every_registry_artifact_is_tracked() -> None:
    module = _load_script()
    assert module.registry_artifacts(), "the registry should not be empty"
    assert module.missing_registry_artifacts() == []


def test_evaluate_flags_file_count() -> None:
    module = _load_script()
    measurement = {
        "tracked_files": 10,
        "tracked_bytes": 100,
        "max_file": {"path": "x", "bytes": 10},
    }
    limits = {"tracked_files": 5, "tracked_bytes": 1000, "max_file_bytes": 100}
    violations = module.evaluate(measurement, limits)
    assert len(violations) == 1
    assert "files" in violations[0]


def test_evaluate_flags_bytes_and_largest_file() -> None:
    module = _load_script()
    measurement = {
        "tracked_files": 1,
        "tracked_bytes": 2000,
        "max_file": {"path": "big.json", "bytes": 2000},
    }
    limits = {"tracked_files": 5, "tracked_bytes": 1000, "max_file_bytes": 1500}
    violations = module.evaluate(measurement, limits)
    assert len(violations) == 2
    assert any("bytes" in item for item in violations)
    assert any("big.json" in item for item in violations)


def test_update_refreshes_the_baseline_but_keeps_the_limits(tmp_path: Path) -> None:
    module = _load_script()
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    copy = tmp_path / "repo_budget.json"
    copy.write_text(json.dumps(budget), encoding="utf-8")
    original_limits = dict(budget["limits"])

    module.write_baseline(
        {"tracked_files": 1, "tracked_bytes": 2, "max_file": {"path": "a", "bytes": 2}},
        copy,
    )

    updated = json.loads(copy.read_text(encoding="utf-8"))
    assert updated["limits"] == original_limits
    assert updated["baseline"]["tracked_files"] == 1
    assert updated["baseline"]["tracked_bytes"] == 2
