"""Enforce the tracked-repository budget (release blocker #5).

The repository tracks benchmark artifacts as evidence, so the budget does not
delete history; it bounds future growth. `--check` compares the tracked tree
against `benchmark_config/repo_budget.json` and also asserts that every
artifact named in `benchmark_results/RESULTS_REGISTRY.json` is still tracked
(the anti-purge invariant). `--update` refreshes the informational baseline
snapshot only; raising a limit is a separate, explicit commit.

Usage::

    python scripts/check_repo_bloat.py --check
    python scripts/check_repo_bloat.py --update
    python scripts/check_repo_bloat.py --json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BUDGET_PATH = ROOT / "benchmark_config" / "repo_budget.json"
REGISTRY_PATH = ROOT / "benchmark_results" / "RESULTS_REGISTRY.json"


def tracked_files(root: Path = ROOT) -> list[str]:
    """Return every path in the git index (empty when git is unavailable)."""
    try:
        completed = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=str(root),
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return [part for part in completed.stdout.decode("utf-8").split("\0") if part]


def measure(root: Path = ROOT) -> dict[str, Any]:
    """Measure the tracked tree: file count, bytes, largest file, per-top-dir."""
    files = tracked_files(root)
    sizes: dict[str, int] = {}
    for name in files:
        path = root / name
        if path.exists():
            sizes[name] = path.stat().st_size
    total = sum(sizes.values())
    largest_path, largest_bytes = ("", 0)
    for name, size in sizes.items():
        if size > largest_bytes:
            largest_path, largest_bytes = name, size
    by_top: dict[str, dict[str, int]] = {}
    for name, size in sizes.items():
        top = name.split("/")[0] if "/" in name else name
        entry = by_top.setdefault(top, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += size
    return {
        "tracked_files": len(files),
        "tracked_bytes": total,
        "max_file": {"path": largest_path, "bytes": largest_bytes},
        "by_top_dir": by_top,
    }


def evaluate(measurement: dict[str, Any], limits: dict[str, Any]) -> list[str]:
    """Return human-readable budget violations (empty when the tree fits)."""
    violations: list[str] = []
    if measurement["tracked_files"] > limits["tracked_files"]:
        violations.append(
            f"tracked files {measurement['tracked_files']} > "
            f"limit {limits['tracked_files']}"
        )
    if measurement["tracked_bytes"] > limits["tracked_bytes"]:
        violations.append(
            f"tracked bytes {measurement['tracked_bytes']} > "
            f"limit {limits['tracked_bytes']}"
        )
    if measurement["max_file"]["bytes"] > limits["max_file_bytes"]:
        violations.append(
            f"largest file {measurement['max_file']['path']} "
            f"({measurement['max_file']['bytes']} bytes) > "
            f"limit {limits['max_file_bytes']}"
        )
    return violations


def registry_artifacts() -> list[str]:
    if not REGISTRY_PATH.exists():
        return []
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return [entry["artifact_path"] for entry in data.get("entries", [])]


def missing_registry_artifacts(tracked: list[str] | None = None) -> list[str]:
    """Registry artifacts that are not in the git index (anti-purge check)."""
    present = set(tracked if tracked is not None else tracked_files())
    return sorted({path for path in registry_artifacts() if path not in present})


def load_budget(path: Path = BUDGET_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_baseline(measurement: dict[str, Any], path: Path = BUDGET_PATH) -> None:
    budget = load_budget(path)
    budget["baseline"] = {
        "measured_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **measurement,
    }
    path.write_text(
        json.dumps(budget, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def print_report(measurement: dict[str, Any], budget: dict[str, Any]) -> None:
    limits = budget["limits"]
    print(
        f"tracked: {measurement['tracked_files']} files, "
        f"{measurement['tracked_bytes']} bytes "
        f"({measurement['tracked_bytes'] / 1024 / 1024:.2f} MiB)"
    )
    print(
        f"limits:  {limits['tracked_files']} files, "
        f"{limits['tracked_bytes']} bytes "
        f"({limits['tracked_bytes'] / 1024 / 1024:.2f} MiB), "
        f"max file {limits['max_file_bytes']} bytes"
    )
    print(
        f"largest: {measurement['max_file']['path']} "
        f"({measurement['max_file']['bytes']} bytes)"
    )
    print("top directories by bytes:")
    for name, entry in sorted(
        measurement["by_top_dir"].items(), key=lambda kv: -kv[1]["bytes"]
    )[:8]:
        print(
            f"  {name:24s} {entry['files']:5d} files "
            f"{entry['bytes'] / 1024 / 1024:8.2f} MiB"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="check the budget (default)")
    group.add_argument(
        "--update", action="store_true", help="refresh the baseline snapshot"
    )
    group.add_argument("--json", action="store_true", help="print the measurement JSON")
    args = parser.parse_args(argv)

    if not BUDGET_PATH.exists():
        print(f"ERROR: budget not found at {BUDGET_PATH}", file=sys.stderr)
        return 1

    budget = load_budget()
    measurement = measure()

    if args.json:
        print(json.dumps(measurement, indent=2, sort_keys=True))
        return 0

    if args.update:
        write_baseline(measurement)
        print_report(measurement, budget)
        print(f"updated baseline in {BUDGET_PATH}")
        return 0

    print_report(measurement, budget)
    violations = evaluate(measurement, budget["limits"])
    missing = missing_registry_artifacts()
    if missing:
        violations.append(
            f"{len(missing)} registry artifact(s) are not tracked: {missing[:5]}"
        )
    if violations:
        print("\nBUDGET VIOLATIONS:", file=sys.stderr)
        for violation in violations:
            print(f"  - {violation}", file=sys.stderr)
        print(
            "\nTo add a legitimate artifact, cite it (registry/docs/test) and raise "
            "the limit in benchmark_config/repo_budget.json in the same commit.",
            file=sys.stderr,
        )
        return 1
    print("\nrepo budget OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
