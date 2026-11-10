"""Deterministic research smoke: reproduce the 0-LLM pricing claims.

Runs the three read-only audits that bound the M14/M15/reflection claims and
fails when a headline number drifts.  No LLM, no network, no external dataset:
the arena is generated from a fixed epoch and a fixed seed-free layout.

Expected values are the measured baseline.  When a change intentionally moves
one, update ``EXPECTED`` in the same commit and record the measurement in
``design_docs/v4_world_class/V4_PROGRAM.md``.

Usage: ``python scripts/benchmarks/run_research_smoke.py``
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "scripts" / "benchmarks"
ARTIFACTS = REPO / "benchmark_results" / "am_current"

SCRIPTS = (
    BENCH / "price_runtime_conflict.py",
    BENCH / "audit_context_composition.py",
    BENCH / "audit_reflection_evidence.py",
)

EXPECTED = {
    "conflict_contradiction_on": 20,
    "conflict_contradiction_off": 0,
    "conflict_other_categories_on": 0,
    "composition_co_presence_rate": 1.0,
    "composition_final_note": 20,
    "composition_final_evidence_both": 20,
    "reflection_evidence_all_off": 10,
    "reflection_oldest_missing_off": 10,
    "reflection_evidence_all_on": 20,
    "reflection_oldest_missing_on": 0,
    "reflection_trait_in_context": 6,
    "reflection_trait_in_source": 6,
}


def _load(name: str) -> dict:
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


def main() -> int:
    for script in SCRIPTS:
        print(f"running {script.name} ...")
        subprocess.run([sys.executable, str(script)], cwd=REPO, check=True)

    conflict = _load("runtime_conflict_pricing.json")
    composition = _load("context_composition_audit.json")
    reflection = _load("reflection_evidence_audit.json")

    on = conflict["on"]["per_cat"]
    off = conflict["off"]["per_cat"]
    other_on = {
        cat: row["note"] for cat, row in on.items()
        if cat != "contradiction_handling" and row["note"] != 0
    }
    stages = composition["stages"]

    actual = {
        "conflict_contradiction_on": on["contradiction_handling"]["note"],
        "conflict_contradiction_off": off["contradiction_handling"]["note"],
        "conflict_other_categories_on": len(other_on),
        "composition_co_presence_rate": composition["co_presence_rate"],
        "composition_final_note": stages["stage_final_note"]["survived"],
        "composition_final_evidence_both": (
            stages["stage_final_evidence_both"]["survived"]
        ),
        "reflection_evidence_all_off": reflection["off"]["summary"]["evidence_all"],
        "reflection_oldest_missing_off": (
            reflection["off"]["summary"]["oldest_missing"]
        ),
        "reflection_evidence_all_on": reflection["on"]["summary"]["evidence_all"],
        "reflection_oldest_missing_on": (
            reflection["on"]["summary"]["oldest_missing"]
        ),
        "reflection_trait_in_context": (
            reflection["off"]["summary"]["trait_in_context"]
        ),
        "reflection_trait_in_source": (
            reflection["off"]["summary"]["trait_in_source"]
        ),
    }

    print("\nresearch smoke -- measured vs expected")
    print(f"{'signal':<38}{'measured':>10}{'expected':>10}")
    print("-" * 58)
    failures = []
    for key, expected in EXPECTED.items():
        measured = actual[key]
        ok = measured == expected
        print(f"{key:<38}{measured!s:>10}{expected!s:>10}"
              f"{'' if ok else '  <-- DRIFT'}")
        if not ok:
            failures.append(f"{key}: measured {measured!r}, expected {expected!r}")

    if failures:
        print("\nFAIL: research smoke drifted:")
        for failure in failures:
            print(f"  - {failure}")
        print("\nIf the change was intentional, update EXPECTED and the V4 log.")
        return 1

    print("\nOK: all 0-LLM research claims reproduce.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
