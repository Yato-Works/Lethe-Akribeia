"""Fail when the mypy error count increases above the committed baseline.

The project is not type-clean: a strict ``mypy`` run reports roughly 1.1k
findings, dominated by untyped third-party decorators and missing stubs. Hiding
that behind ``continue-on-error`` keeps it visible but does not stop the number
from growing. This ratchet makes regressions blocking while leaving the existing
debt explicitly recorded in ``mypy_baseline.json``.

Usage::

    python scripts/check_mypy_ratchet.py

When the count drops, update the baseline in the same pull request:

    python scripts/check_mypy_ratchet.py --write-baseline
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO_ROOT / "mypy_baseline.json"
MYPY_TARGET = "src/artificial_memory"
MYPY_PLATFORM = "linux"

_ERRORS_RE = re.compile(
    r"Found (?P<errors>\d+) errors? in (?P<files>\d+) files? "
    r"\(checked (?P<checked>\d+) source files?\)"
)
_SUCCESS_RE = re.compile(r"Success: no issues found in (?P<checked>\d+) source files?")


def parse_summary(output: str) -> dict[str, int]:
    """Parse the final mypy summary line into a count dictionary."""
    match = _ERRORS_RE.search(output)
    if match:
        return {
            "errors": int(match.group("errors")),
            "files": int(match.group("files")),
            "checked": int(match.group("checked")),
        }

    match = _SUCCESS_RE.search(output)
    if match:
        return {"errors": 0, "files": 0, "checked": int(match.group("checked"))}

    raise ValueError("mypy output did not contain a summary line")


def run_mypy() -> tuple[dict[str, int], str]:
    """Run mypy with the baseline's platform and return ``(summary, output)``."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--platform",
            MYPY_PLATFORM,
            MYPY_TARGET,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    return parse_summary(output), output


def load_baseline() -> dict[str, int]:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def write_baseline(summary: dict[str, int]) -> None:
    payload = {
        **summary,
        "platform": MYPY_PLATFORM,
        "target": MYPY_TARGET,
    }
    BASELINE_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Record the current count as the new baseline instead of checking it.",
    )
    args = parser.parse_args()

    summary, output = run_mypy()

    if args.write_baseline:
        write_baseline(summary)
        print(f"Wrote baseline: {summary['errors']} errors in {summary['files']} files")
        return 0

    baseline = load_baseline()
    recorded = int(baseline["errors"])
    tolerance = int(baseline.get("tolerance", 0))
    allowed = recorded + tolerance
    if summary["errors"] > allowed:
        print(output, file=sys.stderr)
        print(
            f"mypy ratchet failed: {summary['errors']} errors > allowed {allowed} "
            f"(baseline {recorded} + tolerance {tolerance}). Fix the new findings, "
            "or lower the count; do not raise the baseline without recording why "
            "in the pull request.",
            file=sys.stderr,
        )
        return 1

    remaining = allowed - summary["errors"]
    print(
        f"mypy ratchet OK: {summary['errors']} errors <= allowed {allowed} "
        f"(baseline {recorded} + tolerance {tolerance}; {remaining} headroom; "
        f"{summary['files']} files, {summary['checked']} checked)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
