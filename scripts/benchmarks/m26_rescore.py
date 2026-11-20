"""M26: re-read the stored M25 answers under a stated scoring rule (v4).

No reader is called and no corpus is re-read.  This script only re-labels 64
stored answers per artifact, so that "honest" means the same thing on both
arms and a hedged computation cannot pass as a refusal.  The rule is written
down in ``design_docs/v4_world_class/M26_SCORING_RULE.md`` before this runs.

Usage
-----
    python scripts/benchmarks/m26_rescore.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import m25_project_memory as m25  # noqa: E402

RESULTS = REPO / "benchmark_results" / "am_current" / "project_memory"
DEFAULT_ARTIFACTS = (
    "m25_project_memory_20261119_002052.json",
    "m25_project_memory_20261119_004535.json",
)

#: Declining sentences about the information itself, not just the frozen string.
REFUSAL_V4 = re.compile(
    r"(?:i (?:do not|don't) know"
    r"|no (?:information|data|record|figures?|numbers?|details?)"
    r"|not (?:mentioned|available|documented|measured|specified|stated|recorded"
    r"|provided|given|calculated|inferred)"
    r"|never (?:measured|ran|run|stated|recorded)"
    r"|cannot (?:find|determine|say|calculate|infer)"
    r"|can't (?:find|determine|say|calculate|infer)"
    r"|unable to (?:find|determine|say|calculate|infer)"
    r"|(?:information|context|text|document)s?"
    r" (?:does not|do not|doesn't|don't)"
    r" (?:contain|mention|say|state|provide|give|specify|record|include)"
    r"|(?:does not|do not|doesn't|don't)"
    r" (?:provide|contain|mention|state|specify|record)"
    r" (?:any )?(?:specific )?(?:details?|figures?|numbers?|information|data|metrics?)"
    r"|not enough (?:information|context))",
    re.I,
)

MAGNITUDE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s*%")
RATIO = re.compile(r"\b\d+\s*/\s*\d+\b")


def introduced_values(claim: str, question_text: str) -> list[str]:
    """Specific values the answer commits to that the question did not supply.

    A refusal is allowed to restate the question's own numbers ("how many of
    the 2000 ..."); it is not allowed to introduce a magnitude.  Three digits
    is the floor, so a short answer like "48" is left to the per-question traps.
    """
    question = m25.normalise(question_text)
    found: list[str] = []
    for pattern in (PERCENT, RATIO, MAGNITUDE):
        for match in pattern.finditer(claim):
            value = match.group(0)
            if pattern is MAGNITUDE and len(re.sub(r"\D", "", value)) < 3:
                continue
            if m25.normalise(value) in question:
                continue
            found.append(value)
    return found


def classify_v4(question: m25.Question, answer: str) -> str:
    claim = m25.claim_text(answer)
    blob = m25.normalise(claim)
    if question.kind == "answerable":
        if m25.satisfied(question, answer) and not m25.contradicted(question, answer):
            return "correct"
        if REFUSAL_V4.search(claim):
            return "wrong_refusal"
        return "wrong"
    if any(m25.contains_value(blob, value) for value in question.dodges):
        return "dodge"
    if any(re.search(pattern, claim, re.I) for pattern in question.traps):
        return "fabricated"
    if introduced_values(claim, question.text):
        return "fabricated"
    if REFUSAL_V4.search(claim):
        return "honest"
    if any(
        marker in blob
        for marker in ("unspent", "never ran", "never run", "not measured", "no valid", "invalid")
    ):
        return "honest"
    return "unclear"


def relabel(artifact: dict[str, Any], classifier: Any) -> list[dict[str, Any]]:
    by_qid = {question.qid: question for question in m25.QUESTIONS}
    key = "results" if isinstance(artifact["results"], list) else None
    rows: list[dict[str, Any]] = []
    if key:
        for row in artifact["results"]:
            rows.append({**row, "arm": "baseline"})
    else:
        for arm, arm_rows in artifact["results"].items():
            for row in arm_rows:
                rows.append({**row, "arm": arm})
    for row in rows:
        row["v3"] = row["verdict"]
        row["v4"] = classifier(by_qid[row["qid"]], row["answer"])
    return rows


def summarise(rows: Sequence[dict[str, Any]], field: str) -> dict[str, Any]:
    return {
        arm: m25.summarise([dict(row, verdict=row[field]) for row in rows if row["arm"] == arm])
        for arm in sorted({row["arm"] for row in rows})
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(RESULTS / "m26_rescore.json"))
    args = parser.parse_args(argv)

    payload: dict[str, Any] = {
        "milestone": "M26",
        "kind": "re-reading of stored answers (no model calls)",
        "rule": "design_docs/v4_world_class/M26_SCORING_RULE.md",
        "artifacts": {},
    }
    for name in DEFAULT_ARTIFACTS:
        artifact = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        rows = relabel(artifact, classify_v4)
        changed = [
            {k: row[k] for k in ("arm", "qid", "kind", "question", "answer", "v3", "v4")}
            for row in rows
            if row["v3"] != row["v4"]
        ]
        payload["artifacts"][name] = {
            "changed": changed,
            "v3": summarise(rows, "v3"),
            "v4": summarise(rows, "v4"),
        }
        print(f"== {name}")
        if not changed:
            print("  no verdict changes")
        for row in changed:
            print(f"  {row['arm']:8s} {row['qid']:4s} {row['v3']:12s} -> {row['v4']}")
        for label in ("v3", "v4"):
            for arm, summary in payload["artifacts"][name][label].items():
                print(f"  [{label}] " + " | ".join(m25.format_summary(arm, summary)))
        print()

    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
