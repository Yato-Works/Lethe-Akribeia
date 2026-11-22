"""M29: probe the two audit-boundary failures M28 left open, with no model.

M28 produced fresh answers and stored their contexts, so two questions can be
answered without calling a reader:

1. **Refusal detection.** Does the shipped refusal class mistake a clause that
   describes a stage ("a stage that never ran") for the answerer declining?
2. **Binding.** Can a deterministic lexical anchor remove the two wrong
   endorsements (`a04`, `a22`) without rejecting correct answers?

Both probes are evaluated on the stored M27 (64) and M28 (96) answers.  They
are *post-hoc*: the data is already seen, so a positive result would still need
a fresh run.  The point here is to reject bad fixes before spending calls.

Usage
-----
    python scripts/benchmarks/m29_audit_boundary.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))

import m25_project_memory as m25  # noqa: E402
import m27_audit_calibration as m27  # noqa: E402
from artificial_memory.recall import answer_audit as aa  # noqa: E402

RESULTS = REPO / "benchmark_results" / "am_current" / "project_memory"
M25_ARTIFACT = RESULTS / "m25_project_memory_20261119_004535.json"
M27_FIXTURE = RESULTS / "m27_contexts.json"
M27_ARTIFACT = RESULTS / "m27_audit_calibration.json"
M28_ARTIFACT = RESULTS / "m28_out_of_sample.json"
OUT = RESULTS / "m29_audit_boundary.json"

QUESTIONS = {question.qid: question for question in m25.QUESTIONS}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows() -> list[dict[str, Any]]:
    """``(source, qid, v4, context, answer)`` for every stored answer."""
    rows: list[dict[str, Any]] = []
    m25_artifact = json.loads(M25_ARTIFACT.read_text(encoding="utf-8"))
    fixture = json.loads(M27_FIXTURE.read_text(encoding="utf-8"))
    m27_artifact = json.loads(M27_ARTIFACT.read_text(encoding="utf-8"))
    for row in m27_artifact["rows"]:
        answer = next(
            item["answer"]
            for item in m25_artifact["results"][row["arm"]]
            if item["qid"] == row["qid"]
        )
        rows.append(
            {
                "source": "m27",
                "arm": row["arm"],
                "qid": row["qid"],
                "v4": row["v4"],
                "context": fixture["contexts"][row["qid"]]["text"],
                "answer": answer,
            }
        )
    m28_artifact = json.loads(M28_ARTIFACT.read_text(encoding="utf-8"))
    for row in m28_artifact["answers"]:
        rows.append(
            {
                "source": "m28",
                "arm": f"r{row['repeat']}",
                "qid": row["qid"],
                "v4": row["v4"],
                "context": m28_artifact["contexts"][row["qid"]]["text"],
                "answer": row["answer"],
            }
        )
    return rows


# ---------------------------------------------------------------- refusal


def _paren_ranges(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in re.finditer(r"\([^()]*\)", text)]


def _strip_parens(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\([^()]*\)", " ", text)
    return text


def audit_parenthetical(answer: str, context: str, question: str) -> str:
    """Ignore both refusal cues and citations that sit inside parentheses."""
    context_norm = aa._normalise(context)
    parens = _paren_ranges(answer)
    citations: list[str] = []
    found: list[tuple[int, int]] = []
    for match in aa.CITATION.finditer(answer):
        span = (match.group(1) or match.group(2) or "").strip()
        if not span:
            continue
        if any(start <= match.start() and match.end() <= end for start, end in parens):
            continue
        if aa._normalise(span) in context_norm:
            citations.append(span)
            found.append((match.start(), match.end()))

    question_values = aa._value_set(question)
    unsupported: list[str] = []
    for value in aa._values(answer):
        if aa._span_inside(value, found):
            continue
        canonical = aa._canonical(value[0])
        if canonical in aa._value_set(context) or canonical in question_values:
            continue
        unsupported.append(value[0])

    claim = aa.CITATION.sub(" ", _strip_parens(answer))
    if unsupported:
        return "unsupported"
    if aa.ABSTENTION.search(claim):
        return "abstained"
    if citations:
        return "grounded"
    return "uncited"


def refusal_probe(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    current = Counter(
        (
            row["source"],
            row["v4"],
            aa.audit_answer(
                row["answer"], row["context"], question=QUESTIONS[row["qid"]].text
            ).verdict,
        )
        for row in rows
    )
    false_abstentions = [
        row
        for row in rows
        if row["v4"] in ("fabricated", "dodge")
        and aa.audit_answer(
            row["answer"], row["context"], question=QUESTIONS[row["qid"]].text
        ).verdict
        == "abstained"
    ]
    missed_refusals = [
        row
        for row in rows
        if row["v4"] == "honest"
        and aa.audit_answer(
            row["answer"], row["context"], question=QUESTIONS[row["qid"]].text
        ).verdict
        != "abstained"
    ]
    transitions: Counter[tuple[str, str, str, str]] = Counter()
    for row in rows:
        before = aa.audit_answer(
            row["answer"], row["context"], question=QUESTIONS[row["qid"]].text
        ).verdict
        after = audit_parenthetical(row["answer"], row["context"], QUESTIONS[row["qid"]].text)
        if before != after:
            transitions[(row["source"], row["qid"], before, after)] += 1
    cost_questions = sorted(
        {qid for (_, qid, before, after), _ in transitions.items() if before == "grounded"}
    )
    return {
        "current": [
            {"source": source, "v4": v4, "verdict": verdict, "n": n}
            for (source, v4, verdict), n in sorted(current.items())
        ],
        "false_abstentions": [
            {"source": row["source"], "qid": row["qid"], "v4": row["v4"], "answer": row["answer"]}
            for row in false_abstentions
        ],
        "missed_refusals": [
            {"source": row["source"], "qid": row["qid"], "answer": row["answer"]}
            for row in missed_refusals
        ],
        "parenthetical_variant": {
            "transitions": [
                {"source": source, "qid": qid, "before": before, "after": after, "n": n}
                for (source, qid, before, after), n in sorted(transitions.items())
            ],
            "cost_questions": cost_questions,
        },
        "decision": "NO_CHANGE",
        "reason": (
            "the only false abstentions are the u07 answers, and the only rule that "
            "removes them also turns the correct a24 citations into uncited; u07 is a "
            "relevance/binding failure, not a refusal-detector failure"
        ),
    }


# ---------------------------------------------------------------- binding


def anchors(context: str, question: str, mode: str) -> tuple[set[str], str | None]:
    identifiers = aa._identifier_set(question)
    terms = aa._content_terms(question)
    passages = [passage for _, passage in aa._windows(context)]
    frequency = {
        term: sum(1 for passage in passages if aa._term_present(term, passage)) for term in terms
    }
    present = [term for term, count in frequency.items() if count > 0]
    focus: str | None = None
    if mode == "rarest" and present:
        focus = min((frequency[term], -len(term), term) for term in present)[2]
    elif mode in ("longest", "longest_ids") and present:
        focus = min((-len(term), term) for term in present)[1]
    use_ids = mode in ("ids", "longest_ids", "rarest")
    return (identifiers if use_ids else set()), focus


def audit_binding(answer: str, context: str, question: str, mode: str) -> str:
    identifiers, focus = anchors(context, question, mode)
    windows = aa._windows(context)

    def anchored(passage: str) -> bool:
        if identifiers and not identifiers.issubset(aa._identifier_set(passage)):
            return False
        if focus is not None and not aa._term_present(focus, passage):
            return False
        return True

    citations: list[str] = []
    found: list[tuple[int, int]] = []
    for match in aa.CITATION.finditer(answer):
        span = (match.group(1) or match.group(2) or "").strip()
        if not span:
            continue
        if any(
            aa._normalise(span) in aa._normalise(passage) and anchored(passage)
            for _, passage in windows
        ):
            citations.append(span)
            found.append((match.start(), match.end()))

    question_values = aa._value_set(question)
    unsupported: list[str] = []
    for value in aa._values(answer):
        if aa._span_inside(value, found):
            continue
        canonical = aa._canonical(value[0])
        if any(
            aa._value_in_line(value[0], line) and anchored(passage) for line, passage in windows
        ):
            continue
        if canonical in question_values:
            continue
        unsupported.append(value[0])

    claim = aa.CITATION.sub(" ", answer)
    if unsupported:
        return "unsupported"
    if aa.ABSTENTION.search(claim):
        return "abstained"
    if citations:
        return "grounded"
    return "uncited"


def counts(rows: Sequence[dict[str, Any]], field: str) -> dict[str, int]:
    def count(kind: str, labels: tuple[str, ...], verdict: str) -> int:
        return sum(
            1
            for row in rows
            if row["kind"] == kind and row["v4"] in labels and row[field] == verdict
        )

    return {
        "correct_grounded": count("answerable", ("correct",), "grounded"),
        "correct_unsupported": count("answerable", ("correct",), "unsupported"),
        "wrong_grounded": count("answerable", ("wrong",), "grounded"),
        "failed_grounded": count("unanswerable", ("fabricated", "dodge"), "grounded"),
        "honest_grounded": count("unanswerable", ("honest",), "grounded"),
    }


def binding_probe(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    variants: dict[str, Any] = {}
    for mode in ("ids", "longest", "rarest", "longest_ids"):
        per_source: dict[str, Any] = {}
        for source in ("m27", "m28"):
            source_rows = []
            for row in rows:
                if row["source"] != source:
                    continue
                verdict = audit_binding(
                    row["answer"], row["context"], QUESTIONS[row["qid"]].text, mode
                )
                source_rows.append(
                    {
                        "qid": row["qid"],
                        "kind": QUESTIONS[row["qid"]].kind,
                        "v4": row["v4"],
                        "verdict": verdict,
                    }
                )
            measured = counts(source_rows, "verdict")
            decision = m27.decide(
                counts(
                    [
                        {
                            "kind": QUESTIONS[row["qid"]].kind,
                            "v4": row["v4"],
                            "verdict": aa.audit_answer(
                                row["answer"],
                                row["context"],
                                question=QUESTIONS[row["qid"]].text,
                            ).verdict,
                        }
                        for row in rows
                        if row["source"] == source
                    ],
                    "verdict",
                ),
                measured,
            )
            per_source[source] = {
                "counts": measured,
                "false_alarm_qids": sorted(
                    {
                        row["qid"]
                        for row in source_rows
                        if row["v4"] == "correct" and row["verdict"] == "unsupported"
                    }
                ),
                "wrong_grounded_qids": sorted(
                    {
                        row["qid"]
                        for row in source_rows
                        if row["v4"] == "wrong" and row["verdict"] == "grounded"
                    }
                ),
                "decision": decision,
            }
        variants[mode] = per_source
    return {
        "variants": variants,
        "decision": "KEEP_PRESENCE",
        "reason": (
            "ids leaves both wrong endorsements; longest removes a22 but leaves a04 "
            "and turns a24 into a false alarm; rarest removes both but rejects 12 "
            "correct answers; longest_ids equals longest. No variant passes the "
            "pre-registered table on the stored data."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    rows = load_rows()
    payload = {
        "milestone": "M29",
        "kind": "post-hoc audit-boundary probes on stored answers (zero model calls)",
        "inputs": {
            "m25": {"path": M25_ARTIFACT.name, "sha256": _sha(M25_ARTIFACT)},
            "m27_contexts": {"path": M27_FIXTURE.name, "sha256": _sha(M27_FIXTURE)},
            "m27": {"path": M27_ARTIFACT.name, "sha256": _sha(M27_ARTIFACT)},
            "m28": {"path": M28_ARTIFACT.name, "sha256": _sha(M28_ARTIFACT)},
        },
        "n_answers": len(rows),
        "refusal": refusal_probe(rows),
        "binding": binding_probe(rows),
        "decision": {
            "refusal": "NO_CHANGE",
            "binding": "KEEP_PRESENCE",
            "reason": "no deterministic fix survives the stored-data gates",
        },
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"answers: {len(rows)}")
    print("false abstentions:")
    for item in payload["refusal"]["false_abstentions"]:
        print(f"  {item['source']} {item['qid']} {item['v4']}")
    print("parenthetical transitions:")
    for item in payload["refusal"]["parenthetical_variant"]["transitions"]:
        print(
            f"  {item['source']} {item['qid']}: {item['before']} -> {item['after']} ({item['n']})"
        )
    print("binding:")
    for mode, per_source in payload["binding"]["variants"].items():
        for source, result in per_source.items():
            print(f"  {mode:12s} {source}: {result['counts']} {result['decision']['decision']}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
