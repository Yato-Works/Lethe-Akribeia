"""M27: calibrate the answer audit on the M25 contexts, with no model calls.

The M25 artifact stores answers but not the contexts they were given.  The
corpus at the recorded fingerprint is reproducible from git, so the 32 contexts
can be rebuilt deterministically and frozen as a fixture.  Two audit variants
are then run over the same 64 stored answers:

* ``presence`` -- the shipped rule: a quote or value is supported anywhere in
  the context;
* ``attribution`` -- the opt-in variant B: the hit must sit in a passage that
  carries the question's identifiers and its rarest content term.

The rule, the gates and the decision table are in
``design_docs/v4_world_class/M27_AUDIT_CALIBRATION.md``.

Usage
-----
    # once, from a tree prepared as described in the protocol
    python scripts/benchmarks/m27_audit_calibration.py --build-fixture --tree <PATH>

    # every time after that
    python scripts/benchmarks/m27_audit_calibration.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))

import m25_project_memory as m25  # noqa: E402
import m26_rescore as m26  # noqa: E402
from artificial_memory.recall.answer_audit import audit_answer  # noqa: E402

RESULTS = REPO / "benchmark_results" / "am_current" / "project_memory"
M25_ARTIFACT = RESULTS / "m25_project_memory_20261119_004535.json"
FIXTURE = RESULTS / "m27_contexts.json"
OUT = RESULTS / "m27_audit_calibration.json"

#: Fingerprint of the corpus the reported M25 run measured (protocol section 6).
CORPUS_SHA256 = "a7f74fcf60d7009595f5fd32671e449efb59bffd004c680b6aa4ea28d6aa7036"

#: Reverting these three files from the 2c50ba9 commit reproduces the run tree:
#: that commit also wrote the M25 results into them, which moved 626 -> 633.
REVERTED = (
    "CHANGELOG.md",
    "docs/STATUS.md",
    "design_docs/v4_world_class/V4_PROGRAM.md",
)


def context_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_fixture(tree: Path) -> dict[str, Any]:
    """Rebuild the 32 contexts from a prepared checkout and verify every one."""
    m25.REPO = tree  # chunk paths are recorded relative to the tree being read
    chunks = m25.load_corpus(tree)
    fingerprint = m25.corpus_fingerprint(chunks)
    if fingerprint != CORPUS_SHA256:
        raise SystemExit(
            f"corpus drift: expected {CORPUS_SHA256}, got {fingerprint}; {len(chunks)} chunks"
        )

    artifact = json.loads(M25_ARTIFACT.read_text(encoding="utf-8"))
    records = m25.ingest(chunks)
    from artificial_memory_gen.protein.protein_compiler import ProteinContextCompiler

    compiler = ProteinContextCompiler()
    contexts: dict[str, Any] = {}
    for question in m25.QUESTIONS:
        text = compiler.compile(question.text, records).context_text
        words = len(text.split())
        sources = sorted({chunk.path for chunk in chunks if chunk.text[:60] in text})[:3]
        want = artifact["contexts"][question.qid]
        if words != want["words"] or sources != want["sources"]:
            raise SystemExit(
                f"{question.qid}: reconstructed context does not match the artifact "
                f"(words {words} vs {want['words']}, sources {sources} vs {want['sources']})"
            )
        contexts[question.qid] = {
            "text": text,
            "words": words,
            "sources": sources,
            "sha256": context_sha256(text),
        }

    return {
        "milestone": "M27",
        "kind": "reconstructed M25 contexts (zero model calls)",
        "corpus": {
            "chunks": len(chunks),
            "chars": sum(len(chunk.text) for chunk in chunks),
            "sha256": fingerprint,
        },
        "reconstruction": {
            "base_commit": "2c50ba9",
            "reverted": list(REVERTED),
            "artifact": M25_ARTIFACT.name,
        },
        "verification": {
            "contexts": len(contexts),
            "words_match": len(contexts),
            "sources_match": len(contexts),
        },
        "contexts": contexts,
    }


def verify_fixture(fixture: dict[str, Any], artifact: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if fixture["corpus"]["sha256"] != CORPUS_SHA256:
        problems.append("fixture corpus fingerprint is not the recorded one")
    for qid, entry in fixture["contexts"].items():
        want = artifact["contexts"][qid]
        if entry["words"] != want["words"]:
            problems.append(f"{qid}: words {entry['words']} != {want['words']}")
        if entry["sources"] != want["sources"]:
            problems.append(f"{qid}: sources {entry['sources']} != {want['sources']}")
        if context_sha256(entry["text"]) != entry["sha256"]:
            problems.append(f"{qid}: context text does not match its sha256")
    missing = set(artifact["contexts"]) - set(fixture["contexts"])
    if missing:
        problems.append(f"missing contexts: {sorted(missing)}")
    return problems


def summarise(rows: Sequence[dict[str, Any]], field: str) -> dict[str, Any]:
    kinds = ("answerable", "unanswerable")
    labels = sorted({row["v4"] for row in rows})
    verdicts = sorted({row[field] for row in rows})
    table = {
        kind: {label: {verdict: 0 for verdict in verdicts} for label in labels} for kind in kinds
    }
    for row in rows:
        table[row["kind"]][row["v4"]][row[field]] += 1
    return table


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


def decide(presence: dict[str, int], attribution: dict[str, int]) -> dict[str, Any]:
    gates = {
        "safety": attribution["failed_grounded"] == 0,
        "no_correct_unsupported": attribution["correct_unsupported"] == 0,
        "no_honest_grounded": attribution["honest_grounded"] == 0,
    }
    fewer_endorsements = attribution["wrong_grounded"] < presence["wrong_grounded"]
    keeps_correct = attribution["correct_grounded"] >= presence["correct_grounded"]
    if not all(gates.values()):
        decision = "KEEP_PRESENCE"
        reason = "variant B failed a gate"
    elif fewer_endorsements and keeps_correct:
        decision = "ADOPT_ATTRIBUTION"
        reason = "B removed an endorsement without losing a correct grounded answer"
    elif fewer_endorsements and not keeps_correct:
        decision = "KEEP_PRESENCE"
        reason = "B removed an endorsement but lost correct grounded answers"
    else:
        decision = "NO_CHANGE"
        reason = "B did not reduce wrong-answer endorsements"
    return {"gates": gates, "decision": decision, "reason": reason}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build-fixture", action="store_true")
    parser.add_argument("--tree", default=None, help="prepared checkout for --build-fixture")
    parser.add_argument("--fixture", default=str(FIXTURE))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    artifact = json.loads(M25_ARTIFACT.read_text(encoding="utf-8"))
    fixture_path = Path(args.fixture)

    if args.build_fixture:
        if not args.tree:
            parser.error("--build-fixture needs --tree")
        payload = build_fixture(Path(args.tree))
        fixture_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"fixture written: {fixture_path} ({len(payload['contexts'])} contexts)")
        return 0

    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    problems = verify_fixture(fixture, artifact)
    if problems:
        print("fixture verification failed:")
        for problem in problems:
            print("  " + problem)
        return 2

    by_qid = {question.qid: question for question in m25.QUESTIONS}
    rows: list[dict[str, Any]] = []
    for arm, arm_rows in artifact["results"].items():
        for row in arm_rows:
            question = by_qid[row["qid"]]
            context = fixture["contexts"][row["qid"]]["text"]
            presence = audit_answer(row["answer"], context, question=row["question"])
            anchored = audit_answer(
                row["answer"],
                context,
                question=row["question"],
                attribution=True,
            )
            rows.append(
                {
                    "arm": arm,
                    "qid": row["qid"],
                    "kind": row["kind"],
                    "v4": m26.classify_v4(question, row["answer"]),
                    "presence": {
                        "verdict": presence.verdict,
                        "citations": list(presence.citations),
                        "uncited_spans": list(presence.uncited_spans),
                        "unsupported_values": list(presence.unsupported_values),
                    },
                    "attribution": {
                        "verdict": anchored.verdict,
                        "citations": list(anchored.citations),
                        "uncited_spans": list(anchored.uncited_spans),
                        "unsupported_values": list(anchored.unsupported_values),
                    },
                }
            )

    flattened_presence = [dict(row, verdict=row["presence"]["verdict"]) for row in rows]
    presence_counts = counts(flattened_presence, "verdict")
    flattened = [dict(row, verdict=row["attribution"]["verdict"]) for row in rows]
    attribution_counts = counts(flattened, "verdict")
    verdict = decide(presence_counts, attribution_counts)

    payload = {
        "milestone": "M27",
        "kind": "audit calibration on reconstructed M25 contexts (zero model calls)",
        "rule": "design_docs/v4_world_class/M27_AUDIT_CALIBRATION.md",
        "corpus_sha256": fixture["corpus"]["sha256"],
        "verification": fixture["verification"],
        "presence": {
            "counts": presence_counts,
            "table": summarise(flattened_presence, "verdict"),
        },
        "attribution": {
            "counts": attribution_counts,
            "table": summarise(flattened, "verdict"),
        },
        "decision": verdict,
        "rows": rows,
    }
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name in ("presence", "attribution"):
        print(f"== {name} ==")
        for key, value in payload[name]["counts"].items():
            print(f"  {key:22s} {value}")
        for kind, table in payload[name]["table"].items():
            for label, verdicts in table.items():
                used = {k: v for k, v in verdicts.items() if v}
                if used:
                    print(f"  {kind:12s} {label:11s} {used}")
    print(f"decision: {verdict['decision']} -- {verdict['reason']}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
