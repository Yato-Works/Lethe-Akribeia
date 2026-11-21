"""M28: out-of-sample audit calibration on fresh citation-instructed answers.

M27 measured two audit variants on the 64 answers M25 had already stored.  Its
variant B was designed after reading four of those failures, so its wins were
not evidence of generalisation.  M28 produces **fresh answers** with the M25
grounding instruction, three times per question, stores the full contexts, and
runs the same two variants without changing either one.

The rule, predictions and gates are in
``design_docs/v4_world_class/M28_OUT_OF_SAMPLE.md`` and are committed before
the first reader call.  The decision table is *imported* from the M27 script,
not reimplemented, so it cannot drift.

Usage
-----
    # verify the pinned corpus without calling a model (valid at the run commit;
    # writing the result into STATUS/CHANGELOG moves the live tree afterwards)
    python scripts/benchmarks/m28_audit_out_of_sample.py --check-only

    # the run
    python scripts/benchmarks/m28_audit_out_of_sample.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))

import m25_project_memory as m25  # noqa: E402
import m26_rescore as m26  # noqa: E402
import m27_audit_calibration as m27  # noqa: E402
from artificial_memory.recall.answer_audit import audit_answer  # noqa: E402

RESULTS = REPO / "benchmark_results" / "am_current" / "project_memory"
OUT = RESULTS / "m28_out_of_sample.json"

#: Fingerprint of the live corpus after the M28 protocol was written and
#: excluded.  ``--expect-sha256`` refuses a run on a drifted tree.
CORPUS_SHA256 = "9475d60e4b7cd2110732bd8eeabdefcf9b8719bac9939c146965e765df35dcd3"

#: Three answers per question.  At temperature 0 / seed 42 the repeats may be
#: byte-identical; that is reported as a determinism check, not dropped.
REPEATS = 3


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class StubAnswerer:
    """Dry-run stand-in; keeps the same attribute surface as the real reader."""

    instruction: str | None = None

    def answer(self, question_text: str, context: str) -> Any:
        class _Answer:
            text = "DRY RUN: I don't know."
            latency_ms = 0.0
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

        return _Answer()


def build_answerer(num_ctx: int) -> Any:
    from artificial_memory.research.benchmarks.llm import OllamaAnswerer

    answerer = OllamaAnswerer(num_ctx=num_ctx)
    # The M25 knob, unchanged: one appended sentence, no substitution.
    answerer.instruction = m25.GROUNDING_INSTRUCTION
    return answerer


def verify_corpus(chunks: Sequence[m25.Chunk]) -> list[str]:
    problems = m25.check_dataset(chunks)
    if m25.corpus_fingerprint(chunks) != CORPUS_SHA256:
        problems.append(
            "corpus fingerprint is not the M28 pin: "
            f"{m25.corpus_fingerprint(chunks)} != {CORPUS_SHA256}"
        )
    if len(m25.corpus_files(m25.REPO)) != 13:
        problems.append(f"expected 13 corpus files, found {len(m25.corpus_files(m25.REPO))}")
    return problems


def run(
    *,
    out_path: Path,
    repeats: int,
    limit: int = 0,
    dry_run: bool = False,
    log: Any = print,
) -> dict[str, Any]:
    chunks = m25.load_corpus(m25.REPO)
    fingerprint = m25.corpus_fingerprint(chunks)
    if fingerprint != CORPUS_SHA256:
        raise SystemExit(
            f"corpus drift: expected {CORPUS_SHA256}, got {fingerprint}; "
            "a result on a different corpus is not comparable"
        )
    problems = m25.check_dataset(chunks)
    if problems:
        raise SystemExit("dataset check failed:\n  " + "\n  ".join(problems))

    records = m25.ingest(chunks)
    from artificial_memory_gen.protein.protein_compiler import ProteinContextCompiler

    compiler = ProteinContextCompiler()
    answerer = StubAnswerer() if dry_run else build_answerer(8192)
    if dry_run:
        answerer.instruction = m25.GROUNDING_INSTRUCTION

    selected = list(m25.QUESTIONS)
    if limit:
        selected = selected[:limit]

    payload: dict[str, Any] = {
        "milestone": "M28",
        "kind": "out-of-sample audit calibration (fresh answers, not confirmatory)",
        "rule": "design_docs/v4_world_class/M28_OUT_OF_SAMPLE.md",
        "run_stamp": _stamp(),
        "corpus": {
            "files": [path.relative_to(m25.REPO).as_posix() for path in m25.corpus_files(m25.REPO)],
            "chars": sum(len(chunk.text) for chunk in chunks),
            "chunks": len(chunks),
            "records": len(records),
            "sha256": fingerprint,
            "excluded": list(m25.CORPUS_EXCLUDE),
        },
        "dataset_check": "pass",
        "reader": {
            "model": getattr(answerer, "model", "stub"),
            "num_ctx": getattr(answerer, "num_ctx", None),
            "instruction": m25.GROUNDING_INSTRUCTION,
            "instruction_sha256": _sha(m25.GROUNDING_INSTRUCTION),
            "repeats": repeats,
            "max_tokens": getattr(answerer, "max_tokens", None),
            "stop": getattr(answerer, "stop", None),
        },
        "questions_sha256": m25.questions_fingerprint(selected),
        "contexts": {},
        "answers": [],
    }

    started = time.perf_counter()
    for index, question in enumerate(selected, start=1):
        compiled = compiler.compile(question.text, records)
        context = compiled.context_text
        payload["contexts"][question.qid] = {
            "text": context,
            "sha256": _sha(context),
            "words": len(context.split()),
            "sources": sorted({chunk.path for chunk in chunks if chunk.text[:60] in context})[:3],
        }
        for repeat in range(1, repeats + 1):
            answer = answerer.answer(question.text, context)
            text = answer.text
            v4 = m26.classify_v4(question, text)
            presence = audit_answer(text, context, question=question.text)
            attribution = audit_answer(
                text,
                context,
                question=question.text,
                attribution=True,
            )
            payload["answers"].append(
                {
                    "qid": question.qid,
                    "kind": question.kind,
                    "repeat": repeat,
                    "question": question.text,
                    "answer": text,
                    "v4": v4,
                    "presence": {
                        "verdict": presence.verdict,
                        "citations": list(presence.citations),
                        "uncited_spans": list(presence.uncited_spans),
                        "unsupported_values": list(presence.unsupported_values),
                    },
                    "attribution": {
                        "verdict": attribution.verdict,
                        "citations": list(attribution.citations),
                        "uncited_spans": list(attribution.uncited_spans),
                        "unsupported_values": list(attribution.unsupported_values),
                    },
                    "tokens": {
                        "prompt": getattr(answer, "prompt_tokens", None),
                        "completion": getattr(answer, "completion_tokens", None),
                    },
                }
            )
        log(
            f"  {index:2d}/{len(selected)} {question.qid:4s} "
            f"repeats={repeats} v4={v4} {question.text[:44]}"
        )

    presence_rows = [dict(row, verdict=row["presence"]["verdict"]) for row in payload["answers"]]
    attribution_rows = [
        dict(row, verdict=row["attribution"]["verdict"]) for row in payload["answers"]
    ]
    presence_counts = m27.counts(presence_rows, "verdict")
    attribution_counts = m27.counts(attribution_rows, "verdict")
    decision = m27.decide(presence_counts, attribution_counts)

    per_question: dict[str, dict[str, int]] = {}
    for question in selected:
        answers = [row["answer"] for row in payload["answers"] if row["qid"] == question.qid]
        labels = [row["v4"] for row in payload["answers"] if row["qid"] == question.qid]
        per_question[question.qid] = {
            "distinct_answers": len(set(answers)),
            "distinct_v4": len(set(labels)),
        }

    payload["presence"] = {
        "counts": presence_counts,
        "table": m27.summarise(presence_rows, "verdict"),
    }
    payload["attribution"] = {
        "counts": attribution_counts,
        "table": m27.summarise(attribution_rows, "verdict"),
    }
    payload["decision"] = decision
    payload["repeat_consistency"] = {
        "questions": len(selected),
        "answers": len(payload["answers"]),
        "all_identical_answers": sum(
            1 for item in per_question.values() if item["distinct_answers"] == 1
        ),
        "all_identical_v4": sum(1 for item in per_question.values() if item["distinct_v4"] == 1),
        "per_question": per_question,
    }
    payload["elapsed_seconds"] = round(time.perf_counter() - started, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--expect-sha256", default=CORPUS_SHA256)
    args = parser.parse_args(argv)

    chunks = m25.load_corpus(m25.REPO)
    if args.check_only:
        problems = verify_corpus(chunks)
        if problems:
            print("check failed:")
            for problem in problems:
                print("  " + problem)
            return 1
        print(
            f"check passed: {len(m25.ANSWERABLE)} answerable, {len(m25.UNANSWERABLE)} unanswerable"
        )
        print(
            f"corpus: {len(m25.corpus_files(m25.REPO))} files, {len(chunks)} chunks, "
            f"{sum(len(chunk.text) for chunk in chunks)} characters"
        )
        print(f"corpus sha256: {m25.corpus_fingerprint(chunks)}")
        print(f"repeats planned: {args.repeats} x {len(m25.QUESTIONS)} questions")
        return 0

    actual = m25.corpus_fingerprint(chunks)
    if args.expect_sha256 and actual != args.expect_sha256:
        print("corpus drift: refusing to run")
        print(f"  expected {args.expect_sha256}")
        print(f"  actual   {actual}")
        return 2

    payload = run(
        out_path=Path(args.out),
        repeats=args.repeats,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(f"written: {args.out}")
    for name in ("presence", "attribution"):
        print(f"== {name} ==")
        for key, value in payload[name]["counts"].items():
            print(f"  {key:22s} {value}")
    print(
        "repeat consistency: "
        f"{payload['repeat_consistency']['all_identical_answers']}/"
        f"{payload['repeat_consistency']['questions']} questions with identical answers"
    )
    print(f"decision: {payload['decision']['decision']} -- {payload['decision']['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
