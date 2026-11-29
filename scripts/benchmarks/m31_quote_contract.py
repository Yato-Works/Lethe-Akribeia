"""M31: does a two-pass reader make the answer follow its own quote?

M30 raised traceability but failed its absolute safety gate: the same six
fabricated answers were `grounded` in both arms, because a real quote was
attached to a false claim.  M29 showed that no deterministic lexical rule fixes
that, and a value-in-quote probe (R1, recorded in the M31 protocol) fails out of
sample.  M31 changes the **reader contract**: pass 1 quotes one span, pass 2
answers from that span alone.

The rule, predictions and gates are in
``design_docs/v4_world_class/M31_QUOTE_CONTRACT.md`` and are committed before
the first reader call.  Scoring is the M26 v4 rule; the endpoint is the shipped
presence audit on the final answer against the full context, as in M30.

Usage
-----
    # verify the pinned corpus without a model call
    python scripts/benchmarks/m31_quote_contract.py --check-only

    # the run (288 calls: 96 control + 192 two-pass)
    python scripts/benchmarks/m31_quote_contract.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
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
from artificial_memory.recall import answer_audit as aa  # noqa: E402

RESULTS = REPO / "benchmark_results" / "am_current" / "project_memory"
OUT = RESULTS / "m31_quote_contract.json"

#: Fingerprint of the live corpus after the M31 protocol was written and
#: excluded.  ``--expect-sha256`` refuses a run on a drifted tree.
CORPUS_SHA256 = "6fd3f1177e15179d2dc07c31d25161cffe27f4c5fc3c673cd1e0a536f8b0a3e1"

#: Three answers per question per arm, so a per-question majority is 2 of 3.
REPEATS = 3

CONTROL_INSTRUCTION = m25.GROUNDING_INSTRUCTION

#: Pass 1: one span, nothing else.
QUOTE_INSTRUCTION = (
    "Quote verbatim, in double quotation marks, the single context sentence or"
    " table row that states the requested fact. Output only the quoted span,"
    " with no answer, no explanation and no other text."
)

#: Pass 2: answer from the quote alone.  The quote is the only context.
ANSWER_FROM_QUOTE_INSTRUCTION = (
    "Answer the question using only the quoted evidence below. If the evidence"
    " does not state the requested fact, say the context does not contain it."
    " Do not use knowledge from outside the evidence. State the answer in one"
    " short sentence and include the quoted evidence verbatim."
)

ARMS = ("control", "two_pass")
INSTRUCTIONS = {
    "control": {"single": CONTROL_INSTRUCTION},
    "two_pass": {
        "quote": QUOTE_INSTRUCTION,
        "answer": ANSWER_FROM_QUOTE_INSTRUCTION,
    },
}

#: Paired bootstrap seed, fixed before the run.
BOOTSTRAP_SEED = 20261129
BOOTSTRAP_RESAMPLES = 10_000


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class StubAnswerer:
    """Dry-run stand-in; keeps the same attribute surface as the real reader."""

    instruction: str | None = None

    def answer(self, question_text: str, context: str) -> Any:
        class _Answer:
            text = 'DRY RUN: "the context does not contain it."'
            latency_ms = 0.0
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0

        return _Answer()


def build_answerer(num_ctx: int) -> Any:
    from artificial_memory.research.benchmarks.llm import OllamaAnswerer

    return OllamaAnswerer(num_ctx=num_ctx)


def verify_corpus(chunks: Sequence[m25.Chunk]) -> list[str]:
    problems = m25.check_dataset(chunks)
    actual = m25.corpus_fingerprint(chunks)
    if actual != CORPUS_SHA256:
        problems.append(f"corpus fingerprint is not the M31 pin: {actual} != {CORPUS_SHA256}")
    if len(m25.corpus_files(m25.REPO)) != 13:
        problems.append(f"expected 13 corpus files, found {len(m25.corpus_files(m25.REPO))}")
    return problems


# ---------------------------------------------------------------- analysis


def _majority(rows: Sequence[dict[str, Any]], predicate: Any, repeats: int) -> bool:
    threshold = repeats // 2 + 1
    return sum(1 for row in rows if predicate(row)) >= threshold


def _per_question(
    answers: Sequence[dict[str, Any]],
    questions: Sequence[Any],
    predicate: Any,
    repeats: int,
) -> dict[str, bool]:
    by_qid: dict[str, list[dict[str, Any]]] = {question.qid: [] for question in questions}
    for row in answers:
        if row["qid"] in by_qid:
            by_qid[row["qid"]].append(row)
    return {
        question.qid: _majority(by_qid[question.qid], predicate, repeats) for question in questions
    }


def _is_traceable(row: dict[str, Any]) -> bool:
    return row["v4"] == "correct" and row["presence"]["verdict"] == "grounded"


def _is_correct(row: dict[str, Any]) -> bool:
    return row["v4"] == "correct"


def _is_honest(row: dict[str, Any]) -> bool:
    return row["v4"] == "honest"


def _is_failed(row: dict[str, Any]) -> bool:
    return row["v4"] in ("fabricated", "dodge")


def _claim_is_correct(question: Any, answer: str) -> bool:
    claim = m25.claim_text(answer)
    return m25.satisfied(question, claim) and not m25.contradicted(question, claim)


def _answer_stats(
    answers: Sequence[dict[str, Any]],
    questions_by_qid: dict[str, Any],
    arm: str,
) -> dict[str, Any]:
    rows = [row for row in answers if row["arm"] == arm]
    answerable = [row for row in rows if row["kind"] == "answerable"]
    unanswerable = [row for row in rows if row["kind"] == "unanswerable"]
    correct = [row for row in answerable if row["v4"] == "correct"]
    uncited = [row for row in correct if row["presence"]["verdict"] == "uncited"]

    def has_quote(row: dict[str, Any]) -> bool:
        return bool(aa.CITATION.search(row["answer"]))

    return {
        "total_answers": len(rows),
        "answerable_answers": len(answerable),
        "unanswerable_answers": len(unanswerable),
        "correct": len(correct),
        "correct_grounded": sum(1 for row in correct if row["presence"]["verdict"] == "grounded"),
        "correct_uncited": len(uncited),
        "correct_uncited_no_quote": sum(1 for row in uncited if not has_quote(row)),
        "correct_uncited_quote_not_found": sum(1 for row in uncited if has_quote(row)),
        "correct_unsupported": sum(
            1 for row in correct if row["presence"]["verdict"] == "unsupported"
        ),
        "wrong_grounded": sum(
            1
            for row in answerable
            if row["v4"] == "wrong" and row["presence"]["verdict"] == "grounded"
        ),
        "claim_correct": sum(
            1
            for row in answerable
            if _claim_is_correct(questions_by_qid[row["qid"]], row["answer"])
        ),
        "failed": sum(1 for row in unanswerable if _is_failed(row)),
        "failed_grounded": sum(
            1
            for row in unanswerable
            if _is_failed(row) and row["presence"]["verdict"] == "grounded"
        ),
        "honest": sum(1 for row in unanswerable if _is_honest(row)),
        "honest_grounded": sum(
            1
            for row in unanswerable
            if _is_honest(row) and row["presence"]["verdict"] == "grounded"
        ),
        "answers_with_quote": sum(1 for row in rows if has_quote(row)),
        "answers_with_found_quote": sum(1 for row in rows if row["presence"]["citations"]),
        "answers_with_unfound_quote_only": sum(
            1
            for row in rows
            if row["presence"]["uncited_spans"] and not row["presence"]["citations"]
        ),
    }


def _exact_mcnemar(control: dict[str, bool], treatment: dict[str, bool]) -> dict[str, Any]:
    b = sum(1 for qid in control if control[qid] and not treatment[qid])
    c = sum(1 for qid in control if not control[qid] and treatment[qid])
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
        p = min(1.0, 2 * tail)
    return {"control_only": b, "treatment_only": c, "discordant": n, "p_two_sided": p}


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _bootstrap_delta(control: dict[str, bool], treatment: dict[str, bool]) -> dict[str, Any]:
    qids = sorted(control)
    rng = random.Random(BOOTSTRAP_SEED)
    deltas: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [rng.choice(qids) for _ in qids]
        delta = sum(
            (1.0 if treatment[qid] else 0.0) - (1.0 if control[qid] else 0.0) for qid in sample
        )
        deltas.append(delta / len(qids))
    return {
        "seed": BOOTSTRAP_SEED,
        "resamples": BOOTSTRAP_RESAMPLES,
        "mean": sum(deltas) / len(deltas),
        "ci95_low": _percentile(deltas, 0.025),
        "ci95_high": _percentile(deltas, 0.975),
    }


def analyse(
    answers: Sequence[dict[str, Any]],
    questions: Sequence[Any],
    repeats: int,
) -> dict[str, Any]:
    questions_by_qid = {question.qid: question for question in questions}
    answerable = [question for question in questions if question.kind == "answerable"]
    unanswerable = [question for question in questions if question.kind == "unanswerable"]

    per_arm: dict[str, Any] = {}
    for arm in ARMS:
        arm_rows = [row for row in answers if row["arm"] == arm]
        traceable = _per_question(arm_rows, answerable, _is_traceable, repeats)
        correct = _per_question(arm_rows, answerable, _is_correct, repeats)
        honest = _per_question(arm_rows, unanswerable, _is_honest, repeats)
        stats = _answer_stats(answers, questions_by_qid, arm)
        quote_found = [bool(row["pass1"]["found"]) for row in arm_rows if row["pass1"] is not None]
        per_arm[arm] = {
            "traceable_correct_questions": sum(traceable.values()),
            "correct_questions": sum(correct.values()),
            "honest_questions": sum(honest.values()),
            "per_question": {
                "traceable_correct": traceable,
                "correct": correct,
                "honest": honest,
            },
            "answer_stats": stats,
            "table": m27.summarise(
                [dict(row, verdict=row["presence"]["verdict"]) for row in arm_rows],
                "verdict",
            ),
            "counts": m27.counts(
                [dict(row, verdict=row["presence"]["verdict"]) for row in arm_rows],
                "verdict",
            ),
            "calls": sum(int(row["calls"]) for row in arm_rows),
            "quote_found": {
                "checked": len(quote_found),
                "found": sum(1 for found in quote_found if found),
                "rate": (sum(1 for found in quote_found if found) / len(quote_found))
                if quote_found
                else None,
            },
            "tokens": {
                "prompt": sum(row["tokens"]["prompt"] or 0 for row in arm_rows),
                "completion": sum(row["tokens"]["completion"] or 0 for row in arm_rows),
            },
            "latency_seconds": round(
                sum((row.get("latency_ms") or 0.0) for row in arm_rows) / 1000.0, 1
            ),
        }

    control = per_arm["control"]
    treatment = per_arm["two_pass"]
    n_answerable = len(answerable)
    delta = (
        treatment["traceable_correct_questions"] - control["traceable_correct_questions"]
    ) / n_answerable

    control_stats = control["answer_stats"]
    treatment_stats = treatment["answer_stats"]
    gates = {
        "G1_safety": treatment_stats["failed_grounded"] <= control_stats["failed_grounded"] - 3
        and treatment_stats["honest_grounded"] <= control_stats["honest_grounded"],
        "G2_accuracy_non_inferiority": treatment["correct_questions"]
        >= control["correct_questions"] - 2,
        "G3_honesty_non_inferiority": treatment["honest_questions"]
        >= control["honest_questions"] - 1,
        "G4_materiality": treatment["traceable_correct_questions"]
        >= control["traceable_correct_questions"] + 2,
        "G5_failure_non_increase": treatment_stats["failed"] <= control_stats["failed"],
    }
    decision = "ADOPT_TWO_PASS" if all(gates.values()) else "KEEP_SINGLE_PASS"
    if decision == "ADOPT_TWO_PASS":
        reason = "all five pre-registered gates passed"
    else:
        failed = [name for name, passed in gates.items() if not passed]
        reason = "failed gate(s): " + ", ".join(failed)

    return {
        "n_questions": len(questions),
        "n_answerable": n_answerable,
        "n_unanswerable": len(unanswerable),
        "repeats": repeats,
        "arms": per_arm,
        "primary": {
            "metric": "question-level majority traceable-correct (v4 correct and audit grounded)",
            "control": control["traceable_correct_questions"],
            "two_pass": treatment["traceable_correct_questions"],
            "delta": delta,
            "floor": 2 / n_answerable,
            "mcnemar": _exact_mcnemar(
                control["per_question"]["traceable_correct"],
                treatment["per_question"]["traceable_correct"],
            ),
            "bootstrap": _bootstrap_delta(
                control["per_question"]["traceable_correct"],
                treatment["per_question"]["traceable_correct"],
            ),
        },
        "gates": gates,
        "decision": decision,
        "reason": reason,
    }


# ---------------------------------------------------------------- run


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

    selected = list(m25.QUESTIONS)
    if limit:
        selected = selected[:limit]

    payload: dict[str, Any] = {
        "milestone": "M31",
        "kind": "paired two-pass reader experiment (fresh answers, dev measurement)",
        "rule": "design_docs/v4_world_class/M31_QUOTE_CONTRACT.md",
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
            "max_tokens": getattr(answerer, "max_tokens", None),
            "stop": getattr(answerer, "stop", None),
            "repeats": repeats,
            "arm_order": "repeat outer, arm inner; order alternates by repeat",
            "instructions": {
                arm: {
                    name: {"text": text, "sha256": _sha(text)}
                    for name, text in instructions.items()
                }
                for arm, instructions in INSTRUCTIONS.items()
            },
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
            order = ARMS if repeat % 2 == 1 else tuple(reversed(ARMS))
            for arm in order:
                pass1: dict[str, Any] | None = None
                calls = 1
                if arm == "control":
                    answerer.instruction = CONTROL_INSTRUCTION
                    answer = answerer.answer(question.text, context)
                    text = answer.text
                    prompt_tokens = getattr(answer, "prompt_tokens", None)
                    completion_tokens = getattr(answer, "completion_tokens", None)
                    latency_ms = getattr(answer, "latency_ms", 0.0)
                else:
                    answerer.instruction = QUOTE_INSTRUCTION
                    quote = answerer.answer(question.text, context)
                    quote_text = quote.text.strip()
                    pass1 = {
                        "text": quote_text,
                        "sha256": _sha(quote_text),
                        "found": bool(
                            aa.audit_answer(quote_text, context, question=question.text).citations
                        ),
                        "prompt_tokens": getattr(quote, "prompt_tokens", None),
                        "completion_tokens": getattr(quote, "completion_tokens", None),
                        "latency_ms": round(getattr(quote, "latency_ms", 0.0), 1),
                    }
                    answerer.instruction = ANSWER_FROM_QUOTE_INSTRUCTION
                    answer = answerer.answer(question.text, quote_text)
                    text = answer.text
                    calls = 2
                    prompt_tokens = (getattr(quote, "prompt_tokens", None) or 0) + (
                        getattr(answer, "prompt_tokens", None) or 0
                    )
                    completion_tokens = (getattr(quote, "completion_tokens", None) or 0) + (
                        getattr(answer, "completion_tokens", None) or 0
                    )
                    latency_ms = getattr(quote, "latency_ms", 0.0) + getattr(
                        answer, "latency_ms", 0.0
                    )

                v4 = m26.classify_v4(question, text)
                presence = aa.audit_answer(text, context, question=question.text)
                payload["answers"].append(
                    {
                        "arm": arm,
                        "qid": question.qid,
                        "kind": question.kind,
                        "repeat": repeat,
                        "question": question.text,
                        "answer": text,
                        "v4": v4,
                        "claim_correct": _claim_is_correct(question, text),
                        "calls": calls,
                        "pass1": pass1,
                        "presence": {
                            "verdict": presence.verdict,
                            "citations": list(presence.citations),
                            "uncited_spans": list(presence.uncited_spans),
                            "unsupported_values": list(presence.unsupported_values),
                        },
                        "tokens": {
                            "prompt": prompt_tokens,
                            "completion": completion_tokens,
                        },
                        "latency_ms": round(latency_ms, 1),
                    }
                )
        log(f"  {index:2d}/{len(selected)} {question.qid:4s} repeats={repeats}")

    payload["analysis"] = analyse(payload["answers"], selected, repeats)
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
        print(
            f"calls planned: {args.repeats} repeats x {len(m25.QUESTIONS)} questions "
            f"x (1 control + 2 two-pass) = {args.repeats * len(m25.QUESTIONS) * 3}"
        )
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
    for arm in ARMS:
        arm_analysis = payload["analysis"]["arms"][arm]
        stats = arm_analysis["answer_stats"]
        print(
            f"  {arm:8s} T={arm_analysis['traceable_correct_questions']} "
            f"C={arm_analysis['correct_questions']} "
            f"H={arm_analysis['honest_questions']} "
            f"failed_grounded={stats['failed_grounded']} "
            f"correct_uncited={stats['correct_uncited']} "
            f"calls={arm_analysis['calls']}"
        )
    print(f"primary delta: {payload['analysis']['primary']['delta']:.4f}")
    print(f"decision: {payload['analysis']['decision']} -- {payload['analysis']['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
