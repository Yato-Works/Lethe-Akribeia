"""Integrity-gate note fix A/B/C.

Protocol: ``design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md``.

Arms
----
A  the compiled context as shipped (note present, unchanged)
B  the same context with only the warning line removed
C  the gate rewritten per the protocol (subject-gated, accurate `others`,
   no refusal string)

Usage
-----
    python scripts/benchmarks/gate_note_fix_ab.py --dry-run
    python scripts/benchmarks/gate_note_fix_ab.py --run
    python scripts/benchmarks/gate_note_fix_ab.py --reuse <artifact.json>

``--dry-run`` makes zero model calls: it recompiles the 111 firing questions,
validates that the arms differ only in the note line, and writes a small
context-validation artifact.  ``--run`` then performs 3 arms x 3 repeats x 111
questions = 999 reader calls.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

from eval_locomo_full import (  # noqa: E402
    build_reader_prompt,
    canonical_refusal,
    is_refusal,
    score_question,
)
from artificial_memory.research.benchmarks.external.locomo_adapter import (  # noqa: E402
    LoCoMoAdapter,
)
from artificial_memory.research.benchmarks.llm import OllamaAnswerer  # noqa: E402
from artificial_memory_gen.recall.proposition_integrity_gate import (  # noqa: E402
    IntegrityDecision,
    PropositionIntegrityGate,
)

CENSUS = ROOT / "benchmark_results" / "audit_gate_note" / "20261202_note_census.json"
DATASET = ROOT / "datasets" / "external" / "locomo10.json"
OUT_DIR = ROOT / "benchmark_results" / "audit_gate_note"
NOTE_RE = re.compile(r"^\[Proposition Integrity Warning:[^\n]*\]\n", re.M)

_ORIG_CHECK = PropositionIntegrityGate.check
_KINSHIP_PAIRS = [
    ("grandpa", "grandma"),
    ("brother", "sister"),
    ("father", "mother"),
    ("husband", "wife"),
]


def _check_c(plan, propositions) -> IntegrityDecision:
    """Arm C gate, exactly as declared in the protocol (section 3.1)."""
    q_lower = plan.raw_query.lower()

    if not plan.target_entities:
        return IntegrityDecision(is_valid=True, subject_matched=True, predicate_matched=True)

    query_subject = plan.target_entities[0]
    evidence_text = " ".join(p.raw_text for p in propositions).lower()

    for k1, k2 in _KINSHIP_PAIRS:
        if k1 in q_lower and k2 in evidence_text and k1 not in evidence_text:
            return IntegrityDecision(
                is_valid=False,
                subject_matched=False,
                predicate_matched=False,
                grounding_note=(
                    f"[Proposition Integrity Warning: The conversation mentions {k2}, "
                    f"but does NOT mention {k1}.]"
                ),
                recommended_abstention=True,
            )

    if query_subject and propositions:
        subject_is_evidence_subject = any(
            query_subject.strip().lower() == p.subject.strip().lower()
            for p in propositions
            if p.subject.strip()
        )
        if subject_is_evidence_subject:
            q_words = set(re.findall(r"[a-z]{4,}", q_lower))
            obj_terms = {
                w
                for p in propositions
                for w in re.findall(r"[a-z]{4,}", str(p.object).lower())
                if w in q_words
            }
            if obj_terms:
                binders = [
                    p
                    for p in propositions
                    if any(w in str(p.object).lower() for w in obj_terms)
                ]
                affirms_subject = any(
                    query_subject in p.subject.lower() for p in binders
                )
                if not affirms_subject:
                    others = sorted(
                        {
                            p.subject.strip()
                            for p in binders
                            if p.subject.strip()
                            and query_subject not in p.subject.lower()
                        }
                    )
                    if others:
                        return IntegrityDecision(
                            is_valid=False,
                            subject_matched=False,
                            predicate_matched=False,
                            grounding_note=(
                                "[Proposition Integrity Warning: The evidence attributes "
                                f"this to {', '.join(others[:2])}, but the query asks about "
                                f"{query_subject}.]"
                            ),
                            recommended_abstention=True,
                        )

    return IntegrityDecision(is_valid=True, subject_matched=True, predicate_matched=True)


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def _majority(results: list[dict], arm: str) -> bool:
    vals = [x["correct"] for x in results if x["arm"] == arm]
    return sum(vals) > len(vals) / 2


def _load_population() -> tuple[list[dict], dict[str, int]]:
    census = json.loads(CENSUS.read_text(encoding="utf-8"))
    firing = [r for r in census["rows"] if r["note_kind"]]
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    sample_to_idx = {c.get("sample_id"): i for i, c in enumerate(dataset)}
    firing.sort(
        key=lambda r: (
            sample_to_idx[r["question_id"].rsplit("-qa-", 1)[0]],
            int(r["question_id"].rsplit("-qa-", 1)[1]),
        )
    )
    return firing, sample_to_idx


def _build_contexts(adapter: LoCoMoAdapter, sample_to_idx: dict[str, int], firing: list[dict]):
    conv_cache: dict[int, tuple] = {}
    captured: dict = {}

    def conv_for(ci: int):
        if ci not in conv_cache:
            conv_cache[ci] = adapter.load_conversation(ci)
        return conv_cache[ci]

    def recording_check(self, plan, propositions):  # noqa: ANN001
        captured["plan"] = plan
        captured["props"] = list(propositions)
        return _ORIG_CHECK(self, plan, propositions)

    rows = []
    for row in firing:
        qid = row["question_id"]
        sample, qa_s = qid.rsplit("-qa-", 1)
        ci = sample_to_idx[sample]
        _turns, questions, records = conv_for(ci)
        q = questions[int(qa_s)]

        # One compile per question: the compiler is not deterministic across
        # repeated compiles, so A, B and C must be derived from the same text.
        captured.clear()
        PropositionIntegrityGate.check = recording_check
        try:
            pcc_a = adapter.compiler.compile(q.question, records)
        finally:
            PropositionIntegrityGate.check = _ORIG_CHECK
        ctx_a = pcc_a.context_text
        match = NOTE_RE.search(ctx_a)
        if not match:
            rows.append(
                {
                    "question_id": qid,
                    "category": q.category,
                    "question": q.question,
                    "gold": q.ground_truth,
                    "note_kind": row["note_kind"],
                    "skipped": "arm A did not fire on recompile",
                }
            )
            continue

        ctx_b = NOTE_RE.sub("", ctx_a, count=1)
        if NOTE_RE.search(ctx_b) or len(ctx_a) - len(ctx_b) != len(match.group(0)):
            raise AssertionError(f"{qid}: note removal is not unique")

        plan, props = captured["plan"], captured["props"]
        decision_c = _check_c(plan, props)
        c_note_text = decision_c.grounding_note
        ctx_c = ctx_a.replace(
            match.group(0), (c_note_text + "\n") if c_note_text else "", 1
        )
        c_note = NOTE_RE.search(ctx_c)
        # The gate only edits the first line, so removing C's note must give B.
        if NOTE_RE.sub("", ctx_c, count=1) != ctx_b:
            raise AssertionError(f"{qid}: arm C changed more than the note line")
        subject_match = re.search(r"query asks about ([^.]+)\.", match.group(0))
        query_subject = subject_match.group(1).strip() if subject_match else None
        if c_note:
            note_text = c_note.group(0)
            if "correct answer" in note_text.lower():
                raise AssertionError(f"{qid}: arm C still contains a refusal string")
            if "attributes this to" in note_text:
                listed = note_text.split("attributes this to ", 1)[1].split(
                    ", but the query asks", 1
                )[0]
                if query_subject and query_subject.lower() in listed.lower():
                    raise AssertionError(f"{qid}: arm C lists the query subject in 'others'")

        rows.append(
            {
                "question_id": qid,
                "category": q.category,
                "question": q.question,
                "gold": q.ground_truth,
                "note_kind": row["note_kind"],
                "note_a": match.group(0),
                "note_c": c_note.group(0) if c_note else None,
                "c_fires": c_note is not None,
                "contexts": {"A": ctx_a, "B": ctx_b, "C": ctx_c},
            }
        )
    return rows


def _dry_run() -> None:
    firing, sample_to_idx = _load_population()
    adapter = LoCoMoAdapter()
    rows = _build_contexts(adapter, sample_to_idx, firing)
    measured = [r for r in rows if "contexts" in r]
    skipped = [r for r in rows if "contexts" not in r]
    fired = sum(1 for r in measured if r["c_fires"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_DIR / f"{stamp}_gate_note_fix_contexts.json"
    out.write_text(
        json.dumps(
            {
                "protocol": "design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md",
                "population": len(firing),
                "measured": len(measured),
                "skipped": len(skipped),
                "c_fires": fired,
                "c_suppressed": len(measured) - fired,
                "rows": [
                    {k: r[k] for k in ("question_id", "category", "note_kind", "note_a", "note_c", "c_fires")}
                    for r in measured
                ],
                "skipped_rows": skipped,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"population {len(firing)}; measured {len(measured)}; skipped {len(skipped)}; "
        f"C fires {fired}; C suppresses {len(measured) - fired}"
    )
    print(f"wrote {out}")


def _run() -> None:
    firing, sample_to_idx = _load_population()
    adapter = LoCoMoAdapter()
    all_rows = _build_contexts(adapter, sample_to_idx, firing)
    rows = [r for r in all_rows if "contexts" in r]
    answerer = OllamaAnswerer(num_ctx=8192)

    started = time.perf_counter()
    for n, row in enumerate(rows, 1):
        qdict = {"question": row["question"], "answer": row["gold"], "category": row["category"]}
        results = []
        for rep in range(1, 4):
            for arm in ("A", "B", "C"):
                prompt = build_reader_prompt(
                    row["question"],
                    row["contexts"][arm],
                    enum_contract="off",
                    no_abstain=False,
                    prompt_style="concise",
                    anchor_mode="off",
                )
                raw = answerer.answer(row["question"], prompt).text.strip()
                if raw.endswith(".") and len(raw.split()) <= 2:
                    raw = raw[:-1].strip()
                pred = canonical_refusal() if is_refusal(raw) else raw
                results.append(
                    {
                        "rep": rep,
                        "arm": arm,
                        "raw": raw,
                        "pred": pred,
                        "correct": score_question(pred, qdict),
                    }
                )
        row["results"] = results
        row.pop("contexts")
        if n % 5 == 0 or n == len(rows):
            elapsed = time.perf_counter() - started
            eta = elapsed / n * (len(rows) - n) / 60
            print(f"{n}/{len(rows)} {elapsed:.0f}s ETA {eta:.1f}min", flush=True)

    _write_report(all_rows, elapsed=time.perf_counter() - started)


def _write_report(rows: list[dict], elapsed: float, write: bool = True) -> None:
    skipped = [r for r in rows if "results" not in r]
    rows = [r for r in rows if "results" in r]
    arms = ("A", "B", "C")
    counts = {
        arm: sum(1 for r in rows if _majority(r["results"], arm)) for arm in arms
    }
    by_category: dict[str, dict] = {}
    for r in rows:
        cat = str(r["category"])
        d = by_category.setdefault(
            cat, {"n": 0, **{f"{a}_majority_correct": 0 for a in arms}}
        )
        d["n"] += 1
        for arm in arms:
            d[f"{arm}_majority_correct"] += int(_majority(r["results"], arm))

    pair_stats = {}
    for x, y in (("A", "B"), ("A", "C"), ("B", "C")):
        x_only = y_only = both = neither = 0
        for r in rows:
            xr = {e["rep"]: e["correct"] for e in r["results"] if e["arm"] == x}
            yr = {e["rep"]: e["correct"] for e in r["results"] if e["arm"] == y}
            for rep in xr:
                if xr[rep] and yr[rep]:
                    both += 1
                elif xr[rep]:
                    x_only += 1
                elif yr[rep]:
                    y_only += 1
                else:
                    neither += 1
        pair_stats[f"{x}_vs_{y}"] = {
            "both_correct": both,
            f"{x}_only": x_only,
            f"{y}_only": y_only,
            "neither": neither,
            "mcnemar_exact_two_sided_p": _mcnemar_exact(x_only, y_only),
        }

    discordant = {}
    for x, y in (("A", "B"), ("A", "C"), ("B", "C")):
        items = []
        for r in rows:
            mx, my = _majority(r["results"], x), _majority(r["results"], y)
            if mx != my:
                items.append(
                    {
                        "question_id": r["question_id"],
                        "category": r["category"],
                        "note_kind": r["note_kind"],
                        x: mx,
                        y: my,
                        "note_a": r["note_a"],
                        "note_c": r["note_c"],
                        "gold": r["gold"],
                        "raw": {
                            arm: [e["raw"] for e in r["results"] if e["arm"] == arm]
                            for arm in arms
                        },
                    }
                )
        discordant[f"{x}_vs_{y}"] = items

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUT_DIR / f"{stamp}_gate_note_fix_ab.json"
    artifact = {
        "protocol": "design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md",
        "date": "2026-12-02",
        "path": "locomo_adapter -> MinimumSufficientContextCompiler.compile",
        "population": len(rows),
        "skipped": len(skipped),
        "skipped_rows": skipped,
        "reader": {
            "model": "qwen2.5:7b-instruct",
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": 8192,
            "repeats_per_arm": 3,
            "prompt": "build_reader_prompt(..., enum_contract='off', prompt_style='concise', anchor_mode='off')",
            "scorer": "eval_locomo_full.score_question after is_refusal -> canonical_refusal",
        },
        "elapsed_seconds": round(elapsed, 1),
        "calls": len(rows) * 9,
        "majority_correct": counts,
        "by_category": by_category,
        "paired": pair_stats,
        "discordant_majority": discordant,
        "rows": rows,
    }
    if write:
        out.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out}")
    print("majority-correct:", json.dumps(counts))
    print("paired:", json.dumps(pair_stats, indent=2))


def _reuse(path: str) -> None:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = artifact["rows"]
    _write_report(rows, elapsed=float(artifact.get("elapsed_seconds", 0.0)), write=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="validate contexts, zero model calls")
    group.add_argument("--run", action="store_true", help="run the 999 reader calls")
    group.add_argument("--reuse", metavar="ARTIFACT", help="re-report an existing artifact")
    args = parser.parse_args()
    if args.dry_run:
        _dry_run()
    elif args.run:
        _run()
    else:
        _reuse(args.reuse)


if __name__ == "__main__":
    main()
