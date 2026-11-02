"""Paired A/B of temporal-anchor presentation on LoCoMo category 2.

The measurement this script answers
-----------------------------------
The README's three-layer decomposition shows the biggest single loss is not
retrieval but the reader: on category 2 (temporal), oracle recall is 81.62%
while the reader answers only 56.87% of those hits.  The published hypothesis is
that a 7B reader cannot do calendar arithmetic reliably, so it echoes
"yesterday" when the gold answer is an absolute date.

Two treatments are compared against the measured default prompt:

    off     the compiler's context, unchanged (the measured configuration)
    header  the same context plus a session-date block telling the reader to
            resolve relative expressions itself  (more instruction)
    inline  the same context with the arithmetic already done: each relative
            phrase is followed by its deterministically resolved date
            (computation removed from the reader's job)

`header` exists to separate "the reader was told more" from "the reader was
asked to compute less".  If only `inline` moves, the mechanism is the
computation; if both move, it is the instruction.

Every call is the same frozen reader (temperature 0, seed 42) on the same
questions, so the comparison is paired and the McNemar test in
`artificial_memory.compiler.eval.stat_test` applies.

Usage
-----
    python scripts/benchmarks/anchor_ab.py --n 12 --dry-run
    python scripts/benchmarks/anchor_ab.py --n 12
    python scripts/benchmarks/anchor_ab.py --n 24 --arms off,inline
    python scripts/benchmarks/anchor_ab.py --n 24 --category 2 --reuse

`--reuse` reads a previous run directory instead of calling the reader, which
makes the reporting path testable without a model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

EVAL = REPO / "scripts" / "benchmarks" / "eval_locomo_full.py"
DEFAULT_DATA = REPO / "datasets" / "external" / "locomo10.json"
OUT_ROOT = REPO / "benchmark_results" / "anchor_ab"

#: conv-48 (index 7) is the strict clean holdout. Nothing in this harness may
#: touch it: a treatment tuned on the holdout is not a treatment.
HOLDOUT_CONV_IDX = 7

FROZEN_MODEL = "qwen2.5:7b-instruct"
OLLAMA_BASE_URL = "http://localhost:11434"

CAT_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


# ------------------------------------------------------------------- selection
def select_cases(data_path: Path, n: int, category: int) -> list[dict]:
    """Round-robin over conversations so no single conversation dominates.

    Deterministic by construction: conversation order, then question order.
    conv-48 is skipped before any selection happens.
    """
    data = json.loads(data_path.read_text(encoding="utf-8"))
    pools: list[tuple[int, str, list[tuple[int, dict]]]] = []
    for conv_idx, conv in enumerate(data):
        if conv_idx == HOLDOUT_CONV_IDX:
            continue
        qs = [
            (q_idx, q)
            for q_idx, q in enumerate(conv.get("qa", []))
            if int(q.get("category") or 0) == category
        ]
        if qs:
            pools.append((conv_idx, conv.get("sample_id", f"conv-{conv_idx}"), qs))

    cases: list[dict] = []
    cursor = 0
    while len(cases) < n:
        advanced = False
        for conv_idx, conv_id, qs in pools:
            if len(cases) >= n:
                break
            if cursor < len(qs):
                q_idx, q = qs[cursor]
                cases.append({
                    "conv_idx": conv_idx,
                    "q_idx": q_idx,
                    "conversation": conv_id,
                    "category": category,
                    "question": q.get("question", ""),
                    "gold": q.get("answer", ""),
                })
                advanced = True
        if not advanced:
            break
        cursor += 1
    return cases


# ------------------------------------------------------------------- execution
def preflight(model: str, base_url: str = OLLAMA_BASE_URL) -> str | None:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as r:
            tags = json.load(r)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return f"Ollama is not reachable at {base_url} ({exc})"
    names = {m.get("name") for m in tags.get("models", []) if isinstance(m, dict)}
    if model not in names:
        return f"{model!r} is not installed (found: {', '.join(sorted(n for n in names if n))})"
    return None


def git_revision() -> str:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO),
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(REPO),
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return rev + (" (dirty)" if dirty else "")
    except Exception:
        return "unknown"


def run_arm(arm: str, cases: list[dict], data_path: Path, arm_dir: Path) -> dict:
    """Run one arm through the canonical harness and load its artifact."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = arm_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"name": f"anchor-ab-{arm}", "cases": cases},
                   ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    out_path = arm_dir / "results.json"
    cmd = [
        sys.executable, str(EVAL),
        "--data", str(data_path),
        "--manifest", str(manifest_path),
        "--out", str(out_path),
        "--anchor-mode", arm,
        # Audit surface: the exact text each reader call saw, per arm. This is
        # what makes "the treatment was actually applied" checkable after the
        # fact instead of a claim in a report.
        "--dump-prompts", str(arm_dir / "reader_inputs"),
    ]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    started = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=str(REPO), capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=env,
    )
    elapsed = time.perf_counter() - started
    (arm_dir / "run.log").write_text(
        (proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0 or not out_path.exists():
        raise SystemExit(
            f"arm {arm!r} failed (exit {proc.returncode}); see {arm_dir / 'run.log'}")
    artifact = json.loads(out_path.read_text(encoding="utf-8"))
    return {"arm": arm, "elapsed": elapsed, "artifact": artifact}


def load_arm(arm_dir: Path) -> dict:
    """Load a finished arm from disk (`--reuse`)."""
    out_path = arm_dir / "results.json"
    if not out_path.exists():
        raise SystemExit(f"no results.json in {arm_dir}")
    return {"arm": arm_dir.name, "elapsed": 0.0,
            "artifact": json.loads(out_path.read_text(encoding="utf-8"))}


# -------------------------------------------------------------------- analysis
def index_rows(artifact: dict) -> dict[str, dict]:
    return {r.get("question_id", "?"): r for r in artifact.get("results", [])}


def paired_rows(baseline: dict, treatment: dict) -> list[dict]:
    """Rows aligned on question_id; a question missing from either arm is dropped."""
    rows = []
    for qid, base in baseline.items():
        treat = treatment.get(qid)
        if treat is None:
            continue
        rows.append({
            "question_id": qid,
            "is_correct": bool(base.get("is_correct")),
            "treatment_correct": bool(treat.get("is_correct")),
            "question_type": str(base.get("category", "")),
            "prompt_tokens": int(base.get("context_tokens") or 0),
            "treatment_tokens": int(treat.get("context_tokens") or 0),
            "question": base.get("question", ""),
            "gold": base.get("ground_truth", ""),
            "predicted": base.get("predicted_answer", ""),
            "treatment_predicted": treat.get("predicted_answer", ""),
        })
    return rows


def _is_date_gold(gold: object) -> bool:
    """True when the gold answer is a date expression.

    The anchor treatment can only act where the answer depends on calendar
    arithmetic, so the experiment is reported over the whole category and over
    this pre-registered subgroup.  Anything else (a hobby, a name, a place) is
    a case where the treatment is expected to be inert.
    """
    text = str(gold or "")
    if re.search(
        r"\b(19|20)\d{2}\b|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
        text, re.I,
    ):
        return True
    return bool(re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text))


#: Interval constructions in gold answers: "the week before 21 January 2022",
#: "the Sunday before 25 May 2023", "on the weekend before March 26, 2023".
#: These are not points in time, they are ranges, and the scorer matches on the
#: construction itself. Kept separate from absolute dates because the measured
#: anchor A/B broke *only* these and moved nothing else.
_INTERVAL_GOLD = re.compile(
    r"\b(before|after|between|around|the week|the month|the day|weekend|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.I,
)


def _gold_shape(gold: object) -> str:
    """Classify a gold answer as ``interval``, ``absolute`` or ``other``."""
    text = str(gold or "")
    if _INTERVAL_GOLD.search(text):
        return "interval"
    return "absolute" if _is_date_gold(text) else "other"


def compare(baseline_arm: str, treatment_arm: str, rows: list[dict]) -> dict:
    from artificial_memory.compiler.eval.stat_test import StatisticalTester

    tester = StatisticalTester()

    def _stats(subset: list[dict]) -> dict:
        a = [1.0 if r["is_correct"] else 0.0 for r in subset]
        b = [1.0 if r["treatment_correct"] else 0.0 for r in subset]
        if not subset:
            return {"n": 0}
        mcnemar = tester.mcnemar_test([bool(x) for x in a], [bool(x) for x in b])
        ci_a = tester.bootstrap_ci(a, f"{baseline_arm}_accuracy")
        ci_b = tester.bootstrap_ci(b, f"{treatment_arm}_accuracy")
        diff = tester.bootstrap_ci_diff(b, a, "accuracy_diff")  # treatment - baseline
        return {
            "n": len(subset),
            "accuracy": {"baseline": ci_a.mean, "treatment": ci_b.mean},
            "ci": {
                "baseline": [ci_a.ci_lower, ci_a.ci_upper],
                "treatment": [ci_b.ci_lower, ci_b.ci_upper],
                "diff": [diff.ci_lower, diff.ci_upper],
            },
            "mcnemar": {
                "b_baseline_only": mcnemar.b,
                "c_treatment_only": mcnemar.c,
                "p_value": mcnemar.p_value,
                "significant": mcnemar.significant,
            },
        }

    overall = _stats(rows)
    date_rows = [r for r in rows if _is_date_gold(r["gold"])]
    other_rows = [r for r in rows if not _is_date_gold(r["gold"])]

    # Shape decomposition: the treatment can only act on the two date shapes, and
    # the measured run showed it acts on exactly one of them (and negatively).
    shapes: dict[str, dict] = {}
    for shape in ("interval", "absolute", "other"):
        subset = [r for r in rows if _gold_shape(r["gold"]) == shape]
        if subset:
            shapes[shape] = _stats(subset)

    tokens_a = [r["prompt_tokens"] for r in rows]
    tokens_b = [r["treatment_tokens"] for r in rows]
    return {
        "baseline": baseline_arm,
        "treatment": treatment_arm,
        "n": len(rows),
        "accuracy": overall["accuracy"],
        "ci": overall["ci"],
        "mcnemar": overall["mcnemar"],
        "date_gold": _stats(date_rows),
        "answer_shape": shapes,
        # The archived explicit-date rejection (`design_docs/re_engineering_sprint/
        # experiments/REJECTED_explicit_date_branch.md`) was net -30 largely because
        # it fired on questions whose gold is not a date.  Measuring this subgroup
        # is the guard against repeating that failure.
        "other_gold": _stats(other_rows),
        "tokens": {
            "mean_baseline": sum(tokens_a) / len(tokens_a),
            "mean_treatment": sum(tokens_b) / len(tokens_b),
        },
    }


def build_report(meta: dict, comparisons: list[dict], rows_by_arm: dict[str, dict],
                 cases: list[dict]) -> str:
    lines = [f"# Temporal anchor A/B - {meta['stamp']}", ""]
    lines.append(
        "> **Paired experiment, not a leaderboard claim.** Same frozen reader "
        f"(`{meta['model']}`, temperature 0, seed 42), same questions, "
        f"category {meta['category']} ({CAT_NAMES.get(meta['category'], '?')}). "
        "conv-48 (the strict clean holdout) is excluded by construction. "
        f"A single run at n={meta['n']} cannot settle the method."
    )
    lines.append("")
    lines.append("| field | value |")
    lines.append("| --- | --- |")
    lines.append(f"| code | `{meta['revision']}` |")
    lines.append(f"| reader | `{meta['model']}` |")
    lines.append(f"| arms | {', '.join(f'`{a}`' for a in meta['arms'])} |")
    lines.append(f"| questions | {meta['n']} |")
    lines.append(f"| dataset | `{meta['data']}` |")
    if meta.get("elapsed"):
        lines.append(f"| wall clock | {meta['elapsed']:.0f}s |")
    lines.append("")

    lines.append("## What each arm changes")
    lines.append("")
    lines.append("- `off` - the compiler's context untouched (measured configuration).")
    lines.append("- `header` - adds a session-date block and asks the reader to resolve "
                 "relative expressions itself. Tests *instruction*.")
    lines.append("- `inline` - writes the resolved absolute date after each relative "
                 "phrase. Tests *removing the computation*.")
    lines.append("")

    lines.append("## Headline")
    lines.append("")
    lines.append("| arm | correct | accuracy | 95% CI | mean ctx tokens |")
    lines.append("| --- | ---: | ---: | --- | ---: |")
    for arm in meta["arms"]:
        rows = rows_by_arm.get(arm, {})
        if not rows:
            continue
        values = [1.0 if r.get("is_correct") else 0.0 for r in rows.values()]
        acc = sum(values) / len(values)
        tokens = [int(r.get("context_tokens") or 0) for r in rows.values()]
        ci = next((c for c in comparisons if c["treatment"] == arm), None)
        ci_text = "-"
        if ci is not None:
            lo, hi = ci["ci"]["treatment"]
            ci_text = f"[{lo:.1%}, {hi:.1%}]"
        elif comparisons and arm == comparisons[0]["baseline"]:
            lo, hi = comparisons[0]["ci"]["baseline"]
            ci_text = f"[{lo:.1%}, {hi:.1%}]"
        lines.append(
            f"| `{arm}` | {int(sum(values))}/{len(values)} | {acc:.1%} | {ci_text} | "
            f"{sum(tokens) / len(tokens):.0f} |")
    lines.append("")

    for comp in comparisons:
        lines.append(f"## `{comp['baseline']}` vs `{comp['treatment']}`")
        lines.append("")
        lo, hi = comp["ci"]["diff"]
        lines.append(
            f"- accuracy: {comp['accuracy']['baseline']:.1%} -> "
            f"{comp['accuracy']['treatment']:.1%} "
            f"(diff 95% CI [{lo:+.1%}, {hi:+.1%}])")
        lines.append(
            f"- discordant pairs: b={comp['mcnemar']['b_baseline_only']} "
            f"(baseline only), c={comp['mcnemar']['c_treatment_only']} (treatment only)")
        lines.append(
            f"- McNemar exact p = {comp['mcnemar']['p_value']:.4f} "
            f"({'significant' if comp['mcnemar']['significant'] else 'not significant'} at alpha=0.05)")
        lines.append(
            f"- mean context: {comp['tokens']['mean_baseline']:.0f} -> "
            f"{comp['tokens']['mean_treatment']:.0f} tokens")
        lines.append("")
        dg = comp.get("date_gold") or {}
        if dg.get("n"):
            lo, hi = dg["ci"]["diff"]
            lines.append(
                f"**Pre-registered subgroup: date-gold questions only (n={dg['n']})** - the "
                "only place the treatment can act. "
                f"{dg['accuracy']['baseline']:.1%} -> {dg['accuracy']['treatment']:.1%} "
                f"(diff 95% CI [{lo:+.1%}, {hi:+.1%}]), "
                f"b={dg['mcnemar']['b_baseline_only']} c={dg['mcnemar']['c_treatment_only']}, "
                f"p={dg['mcnemar']['p_value']:.4f}.")
            lines.append("")
        og = comp.get("other_gold") or {}
        if og.get("n"):
            lo, hi = og["ci"]["diff"]
            lines.append(
                f"**Regression guard: questions whose gold is not a date (n={og['n']})** - "
                "the treatment is expected to be inert here; a drop is a confound. "
                f"{og['accuracy']['baseline']:.1%} -> {og['accuracy']['treatment']:.1%} "
                f"(diff 95% CI [{lo:+.1%}, {hi:+.1%}]), "
                f"b={og['mcnemar']['b_baseline_only']} c={og['mcnemar']['c_treatment_only']}, "
                f"p={og['mcnemar']['p_value']:.4f}.")
            lines.append("")
        shapes = comp.get("answer_shape") or {}
        if len(shapes) > 1:
            lines.append(
                "**Answer-shape decomposition.** `interval` gold is a construction "
                "(\"the week before 21 January 2022\"), `absolute` is a point in time, "
                "`other` is not a date at all. A date treatment can only act on the "
                "first two, and only the interval shape exposes what it costs to "
                "replace a construction with a computed date.")
            lines.append("")
            lines.append("| gold shape | n | baseline | treatment | b | c | p |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for shape in ("interval", "absolute", "other"):
                stats = shapes.get(shape)
                if not stats:
                    continue
                lines.append(
                    f"| {shape} | {stats['n']} | "
                    f"{stats['accuracy']['baseline']:.1%} | "
                    f"{stats['accuracy']['treatment']:.1%} | "
                    f"{stats['mcnemar']['b_baseline_only']} | "
                    f"{stats['mcnemar']['c_treatment_only']} | "
                    f"{stats['mcnemar']['p_value']:.4f} |")
            lines.append("")
        flips = [
            r for r in paired_rows(rows_by_arm[comp["baseline"]],
                                   rows_by_arm[comp["treatment"]])
            if r["is_correct"] != r["treatment_correct"]
        ]
        if flips:
            lines.append("| case | question | gold | baseline | treatment |")
            lines.append("| --- | --- | --- | --- | --- |")
            for r in flips:
                lines.append(
                    f"| {r['question_id']} | {_clip(r['question'], 60)} | "
                    f"{_clip(r['gold'], 24)} | {_clip(r['predicted'], 30)} | "
                    f"{_clip(r['treatment_predicted'], 30)} |")
            lines.append("")

    lines.append("## Verdict rules")
    lines.append("")
    lines.append(
        "A treatment is only promoted if the paired diff 95% CI excludes 0 **and** "
        "McNemar is significant. A directional move with a CI that contains 0 is a "
        "lead, not a result, and belongs in the negative-results table until it "
        "reproduces on a larger n.")
    lines.append("")
    return "\n".join(lines) + "\n"


def _clip(text: object, limit: int) -> str:
    s = " ".join(("" if text is None else str(text)).split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


# ------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Paired A/B of temporal anchor presentation.")
    ap.add_argument("--n", type=int, default=24, help="number of category-N questions")
    ap.add_argument("--category", type=int, default=2, help="LoCoMo category (default 2 = temporal)")
    ap.add_argument("--arms", default="off,header,inline",
                    help="comma-separated arms; the first is the baseline")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--reader", default=FROZEN_MODEL)
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    ap.add_argument("--dry-run", action="store_true", help="print the selection and exit")
    ap.add_argument("--reuse", default="", metavar="RUN_DIR",
                    help="analyze a finished run directory; makes no reader calls")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms:
        raise SystemExit("no arms selected")
    for arm in arms:
        if arm not in {"off", "header", "inline"}:
            raise SystemExit(f"unknown arm {arm!r}")

    data_path = Path(args.data).expanduser().resolve()

    if args.reuse:
        run_dir = Path(args.reuse).expanduser().resolve()
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        arms = meta["arms"]
        cases = json.loads((run_dir / "cases.json").read_text(encoding="utf-8"))
        rows_by_arm = {a: index_rows(load_arm(run_dir / a)["artifact"]) for a in arms}
        comparisons = [
            compare(arms[0], arm, paired_rows(rows_by_arm[arms[0]], rows_by_arm[arm]))
            for arm in arms[1:]
        ]
        report = build_report(meta, comparisons, rows_by_arm, cases)
        (run_dir / "report.md").write_text(report, encoding="utf-8")
        print(report)
        print(f"written: {run_dir / 'report.md'}")
        return 0

    if not data_path.exists():
        print(f"error: dataset not found: {data_path}")
        return 2

    cases = select_cases(data_path, args.n, args.category)
    if not cases:
        print(f"error: no category-{args.category} questions found")
        return 2

    print(f"selection: {len(cases)} category-{args.category} questions, "
          f"conversations {sorted({c['conversation'] for c in cases})}")
    if args.dry_run:
        for c in cases:
            print(f"  {c['conversation']} q{c['q_idx']:<4} {_clip(c['question'], 70)}  -> {c['gold']}")
        return 0

    problem = preflight(args.reader)
    if problem:
        print(f"error: {problem}")
        return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir).expanduser().resolve() / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    meta = {
        "stamp": stamp,
        "model": args.reader,
        "arms": arms,
        "category": args.category,
        "n": len(cases),
        "data": str(data_path),
        "revision": git_revision(),
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    rows_by_arm: dict[str, dict] = {}
    started = time.perf_counter()
    for arm in arms:
        print(f"\n[{arm}] running {len(cases)} questions ...", flush=True)
        arm_started = time.perf_counter()
        result = run_arm(arm, cases, data_path, run_dir / arm)
        rows_by_arm[arm] = index_rows(result["artifact"])
        print(f"[{arm}] done in {time.perf_counter() - arm_started:.0f}s", flush=True)

    meta["elapsed"] = time.perf_counter() - started
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    comparisons = [
        compare(arms[0], arm, paired_rows(rows_by_arm[arms[0]], rows_by_arm[arm]))
        for arm in arms[1:]
    ]
    report = build_report(meta, comparisons, rows_by_arm, cases)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"written: {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
