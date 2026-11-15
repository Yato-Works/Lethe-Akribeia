"""M16 paired reader E2E: relevance-first allocation (off vs on vs guarded).

The 0-LLM audit priced the composition fix (reflection evidence 10/20 ->
20/20, oldest-missing 10/20 -> 0/20) with contradiction co-presence and
off-category note firing unchanged.  The paired reader then priced what the
audit could not: the same frozen reader answered the reordered context better
overall (+10.0pp) but lost distractor_resistance (-35pp), because relevance
ranking floods the top of the context with one template shape.

This runs the product read path (``AMRuntimeConflictPlayer``, the exact
``EnhancedContextBuilder`` path ``LLMManager.chat`` takes) three times on the
same questions with the same frozen reader:

    off      newest-first current-pool allocation (frozen, "AM runtime")
    on       query-relevance current-pool allocation
             ("AM runtime relevance", ``relevance_first_current``)
    diverse  the same relevance order with an MMR guard over its head
             ("AM runtime relevance diverse",
             ``relevance_first_diversity`` / LETHE_RELEVANCE_FIRST_DIVERSITY)
    bound    the M16.1 entity/attribute gate: memories carrying the query's
             named entity are promoted (attribute matches first, entity-only
             next; every other entity keeps recency order)
             ("AM runtime relevance bound", ``relevance_first_binding`` /
             LETHE_RELEVANCE_FIRST_BINDING)
    bridge   the M17 one-hop bridge on top of bound: up to two project-less
             facts that share a distinctive term with the binders sit between
             the two tiers, so a chained question reaches its companion fact
             ("AM runtime relevance bridge", ``relevance_first_bridge`` /
             LETHE_RELEVANCE_FIRST_BRIDGE)
    boundc   bound plus the M14 conflict-surfacing annotation: the builder
             reserves one NOTE line naming both contested values and that the
             conflict is unverified ("AM runtime relevance bound conflict",
             ``conflict_surfacing`` / LETHE_CONFLICT_SURFACING)
    boundp   bound plus data-backed timestamps (``provenance_days``), with no
             note: the M18 control arm ("AM runtime relevance bound
             provenance")
    boundt   boundp plus the M18 state-at-date note: when the question names
             an ISO date, one NOTE line states the entity's assertion in force
             at that date ("AM runtime relevance bound temporal",
             ``temporal_window`` / LETHE_TEMPORAL_WINDOW)
    boundi   bound plus the M19 answer-side composition instruction ("the
             conclusion several lines jointly support"): identical context, one
             sentence appended to the frozen system prompt ("AM runtime
             relevance bound compose", ``answer_composition: "joint"``)
    boundj   the same obligation stated operationally ("what they have in
             common, not one of them"), measured as its own arm so a null is
             attributable to the obligation and not to one phrasing
             ("AM runtime relevance bound common", ``answer_composition:
             "common"``)
    boundsy  bound plus the M20 write-side synthesis memory: one
             ``MemoryType.SYNTHESIS`` line per project subject written at
             ingest from a fixed, question-free instruction, allocated first in
             the current pool ("AM runtime relevance bound synthesis",
             ``synthesis_memory`` / LETHE_SYNTHESIS_MEMORY)

All arms ingest the same scenarios into independent runtimes, so the only
difference is the allocation order (and, for ``boundsy``, the memories written
at ingest).  Scoring is the frozen, LLM-free scorer
replayed from the recorded traces.  Comparisons are paired by question_id and
reported with McNemar's exact test.

Usage
-----
    python scripts/benchmarks/paired_relevance_first.py --limit 5
    python scripts/benchmarks/paired_relevance_first.py --category reflection_reinterpretation
    python scripts/benchmarks/paired_relevance_first.py            # full 200
    python scripts/benchmarks/paired_relevance_first.py --dry-run  # wiring only

`--limit N` keeps the first N questions of every category (the P2 E2E subset).
`--category` keeps only the named categories (comma-separated).
`--diversity` sets the MMR penalty for the guarded arm (default 1.0).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

from artificial_memory.research.benchmarks.arena import (  # noqa: E402
    ARENA_VERSION,
    build_dataset,
)
from artificial_memory.research.benchmarks.llm import (  # noqa: E402
    ANSWER_COMPOSITION_SHA256,
    sha256_of,
)
from artificial_memory.research.benchmarks.runner import (  # noqa: E402
    ArenaRunner,
    RunConfig,
)
from artificial_memory.research.benchmarks.scorer import (  # noqa: E402
    player_aggregates,
    score_run_dir,
)
from am_current_player import (  # noqa: E402
    COMPOSITION_VARIANTS,
    AMRuntimeConflictPlayer,
)

OUT_ROOT = REPO / "benchmark_results" / "am_current" / "relevance_first_reader"

OFF_NAME = "AM runtime"
ON_NAME = "AM runtime relevance"
DIVERSE_NAME = "AM runtime relevance diverse"
BOUND_NAME = "AM runtime relevance bound"
BRIDGE_NAME = "AM runtime relevance bridge"
BOUNDC_NAME = "AM runtime relevance bound conflict"
BOUNDP_NAME = "AM runtime relevance bound provenance"
BOUNDT_NAME = "AM runtime relevance bound temporal"
BOUNDI_NAME = "AM runtime relevance bound compose"
BOUNDJ_NAME = "AM runtime relevance bound common"
BOUNDSY_NAME = "AM runtime relevance bound synthesis"
ARM_NAMES = {
    "off": OFF_NAME,
    "on": ON_NAME,
    "diverse": DIVERSE_NAME,
    "bound": BOUND_NAME,
    "bridge": BRIDGE_NAME,
    "boundc": BOUNDC_NAME,
    "boundp": BOUNDP_NAME,
    "boundt": BOUNDT_NAME,
    "boundi": BOUNDI_NAME,
    "boundj": BOUNDJ_NAME,
    "boundsy": BOUNDSY_NAME,
}
# Optional third-arm columns, in report order.
EXTRA_ARMS = (
    ("diverse", "guarded"),
    ("bound", "bound"),
    ("bridge", "bridge"),
    ("boundc", "bound+conflict"),
    ("boundp", "bound+prov"),
    ("boundt", "bound+window"),
    ("boundi", "bound+compose"),
    ("boundj", "bound+common"),
    ("boundsy", "bound+synth"),
)


def _select_questions(dataset, limit: int, categories: set[str]):
    seen: dict[str, int] = {}
    chosen = []
    for question in dataset.questions:
        cat = question.category.value
        if categories and cat not in categories:
            continue
        if limit > 0 and seen.get(cat, 0) >= limit:
            continue
        chosen.append(question.question_id)
        seen[cat] = seen.get(cat, 0) + 1
    return chosen


def _make_players(
    answerer,
    diversity: float = 1.0,
    arms: set[str] | None = None,
):
    off = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": False,
        },
        answerer=answerer,
    )
    on = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
        },
        answerer=answerer,
    )
    diverse = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_diversity": diversity,
        },
        answerer=answerer,
    )
    bound = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_binding": True,
        },
        answerer=answerer,
    )
    bridge = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "relevance_first_bridge": True,
        },
        answerer=answerer,
    )
    boundc = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": True,
            "relevance_first_current": True,
            "relevance_first_binding": True,
        },
        answerer=answerer,
    )
    # M18 temporal pricing: boundp is the provenance control (data-backed
    # valid_from, no note) and boundt adds the state-at-date note, so the
    # difference between them is the note alone rather than the timestamps.
    boundp = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "provenance_days": True,
        },
        answerer=answerer,
    )
    boundt = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "provenance_days": True,
            "temporal_window": True,
        },
        answerer=answerer,
    )
    # M19 answer-side overlay: identical context to bound (same config, no
    # context knob), so the only difference between bound and boundi is the
    # sentence appended to the frozen system prompt.
    boundi = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "answer_composition": "joint",
        },
        answerer=answerer,
    )
    boundj = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "answer_composition": "common",
        },
        answerer=answerer,
    )
    # Fail loudly if a future naming change collapses the arms into one key.
    boundsy = AMRuntimeConflictPlayer(
        {
            "context_budget": 2000,
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": True,
            "relevance_first_binding": True,
            "synthesis_memory": True,
        },
        answerer=answerer,
    )
    assert off.name == OFF_NAME, off.name
    assert on.name == ON_NAME, on.name
    assert diverse.name == DIVERSE_NAME, diverse.name
    assert bound.name == BOUND_NAME, bound.name
    assert bridge.name == BRIDGE_NAME, bridge.name
    assert boundc.name == BOUNDC_NAME, boundc.name
    assert boundp.name == BOUNDP_NAME, boundp.name
    assert boundt.name == BOUNDT_NAME, boundt.name
    assert boundi.name == BOUNDI_NAME, boundi.name
    assert boundj.name == BOUNDJ_NAME, boundj.name
    assert boundsy.name == BOUNDSY_NAME, boundsy.name
    players = {
        "off": off,
        "on": on,
        "diverse": diverse,
        "bound": bound,
        "bridge": bridge,
        "boundc": boundc,
        "boundp": boundp,
        "boundt": boundt,
        "boundi": boundi,
        "boundj": boundj,
        "boundsy": boundsy,
    }
    if arms is None:
        return list(players.values())
    return [
        players[arm]
        for arm in ("off", "on", "diverse", "bound", "bridge", "boundc",
                    "boundp", "boundt", "boundi", "boundj", "boundsy")
        if arm in arms
    ]


def _paired_rows(scores) -> list[dict]:
    by_player: dict[str, dict[str, object]] = {
        name: {} for name in ARM_NAMES.values()
    }
    for score in scores:
        if score.player_name in by_player:
            by_player[score.player_name][score.question_id] = score
    rows = []
    for qid, off in by_player[OFF_NAME].items():
        on = by_player[ON_NAME].get(qid)
        if on is None:
            continue
        row = {
            "question_id": qid,
            "category": off.category,
            "off_correct": bool(off.correct),
            "on_correct": bool(on.correct),
            "off_answer": off.answer_text,
            "on_answer": on.answer_text,
        }
        for arm, _label in EXTRA_ARMS:
            extra = by_player[ARM_NAMES[arm]].get(qid)
            if extra is not None:
                row[f"{arm}_correct"] = bool(extra.correct)
                row[f"{arm}_answer"] = extra.answer_text
        rows.append(row)
    return rows


def _compare(
    rows: list[dict],
    a_key: str = "off_correct",
    b_key: str = "on_correct",
) -> dict:
    from artificial_memory.compiler.eval.stat_test import StatisticalTester

    tester = StatisticalTester(n_bootstrap=2000, seed=42)
    a = [1.0 if r[a_key] else 0.0 for r in rows]
    b = [1.0 if r[b_key] else 0.0 for r in rows]
    if not rows:
        return {"n": 0}
    mcnemar = tester.mcnemar_test(
        [bool(x) for x in a], [bool(x) for x in b]
    )
    ci_a = tester.bootstrap_ci(a, "off_accuracy")
    ci_b = tester.bootstrap_ci(b, "on_accuracy")
    diff = tester.bootstrap_ci_diff(b, a, "accuracy_diff")
    return {
        "n": len(rows),
        "accuracy": {"off": float(ci_a.mean), "on": float(ci_b.mean)},
        "ci": {
            "off": [float(ci_a.ci_lower), float(ci_a.ci_upper)],
            "on": [float(ci_b.ci_lower), float(ci_b.ci_upper)],
            "diff": [float(diff.ci_lower), float(diff.ci_upper)],
        },
        "mcnemar": {
            "off_only": int(mcnemar.b),
            "on_only": int(mcnemar.c),
            "p_value": float(mcnemar.p_value),
            "significant": bool(mcnemar.significant),
        },
    }


def _per_category(
    rows: list[dict],
    a_key: str = "off_correct",
    b_key: str = "on_correct",
) -> dict[str, dict]:
    cats: dict[str, list[dict]] = {}
    for row in rows:
        cats.setdefault(row["category"], []).append(row)
    return {
        cat: _compare(sub, a_key, b_key) for cat, sub in sorted(cats.items())
    }


def _accuracy(rows: list[dict], key: str) -> float:
    return sum(1 for row in rows if row.get(key)) / len(rows) if rows else 0.0


def _report(
    meta: dict,
    overall: dict,
    per_cat: dict,
    flips: list[dict],
    *,
    all_rows: list[dict] | None = None,
) -> str:
    rows = all_rows or []
    present = [
        (arm, label)
        for arm, label in EXTRA_ARMS
        if rows and all(f"{arm}_correct" in r for r in rows)
    ]
    lines = [f"# Relevance-first reader E2E - {meta['stamp']}", ""]
    lines.append(
        "> **Paired experiment.** Same frozen reader, same questions, "
        "product-path arms that differ only in current-pool allocation order "
        "or in the recorded answer-side instruction. "
        f"Questions: {meta['n']}. `--limit {meta['limit']}`."
    )
    lines.append("")
    lines.append("| field | value |")
    lines.append("| --- | --- |")
    lines.append(f"| code | `{meta['revision']}` |")
    lines.append(f"| reader | `{meta['model']}` |")
    lines.append(f"| run | `{meta['run_id']}` |")
    lines.append(f"| questions | {meta['n']} |")
    lines.append(f"| repeats | {meta['repeats']} |")
    if any(arm == "diverse" for arm, _ in present):
        lines.append(f"| diversity | {meta.get('diversity', 0.0)} |")
    if any(arm in ("boundi", "boundj") for arm, _ in present):
        # The overlay is not part of the frozen prompt hash, so an
        # instruction arm must carry its own hash in the artifact.
        lines.append(
            f"| answer instruction (joint) | "
            f"`sha256:{ANSWER_COMPOSITION_SHA256[:16]}` |")
        if any(arm == "boundj" for arm, _ in present):
            lines.append(
                f"| answer instruction (common) | "
                f"`sha256:{sha256_of(COMPOSITION_VARIANTS['common'])[:16]}` |")
    lines.append("")
    lines.append("## Headline")
    lines.append("")
    if overall.get("n"):
        lo, hi = overall["ci"]["diff"]
        lines.append(
            f"- accuracy (relevance vs off): "
            f"{overall['accuracy']['off']:.1%} -> "
            f"{overall['accuracy']['on']:.1%} "
            f"(diff 95% CI [{lo:+.1%}, {hi:+.1%}])"
        )
        lines.append(
            f"- discordant pairs: off-only={overall['mcnemar']['off_only']}, "
            f"on-only={overall['mcnemar']['on_only']}, "
            f"McNemar exact p={overall['mcnemar']['p_value']:.4f} "
            f"({'significant' if overall['mcnemar']['significant'] else 'not significant'})"
        )
    for arm, label in present:
        stats = _compare(rows, "off_correct", f"{arm}_correct")
        lo, hi = stats["ci"]["diff"]
        lines.append(
            f"- accuracy ({label} vs off): "
            f"{stats['accuracy']['off']:.1%} -> "
            f"{stats['accuracy']['on']:.1%} "
            f"(diff 95% CI [{lo:+.1%}, {hi:+.1%}])"
        )
        lines.append(
            f"- discordant pairs: off-only={stats['mcnemar']['off_only']}, "
            f"{label}-only={stats['mcnemar']['on_only']}, "
            f"McNemar exact p={stats['mcnemar']['p_value']:.4f} "
            f"({'significant' if stats['mcnemar']['significant'] else 'not significant'})"
        )
    lines.append("")
    lines.append("## Per category")
    lines.append("")
    if present:
        cats: dict[str, list[dict]] = {}
        for row in rows:
            cats.setdefault(row["category"], []).append(row)
        header = "| category | n | off | on | " + " | ".join(
            label for _arm, label in present
        )
        header += " | on-only vs off | " + " | ".join(
            f"{label}-only vs off" for _arm, label in present
        )
        header += " | " + " | ".join(
            f"p (off vs {label})" for _arm, label in present
        ) + " |"
        lines.append(header)
        lines.append(
            "| --- | ---: | ---: | ---: | "
            + " | ".join("---:" for _ in present)
            + " | ---: | "
            + " | ".join("---:" for _ in present)
            + " | "
            + " | ".join("---:" for _ in present)
            + " |"
        )
        for cat, sub in sorted(cats.items()):
            stats = [
                _compare(sub, "off_correct", f"{arm}_correct")
                for arm, _label in present
            ]
            parts = [
                cat,
                str(len(sub)),
                f"{_accuracy(sub, 'off_correct'):.1%}",
                f"{_accuracy(sub, 'on_correct'):.1%}",
            ]
            parts += [
                f"{_accuracy(sub, f'{arm}_correct'):.1%}" for arm, _ in present
            ]
            parts.append(str(stats[0]["mcnemar"]["off_only"]))
            parts += [str(s["mcnemar"]["on_only"]) for s in stats]
            parts += [f"{s['mcnemar']['p_value']:.4f}" for s in stats]
            lines.append("| " + " | ".join(parts) + " |")
    else:
        lines.append("| category | n | off | on | off-only | on-only | p |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for cat, stats in per_cat.items():
            if not stats.get("n"):
                continue
            lines.append(
                f"| {cat} | {stats['n']} | {stats['accuracy']['off']:.1%} | "
                f"{stats['accuracy']['on']:.1%} | {stats['mcnemar']['off_only']} | "
                f"{stats['mcnemar']['on_only']} | {stats['mcnemar']['p_value']:.4f} |"
            )
    lines.append("")
    if flips:
        lines.append("## Answer flips")
        lines.append("")
        if present:
            header = "| question | category | off | on | " + " | ".join(
                label for _arm, label in present
            ) + " |"
            lines.append(header)
            lines.append(
                "| --- | --- | --- | --- | "
                + " | ".join("---" for _ in present)
                + " |"
            )
            for row in flips:
                off = "OK" if row["off_correct"] else "X"
                on = "OK" if row["on_correct"] else "X"
                extras = " | ".join(
                    "OK" if row.get(f"{arm}_correct") else "X"
                    for arm, _label in present
                )
                lines.append(
                    f"| {row['question_id']} | {row['category']} | "
                    f"{off} | {on} | {extras} |"
                )
        else:
            lines.append("| question | category | off | on |")
            lines.append("| --- | --- | --- | --- |")
            for row in flips:
                off = "OK" if row["off_correct"] else "X"
                on = "OK" if row["on_correct"] else "X"
                lines.append(
                    f"| {row['question_id']} | {row['category']} | {off} | {on} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="M16 paired relevance-first reader E2E")
    parser.add_argument("--limit", type=int, default=0,
                        help="first N questions of every category; 0 = all 200")
    parser.add_argument("--category", default="",
                        help="comma-separated category filter (default: all)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="answer repeats per question")
    parser.add_argument("--diversity", type=float, default=1.0,
                        help="MMR penalty for the guarded arm (default 1.0)")
    parser.add_argument("--arms", default="off,on,diverse",
                        help="comma-separated arms: off,on,diverse,bound,bridge,boundc,boundp,boundt,boundi,boundj "
                             "(default: off,on,diverse)")
    parser.add_argument("--dry-run", action="store_true",
                        help="no LLM: deterministic abstention answers (wiring only)")
    parser.add_argument("--out-dir", default=str(OUT_ROOT))
    args = parser.parse_args(argv)

    categories = {c.strip() for c in args.category.split(",") if c.strip()}
    arms = {a.strip() for a in args.arms.split(",") if a.strip()}
    unknown = arms - {"off", "on", "diverse", "bound", "bridge", "boundc",
                      "boundp", "boundt", "boundi", "boundj", "boundsy"}
    if unknown:
        print(f"error: unknown arms {sorted(unknown)}")
        return 2
    if not {"off", "on"} <= arms:
        print("error: the paired comparison needs at least off,on")
        return 2

    dataset = build_dataset(
        version=ARENA_VERSION, created_at=datetime.now().isoformat()
    )
    question_ids = _select_questions(dataset, args.limit, categories)
    if not question_ids:
        print("error: no questions selected")
        return 2

    answerer = None
    if not args.dry_run:
        from artificial_memory.research.benchmarks.players import get_shared_answerer

        answerer = get_shared_answerer()

    players = _make_players(answerer, args.diversity, arms)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir_root = Path(args.out_dir) / stamp

    print(
        f"running {len(question_ids)} questions x {len(players)} arms "
        f"(dry-run={args.dry_run}) ...",
        flush=True,
    )
    runner = ArenaRunner(
        RunConfig(
            arena_class="controlled",
            players=players,
            dataset=dataset,
            answer_repeats=args.repeats,
            question_ids=question_ids,
            output_dir=str(run_dir_root),
        )
    )
    result = runner.run()
    run_dir = run_dir_root / "controlled" / result.run_id
    scores = score_run_dir(run_dir, dataset, write=True)

    rows = _paired_rows(scores)
    overall = _compare(rows)
    per_cat = _per_category(rows)
    flips = [
        r for r in rows
        if r["off_correct"] != r["on_correct"]
        or any(
            r["off_correct"] != r.get(f"{arm}_correct", r["off_correct"])
            for arm, _label in EXTRA_ARMS
        )
    ]
    extras = {
        arm: {
            "vs_off": _compare(rows, "off_correct", f"{arm}_correct"),
            "vs_on": _compare(rows, "on_correct", f"{arm}_correct"),
            "on_vs_extra_flips": [
                r for r in rows
                if f"{arm}_correct" in r
                and r["on_correct"] != r[f"{arm}_correct"]
            ],
        }
        for arm, _label in EXTRA_ARMS
        if rows and all(f"{arm}_correct" in r for r in rows)
    }

    meta = {
        "stamp": stamp,
        "run_id": result.run_id,
        "model": "qwen2.5:7b-instruct",
        "revision": _git_revision(),
        "n": len(rows),
        "limit": args.limit,
        "repeats": args.repeats,
        "dry_run": args.dry_run,
        "diversity": args.diversity,
        "categories": sorted(categories) if categories else "all",
    }
    report = _report(meta, overall, per_cat, flips, all_rows=rows)
    (run_dir / "paired_report.md").write_text(report, encoding="utf-8")
    (run_dir / "paired_report.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "overall": overall,
                "extras": extras,
                "per_category": per_cat,
                "flips": flips,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + report)
    print(f"written: {run_dir / 'paired_report.md'}")
    print(f"written: {run_dir / 'paired_report.json'}")
    return 0


def _git_revision() -> str:
    import subprocess

    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO), capture_output=True, text=True, timeout=5,
        ).stdout.strip() or "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO), capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return rev + (" (dirty)" if dirty else "")
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
