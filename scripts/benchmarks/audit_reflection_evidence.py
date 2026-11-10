"""Reflection-reinterpretation evidence audit (read-only, 0 LLM).

V4 4.26 diagnosed the reflection wall as an abstraction step: the three
concrete observations are reached, but the reader reports a salient concrete
fact instead of the trait the observations jointly evidence.  That diagnosis
was made from reader answers.  This script prices the same claim without an
LLM, and prices the M16 composition fix beside it.

Two arms, identical data and budget:

  off  current-state pool allocated newest-first (frozen behaviour)
  on   current-state pool allocated by query relevance
       (``relevance_first_current`` / ``LETHE_RELEVANCE_FIRST_CURRENT``)

Per arm it records, for every reflection question:

  evidence        all three planted observations appear in the context
  oldest_missing  the oldest observation is absent (the composition lottery)
  trait           the canonical trait word appears (stability/minimal/measurement)

Expected: off = evidence 10/20, oldest_missing 10/20; on = evidence 20/20,
oldest_missing 0/20.  The canonical trait is only in the context when the
observation text already contains it (6/20), so a deterministic
observation->trait lexicon would be hard-coding the scorer's vocabulary
(rejected by the program guards).

Output: JSON artifact + stdout table.  Production behaviour is unchanged
(the knob defaults off); this only measures it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

from artificial_memory.research.benchmarks.arena import (  # noqa: E402
    ArenaCategory,
    _plot_reflection_reinterpretation,
    build_dataset,
)
from am_current_player import AMRuntimeConflictPlayer  # noqa: E402


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def run_arm(dataset, knob: bool) -> dict:
    """Build a fresh runtime and audit all 20 reflection questions."""
    player = AMRuntimeConflictPlayer(
        {
            "lexical_recall": True,
            "conflict_surfacing": False,
            "relevance_first_current": knob,
        },
        answerer=None,
    )
    player.ingest(list(dataset.scenarios))

    topic = player._runtime.conversation_manager.get_or_create_topic("Arena")
    current = player._all_active_current(topic.id)

    rows = []
    for index in range(20):
        facts, spec = _plot_reflection_reinterpretation(index)
        question = next(
            q for q in dataset.questions
            if q.category == ArenaCategory.REFLECTION_REINTERPRETATION
            and q.question == spec["question"]
        )
        context = player._runtime.context_builder.build_context(
            question.question, topic.id, max_tokens=player.context_budget,
            current_memories=current,
        )
        context_norm = _norm(context)
        observations = [fact.content for fact in facts]
        missing = [obs for obs in observations if _norm(obs) not in context_norm]
        reached = len(observations) - len(missing)
        # The first marker is the canonical trait label (stability / minimal /
        # measurement); the rest of the group are broad lexical cues that also
        # occur in the observations, so they cannot prove the conclusion is
        # absent.
        canonical = question.ground_truth[0][0]
        source_blob = _norm(" ".join(observations))
        trait_in_context = _norm(canonical) in context_norm
        trait_in_source = _norm(canonical) in source_blob
        oldest_missing = _norm(observations[0]) not in context_norm
        rows.append({
            "question_id": question.question_id,
            "observations": len(observations),
            "reached": reached,
            "missing": missing,
            "oldest_missing": oldest_missing,
            "canonical_trait": canonical,
            "trait_in_context": trait_in_context,
            "trait_in_source": trait_in_source,
            "ctx_tokens": len(context) // 4,
        })

    evidence_all = sum(r["reached"] == r["observations"] for r in rows)
    oldest_missing = sum(r["oldest_missing"] for r in rows)
    trait_context = sum(r["trait_in_context"] for r in rows)
    trait_source = sum(r["trait_in_source"] for r in rows)
    mean_tokens = int(sum(r["ctx_tokens"] for r in rows) / len(rows))
    return {
        "rows": rows,
        "summary": {
            "evidence_all": evidence_all,
            "oldest_missing": oldest_missing,
            "trait_in_context": trait_context,
            "trait_in_source": trait_source,
            "mean_ctx_tokens": mean_tokens,
        },
    }


def _print_arm(name: str, result: dict) -> None:
    s = result["summary"]
    print(f"[{name}]")
    print(f"  all observations reached in context : {s['evidence_all']}/20")
    print(f"  oldest observation missing          : {s['oldest_missing']}/20")
    print(f"  canonical trait stated in context   : {s['trait_in_context']}/20")
    print(f"  canonical trait in observations     : {s['trait_in_source']}/20")
    print(f"  mean context tokens                 : ~{s['mean_ctx_tokens']}")


def main() -> None:
    dataset = build_dataset()
    off = run_arm(dataset, knob=False)
    on = run_arm(dataset, knob=True)

    print("reflection-reinterpretation evidence audit -- 20 questions, 0 LLM")
    _print_arm("off (recency-first)", off)
    _print_arm("on  (relevance-first)", on)

    s_off, s_on = off["summary"], on["summary"]
    if s_on["evidence_all"] == 20 and s_on["oldest_missing"] == 0 \
            and s_off["evidence_all"] == 10 and s_off["oldest_missing"] == 10:
        print("\nverdict: relevance-first retains the oldest observation "
              "(10/20 -> 20/20); trait still only where the text states it")
    else:
        print("\nverdict: unexpected shape; inspect rows")

    out = REPO / "benchmark_results" / "am_current" / "reflection_evidence_audit.json"
    out.write_text(json.dumps({"off": off, "on": on}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
