"""Reflection-reinterpretation evidence audit (read-only, 0 LLM).

V4 4.26 diagnosed the reflection wall as an abstraction step: the three
concrete observations are reached, but the reader reports a salient concrete
fact instead of the trait the observations jointly evidence.  That diagnosis
was made from reader answers.  This script prices the same claim without an
LLM:

  evidence   all three planted observations appear in the product context
  trait      a gold trait marker appears in the context
  source     a gold trait marker appears in the planted observations at all

Expected end-state: evidence 20/20, trait 0/20, source 0/20.  If evidence is
high and trait/source are zero, the wall is interpretive generalisation, not
retrieval, and a deterministic observation->trait lexicon would be hard-coding
the scorer's vocabulary (rejected by the program guards).

Output: JSON artifact + stdout table.  Production code is untouched.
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


def main() -> None:
    dataset = build_dataset()
    player = AMRuntimeConflictPlayer(
        {"lexical_recall": True, "conflict_surfacing": False}, answerer=None)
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

    print("reflection-reinterpretation evidence audit -- 20 questions, 0 LLM")
    print(f"all observations reached in context : {evidence_all}/20")
    print(f"oldest observation missing          : {oldest_missing}/20")
    print(f"canonical trait stated in context   : {trait_context}/20")
    print(f"canonical trait in observations     : {trait_source}/20")
    print(f"mean context tokens                 : ~{mean_tokens}")
    if evidence_all == 20 and trait_context == 0 and trait_source == 0:
        print("\nverdict: evidence reached, conclusion absent => abstraction step")
    elif oldest_missing == 20 - evidence_all:
        print("\nverdict: product composition drops the oldest observation; "
              "abstraction cannot be tested until evidence is complete")
    else:
        print("\nverdict: mixed shape; inspect rows")

    out = REPO / "benchmark_results" / "am_current" / "reflection_evidence_audit.json"
    out.write_text(json.dumps({
        "rows": rows,
        "summary": {
            "evidence_all": evidence_all,
            "oldest_missing": oldest_missing,
            "trait_in_context": trait_context,
            "trait_in_source": trait_source,
            "mean_ctx_tokens": mean_tokens,
        },
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
