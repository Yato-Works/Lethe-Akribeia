"""Price *stance* separability with pairwise judgements (M21 diagnostic).

G1 showed that similarity groups wording, not stance: the embedding's top-3
neighbourhood of a behaviour observation is occupied by same-frame facts about
the same entity.  Before paying for a per-observation labeller (Track C, ~520
calls), this script asks the cheapest question that can settle the direction:

    given ONLY the two observation texts, can a reader tell that they are the
    same kind of working preference?

There are only 9 unique entity-stripped observation texts in the arena history
(three planted themes x three observations, repeated across 20 projects), so the
question costs 36 pairs x 2 orderings = 72 frozen-reader calls.

**This is a diagnostic / upper bound, not a mechanism.**  A pairwise judge sees
both sentences at once and answers a leading yes/no question, so it is the most
favourable possible reading of "can text alone carry the stance key".  If it
fails here, an ingest-side (text-only) key is dead, and the failure is not
attributable to the grouping rule.  If it succeeds, the failure of G1 is
attributable to similarity-as-the-key, and Track C has evidence to spend on.

Pre-registered before the first run (recorded in
`design_docs/v4_world_class/M21_PATTERN_KEY_PROTOCOL.md`):

* edge  = "yes" in *both* orderings (order is a free consistency check; a pair
  that flips is recorded as a disagreeing pair and is not an edge);
* delimiters: an answer that contains both a yes and a no, or neither, is
  ``unparsed`` and is not an edge;
* primary gate: **purity >= 15/20** on the 20 reflection questions (the same
  number as G1, so a Track C labeller competes against the same bar);
* attribution (not a gate): per-theme connectivity, within-theme edge counts
  and the cross-theme edge rate, so a partial pass says *which* texture the
  judge can read;
* no threshold, no tuning afterwards: the run is reported once.

Separation from the "preferred editor toolchain" line is deliberately **out of
scope** here -- this pair set contains no distractors, so it can only bound
purity, never separation.  A pass at purity alone does not license a write; it
licenses the Track C gate, which re-measures purity per observation *and*
re-measures separation.

Usage::

    python scripts/benchmarks/price_stance_pairs.py
    python scripts/benchmarks/price_stance_pairs.py --out benchmark_results/am_current/stance_pair_screen.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "src", ROOT / "scripts" / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from artificial_memory.research.benchmarks.llm import (  # noqa: E402
    FROZEN_MODEL,
    FROZEN_SEED,
    FROZEN_TEMPERATURE,
    frozen_config_sha256,
    sha256_of,
)
from artificial_memory.research.benchmarks.players import (  # noqa: E402
    get_shared_answerer,
)

# Imported for the frozen observation rows only; the embedding screen's rules are
# not reused, and no model is loaded by this import.
import price_pattern_key as pkey  # noqa: E402

OUT_PATH = ROOT / "benchmark_results" / "am_current" / "stance_pair_screen.json"

# Fixed before the first run.  Category-agnostic: one sentence, one yes/no shape,
# no theme word, no trait word, no gold marker.
PRIMARY_QUESTION = (
    "Do these two recorded observations reveal the same kind of working "
    "preference or habit? Answer with one word: yes or no."
)

# Framing control, declared **after** the primary run and reported alongside it,
# never instead of it.  It changes exactly one thing -- "same kind of working
# preference" becomes "same underlying working habit", and it says the two
# observations are about the same user (true of the arena, and what ingest
# knows).  Purpose: decide whether the primary 0/9 is a stance limit or an
# artifact of one abstract wording.  It cannot upgrade the primary gate.
CONTROL_QUESTION = (
    "Below are two observations about the same user. Do they show the same "
    "underlying working habit? Answer with one word: yes or no."
)

QUESTIONS = {"primary": PRIMARY_QUESTION, "control": CONTROL_QUESTION}

PURITY_GATE = 15  # same bar as G1, so Track C competes against it

_CONTEXT_TEMPLATE = "Observation A: {a}\nObservation B: {b}"


# ---------------------------------------------------------------- pairs


def _unique_texts(rows: list[dict[str, Any]]) -> list[str]:
    """The 9 entity-stripped observation texts, sorted for a stable pair order."""
    return sorted({text for row in rows for text in row["observations"]})


def _theme_of(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Text -> theme.  Raises if a text is shared by two themes (it is not)."""
    theme_of: dict[str, int] = {}
    for row in rows:
        for text in row["observations"]:
            previous = theme_of.setdefault(text, row["theme"])
            if previous != row["theme"]:
                raise ValueError(f"text belongs to two themes: {text!r}")
    return theme_of


def build_pairs(texts: list[str]) -> list[tuple[str, str]]:
    """All unordered pairs; the tuple order is the canonical A/B order."""
    return list(itertools.combinations(texts, 2))


def parse_verdict(answer: str) -> str:
    """``yes`` / ``no`` / ``unparsed`` from a one-word answer.

    A model that says both words has not answered the question; a model that
    says neither has not either.  Counting either as yes would inflate the key.
    """
    lowered = answer.lower()
    has_yes = re.search(r"\byes\b", lowered) is not None
    has_no = re.search(r"\bno\b", lowered) is not None
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return "unparsed"


def context_for(a: str, b: str) -> str:
    return _CONTEXT_TEMPLATE.format(a=a, b=b)


# ---------------------------------------------------------------- graph


def components(texts: list[str], edges: set[tuple[str, str]]) -> dict[str, int]:
    """Single-link label per text over the undirected edge set."""
    parent = {text: text for text in texts}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = {text: find(text) for text in texts}
    return {text: sorted(set(roots.values())).index(root) for text, root in roots.items()}


def purity(rows: list[dict[str, Any]], label_of: dict[str, int]) -> dict[str, Any]:
    """A question passes when all three observations land in one group."""
    passed = 0
    per_row = []
    for row in rows:
        labels = [label_of[text] for text in row["observations"]]
        ok = len(set(labels)) == 1
        passed += int(ok)
        per_row.append(
            {
                "question_id": row["question_id"],
                "theme": row["theme"],
                "project": row["project"],
                "distinct_groups": len(set(labels)),
                "passes": ok,
            }
        )
    return {"purity": passed, "n": len(rows), "passes_gate": passed >= PURITY_GATE, "rows": per_row}


def theme_connectivity(
    theme_of: dict[str, int], label_of: dict[str, int], edges: set[tuple[str, str]]
) -> dict[str, Any]:
    """Per-theme attribution: are the three observations one closed group?"""
    per_theme: dict[str, Any] = {}
    for theme in sorted(set(theme_of.values())):
        members = sorted(text for text, value in theme_of.items() if value == theme)
        labels = {label_of[text] for text in members}
        within = [
            (a, b)
            for a, b in itertools.combinations(members, 2)
            if (min(a, b), max(a, b)) in edges
        ]
        closed = len(labels) == 1
        if closed:
            root = next(iter(labels))
            closed = all(label_of[text] != root for text in theme_of if theme_of[text] != theme)
        per_theme[str(theme)] = {
            "members": sorted(members, key=len),
            "distinct_groups": len(labels),
            "within_theme_edges": len(within),
            "within_theme_pairs": len(list(itertools.combinations(members, 2))),
            "one_closed_group": closed,
        }
    return per_theme


# ---------------------------------------------------------------- run


def _ask(answerer: Any, question: str, a: str, b: str) -> dict[str, Any]:
    answer = answerer.answer(question, context_for(a, b))
    return {
        "answer": answer.text,
        "verdict": parse_verdict(answer.text),
        "latency_ms": round(float(answer.latency_ms), 1),
        "prompt_tokens": int(answer.prompt_tokens),
        "completion_tokens": int(answer.completion_tokens),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=sorted(QUESTIONS),
        default="primary",
        help="primary = pre-registered wording; control = declared framing control",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the 36 pairs and the prompt/context shape, make no calls",
    )
    args = parser.parse_args(argv)
    question = QUESTIONS[args.variant]
    if args.out is None:
        args.out = (
            OUT_PATH
            if args.variant == "primary"
            else OUT_PATH.with_name(f"{OUT_PATH.stem}_control{OUT_PATH.suffix}")
        )

    rows = pkey._reflection_rows()
    texts = _unique_texts(rows)
    theme_of = _theme_of(rows)
    pairs = build_pairs(texts)

    if args.dry_run:
        print(f"observations: {len(texts)} pairs: {len(pairs)} calls: {len(pairs) * 2}")
        print(f"variant: {args.variant}")
        print(f"question: {question}")
        print(context_for(pairs[0][0], pairs[0][1]))
        for a, b in pairs:
            print(f"  theme{theme_of[a]}/theme{theme_of[b]}: {a} || {b}")
        return 0

    answerer = get_shared_answerer()

    results: list[dict[str, Any]] = []
    for index, (a, b) in enumerate(pairs, start=1):
        forward = _ask(answerer, question, a, b)
        backward = _ask(answerer, question, b, a)
        edge = forward["verdict"] == "yes" and backward["verdict"] == "yes"
        disagree = (
            forward["verdict"] != "unparsed"
            and backward["verdict"] != "unparsed"
            and forward["verdict"] != backward["verdict"]
        )
        entry = {
            "pair": index,
            "a": a,
            "b": b,
            "theme_a": theme_of[a],
            "theme_b": theme_of[b],
            "same_theme": theme_of[a] == theme_of[b],
            "a_then_b": forward,
            "b_then_a": backward,
            "edge": edge,
            "order_disagrees": disagree,
            "unparsed": forward["verdict"] == "unparsed" or backward["verdict"] == "unparsed",
        }
        results.append(entry)
        print(
            f"[{index:2d}/{len(pairs)}] t{theme_of[a]}/t{theme_of[b]} "
            f"{forward['verdict']:>8}/{backward['verdict']:<8} edge={edge} "
            f"{a[:28]!r} | {b[:28]!r}"
        )

    edges = {(min(item["a"], item["b"]), max(item["a"], item["b"])) for item in results if item["edge"]}
    label_of = components(texts, edges)
    purity_result = purity(rows, label_of)
    connectivity = theme_connectivity(theme_of, label_of, edges)

    within = [item for item in results if item["same_theme"]]
    cross = [item for item in results if not item["same_theme"]]
    parsed_both = [item for item in results if not item["unparsed"]]

    payload = {
        "milestone": "M21",
        "step": "stance pair diagnostic (upper bound, not a mechanism)",
        "variant": args.variant,
        "method": f"{len(pairs) * 2} frozen-reader calls; pairwise yes/no on both orderings",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "reader": {
            "model": FROZEN_MODEL,
            "temperature": FROZEN_TEMPERATURE,
            "seed": FROZEN_SEED,
            "config_sha256": frozen_config_sha256(),
        },
        "prompt": {"question": question, "question_sha256": sha256_of(question)},
        "declared_before_run": {
            "edge": "yes in both orderings",
            "unparsed_policy": "not an edge; reported, never counted as yes",
            "purity_gate": f">= {PURITY_GATE}/20",
            "separation": "out of scope (no distractor in this pair set)",
        },
        "pool": {
            "observations": len(texts),
            "themes": sorted(set(theme_of.values())),
            "pairs": len(pairs),
            "calls": len(pairs) * 2,
        },
        "results": {
            "purity": purity_result,
            "edges": len(edges),
            "groups": label_of,
            "group_count": len(set(label_of.values())),
            "theme_connectivity": connectivity,
            "within_theme_edges": sum(1 for item in within if item["edge"]),
            "within_theme_pairs": len(within),
            "cross_theme_edges": sum(1 for item in cross if item["edge"]),
            "cross_theme_pairs": len(cross),
            "order_disagreements": sum(1 for item in results if item["order_disagrees"]),
            "order_disagreement_rate": (
                round(sum(1 for item in results if item["order_disagrees"]) / len(parsed_both), 4)
                if parsed_both
                else None
            ),
            "pairs_with_unparsed": sum(1 for item in results if item["unparsed"]),
            "unparsed_answers": sum(
                1
                for item in results
                for side in ("a_then_b", "b_then_a")
                if item[side]["verdict"] == "unparsed"
            ),
        },
        "pairs": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print(
        f"purity {purity_result['purity']}/{purity_result['n']}"
        f" (gate >= {PURITY_GATE}) passes={purity_result['passes_gate']}"
    )
    print(
        f"edges {len(edges)} groups {payload['results']['group_count']}"
        f" within {payload['results']['within_theme_edges']}/{len(within)}"
        f" cross {payload['results']['cross_theme_edges']}/{len(cross)}"
    )
    print(
        f"order disagreements {payload['results']['order_disagreements']}"
        f" ({payload['results']['order_disagreement_rate']})"
        f" unparsed pairs {payload['results']['pairs_with_unparsed']}"
        f" unparsed answers {payload['results']['unparsed_answers']}"
    )
    for theme, item in connectivity.items():
        print(
            f"theme {theme}: distinct groups {item['distinct_groups']}"
            f" within edges {item['within_theme_edges']}/{item['within_theme_pairs']}"
            f" closed {item['one_closed_group']}"
        )
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
