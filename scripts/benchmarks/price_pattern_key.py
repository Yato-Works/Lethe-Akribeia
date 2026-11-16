"""Price an ingest-side pattern key with zero LLM calls (M21, gate G1, track B).

The M20 null had a structural cause: grouping observations by *entity* is not
grouping them by *pattern*.  The replacement key is a kind of behaviour, so the
first question is not "does the digest help the reader" but "can a key derived
from the observation text alone put the three observations of a pattern in one
group, and keep the fluent single-line distractor out of it".

This script answers that with embeddings and **no reader calls**:

* collect every entity-scoped fact from the arena history;
* strip the entity from the text (the contract says a key is not an entity);
* build groups under two pre-registered rules -- single-link at a fixed cosine
  threshold (R1) and threshold-free mutual kNN (R2);
* measure target purity, separation from the "preferred editor toolchain"
  line, over-merge across the three planted themes, and a threshold-free AUC.

The planted grouping is used as a **measurement oracle only**.  It never enters
the key, the grouping, or any prompt; the key function sees one fact string and
nothing else.

Pre-registration: `design_docs/v4_world_class/M21_PATTERN_KEY_PROTOCOL.md`.
Both rules and the thresholds below were fixed before the first run.

Usage::

    python scripts/benchmarks/price_pattern_key.py
    python scripts/benchmarks/price_pattern_key.py --model all-MiniLM-L6-v2
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from artificial_memory.research.benchmarks.arena import (  # noqa: E402
    ARENA_VERSION,
    PROJECTS,
    QUESTIONS_PER_CATEGORY,
    THEME_OBSERVATIONS,
    ArenaCategory,
    build_dataset,
    build_scenarios,
)

OUT_PATH = ROOT / "benchmark_results" / "am_current" / "pattern_key_screen.json"

# Pre-registered rules (fixed before the first run; see the protocol, G1).
R1_THRESHOLD = 0.50  # single-link: an edge at cosine >= 0.50, groups = components
R2_NEIGHBOURS = 2  # mutual kNN: both sides must list the other in their top 2

DISTRACTOR_MARKER = "preferred editor toolchain"

_ALL_FACTS: list[str] | None = None

_ENTITY_PREFIX = re.compile(
    r"^(?:Recorded (?:measurement )?for project [a-z]+:\s*|For project [a-z]+[,\s]+)"
)


# ---------------------------------------------------------------- extraction


def _strip_entity(text: str) -> str:
    """Remove the leading entity phrase; the key must not be an entity."""
    return _ENTITY_PREFIX.sub("", text.strip(), count=1).strip()


def _entity_scoped_facts() -> list[str]:
    """Every fact in the shared history that names a project."""
    global _ALL_FACTS
    if _ALL_FACTS is not None:
        return _ALL_FACTS
    facts: list[str] = []
    seen: set[str] = set()
    for scenario in build_scenarios():
        for turn in scenario.turns:
            content = turn.content
            if "project " not in content.lower():
                continue
            if content in seen:
                continue
            seen.add(content)
            facts.append(content)
    _ALL_FACTS = facts
    return facts


def _reflection_rows() -> list[dict[str, Any]]:
    """For each reflection question: its project, its 3 observations, theme."""
    dataset = build_dataset(version=ARENA_VERSION)
    rows: list[dict[str, Any]] = []
    questions = [
        q
        for q in dataset.questions
        if q.category == ArenaCategory.REFLECTION_REINTERPRETATION
    ]
    questions.sort(key=lambda q: q.question_id)
    for question in questions[:QUESTIONS_PER_CATEGORY]:
        text = question.question
        project = next((p for p in PROJECTS if f"project {p}" in text.lower()), None)
        if project is None:
            raise RuntimeError(f"cannot resolve project for {question.question_id}")
        observations: list[str] = []
        theme_index: int | None = None
        for index, theme in enumerate(THEME_OBSERVATIONS):
            if all(any(obs in fact for fact in _entity_facts(project)) for obs in theme):
                observations = [
                    _strip_entity(f"For project {project}, {obs}.")
                    for obs in theme
                ]
                theme_index = index
                break
        if theme_index is None or len(observations) != 3:
            raise RuntimeError(f"cannot reconstruct theme for {question.question_id}")
        rows.append(
            {
                "question_id": question.question_id,
                "project": project,
                "theme": theme_index,
                "observations": observations,
            }
        )
    return rows


_FACT_CACHE: dict[str, list[str]] = {}


def _entity_facts(project: str) -> list[str]:
    if project not in _FACT_CACHE:
        marker = f"project {project}"
        _FACT_CACHE[project] = [
            fact for fact in _entity_scoped_facts() if marker in fact.lower()
        ]
    return _FACT_CACHE[project]


def _distractor_facts(project: str) -> list[str]:
    return [fact for fact in _entity_facts(project) if DISTRACTOR_MARKER in fact.lower()]


# ---------------------------------------------------------------- grouping


def _cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    return vectors @ vectors.T


def _union_find(n: int, edges: Iterable[tuple[int, int]]) -> list[int]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    return [find(i) for i in range(n)]


def _groups_single_link(similarity: np.ndarray, threshold: float) -> list[int]:
    n = similarity.shape[0]
    edges = [
        (i, j)
        for i, j in itertools.combinations(range(n), 2)
        if similarity[i, j] >= threshold
    ]
    return _union_find(n, edges)


def _groups_mutual_knn(similarity: np.ndarray, k: int) -> list[int]:
    n = similarity.shape[0]
    ranked = np.argsort(-similarity, axis=1)
    top: list[set[int]] = []
    for i in range(n):
        neighbours = [int(j) for j in ranked[i] if j != i][:k]
        top.append(set(neighbours))
    edges = [(i, j) for i in range(n) for j in top[i] if i in top[j] and i < j]
    return _union_find(n, edges)


# ---------------------------------------------------------------- metrics


def _auc(positives: Sequence[float], negatives: Sequence[float]) -> float | None:
    if not positives or not negatives:
        return None
    pos = np.asarray(positives, dtype=float)
    neg = np.asarray(negatives, dtype=float)
    wins = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((wins + 0.5 * ties) / (len(pos) * len(neg)))


def _score_rule(
    name: str,
    groups: list[int],
    texts: list[str],
    rows: list[dict[str, Any]],
    similarity: np.ndarray,
    index_of: dict[str, int],
) -> dict[str, Any]:
    group_members: dict[int, set[str]] = defaultdict(set)
    for text, group in zip(texts, groups):
        group_members[group].add(text)

    purity_rows: list[dict[str, Any]] = []
    for row in rows:
        members = [group_members[groups[index_of[text]]] for text in row["observations"]]
        shared = set.intersection(*members)
        distractor_texts = [_strip_entity(fact) for fact in _distractor_facts(row["project"])]
        known = [text for text in distractor_texts if text in index_of]
        distractor_ok: bool | None = None
        if known:
            distractor_ok = all(
                groups[index_of[text]] != groups[index_of[obs]]
                for text in known
                for obs in row["observations"]
            )
        purity_rows.append(
            {
                "question_id": row["question_id"],
                "theme": row["theme"],
                "group_count": len(set(groups[index_of[t]] for t in row["observations"])),
                "one_group": bool(shared),
                "distractor_separated": distractor_ok,
                "group_sizes": sorted(len(m) for m in members),
            }
        )

    # Over-merge: a group containing observations from more than one theme.
    theme_by_text: dict[str, int] = {}
    for row in rows:
        for text in row["observations"]:
            theme_by_text[text] = row["theme"]
    themes_per_group: dict[int, set[int]] = defaultdict(set)
    for text, group in zip(texts, groups):
        if text in theme_by_text:
            themes_per_group[group].add(theme_by_text[text])
    over_merge = sum(1 for themes in themes_per_group.values() if len(themes) > 1)

    by_theme: dict[int, dict[str, int]] = defaultdict(lambda: {"n": 0, "purity": 0})
    for item in purity_rows:
        by_theme[item["theme"]]["n"] += 1
        by_theme[item["theme"]]["purity"] += int(item["one_group"])

    separated = [item for item in purity_rows if item["distractor_separated"] is not None]
    return {
        "rule": name,
        "groups": len(set(groups)),
        "singletons": sum(1 for g in set(groups) if len(group_members[g]) == 1),
        "purity": sum(int(item["one_group"]) for item in purity_rows),
        "purity_by_theme": {
            str(theme): {"n": value["n"], "purity": value["purity"]}
            for theme, value in sorted(by_theme.items())
        },
        "separation": sum(int(bool(item["distractor_separated"])) for item in separated),
        "separation_n": len(separated),
        "over_merge_groups": over_merge,
        "rows": purity_rows,
    }


# ---------------------------------------------------------------- diagnostics


def _diagnostics(
    rows: Sequence[dict[str, Any]],
    similarity: np.ndarray,
    texts: list[str],
    index_of: dict[str, int],
    positives: Sequence[float],
    negatives: Sequence[float],
) -> dict[str, Any]:
    """Post-hoc, non-gated description of *why* a rule fails.

    None of these numbers can promote a track: the gate was fixed in the
    protocol.  They exist so a failure is attributed (representation vs rule)
    instead of being reported as an unexplained zero.
    """
    pos = np.asarray(positives, dtype=float)
    neg = np.asarray(negatives, dtype=float)
    min_pos = float(pos.min()) if len(pos) else None
    quantiles = {
        str(q): float(np.percentile(neg, q)) for q in (50, 90, 95, 99)
    } if len(neg) else {}
    overlap = float((neg >= min_pos).mean()) if min_pos is not None else None
    best_global = None
    if len(pos) and len(neg):
        grid = np.unique(np.round(np.concatenate([pos, neg]), 3))
        best_global = float(
            max(((pos >= t).mean() + (neg < t).mean()) / 2 for t in grid)
        )

    by_theme: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        idx = [index_of[text] for text in row["observations"]]
        for a, b in itertools.combinations(idx, 2):
            by_theme[str(row["theme"])].append(round(float(similarity[a, b]), 4))

    labels: dict[str, tuple[int, str]] = {}
    for row in rows:
        for text in row["observations"]:
            labels[text] = (row["theme"], row["project"])

    neighbours: list[dict[str, Any]] = []
    for text, (theme, project) in sorted(labels.items(), key=lambda kv: (kv[1][0], kv[0])):
        i = index_of[text]
        ranked = [int(j) for j in np.argsort(-similarity[i]) if j != i][:3]
        described = []
        for j in ranked:
            other = texts[j]
            if other in labels:
                other_theme, _ = labels[other]
                kind = "sibling" if other_theme == theme else f"other_theme_{other_theme}"
            else:
                kind = "non_reflection"
            described.append(
                {"similarity": round(float(similarity[i, j]), 4), "kind": kind, "text": other}
            )
        neighbours.append({"text": text, "theme": theme, "project": project, "top3": described})

    summary: dict[str, dict[str, int]] = defaultdict(
        lambda: {"observations": 0, "two_siblings_in_top3": 0, "sibling_rank1": 0}
    )
    for item in neighbours:
        bucket = summary[str(item["theme"])]
        bucket["observations"] += 1
        bucket["two_siblings_in_top3"] += int(
            sum(1 for n in item["top3"] if n["kind"] == "sibling") >= 2
        )
        bucket["sibling_rank1"] += int(bool(item["top3"]) and item["top3"][0]["kind"] == "sibling")

    return {
        "note": "post-hoc, not gated",
        "within_question_by_theme": {k: sorted(v) for k, v in sorted(by_theme.items())},
        "negative_quantiles": quantiles,
        "min_within_pair": min_pos,
        "fraction_negatives_at_or_above_min_within": overlap,
        "best_balanced_accuracy_any_global_threshold": best_global,
        "neighbour_summary": {k: dict(v) for k, v in sorted(summary.items())},
        "neighbours": neighbours,
    }


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--out", default=str(OUT_PATH))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)

    rows = _reflection_rows()
    facts = _entity_scoped_facts()
    texts = [_strip_entity(fact) for fact in facts]
    # Deduplicate identical stripped texts: multiplicities do not change groups.
    unique_texts = sorted(set(texts))
    index_of = {text: i for i, text in enumerate(unique_texts)}

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model, device="cpu")
    vectors = model.encode(
        unique_texts,
        normalize_embeddings=True,
        batch_size=args.batch_size,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    similarity = _cosine_matrix(vectors)

    rules = {
        "R1_single_link": _groups_single_link(similarity, R1_THRESHOLD),
        "R2_mutual_knn": _groups_mutual_knn(similarity, R2_NEIGHBOURS),
    }

    # Threshold-free separation of the target pairs from cross-theme pairs.
    positives: list[float] = []
    negatives: list[float] = []
    distractor_sims: list[float] = []
    for row in rows:
        idx = [index_of[text] for text in row["observations"]]
        for a, b in itertools.combinations(idx, 2):
            positives.append(float(similarity[a, b]))
        for fact in _distractor_facts(row["project"]):
            text = _strip_entity(fact)
            if text in index_of:
                d = index_of[text]
                distractor_sims.extend(float(similarity[d, i]) for i in idx)
    for row_a, row_b in itertools.combinations(rows, 2):
        if row_a["theme"] == row_b["theme"]:
            continue
        for text_a in row_a["observations"]:
            for text_b in row_b["observations"]:
                negatives.append(float(similarity[index_of[text_a], index_of[text_b]]))

    per_rule = {
        name: _score_rule(name, groups, unique_texts, rows, similarity, index_of)
        for name, groups in rules.items()
    }
    diagnostics = _diagnostics(rows, similarity, unique_texts, index_of, positives, negatives)

    payload = {
        "milestone": "M21",
        "gate_id": "G1",
        "track": "B (embeddings)",
        "method": "0 LLM calls; sentence embeddings + pre-registered grouping rules",
        "arena_version": ARENA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "rules_declared_before_run": {
            "R1_single_link": {"threshold": R1_THRESHOLD},
            "R2_mutual_knn": {"k": R2_NEIGHBOURS},
        },
        "pool": {
            "facts": len(facts),
            "unique_stripped_texts": len(unique_texts),
            "entities": len(PROJECTS),
            "reflection_questions": len(rows),
        },
        "similarity": {
            "within_question_mean": float(np.mean(positives)) if positives else None,
            "cross_theme_mean": float(np.mean(negatives)) if negatives else None,
            "distractor_vs_observation_mean": (
                float(np.mean(distractor_sims)) if distractor_sims else None
            ),
            "auc_within_vs_cross_theme": _auc(positives, negatives),
            "positive_pairs": len(positives),
            "negative_pairs": len(negatives),
        },
        "results": per_rule,
        "diagnostics": diagnostics,
        "gate": {
            "purity_threshold": 15,
            "separation_threshold": 20,
            "over_merge_max": 1,
        },
    }
    for name, result in per_rule.items():
        result["passes_gate"] = (
            result["purity"] >= 15
            and result["separation"] == result["separation_n"] == 20
            and result["over_merge_groups"] <= 1
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "results"}, indent=2))
    for name, result in per_rule.items():
        print(
            f"{name}: purity {result['purity']}/{len(rows)}"
            f" separation {result['separation']}/{result['separation_n']}"
            f" over_merge {result['over_merge_groups']}"
            f" groups {result['groups']} singletons {result['singletons']}"
            f" passes {result['passes_gate']}"
        )
    print(
        "diagnostics: "
        f"min within pair {diagnostics['min_within_pair']}"
        f", negatives above it {diagnostics['fraction_negatives_at_or_above_min_within']:.1%}"
        f", best global threshold {diagnostics['best_balanced_accuracy_any_global_threshold']:.3f}"
    )
    print("neighbour summary:", json.dumps(diagnostics["neighbour_summary"]))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
