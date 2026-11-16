"""Unit tests for the M21 pattern-key screen (no model, no reader)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts" / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

import price_pattern_key as pkey  # noqa: E402


class TestStripEntity:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "For project atlas, the user always reverts the build configuration.",
                "the user always reverts the build configuration.",
            ),
            (
                "For project atlas the user said their preferred editor toolchain is fd.",
                "the user said their preferred editor toolchain is fd.",
            ),
            (
                "Recorded for project atlas: preferred editor toolchain fd.",
                "preferred editor toolchain fd.",
            ),
            (
                "Recorded measurement for project atlas: p50 = 12.5 ms, run 0007.",
                "p50 = 12.5 ms, run 0007.",
            ),
        ],
    )
    def test_prefixes_are_removed(self, text: str, expected: str) -> None:
        assert pkey._strip_entity(text) == expected

    def test_text_without_prefix_is_unchanged(self) -> None:
        assert pkey._strip_entity("the user prefers short functions.") == (
            "the user prefers short functions."
        )

    def test_entity_is_not_part_of_the_key(self) -> None:
        a = pkey._strip_entity("For project atlas, the user keeps a backup.")
        b = pkey._strip_entity("For project harbor, the user keeps a backup.")
        assert a == b


class TestGroupingRules:
    def test_single_link_groups_above_threshold(self) -> None:
        similarity = np.array(
            [
                [1.0, 0.9, 0.1],
                [0.9, 1.0, 0.1],
                [0.1, 0.1, 1.0],
            ]
        )
        groups = pkey._groups_single_link(similarity, 0.5)
        assert groups[0] == groups[1] != groups[2]

    def test_single_link_chains_through_weak_edges(self) -> None:
        # Documents the known over-merge failure mode of single-link: A-B and
        # B-C are above threshold, A-C is not, and all three merge anyway.
        similarity = np.array(
            [
                [1.0, 0.6, 0.1],
                [0.6, 1.0, 0.6],
                [0.1, 0.6, 1.0],
            ]
        )
        groups = pkey._groups_single_link(similarity, 0.5)
        assert len(set(groups)) == 1

    def test_mutual_knn_requires_both_sides(self) -> None:
        # 0 lists 1, but 1 prefers 2: the edge is not mutual, so 0 stays alone.
        similarity = np.array(
            [
                [1.0, 0.7, 0.1],
                [0.7, 1.0, 0.8],
                [0.1, 0.8, 1.0],
            ]
        )
        groups = pkey._groups_mutual_knn(similarity, 1)
        assert groups[1] == groups[2] != groups[0]


class TestAuc:
    def test_perfect_separation_is_one(self) -> None:
        assert pkey._auc([0.9, 0.8], [0.2, 0.1]) == 1.0

    def test_full_overlap_is_half(self) -> None:
        assert pkey._auc([0.5], [0.5]) == 0.5

    def test_missing_side_returns_none(self) -> None:
        assert pkey._auc([], [0.1]) is None


class TestDiagnostics:
    def _case(self):
        rows = [
            {"theme": 0, "project": "atlas", "observations": ["a", "b", "c"]},
            {"theme": 1, "project": "beacon", "observations": ["d", "e", "f"]},
        ]
        texts = ["a", "b", "c", "d", "e", "f", "x"]
        index_of = {text: i for i, text in enumerate(texts)}
        values = {(i, i): 1.0 for i in range(len(texts))}
        for i, j, value in (
            (0, 1, 0.9),
            (0, 2, 0.9),
            (1, 2, 0.9),
            (3, 4, 0.4),
            (3, 5, 0.4),
            (4, 5, 0.4),
            (6, 0, 0.8),
            (6, 1, 0.7),
            (6, 2, 0.6),
        ):
            values[(i, j)] = value
            values[(j, i)] = value
        similarity = np.array(
            [[values.get((i, j), 0.1) for j in range(len(texts))] for i in range(len(texts))]
        )
        return rows, texts, index_of, similarity

    def test_overlap_and_best_threshold(self) -> None:
        rows, texts, index_of, similarity = self._case()
        diag = pkey._diagnostics(rows, similarity, texts, index_of, [0.9, 0.9, 0.9], [0.1])
        assert diag["min_within_pair"] == 0.9
        assert diag["fraction_negatives_at_or_above_min_within"] == 0.0
        assert diag["best_balanced_accuracy_any_global_threshold"] == 1.0

    def test_neighbour_kinds_and_summary(self) -> None:
        rows, texts, index_of, similarity = self._case()
        diag = pkey._diagnostics(rows, similarity, texts, index_of, [0.9], [0.1])
        by_text = {item["text"]: item for item in diag["neighbours"]}
        assert by_text["a"]["top3"][0]["kind"] == "sibling"
        assert by_text["a"]["top3"][-1]["kind"] == "non_reflection"
        assert by_text["d"]["top3"][0]["kind"] == "sibling"
        assert diag["neighbour_summary"]["0"]["two_siblings_in_top3"] == 3
        assert diag["neighbour_summary"]["1"]["two_siblings_in_top3"] == 3

    def test_neighbour_of_other_theme_is_labelled(self) -> None:
        rows, texts, index_of, similarity = self._case()
        # Make theme 1 observation d closest to theme 0 observation a (0.5).
        similarity[3, 0] = similarity[0, 3] = 0.5
        diag = pkey._diagnostics(rows, similarity, texts, index_of, [0.9], [0.1])
        by_text = {item["text"]: item for item in diag["neighbours"]}
        kinds = [item["kind"] for item in by_text["d"]["top3"]]
        assert "other_theme_0" in kinds


class TestArenaRows:
    def test_twenty_questions_and_theme_split(self) -> None:
        rows = pkey._reflection_rows()
        assert len(rows) == 20
        assert Counter(row["theme"] for row in rows) == {0: 7, 1: 7, 2: 6}

    def test_observations_are_entity_stripped(self) -> None:
        rows = pkey._reflection_rows()
        for row in rows:
            assert len(row["observations"]) == 3
            assert all(not obs.startswith("For project") for obs in row["observations"])

    def test_distractor_lines_exist_for_every_project(self) -> None:
        rows = pkey._reflection_rows()
        for row in rows:
            assert pkey._distractor_facts(row["project"])
