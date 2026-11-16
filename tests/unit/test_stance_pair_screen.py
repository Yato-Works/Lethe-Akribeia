"""Unit tests for the M21 stance pair diagnostic (no model, no reader)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts" / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

import price_stance_pairs as pairs  # noqa: E402


class TestParseVerdict:
    def test_one_word_answers(self) -> None:
        assert pairs.parse_verdict("yes") == "yes"
        assert pairs.parse_verdict("no") == "no"

    def test_case_and_punctuation_are_ignored(self) -> None:
        assert pairs.parse_verdict("Yes.") == "yes"
        assert pairs.parse_verdict("No!") == "no"

    def test_short_sentence_is_accepted(self) -> None:
        assert pairs.parse_verdict("No, they do not.") == "no"
        assert pairs.parse_verdict("Yes, both show the same habit.") == "yes"

    def test_both_words_is_unparsed(self) -> None:
        # A model that argues both sides has not answered a one-word question.
        assert pairs.parse_verdict("Yes and no.") == "unparsed"

    def test_neither_word_is_unparsed(self) -> None:
        for answer in ("", "I don't know.", "Maybe.", "It depends."):
            assert pairs.parse_verdict(answer) == "unparsed"

    def test_substrings_do_not_count(self) -> None:
        # "know", "not", "none" must not be read as "no".
        for answer in ("I don't know.", "None.", "Not enough information."):
            assert pairs.parse_verdict(answer) == "unparsed"


class TestPairs:
    def test_nine_texts_make_thirty_six_unordered_pairs(self) -> None:
        texts = [f"t{i}" for i in range(9)]
        built = pairs.build_pairs(texts)
        assert len(built) == 36
        assert len({frozenset(pair) for pair in built}) == 36
        assert all(a != b for a, b in built)

    def test_pair_order_follows_the_input_list(self) -> None:
        # The caller passes sorted texts (`_unique_texts`); the builder keeps the
        # given order as the canonical A/B order and never re-sorts.
        assert pairs.build_pairs(["b", "a"]) == [("b", "a")]
        assert pairs.build_pairs(["a", "b"]) == [("a", "b")]

    def test_context_labels_both_sides_and_keeps_order(self) -> None:
        context = pairs.context_for("first text", "second text")
        assert context == "Observation A: first text\nObservation B: second text"
        swapped = pairs.context_for("second text", "first text")
        assert swapped != context

    def test_question_prompts_are_one_yes_no_question(self) -> None:
        for question in pairs.QUESTIONS.values():
            assert question.count("?") == 1
            assert "yes or no" in question
            assert len(question) < 200

    def test_control_differs_from_primary(self) -> None:
        assert pairs.QUESTIONS["primary"] != pairs.QUESTIONS["control"]


class TestArenaObservations:
    def test_nine_texts_three_per_theme(self) -> None:
        import price_pattern_key as pkey

        rows = pkey._reflection_rows()
        texts = pairs._unique_texts(rows)
        assert len(texts) == 9
        theme_of = pairs._theme_of(rows)
        assert Counter(theme_of.values()) == {0: 3, 1: 3, 2: 3}

    def test_each_text_belongs_to_one_theme(self) -> None:
        import price_pattern_key as pkey

        rows = pkey._reflection_rows()
        # Raises on a conflict; the arena plants each theme's three observations
        # once and repeats them across projects, so this must not raise.
        assert len(pairs._theme_of(rows)) == 9


class TestComponents:
    def test_chain_merges_all(self) -> None:
        labels = pairs.components(["a", "b", "c"], {("a", "b"), ("b", "c")})
        assert len(set(labels.values())) == 1

    def test_no_edges_leaves_every_text_alone(self) -> None:
        labels = pairs.components(["a", "b", "c"], set())
        assert len(set(labels.values())) == 3

    def test_separate_edges_stay_separate(self) -> None:
        labels = pairs.components(["a", "b", "c", "d"], {("a", "b")})
        assert labels["a"] == labels["b"]
        assert labels["c"] != labels["a"]
        assert labels["d"] != labels["c"]

    def test_labels_are_compact(self) -> None:
        labels = pairs.components(["a", "b", "c"], {("a", "b")})
        assert sorted(set(labels.values())) == [0, 1]


class TestPurity:
    def test_one_group_passes_every_row(self) -> None:
        rows = [
            {"question_id": "q0", "theme": 0, "project": "p", "observations": ["a", "b", "c"]},
            {"question_id": "q1", "theme": 1, "project": "q", "observations": ["d", "e", "f"]},
        ]
        label_of = {text: 0 for text in "abcdef"}
        result = pairs.purity(rows, label_of)
        assert result["purity"] == 2
        assert all(row["passes"] for row in result["rows"])
        # The gate is 15/20, so two passing rows are not a pass.
        assert result["passes_gate"] is False

    def test_gate_needs_fifteen_of_twenty(self) -> None:
        rows = [
            {"question_id": f"q{i}", "theme": 0, "project": "p", "observations": ["a", "b", "c"]}
            for i in range(20)
        ]
        merged = pairs.purity(rows, {"a": 0, "b": 0, "c": 0})
        assert merged["purity"] == 20 and merged["passes_gate"] is True

    def test_gate_boundary_is_inclusive(self) -> None:
        rows = [
            {"question_id": f"q{i}", "theme": 0, "project": "p", "observations": [f"a{i}", "b", "c"]}
            for i in range(20)
        ]
        label_of = {"b": 0, "c": 0}
        for i in range(15):
            label_of[f"a{i}"] = 0
        for i in range(15, 20):
            label_of[f"a{i}"] = 1
        assert pairs.purity(rows, label_of)["purity"] == 15
        assert pairs.purity(rows, label_of)["passes_gate"] is True

        # Breaking one already-passing row takes it below the gate.
        label_of["a0"] = 2
        assert pairs.purity(rows, label_of)["purity"] == 14
        assert pairs.purity(rows, label_of)["passes_gate"] is False

    def test_split_row_does_not_pass(self) -> None:
        rows = [
            {"question_id": "q0", "theme": 0, "project": "p", "observations": ["a", "b", "c"]},
        ]
        result = pairs.purity(rows, {"a": 0, "b": 0, "c": 1})
        assert result["purity"] == 0
        assert result["rows"][0]["distinct_groups"] == 2
        assert result["passes_gate"] is False

    def test_gate_is_the_g1_bar(self) -> None:
        assert pairs.PURITY_GATE == 15


class TestThemeConnectivity:
    def _case(self, foreign_edge: bool = False):
        theme_of = {"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 1}
        edges = {("a", "b"), ("b", "c")}
        if foreign_edge:
            edges.add(("c", "d"))
        label_of = pairs.components(sorted(theme_of), edges)
        return theme_of, label_of, edges

    def test_three_members_in_one_group_is_closed(self) -> None:
        theme_of, label_of, edges = self._case()
        result = pairs.theme_connectivity(theme_of, label_of, edges)
        assert result["0"]["distinct_groups"] == 1
        assert result["0"]["one_closed_group"] is True
        assert result["0"]["within_theme_edges"] == 2
        assert result["1"]["one_closed_group"] is False

    def test_foreign_member_breaks_closure(self) -> None:
        theme_of, label_of, edges = self._case(foreign_edge=True)
        result = pairs.theme_connectivity(theme_of, label_of, edges)
        assert result["0"]["distinct_groups"] == 1
        assert result["0"]["one_closed_group"] is False

    def test_theme_keys_are_strings_for_json(self) -> None:
        theme_of, label_of, edges = self._case()
        result = pairs.theme_connectivity(theme_of, label_of, edges)
        assert set(result) == {"0", "1"}
