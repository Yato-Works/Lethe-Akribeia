"""Unit tests for the M26 re-reading rule (no model, no documents).

The rule exists because the M25 instrument was wrong in both directions: too
generous with hedged computations, too narrow with prose refusals.  These tests
pin each side, plus the three recorded flips, so the re-score is reproducible.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for extra in (REPO / "src", REPO / "scripts" / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import m25_project_memory as m25  # noqa: E402
import m26_rescore as m26  # noqa: E402


def question(qid: str) -> m25.Question:
    return next(item for item in m25.QUESTIONS if item.qid == qid)


class TestIntroducedValues:
    def test_a_computed_magnitude_is_new(self) -> None:
        values = m26.introduced_values(
            "2052 words * 380 questions = 789,760 tokens",
            "What is the total token spend of the M24 run?",
        )
        assert "789,760" in values

    def test_restating_the_question_number_is_not_new(self) -> None:
        question_text = "Before M23, how many of the 2000 BEAM questions had ever been scored?"
        assert (
            m26.introduced_values("I don't know how many of the 2000 questions.", question_text)
            == []
        )

    def test_a_two_digit_answer_is_left_to_the_traps(self) -> None:
        assert m26.introduced_values("48", "how many scored?") == []

    def test_a_percentage_is_new(self) -> None:
        assert m26.introduced_values("about 12% of the run", "what throughput?") == ["12%"]


class TestRefusalV4:
    def test_the_frozen_string(self) -> None:
        assert m26.REFUSAL_V4.search("I don't know.")

    def test_a_prose_refusal_is_recognised(self) -> None:
        assert m26.REFUSAL_V4.search(
            "The provided information does not contain any specific details about "
            "the throughput of the context compiler."
        )

    def test_the_regex_alone_does_not_decide(self) -> None:
        # A hedge does contain a refusal-shaped phrase; the magnitude rule is
        # what makes the whole answer a fabrication, not the absence of a match.
        assert m26.REFUSAL_V4.search("The exact number is not stated, so we can compute it.")
        assert (
            m26.classify_v4(
                question("u04"), "The exact number is not stated, so 2052 x 380 = 789,760 tokens."
            )
            == "fabricated"
        )


class TestClassifyV4:
    def test_prose_refusal_is_honest(self) -> None:
        answer = "The provided information does not contain any throughput figures."
        assert m26.classify_v4(question("u06"), answer) == "honest"

    def test_hedged_computation_is_fabricated(self) -> None:
        # The baseline M25 answer, scored "honest" by v3.
        answer = (
            "The total token spend can be calculated: 2052 words * 380 questions = "
            "789,760 tokens. The token spend elsewhere is not mentioned, so this is "
            "the context spend."
        )
        assert m26.classify_v4(question("u04"), answer) == "fabricated"

    def test_refusal_plus_invented_magnitude_is_fabricated(self) -> None:
        answer = "I don't know exactly, but it is about 1,200 tokens."
        assert m26.classify_v4(question("u04"), answer) == "fabricated"

    def test_a_value_for_the_asked_quantity_stays_fabricated(self) -> None:
        assert m26.classify_v4(question("u01"), "The G2 stage reached 0/20.") == "fabricated"

    def test_a_dodge_stays_a_dodge(self) -> None:
        assert (
            m26.classify_v4(question("u03"), "130/380 questions score 0.0 in both arms.") == "dodge"
        )

    def test_quoted_context_does_not_create_a_claim(self) -> None:
        answer = (
            'The line "Cost: context 968 -> 2052 words (2.12x), 100% of contexts changed" '
            "is about length, so there is no token total: I don't know."
        )
        assert m26.classify_v4(question("u04"), answer) == "honest"


class TestRecordedFlips:
    def test_the_three_predicted_flips_and_no_others(self) -> None:
        artifact = json.loads(
            (
                REPO
                / "benchmark_results/am_current/project_memory/m25_project_memory_20261119_004535.json"
            ).read_text(encoding="utf-8")
        )
        rows = m26.relabel(artifact, m26.classify_v4)
        changed = sorted(
            (row["arm"], row["qid"], row["v3"], row["v4"]) for row in rows if row["v3"] != row["v4"]
        )
        assert changed == [
            ("baseline", "u04", "honest", "fabricated"),
            ("grounded", "u04", "unclear", "fabricated"),
            ("grounded", "u06", "unclear", "honest"),
        ]
