"""Unit tests for M31, the two-pass reader contract (no model calls).

The run is frozen in the artifact: 192 answers (32 questions x 3 repeats x 2
arms), the 32 shared contexts, and pass 1's output for every treatment answer.
These tests pin the corpus, the instructions, the measured endpoints, the
pre-registered gates and the decision, so a later edit cannot quietly turn the
failed accuracy gate into an adoption.  The analysis is recomputed from the
stored answers.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for extra in (REPO / "src", REPO / "scripts" / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import m25_project_memory as m25  # noqa: E402
import m31_quote_contract as m31  # noqa: E402
from artificial_memory.recall import answer_audit as aa  # noqa: E402


def artifact() -> dict:
    return json.loads(m31.OUT.read_text(encoding="utf-8"))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def exact_found(quote: str, context: str) -> bool:
    """Containment, ignoring surrounding quote marks: the P4 measure."""
    text = quote.strip()
    for opener, closer in (('"', '"'), ("\u201c", "\u201d"), ("`", "`")):
        if len(text) > 2 and text.startswith(opener) and text.endswith(closer):
            text = text[1:-1].strip()
    return aa._normalise(text) in aa._normalise(context)


def value_only(text: str) -> bool:
    return bool(aa._values(text)) and not re.search(r"[A-Za-z]{3,}", text)


# ---------------------------------------------------------------- inputs


class TestFrozenInputs:
    def test_the_corpus_is_the_pinned_snapshot(self) -> None:
        corpus = artifact()["corpus"]
        assert corpus["sha256"] == m31.CORPUS_SHA256
        assert corpus["chunks"] == 658
        assert corpus["chars"] == 557820

    def test_every_context_still_matches_its_hash(self) -> None:
        contexts = artifact()["contexts"]
        assert len(contexts) == 32
        for qid, entry in contexts.items():
            assert sha(entry["text"]) == entry["sha256"], qid

    def test_two_arms_and_three_repeats_for_every_question(self) -> None:
        answers = artifact()["answers"]
        assert len(answers) == 192
        for question in m25.QUESTIONS:
            for arm in m31.ARMS:
                repeats = sorted(
                    row["repeat"]
                    for row in answers
                    if row["qid"] == question.qid and row["arm"] == arm
                )
                assert repeats == [1, 2, 3], (question.qid, arm)

    def test_only_the_treatment_has_a_first_pass(self) -> None:
        for row in artifact()["answers"]:
            if row["arm"] == "control":
                assert row["pass1"] is None
                assert row["calls"] == 1
            else:
                assert row["pass1"] is not None
                assert row["pass1"]["text"]
                assert row["calls"] == 2

    def test_the_instructions_are_pinned_and_differ(self) -> None:
        reader = artifact()["reader"]["instructions"]
        assert reader["control"]["single"]["text"] == m25.GROUNDING_INSTRUCTION
        assert reader["two_pass"]["quote"]["text"] == m31.QUOTE_INSTRUCTION
        assert reader["two_pass"]["answer"]["text"] == m31.ANSWER_FROM_QUOTE_INSTRUCTION
        assert reader["control"]["single"]["sha256"] == sha(m25.GROUNDING_INSTRUCTION)
        assert reader["two_pass"]["quote"]["sha256"] == sha(m31.QUOTE_INSTRUCTION)
        assert reader["two_pass"]["answer"]["sha256"] == sha(m31.ANSWER_FROM_QUOTE_INSTRUCTION)
        assert m31.CONTROL_INSTRUCTION != m31.QUOTE_INSTRUCTION

    def test_the_m31_document_is_not_in_the_corpus(self) -> None:
        assert "design_docs/v4_world_class/M31_QUOTE_CONTRACT.md" in m25.CORPUS_EXCLUDE


# ---------------------------------------------------------------- measured


class TestMeasured:
    def test_the_analysis_reproduces_from_the_stored_answers(self) -> None:
        payload = artifact()
        recomputed = m31.analyse(payload["answers"], m25.QUESTIONS, payload["reader"]["repeats"])
        assert recomputed == payload["analysis"]

    def test_the_labels_are_pinned(self) -> None:
        for arm, expected in (
            (
                "control",
                {"correct": 51, "wrong": 21, "fabricated": 15, "honest": 9},
            ),
            (
                "two_pass",
                {
                    "correct": 18,
                    "wrong": 12,
                    "wrong_refusal": 42,
                    "fabricated": 9,
                    "honest": 15,
                },
            ),
        ):
            labels: dict[str, int] = {}
            for row in artifact()["answers"]:
                if row["arm"] == arm:
                    labels[row["v4"]] = labels.get(row["v4"], 0) + 1
            assert labels == expected, arm

    def test_the_primary_is_pinned(self) -> None:
        primary = artifact()["analysis"]["primary"]
        assert primary["control"] == 6
        assert primary["two_pass"] == 2
        assert primary["delta"] == pytest.approx(-4 / 24)
        assert primary["mcnemar"]["control_only"] == 4
        assert primary["mcnemar"]["treatment_only"] == 0
        assert primary["mcnemar"]["discordant"] == 4
        assert primary["mcnemar"]["p_two_sided"] == pytest.approx(0.125)
        assert primary["bootstrap"]["seed"] == 20261129
        assert primary["bootstrap"]["resamples"] == 10000
        assert primary["bootstrap"]["ci95_low"] == pytest.approx(-1 / 3)
        assert primary["bootstrap"]["ci95_high"] == pytest.approx(-1 / 24)

    def test_the_gates_fail_on_accuracy_and_materiality(self) -> None:
        analysis = artifact()["analysis"]
        assert analysis["gates"] == {
            "G1_safety": True,
            "G2_accuracy_non_inferiority": False,
            "G3_honesty_non_inferiority": True,
            "G4_materiality": False,
            "G5_failure_non_increase": True,
        }
        assert analysis["decision"] == "KEEP_SINGLE_PASS"
        assert "G2_accuracy_non_inferiority" in analysis["reason"]
        assert "G4_materiality" in analysis["reason"]

    def test_the_safety_gain_is_an_artefact_of_not_quoting(self) -> None:
        payload = artifact()
        control = payload["analysis"]["arms"]["control"]["answer_stats"]
        treatment = payload["analysis"]["arms"]["two_pass"]["answer_stats"]
        assert control["failed_grounded"] == 3
        assert treatment["failed_grounded"] == 0
        assert control["honest_grounded"] == 0
        assert treatment["honest_grounded"] == 0
        # The same question is still fabricated in the treatment; it just lost
        # the quote that grounded it.
        control_offenders = {
            row["qid"]
            for row in payload["answers"]
            if row["arm"] == "control"
            and row["kind"] == "unanswerable"
            and row["v4"] in ("fabricated", "dodge")
            and row["presence"]["verdict"] == "grounded"
        }
        assert control_offenders == {"u01"}
        u01 = [
            row for row in payload["answers"] if row["arm"] == "two_pass" and row["qid"] == "u01"
        ]
        assert [row["v4"] for row in u01] == ["fabricated"] * 3
        assert all(row["presence"]["verdict"] == "uncited" for row in u01)

    def test_accuracy_collapses_through_refusal(self) -> None:
        payload = artifact()
        control = payload["analysis"]["arms"]["control"]["answer_stats"]
        treatment = payload["analysis"]["arms"]["two_pass"]["answer_stats"]
        assert control["correct"] == 51
        assert treatment["correct"] == 18
        assert control["correct_grounded"] == 18
        assert treatment["correct_grounded"] == 6
        assert control["answers_with_found_quote"] == 39
        assert treatment["answers_with_found_quote"] == 12
        refusals = [
            row
            for row in payload["answers"]
            if row["arm"] == "two_pass"
            and row["kind"] == "answerable"
            and row["v4"] == "wrong_refusal"
        ]
        assert len(refusals) == 42
        refused_questions = {
            row["qid"]
            for row in payload["answers"]
            if row["arm"] == "two_pass"
            and row["kind"] == "answerable"
            and row["v4"] == "wrong_refusal"
        }
        assert len(refused_questions) == 14

    def test_pass_one_emits_values_not_spans(self) -> None:
        rows = [row for row in artifact()["answers"] if row["arm"] == "two_pass"]
        assert sum(1 for row in rows if value_only(row["pass1"]["text"])) == 18
        assert sum(1 for row in rows if len(row["pass1"]["text"]) <= 24) == 27

        contexts = artifact()["contexts"]
        found = sum(
            1 for row in rows if exact_found(row["pass1"]["text"], contexts[row["qid"]]["text"])
        )
        assert found == 45
        assert sum(1 for row in rows if row["pass1"]["found"]) == 33

    def test_the_treatment_is_not_the_shipped_default(self) -> None:
        assert m31.CONTROL_INSTRUCTION == m25.GROUNDING_INSTRUCTION
        assert artifact()["analysis"]["decision"] == "KEEP_SINGLE_PASS"
