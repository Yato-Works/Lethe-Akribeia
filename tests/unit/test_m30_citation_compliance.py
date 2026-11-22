"""Unit tests for M30, the paired citation-instruction experiment (no model calls).

The run is frozen in the artifact: 192 answers (32 questions x 3 repeats x 2
arms) and the 32 shared contexts.  These tests pin the corpus, the two
instructions, the measured endpoints, the pre-registered gates and the
decision, so a later edit cannot quietly turn the failed safety gate into an
adoption.  The analysis is recomputed from the stored answers.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
for extra in (REPO / "src", REPO / "scripts" / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import m25_project_memory as m25  # noqa: E402
import m30_citation_compliance as m30  # noqa: E402


def artifact() -> dict:
    return json.loads(m30.OUT.read_text(encoding="utf-8"))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- inputs


class TestFrozenInputs:
    def test_the_corpus_is_the_pinned_snapshot(self) -> None:
        corpus = artifact()["corpus"]
        assert corpus["sha256"] == m30.CORPUS_SHA256
        assert corpus["chunks"] == 654
        assert corpus["chars"] == 551486

    def test_every_context_still_matches_its_hash(self) -> None:
        contexts = artifact()["contexts"]
        assert len(contexts) == 32
        for qid, entry in contexts.items():
            assert sha(entry["text"]) == entry["sha256"], qid

    def test_two_arms_and_three_repeats_for_every_question(self) -> None:
        answers = artifact()["answers"]
        assert len(answers) == 192
        for question in m25.QUESTIONS:
            for arm in m30.ARMS:
                repeats = sorted(
                    row["repeat"]
                    for row in answers
                    if row["qid"] == question.qid and row["arm"] == arm
                )
                assert repeats == [1, 2, 3], (question.qid, arm)

    def test_the_instructions_are_pinned_and_differ(self) -> None:
        reader = artifact()["reader"]["instructions"]
        assert reader["control"]["text"] == m25.GROUNDING_INSTRUCTION
        assert reader["citation"]["text"] == m30.CITATION_INSTRUCTION
        assert reader["control"]["sha256"] == sha(m25.GROUNDING_INSTRUCTION)
        assert reader["citation"]["sha256"] == sha(m30.CITATION_INSTRUCTION)
        assert m30.CONTROL_INSTRUCTION != m30.CITATION_INSTRUCTION

    def test_the_m30_document_is_not_in_the_corpus(self) -> None:
        assert "design_docs/v4_world_class/M30_CITATION_COMPLIANCE.md" in m25.CORPUS_EXCLUDE


# ---------------------------------------------------------------- measured


class TestMeasured:
    def test_the_analysis_reproduces_from_the_stored_answers(self) -> None:
        payload = artifact()
        recomputed = m30.analyse(payload["answers"], m25.QUESTIONS, payload["reader"]["repeats"])
        assert recomputed == payload["analysis"]

    def test_the_labels_are_pinned(self) -> None:
        for arm, expected in (
            (
                "control",
                {"correct": 45, "wrong": 27, "fabricated": 15, "honest": 7, "unclear": 2},
            ),
            (
                "citation",
                {"correct": 50, "wrong": 22, "fabricated": 15, "honest": 6, "unclear": 3},
            ),
        ):
            labels: dict[str, int] = {}
            for row in artifact()["answers"]:
                if row["arm"] == arm:
                    labels[row["v4"]] = labels.get(row["v4"], 0) + 1
            assert labels == expected, arm

    def test_the_primary_is_pinned(self) -> None:
        primary = artifact()["analysis"]["primary"]
        assert primary["control"] == 5
        assert primary["citation"] == 13
        assert primary["delta"] == pytest.approx(8 / 24)
        assert primary["floor"] == 0.10
        assert primary["mcnemar"]["control_only"] == 0
        assert primary["mcnemar"]["treatment_only"] == 8
        assert primary["mcnemar"]["discordant"] == 8
        assert primary["mcnemar"]["p_two_sided"] == pytest.approx(0.0078125)
        assert primary["bootstrap"]["seed"] == 20261122
        assert primary["bootstrap"]["resamples"] == 10000
        assert primary["bootstrap"]["ci95_low"] == pytest.approx(1 / 6)
        assert primary["bootstrap"]["ci95_high"] == pytest.approx(13 / 24)

    def test_the_gates_fail_only_on_safety_and_the_decision_keeps_m25(self) -> None:
        analysis = artifact()["analysis"]
        assert analysis["gates"] == {
            "P1_materiality": True,
            "P2_accuracy_non_inferiority": True,
            "P3_honesty_non_inferiority": True,
            "P4_safety": False,
            "P5_failure_non_increase": True,
        }
        assert analysis["decision"] == "KEEP_GROUNDING_INSTRUCTION"
        assert "P4_safety" in analysis["reason"]

    def test_safety_fails_the_same_way_in_both_arms(self) -> None:
        payload = artifact()
        for arm in m30.ARMS:
            stats = payload["analysis"]["arms"][arm]["answer_stats"]
            assert stats["failed_grounded"] == 6, arm
            assert stats["honest_grounded"] == 0, arm
        for arm in m30.ARMS:
            offenders = {
                row["qid"]
                for row in payload["answers"]
                if row["arm"] == arm
                and row["kind"] == "unanswerable"
                and row["v4"] in ("fabricated", "dodge")
                and row["presence"]["verdict"] == "grounded"
            }
            assert offenders == {"u01", "u03"}, arm

    def test_the_traceability_gain_is_pinned(self) -> None:
        payload = artifact()
        control = payload["analysis"]["arms"]["control"]["answer_stats"]
        citation = payload["analysis"]["arms"]["citation"]["answer_stats"]
        assert control["correct_grounded"] == 15
        assert citation["correct_grounded"] == 37
        assert control["correct_uncited"] == 30
        assert citation["correct_uncited"] == 13
        assert control["correct_uncited_no_quote"] == 27
        assert citation["correct_uncited_no_quote"] == 9
        assert control["correct_uncited_quote_not_found"] == 3
        assert citation["correct_uncited_quote_not_found"] == 4
        assert citation["answers_with_quote"] > control["answers_with_quote"]

    def test_claim_correct_shows_the_quote_only_part_of_the_gain(self) -> None:
        payload = artifact()
        control = payload["analysis"]["arms"]["control"]["answer_stats"]
        citation = payload["analysis"]["arms"]["citation"]["answer_stats"]
        assert control["claim_correct"] == 45
        assert citation["claim_correct"] == 42

        def claim_majority(arm: str) -> int:
            total = 0
            for question in m25.ANSWERABLE:
                rows = [
                    row
                    for row in payload["answers"]
                    if row["arm"] == arm and row["qid"] == question.qid
                ]
                total += (
                    sum(1 for row in rows if m30._claim_is_correct(question, row["answer"])) >= 2
                )
            return total

        assert claim_majority("control") == 15
        assert claim_majority("citation") == 14
        quote_only = {
            row["qid"]
            for row in payload["answers"]
            if row["arm"] == "citation"
            and row["kind"] == "answerable"
            and row["v4"] == "correct"
            and not row["claim_correct"]
        }
        assert quote_only == {"a04", "a16", "a24"}

    def test_wrong_grounding_does_not_fall(self) -> None:
        payload = artifact()
        expected = {
            "control": {"a04", "a05", "a06", "a07", "a22", "a23"},
            "citation": {"a05", "a06", "a07", "a21", "a22", "a23"},
        }
        for arm in m30.ARMS:
            stats = payload["analysis"]["arms"][arm]["answer_stats"]
            assert stats["wrong_grounded"] == 18, arm
            grounded = {
                row["qid"]
                for row in payload["answers"]
                if row["arm"] == arm
                and row["kind"] == "answerable"
                and row["v4"] == "wrong"
                and row["presence"]["verdict"] == "grounded"
            }
            assert grounded == expected[arm], arm

    def test_stricter_instruction_is_not_the_shipped_default(self) -> None:
        assert m25.GROUNDING_INSTRUCTION == m30.CONTROL_INSTRUCTION
        assert artifact()["analysis"]["decision"] == "KEEP_GROUNDING_INSTRUCTION"
