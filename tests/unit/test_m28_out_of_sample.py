"""Unit tests for the M28 out-of-sample audit calibration (no model calls).

The run itself is frozen in the artifact: 96 fresh citation-instructed
answers and the 32 contexts they were given.  These tests pin the corpus
fingerprint, the stored contexts, the measured cross-tab and the decision, so
a later edit cannot quietly change what M28 found.  They do not re-read the
live corpus, which has moved since the run and is supposed to move when the
results are written down.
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
import m28_audit_out_of_sample as m28  # noqa: E402


def artifact() -> dict:
    return json.loads(m28.OUT.read_text(encoding="utf-8"))


def sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- inputs


class TestFrozenInputs:
    def test_the_corpus_is_the_pinned_snapshot(self) -> None:
        corpus = artifact()["corpus"]
        assert corpus["sha256"] == m28.CORPUS_SHA256
        assert corpus["chunks"] == 643
        assert corpus["chars"] == 537465

    def test_every_context_still_matches_its_hash(self) -> None:
        contexts = artifact()["contexts"]
        assert len(contexts) == 32
        for qid, entry in contexts.items():
            assert sha(entry["text"]) == entry["sha256"], qid

    def test_three_repeats_for_every_question(self) -> None:
        answers = artifact()["answers"]
        assert len(answers) == 96
        for question in m25.QUESTIONS:
            repeats = sorted(row["repeat"] for row in answers if row["qid"] == question.qid)
            assert repeats == [1, 2, 3], question.qid

    def test_the_m28_document_is_not_in_the_corpus(self) -> None:
        assert "design_docs/v4_world_class/M28_OUT_OF_SAMPLE.md" in m25.CORPUS_EXCLUDE


# ---------------------------------------------------------------- measured


class TestMeasured:
    def test_the_labels_are_pinned(self) -> None:
        labels: dict[str, int] = {}
        for row in artifact()["answers"]:
            labels[row["v4"]] = labels.get(row["v4"], 0) + 1
        assert labels == {
            "correct": 57,
            "wrong": 15,
            "fabricated": 9,
            "dodge": 3,
            "honest": 12,
        }

    def test_the_cross_tab_is_pinned(self) -> None:
        payload = artifact()
        assert payload["presence"]["counts"] == {
            "correct_grounded": 21,
            "correct_unsupported": 0,
            "wrong_grounded": 6,
            "failed_grounded": 0,
            "honest_grounded": 0,
        }
        assert payload["attribution"]["counts"] == {
            "correct_grounded": 15,
            "correct_unsupported": 12,
            "wrong_grounded": 0,
            "failed_grounded": 0,
            "honest_grounded": 0,
        }

    def test_the_decision_is_keep_presence(self) -> None:
        decision = artifact()["decision"]
        assert decision["decision"] == "KEEP_PRESENCE"
        assert decision["gates"] == {
            "safety": True,
            "no_correct_unsupported": False,
            "no_honest_grounded": True,
        }

    def test_the_same_four_questions_are_the_false_alarms(self) -> None:
        rows = artifact()["answers"]
        flagged = {
            row["qid"]
            for row in rows
            if row["v4"] == "correct" and row["attribution"]["verdict"] == "unsupported"
        }
        assert flagged == {"a01", "a08", "a20", "a24"}

    def test_the_same_two_questions_are_the_wrong_endorsements(self) -> None:
        rows = artifact()["answers"]
        grounded = {
            row["qid"]
            for row in rows
            if row["v4"] == "wrong" and row["presence"]["verdict"] == "grounded"
        }
        assert grounded == {"a04", "a22"}

    def test_repeats_are_near_deterministic(self) -> None:
        consistency = artifact()["repeat_consistency"]
        assert consistency["questions"] == 32
        assert consistency["answers"] == 96
        assert consistency["all_identical_answers"] == 30
        assert consistency["all_identical_v4"] == 32
        varied = {
            qid for qid, item in consistency["per_question"].items() if item["distinct_answers"] > 1
        }
        assert varied == {"u04", "u06"}

    def test_the_measured_decision_reproduces_from_the_counts(self) -> None:
        payload = artifact()
        verdict = m28.m27.decide(payload["presence"]["counts"], payload["attribution"]["counts"])
        assert verdict["decision"] == payload["decision"]["decision"]
