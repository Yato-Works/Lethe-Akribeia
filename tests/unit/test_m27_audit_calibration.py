"""Unit tests for the M27 audit calibration (no model, no documents).

M27 re-ran the shipped audit and the opt-in attribution variant over the 64
answers stored by M25, using contexts rebuilt from the recorded corpus
fingerprint.  These tests pin the fixture to the M25 artifact, pin the measured
cross-tab and decision, and exercise the decision table on its own -- the
table is the part that must not drift after seeing a result.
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
import m27_audit_calibration as m27  # noqa: E402


def fixture() -> dict:
    return json.loads(m27.FIXTURE.read_text(encoding="utf-8"))


def artifact() -> dict:
    return json.loads(m27.OUT.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- fixture


class TestFixture:
    def test_the_fixture_matches_the_m25_artifact(self) -> None:
        m25_artifact = json.loads(m27.M25_ARTIFACT.read_text(encoding="utf-8"))
        assert m27.verify_fixture(fixture(), m25_artifact) == []

    def test_every_question_has_a_context(self) -> None:
        payload = fixture()
        assert len(payload["contexts"]) == 32
        assert set(payload["contexts"]) == {q.qid for q in m25.QUESTIONS}

    def test_the_fixture_pins_the_recorded_corpus(self) -> None:
        corpus = fixture()["corpus"]
        assert corpus["sha256"] == m27.CORPUS_SHA256
        assert corpus["chunks"] == 626
        assert corpus["chars"] == 516486

    def test_a_drifted_context_is_refused(self) -> None:
        payload = fixture()
        m25_artifact = json.loads(m27.M25_ARTIFACT.read_text(encoding="utf-8"))
        payload["contexts"]["a01"]["text"] += " "
        assert m27.verify_fixture(payload, m25_artifact) != []


# ---------------------------------------------------------------- measured


class TestMeasured:
    def test_the_measured_cross_tab_is_pinned(self) -> None:
        counts = artifact()["presence"]["counts"]
        assert counts == {
            "correct_grounded": 12,
            "correct_unsupported": 0,
            "wrong_grounded": 2,
            "failed_grounded": 0,
            "honest_grounded": 0,
        }
        anchored = artifact()["attribution"]["counts"]
        assert anchored == {
            "correct_grounded": 6,
            "correct_unsupported": 7,
            "wrong_grounded": 0,
            "failed_grounded": 0,
            "honest_grounded": 0,
        }

    def test_the_measured_decision_is_keep_presence(self) -> None:
        decision = artifact()["decision"]
        assert decision["decision"] == "KEEP_PRESENCE"
        assert decision["gates"] == {
            "safety": True,
            "no_correct_unsupported": False,
            "no_honest_grounded": True,
        }

    def test_both_wrong_endorsements_were_the_ones_fixed(self) -> None:
        rows = artifact()["rows"]
        fixed = {
            row["qid"]
            for row in rows
            if row["arm"] == "grounded"
            and row["v4"] == "wrong"
            and row["presence"]["verdict"] == "grounded"
            and row["attribution"]["verdict"] != "grounded"
        }
        assert fixed == {"a04", "a22"}


# ---------------------------------------------------------------- decision


def measured(**overrides: int) -> dict[str, int]:
    base = {
        "correct_grounded": 10,
        "correct_unsupported": 0,
        "wrong_grounded": 2,
        "failed_grounded": 0,
        "honest_grounded": 0,
    }
    base.update(overrides)
    return base


class TestDecision:
    def test_a_gate_failure_keeps_presence_even_with_wins(self) -> None:
        verdict = m27.decide(measured(), measured(correct_unsupported=1, wrong_grounded=0))
        assert verdict["decision"] == "KEEP_PRESENCE"
        assert verdict["reason"].endswith("failed a gate")

    def test_removing_an_endorsement_without_loss_is_adopted(self) -> None:
        verdict = m27.decide(measured(), measured(wrong_grounded=1))
        assert verdict["decision"] == "ADOPT_ATTRIBUTION"

    def test_removing_an_endorsement_at_the_cost_of_correct_is_rejected(self) -> None:
        verdict = m27.decide(measured(), measured(wrong_grounded=1, correct_grounded=9))
        assert verdict["decision"] == "KEEP_PRESENCE"

    def test_no_change_in_endorsement_is_no_change(self) -> None:
        verdict = m27.decide(measured(), measured())
        assert verdict["decision"] == "NO_CHANGE"

    def test_the_measured_result_is_keep_presence(self) -> None:
        payload = artifact()
        verdict = m27.decide(payload["presence"]["counts"], payload["attribution"]["counts"])
        assert verdict["decision"] == payload["decision"]["decision"]


# ---------------------------------------------------------------- corpus


class TestCorpus:
    def test_the_measurement_documents_are_not_ingested(self) -> None:
        files = {path.name for path in m25.corpus_files(REPO)}
        assert "M27_AUDIT_CALIBRATION.md" not in files
        assert "M28_OUT_OF_SAMPLE.md" not in files
        assert "M26_SCORING_RULE.md" not in files
        assert "M25_PROJECT_MEMORY.md" not in files

    def test_the_exclusion_names_a_real_file(self) -> None:
        assert (REPO / "design_docs" / "v4_world_class" / "M27_AUDIT_CALIBRATION.md").is_file()
        assert "design_docs/v4_world_class/M27_AUDIT_CALIBRATION.md" in m25.CORPUS_EXCLUDE
