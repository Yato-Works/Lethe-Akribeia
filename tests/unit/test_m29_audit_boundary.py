"""Unit tests for the M29 audit-boundary probes (no model calls).

M29 measured two post-hoc fixes on the stored M27/M28 answers: a parenthetical
refusal rule and three lexical binding anchors.  Both were rejected.  These
tests pin the artifact so the negative result cannot be quietly reversed
without a fresh run, and record the two known limits the audit still has.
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
import m29_audit_boundary as m29  # noqa: E402


def artifact() -> dict:
    return json.loads(m29.OUT.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- refusal


class TestRefusal:
    def test_the_false_abstentions_are_only_u07(self) -> None:
        rows = artifact()["refusal"]["false_abstentions"]
        assert len(rows) == 3
        assert {(row["source"], row["qid"], row["v4"]) for row in rows} == {
            ("m28", "u07", "fabricated")
        }

    def test_no_honest_answer_was_missed(self) -> None:
        assert artifact()["refusal"]["missed_refusals"] == []

    def test_the_parenthetical_rule_costs_a24(self) -> None:
        transitions = {
            (item["source"], item["qid"], item["before"], item["after"]): item["n"]
            for item in artifact()["refusal"]["parenthetical_variant"]["transitions"]
        }
        assert transitions[("m28", "u07", "abstained", "uncited")] == 3
        assert transitions[("m28", "a24", "grounded", "uncited")] == 3
        assert transitions[("m27", "a24", "grounded", "uncited")] == 1

    def test_the_decision_is_no_change(self) -> None:
        assert artifact()["refusal"]["decision"] == "NO_CHANGE"


# ---------------------------------------------------------------- binding


class TestBinding:
    def test_identifiers_only_is_free_but_useless(self) -> None:
        result = artifact()["binding"]["variants"]["ids"]
        assert result["m27"]["counts"]["wrong_grounded"] == 2
        assert result["m28"]["counts"]["wrong_grounded"] == 6
        assert result["m27"]["counts"]["correct_grounded"] == 12
        assert result["m28"]["counts"]["correct_grounded"] == 21
        assert result["m27"]["decision"]["decision"] == "NO_CHANGE"
        assert result["m28"]["decision"]["decision"] == "NO_CHANGE"

    def test_longest_term_trades_one_wrong_for_one_question(self) -> None:
        result = artifact()["binding"]["variants"]["longest"]
        assert result["m28"]["wrong_grounded_qids"] == ["a04"]
        assert result["m28"]["false_alarm_qids"] == ["a24"]
        assert result["m28"]["counts"]["correct_unsupported"] == 3

    def test_rarest_term_is_rejected_again(self) -> None:
        result = artifact()["binding"]["variants"]["rarest"]
        assert result["m28"]["counts"]["wrong_grounded"] == 0
        assert result["m28"]["counts"]["correct_unsupported"] == 12
        assert result["m28"]["decision"]["decision"] == "KEEP_PRESENCE"

    def test_no_variant_is_adopted(self) -> None:
        assert artifact()["binding"]["decision"] == "KEEP_PRESENCE"
        assert artifact()["decision"]["binding"] == "KEEP_PRESENCE"


# ---------------------------------------------------------------- inputs


class TestInputs:
    def test_the_probe_reads_the_stored_answers(self) -> None:
        assert artifact()["n_answers"] == 160

    def test_the_m29_document_is_not_in_the_corpus(self) -> None:
        assert "design_docs/v4_world_class/M29_AUDIT_BOUNDARY.md" in m25.CORPUS_EXCLUDE
