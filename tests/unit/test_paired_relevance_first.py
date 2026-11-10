"""Reporting path of the M16 paired reader E2E (no model, no runner).

`scripts/benchmarks/paired_relevance_first.py` is measurement machinery, so the
unit tests pin its pure reporting functions: pairing by question_id, the
McNemar counts, JSON-safe types, and the report shape.  The reader itself is
never called here.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

import paired_relevance_first as prf  # noqa: E402


@dataclass
class _Score:
    question_id: str
    category: str
    player_name: str
    correct: bool
    answer_text: str


def _score(qid, cat, player, correct, answer="") -> _Score:
    return _Score(qid, cat, player, correct, answer)


def test_paired_rows_align_by_question_id_and_drop_unpaired() -> None:
    scores = [
        _score("q1", "factual_recall", prf.OFF_NAME, False, "no"),
        _score("q1", "factual_recall", prf.ON_NAME, True, "yes"),
        _score("q2", "factual_recall", prf.OFF_NAME, True, "yes"),
        _score("q2", "factual_recall", prf.ON_NAME, True, "yes"),
        # An on-only row (a failed off answer) must be dropped, not paired.
        _score("q3", "factual_recall", prf.ON_NAME, True, "yes"),
    ]

    rows = prf._paired_rows(scores)

    assert [r["question_id"] for r in rows] == ["q1", "q2"]
    assert rows[0]["off_correct"] is False
    assert rows[0]["on_correct"] is True


def test_compare_reports_mcnemar_counts_and_json_safe_types() -> None:
    rows = [
        {"question_id": "q1", "category": "c", "off_correct": False, "on_correct": True},
        {"question_id": "q2", "category": "c", "off_correct": False, "on_correct": True},
        {"question_id": "q3", "category": "c", "off_correct": True, "on_correct": False},
        {"question_id": "q4", "category": "c", "off_correct": True, "on_correct": True},
    ]

    stats = prf._compare(rows)

    assert stats["n"] == 4
    assert stats["mcnemar"]["on_only"] == 2
    assert stats["mcnemar"]["off_only"] == 1
    # The report is persisted with json.dumps; numpy scalars would raise here.
    json.dumps(stats)
    assert isinstance(stats["mcnemar"]["p_value"], float)


def test_report_names_both_arms_and_every_flip() -> None:
    rows = [
        {"question_id": "q1", "category": "distractor_resistance",
         "off_correct": True, "on_correct": False,
         "off_answer": "right", "on_answer": "wrong"},
    ]
    meta = {
        "stamp": "20260101_000000",
        "run_id": "run",
        "model": "qwen2.5:7b-instruct",
        "revision": "abc",
        "n": 1,
        "limit": 0,
        "repeats": 1,
        "dry_run": False,
        "categories": "all",
    }

    report = prf._report(meta, prf._compare(rows), prf._per_category(rows), rows)

    assert "distractor_resistance" in report
    assert "q1" in report
    assert "McNemar" in report
