"""Tests for the anchor A/B harness's reporting path (no model required).

The experiment itself needs a local Ollama reader, so CI cannot reproduce it.
What CI *can* pin is the part that turns two artifacts into a verdict: the
paired alignment, the subgroup split, and the rule that a non-significant move
must not be reported as a win.  These tests feed hand-built artifacts through
``anchor_ab --reuse`` and read the report it writes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

import anchor_ab  # noqa: E402


def _row(qid: str, correct: bool, *, category: int = 2,
         gold: str = "7 May 2023", predicted: str = "x") -> dict:
    return {
        "question_id": qid,
        "category": category,
        "question": f"question {qid}",
        "ground_truth": gold,
        "predicted_answer": predicted,
        "is_correct": correct,
        "context_tokens": 1000,
    }


def _write_arm(run_dir: Path, arm: str, rows: list[dict]) -> None:
    arm_dir = run_dir / arm
    arm_dir.mkdir(parents=True)
    (arm_dir / "results.json").write_text(
        json.dumps({"results": rows}), encoding="utf-8")


def _make_run(tmp_path: Path, arms: dict[str, list[dict]], cases: list[dict]) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    meta = {
        "stamp": "test", "model": "fake", "arms": list(arms),
        "category": 2, "n": len(cases), "data": "fake", "revision": "test",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (run_dir / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    for arm, rows in arms.items():
        _write_arm(run_dir, arm, rows)
    return run_dir


CASES = [
    {"conv_idx": 0, "q_idx": 0, "conversation": "conv-26", "category": 2,
     "question": "q1", "gold": "7 May 2023"},
]


def test_report_counts_fixed_and_broken_cases_as_discordant_pairs(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, {
        "off": [_row("a", False), _row("b", True), _row("c", True)],
        "inline": [_row("a", True), _row("b", False), _row("c", True)],
    }, CASES)

    anchor_ab.main(["--reuse", str(run_dir)])
    report = (run_dir / "report.md").read_text(encoding="utf-8")

    # b=1 (baseline only), c=1 (treatment only), net zero.
    assert "b=1" in report and "c=1" in report
    assert "| `off` | 2/3 |" in report
    assert "| `inline` | 2/3 |" in report


def test_a_null_result_is_not_reported_as_a_win(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, {
        "off": [_row("a", True), _row("b", False), _row("c", False), _row("d", True)],
        "header": [_row("a", True), _row("b", True), _row("c", False), _row("d", True)],
    }, CASES)

    anchor_ab.main(["--reuse", str(run_dir)])
    report = (run_dir / "report.md").read_text(encoding="utf-8")

    # One case fixed, none broken: the direction is positive, but n=4 cannot
    # make McNemar significant, so p must be reported and not called a result.
    assert "not significant" in report
    assert "A treatment is only promoted if" in report


def test_date_gold_subgroup_excludes_questions_the_treatment_cannot_affect(tmp_path: Path) -> None:
    rows_off = [
        _row("date1", False, gold="7 May 2023"),
        _row("hobby1", True, gold="painting"),
    ]
    rows_inline = [
        _row("date1", True, gold="7 May 2023"),
        _row("hobby1", True, gold="painting"),
    ]
    run_dir = _make_run(tmp_path, {"off": rows_off, "inline": rows_inline}, CASES)

    anchor_ab.main(["--reuse", str(run_dir)])
    report = (run_dir / "report.md").read_text(encoding="utf-8")

    assert "date-gold questions only (n=1)" in report
    assert "0.0% -> 100.0%" in report


def test_overall_and_subgroup_are_both_reported(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path, {
        "off": [_row("date1", False), _row("hobby1", False, gold="painting")],
        "inline": [_row("date1", True), _row("hobby1", False, gold="painting")],
    }, CASES)

    anchor_ab.main(["--reuse", str(run_dir)])
    report = (run_dir / "report.md").read_text(encoding="utf-8")

    assert "50.0%" in report  # overall: 1/2
    assert "date-gold questions only (n=1)" in report


def test_interval_gold_is_split_from_absolute_gold(tmp_path: Path) -> None:
    """The measured run broke only interval-gold questions; the report must show it.

    "the week before X" is a construction the scorer matches on, not a point in
    time, so a treatment that replaces it with a computed date can only lose.
    Burying that in the overall number is how a negative result gets re-tried.
    """
    rows_off = [
        _row("interval1", True, gold="the week before 21 January 2022"),
        _row("absolute1", True, gold="7 May 2023"),
    ]
    rows_inline = [
        _row("interval1", False, gold="the week before 21 January 2022"),
        _row("absolute1", True, gold="7 May 2023"),
    ]
    run_dir = _make_run(tmp_path, {"off": rows_off, "inline": rows_inline}, CASES)

    anchor_ab.main(["--reuse", str(run_dir)])
    report = (run_dir / "report.md").read_text(encoding="utf-8")

    assert "Answer-shape decomposition" in report
    assert "| interval | 1 | 100.0% | 0.0% | 1 | 0 |" in report
    assert "| absolute | 1 | 100.0% | 100.0% | 0 | 0 |" in report


def test_unknown_arm_is_rejected_before_any_work() -> None:
    try:
        anchor_ab.main(["--n", "1", "--arms", "off,nonsense", "--dry-run"])
    except SystemExit as exc:
        assert "nonsense" in str(exc)
    else:  # pragma: no cover - the guard must exist
        raise AssertionError("unknown arm was accepted")
