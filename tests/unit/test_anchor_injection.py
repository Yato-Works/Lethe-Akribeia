"""Unit tests for deterministic temporal anchor injection.

The whole value of this module is that it does arithmetic the reader cannot do
reliably, *without* guessing.  These tests pin three properties:

1. the calendar arithmetic is right for the expressions it claims to handle;
2. it declines on anything ambiguous instead of inventing a date;
3. the default reader prompt is byte-identical when the treatment is off, so a
   measurement taken with ``--anchor-mode off`` still matches the stored runs.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

from artificial_memory.temporal.anchor_injection import (  # noqa: E402
    annotate_context,
    annotate_line,
    find_relative_dates,
    parse_session_date,
    resolve_relative_phrase,
    session_dates,
    temporal_anchor_block,
)

ANCHOR = date(2023, 5, 8)  # a Monday


# ------------------------------------------------------------------- headers
def test_parses_the_locomo_session_header() -> None:
    assert parse_session_date("[session_1 on 1:56 pm on 8 May, 2023] Caroline: hi") == ANCHOR


def test_parses_the_iso_header_and_abbreviated_months() -> None:
    assert parse_session_date("[sid on 2023/05/22]") == date(2023, 5, 22)
    assert parse_session_date("[session_1 on 8 Sept, 2023]") == date(2023, 9, 8)


def test_returns_none_when_the_header_has_no_date() -> None:
    assert parse_session_date("=== VERIFIED EVIDENCE ===") is None
    assert parse_session_date("[session_1 on 8 Foo, 2023]") is None


# --------------------------------------------------------------- arithmetic
def test_day_offsets() -> None:
    assert resolve_relative_phrase("yesterday", ANCHOR) == date(2023, 5, 7)
    assert resolve_relative_phrase("today", ANCHOR) == ANCHOR
    assert resolve_relative_phrase("tomorrow", ANCHOR) == date(2023, 5, 9)
    assert resolve_relative_phrase("the day before yesterday", ANCHOR) == date(2023, 5, 6)


def test_week_and_month_and_year_offsets() -> None:
    assert resolve_relative_phrase("last week", ANCHOR) == date(2023, 5, 1)
    assert resolve_relative_phrase("next week", ANCHOR) == date(2023, 5, 15)
    assert resolve_relative_phrase("last month", ANCHOR) == date(2023, 4, 8)
    assert resolve_relative_phrase("last year", ANCHOR) == date(2022, 5, 8)


def test_month_arithmetic_clamps_the_day() -> None:
    # 31 March minus one month must not become 31 February.
    assert resolve_relative_phrase("last month", date(2023, 3, 31)) == date(2023, 2, 28)


def test_last_weekday_is_strictly_before_the_anchor() -> None:
    # 2023-05-08 is a Monday.
    assert resolve_relative_phrase("last Friday", ANCHOR) == date(2023, 5, 5)
    assert resolve_relative_phrase("last Monday", ANCHOR) == date(2023, 5, 1)


def test_ago_phrases_accept_digits_and_number_words() -> None:
    assert resolve_relative_phrase("two weeks ago", ANCHOR) == date(2023, 4, 24)
    assert resolve_relative_phrase("3 days ago", ANCHOR) == date(2023, 5, 5)
    assert resolve_relative_phrase("a week ago", ANCHOR) == date(2023, 5, 1)
    assert resolve_relative_phrase("two years ago", ANCHOR) == date(2021, 5, 8)


def test_ambiguous_phrases_decline_rather_than_guess() -> None:
    for phrase in ("soon", "recently", "a while ago", "ago", "the other day", "later"):
        assert resolve_relative_phrase(phrase, ANCHOR) is None


# ---------------------------------------------------------------- detection
def test_overlapping_matches_keep_the_longest_and_do_not_double_annotate() -> None:
    hits = find_relative_dates("I went the day before yesterday", ANCHOR)
    assert [h.phrase for h in hits] == ["the day before yesterday"]
    assert hits[0].resolved == date(2023, 5, 6)


def test_annotation_is_appended_next_to_the_phrase() -> None:
    line = "[session_1 on 1:56 pm on 8 May, 2023] Caroline: I went yesterday."
    assert annotate_line(line, ANCHOR) == (
        "[session_1 on 1:56 pm on 8 May, 2023] Caroline: I went yesterday (7 May 2023).")


def test_a_line_without_an_anchor_is_left_byte_identical() -> None:
    line = "Caroline: I went yesterday."
    assert annotate_line(line, None) == line
    assert annotate_context(line) == line


def test_undated_lines_are_not_annotated_even_when_they_contain_relative_words() -> None:
    ctx = "=== VERIFIED EVIDENCE ===\nCaroline: I went yesterday."
    assert annotate_context(ctx) == ctx


def test_context_annotation_only_touches_dated_evidence_lines() -> None:
    ctx = (
        "[session_1 on 1:56 pm on 8 May, 2023] Caroline: I went yesterday.\n"
        "[session_2 on 10:00 am on 20 May, 2023] Melanie: Nothing temporal here.\n"
        "=== END ==="
    )
    out = annotate_context(ctx)
    assert "yesterday (7 May 2023)" in out
    assert "Nothing temporal here." in out
    assert out.count("(7 May 2023)") == 1


def test_session_dates_are_distinct_and_in_first_seen_order() -> None:
    ctx = (
        "[session_2 on 10:00 am on 20 May, 2023] A: x\n"
        "[session_1 on 1:56 pm on 8 May, 2023] B: y\n"
        "[session_3 on 10:00 am on 20 May, 2023] C: z\n"
    )
    assert session_dates(ctx) == [date(2023, 5, 20), ANCHOR]


def test_anchor_block_is_empty_when_there_is_no_date() -> None:
    assert temporal_anchor_block("no dates here") == ""


# ------------------------------------------------------- prompt integration
def test_off_mode_is_byte_identical_to_the_measured_prompt() -> None:
    """The default must not move: stored runs were produced with this prompt."""
    from eval_locomo_full import build_reader_prompt

    ctx = "[session_1 on 8 May, 2023] Caroline: I went yesterday."
    default = build_reader_prompt("When did Caroline go?", ctx)
    explicit_off = build_reader_prompt("When did Caroline go?", ctx, anchor_mode="off")
    assert default == explicit_off
    assert "TEMPORAL ANCHOR" not in default


def test_inline_mode_annotates_but_header_mode_only_instructs() -> None:
    from eval_locomo_full import build_reader_prompt

    ctx = "[session_1 on 8 May, 2023] Caroline: I went yesterday."
    inline = build_reader_prompt("q", ctx, anchor_mode="inline")
    header = build_reader_prompt("q", ctx, anchor_mode="header")

    assert "yesterday (7 May 2023)" in inline
    assert "TEMPORAL ANCHOR" not in inline

    assert "TEMPORAL ANCHOR" in header
    assert "8 May 2023" in header
    assert "yesterday (" not in header  # nothing resolved in the evidence itself


# ------------------------------------------------------------ case selection
def test_selection_excludes_the_holdout_and_round_robins_conversations() -> None:
    from anchor_ab import HOLDOUT_CONV_IDX, select_cases

    data = REPO / "datasets" / "external" / "locomo10.json"
    cases = select_cases(data, 12, 2)

    assert len(cases) == 12
    assert all(c["conv_idx"] != HOLDOUT_CONV_IDX for c in cases)
    assert len({c["conversation"] for c in cases}) > 1, "one conversation must not dominate"

    # Deterministic: the same call selects the same cases.
    assert cases == select_cases(data, 12, 2)


def test_selection_reports_the_available_questions_when_n_is_too_large() -> None:
    from anchor_ab import select_cases

    data = REPO / "datasets" / "external" / "locomo10.json"
    cases = select_cases(data, 10_000, 2)
    assert len(cases) < 10_000
    assert all(c["category"] == 2 for c in cases)
