"""Deterministic temporal anchor injection.

Why this module exists
----------------------
The measured reader cliff on LoCoMo category 2 is not a retrieval failure:
oracle recall is 81.62% while the reader answers only 56.87% of those hits
(V0.3.0 release artifacts). The evidence is in the context. What the 7B reader
does badly is *calendar arithmetic* -- it echoes "yesterday" when the gold is
an absolute date, and the repo's own comment in ``eval_locomo_full.py`` records
11 of 93 failures on a 150-question sample from exactly this.

This module removes the arithmetic from the reader's job. Each evidence line in
a compiled MSC context is already prefixed with its session timestamp
(``[session_1 on 1:56 pm on 8 May, 2023]``). Given that anchor, a relative
expression can be resolved *deterministically* and written next to the phrase:

    [session_1 on 1:56 pm on 8 May, 2023] Caroline: I went yesterday (7 May 2023).

Scope boundary
--------------
This is **calendar arithmetic only** -- the same contract as
``resolve_relative_dates`` in the benchmark harness. It deliberately does not
resolve paraphrase ("creating art" vs "painting"), does not infer event dates
that the text never states, and returns ``None`` rather than guessing whenever
the expression is ambiguous (``soon``, ``recently``, ``a while ago``). Widening
the binding contract is a measured change, not a silent one.

Every function here is pure: no model calls, no clock reads, no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

__all__ = [
    "RelativeDate",
    "annotate_context",
    "annotate_line",
    "find_relative_dates",
    "format_absolute_date",
    "parse_session_date",
    "resolve_relative_phrase",
    "session_dates",
    "temporal_anchor_block",
]


_MONTHS = {
    name: index
    for index, name in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ],
        start=1,
    )
}
_MONTHS.update({name[:3]: index for name, index in list(_MONTHS.items())})
_MONTHS["sept"] = 9

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}

_NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12,
}

#: Marker that separates an annotated phrase from its resolved absolute date.
#: Kept short and bracket-free so it cannot be mistaken for a speaker/session tag.
#: The date is rendered in the corpus's own style ("7 May 2023") rather than ISO:
#: a first pilot showed an ISO annotation teaching the 7B reader to answer
#: "2019-01-21" where the gold was "2019" -- a format confound, not a gain.
ANNOTATION = " ({date})"

_MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def format_absolute_date(value: date) -> str:
    """Render a date the way LoCoMo evidence and gold answers do."""
    return f"{value.day} {_MONTH_NAMES[value.month - 1]} {value.year}"


@dataclass(frozen=True)
class RelativeDate:
    """A relative time expression found in text, with its resolved date."""

    phrase: str
    start: int
    end: int
    resolved: date
    kind: str


# --------------------------------------------------------------------- anchors
def parse_session_date(header: str) -> date | None:
    """Extract the calendar date from an evidence line header.

    Accepts the two header shapes the pipeline emits::

        [session_1 on 1:56 pm on 8 May, 2023]   -> date(2023, 5, 8)
        [sid on 2023/05/22]                     -> date(2023, 5, 22)

    Returns ``None`` when no date can be read, rather than inventing one.
    """
    m = re.search(r"(\d{1,2})\s+([A-Za-z]{3,9}),?\s+(\d{4})", header)
    if m:
        month = _MONTHS.get(m.group(2).lower())
        if month is not None:
            try:
                return date(int(m.group(3)), month, int(m.group(1)))
            except ValueError:
                return None
    m = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", header)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def _add_months(anchor: date, months: int) -> date:
    """Shift by whole months, clamping the day to the target month's length."""
    total = anchor.year * 12 + (anchor.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    day = anchor.day
    while day > 1:
        try:
            return date(year, month, day)
        except ValueError:
            day -= 1
    return date(year, month, 1)


def _previous_weekday(anchor: date, weekday: int) -> date:
    """The most recent occurrence of ``weekday`` strictly before ``anchor``."""
    delta = (anchor.weekday() - weekday) % 7 or 7
    return anchor - timedelta(days=delta)


# ------------------------------------------------------------------ resolution
# Ordered longest-first: "the day before yesterday" must win over "yesterday",
# and "last week" must win over "last <weekday>".
_FIXED_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bthe day before yesterday\b", re.I), "d-2"),
    (re.compile(r"\bthe day after tomorrow\b", re.I), "d+2"),
    (re.compile(r"\byesterday\b", re.I), "d-1"),
    (re.compile(r"\btoday\b", re.I), "d+0"),
    (re.compile(r"\btomorrow\b", re.I), "d+1"),
    (re.compile(r"\blast night\b", re.I), "d-1"),
    (re.compile(r"\blast week\b", re.I), "d-7"),
    (re.compile(r"\bnext week\b", re.I), "d+7"),
    (re.compile(r"\blast month\b", re.I), "m-1"),
    (re.compile(r"\bnext month\b", re.I), "m+1"),
    (re.compile(r"\blast year\b", re.I), "y-1"),
    (re.compile(r"\bnext year\b", re.I), "y+1"),
]

_WEEKDAY_PATTERN = re.compile(
    r"\blast\s+(" + "|".join(_WEEKDAYS) + r")\b", re.I)

_AGO_PATTERN = re.compile(
    r"\b(\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")\s+"
    r"(day|week|month|year)s?\s+ago\b",
    re.I,
)

_UNIT_DAYS = {"day": 1, "week": 7}


def _apply(kind: str, anchor: date) -> date:
    """Apply a compact opcode: ``d±N`` days, ``m±N`` months, ``y±N`` years."""
    op = kind[0]
    value = int(kind[1:])
    if op == "d":
        return anchor + timedelta(days=value)
    if op == "m":
        return _add_months(anchor, value)
    return _add_months(anchor, value * 12)


def resolve_relative_phrase(phrase: str, anchor: date) -> date | None:
    """Resolve one expression against ``anchor``; ``None`` when not resolvable.

    Ambiguous phrases (``soon``, ``recently``, ``a while ago``, bare ``ago``)
    return ``None`` on purpose: the design rule of this repository is to decline
    rather than guess when the text does not determine the answer.
    """
    text = phrase.strip()
    for pattern, kind in _FIXED_PATTERNS:
        if pattern.fullmatch(text):
            return _apply(kind, anchor)
    m = _WEEKDAY_PATTERN.fullmatch(text)
    if m:
        return _previous_weekday(anchor, _WEEKDAYS[m.group(1).lower()])
    m = _AGO_PATTERN.fullmatch(text)
    if m:
        raw, unit = m.group(1).lower(), m.group(2).lower()
        count = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
        if unit in _UNIT_DAYS:
            return anchor - timedelta(days=count * _UNIT_DAYS[unit])
        if unit == "month":
            return _add_months(anchor, -count)
        return _add_months(anchor, -count * 12)
    return None


def find_relative_dates(text: str, anchor: date) -> list[RelativeDate]:
    """All resolvable relative expressions in ``text``, in reading order.

    Overlapping matches are suppressed (longest wins) so a line cannot be
    annotated twice for the same phrase.
    """
    found: list[RelativeDate] = []
    for pattern, kind in _FIXED_PATTERNS:
        for m in pattern.finditer(text):
            resolved = _apply(kind, anchor)
            found.append(RelativeDate(m.group(0), m.start(), m.end(), resolved, kind))
    for m in _WEEKDAY_PATTERN.finditer(text):
        resolved = _previous_weekday(anchor, _WEEKDAYS[m.group(1).lower()])
        found.append(RelativeDate(m.group(0), m.start(), m.end(), resolved, "weekday"))
    for m in _AGO_PATTERN.finditer(text):
        resolved = resolve_relative_phrase(m.group(0), anchor)
        if resolved is not None:
            found.append(RelativeDate(m.group(0), m.start(), m.end(), resolved, "ago"))

    found.sort(key=lambda r: (r.start, -(r.end - r.start)))
    kept: list[RelativeDate] = []
    for item in found:
        if kept and item.start < kept[-1].end:
            continue  # overlaps the previous, longer match
        kept.append(item)
    return kept


# ------------------------------------------------------------------ annotation
def annotate_line(line: str, anchor: date | None) -> str:
    """Append ``(YYYY-MM-DD)`` after each resolvable relative phrase in a line.

    Lines whose date cannot be read are returned unchanged: a guessed anchor
    would be worse than no anchor.
    """
    if anchor is None:
        return line
    hits = find_relative_dates(line, anchor)
    if not hits:
        return line
    out: list[str] = []
    cursor = 0
    for hit in hits:
        out.append(line[cursor:hit.end])
        out.append(ANNOTATION.format(date=format_absolute_date(hit.resolved)))
        cursor = hit.end
    out.append(line[cursor:])
    return "".join(out)


def annotate_context(context: str) -> str:
    """Annotate every evidence line whose header carries a session date.

    Header detection is the same bracket convention the compiler emits; other
    lines (separators, notes) pass through untouched.
    """
    lines = context.split("\n")
    return "\n".join(annotate_line(line, parse_session_date(line)) for line in lines)


def session_dates(context: str) -> list[date]:
    """Distinct session dates found in the context, in first-seen order."""
    seen: list[date] = []
    for line in context.split("\n"):
        d = parse_session_date(line)
        if d is not None and d not in seen:
            seen.append(d)
    return seen


def temporal_anchor_block(context: str) -> str:
    """Instruction-only anchor block (the weaker of the two treatments).

    Kept as its own function so an A/B can separate "tell the reader more"
    from "remove the arithmetic from the reader's job".
    """
    dates = session_dates(context)
    if not dates:
        return ""
    listed = ", ".join(format_absolute_date(d) for d in dates)
    return (
        "=== TEMPORAL ANCHOR ===\n"
        "Each evidence line is prefixed with the date of its conversation session.\n"
        f"Session dates in this evidence: {listed}.\n"
        "Resolve every relative time expression ('yesterday', 'last week', "
        "'two months ago') against the session date of the line it appears in "
        "before answering.\n"
    )
