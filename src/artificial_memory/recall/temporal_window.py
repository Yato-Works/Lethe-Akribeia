"""State-at-date annotation for date-bearing questions (opt-in, M18).

The arena's ``temporal_reasoning`` plot plants two assertions for one project::

    For project atlas, the user was working from Kyoto until 2026-02-03.
    For project atlas, the user relocated to Turku on 2026-02-03.

and asks "Where was the user working on 2026-01-27 while project atlas was
active?".  The 0-LLM audit shows retrieval is not the problem: both lines are
in the context (measured at L0 and L8 under the binding arm), and both carry
the boundary date in their own text.  The 3-repeat reader baseline shows the
failure is conversion, not recall: off 0/60, on 3/60, bound 6/60, and 16 of 20
questions are answered ``I don't know.`` rather than with the wrong city.

This module resolves the state at the asked date deterministically, from data
the runtime already holds:

* the asked date is the ISO date the question names (no other parsing);
* the candidates are the queried entity's current memories that carry an
  explicit ISO date of their own -- in arena-3 exactly the 40 planted temporal
  facts, so an unrelated attribute of the same project can never be promoted;
* "reported at" is ``valid_from`` (the dataset's own day when the ingest path
  passes ``occurred_at``, i.e. the ``provenance_days`` knob), because both
  facts mention the *same* boundary date in their text and the text alone
  cannot order them;
* the state at ``T`` is the most recent dated assertion reported at or before
  ``T``, with the next dated report surfaced as the point of change.

No temporal lexicon: the ordering comes from timestamps, not from words like
"until", "since" or "on".  When the timestamps cannot order the candidates
(missing provenance, equal stamps) nothing is emitted instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from artificial_memory.recall.engine import project_subjects, query_focus

ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


@dataclass(frozen=True)
class DatedAssertion:
    """One entity assertion that carries a date and a when-it-was-reported."""

    reported: date
    content: str


def query_date(query: str) -> date | None:
    """The first ISO date the question names, or None."""
    match = ISO_DATE.search(query or "")
    if match is None:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def dated_assertions(query: str, memories) -> list[DatedAssertion]:
    """The queried entity's memories that carry their own explicit date.

    Entity binding reuses ``query_focus``/``project_subjects`` so this module
    cannot disagree with the ranking arms about which project a memory is
    about.  A question with no project anchor yields no candidates: the
    mechanism is inert rather than guessing at an entity.
    """
    entity, _ = query_focus(query or "")
    if not entity:
        return []
    rows: list[DatedAssertion] = []
    for mem in memories:
        content = mem.content or ""
        if ISO_DATE.search(content) is None:
            continue
        if not (project_subjects(content) & entity):
            continue
        stamp = mem.valid_from or mem.created_at
        if stamp is None:
            continue
        rows.append(DatedAssertion(reported=stamp.date(), content=content))
    return rows


def state_at(
    assertions: list[DatedAssertion], when: date
) -> tuple[DatedAssertion, DatedAssertion | None] | None:
    """The assertion in force at ``when``, plus the next report after it.

    Returns None when nothing was reported at or before ``when``, or when the
    winning timestamp is shared (the data cannot order those assertions, so
    the mechanism declines to pick one).
    """
    at_or_before = [row for row in assertions if row.reported <= when]
    if not at_or_before:
        return None
    latest = max(row.reported for row in at_or_before)
    winners = [row for row in at_or_before if row.reported == latest]
    if len(winners) != 1:
        return None
    following = [row for row in assertions if row.reported > when]
    nxt = min(following, key=lambda row: row.reported) if following else None
    return winners[0], nxt


def note_line(
    active: DatedAssertion,
    following: DatedAssertion | None,
    when: date,
) -> str:
    """One line the reader can answer from without comparing dates."""
    text = (
        f"NOTE: state on {when.isoformat()}: {active.content} "
        f"(latest dated report at or before that date, "
        f"{active.reported.isoformat()})."
    )
    if following is not None:
        text += (
            f" The next dated report is {following.reported.isoformat()}."
        )
    return text
