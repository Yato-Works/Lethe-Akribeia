"""Deterministic auditing of an answer against the context it was given.

``am ask`` deliberately does not call a model: it retrieves evidence and
compiles the context, and the calling agent's own model writes the answer.  That
leaves one question the product can still answer without a model: *is the answer
this agent just produced supported by the context it was handed?*

This module is that check, and it is deterministic.  It recognises four states:

``abstained``
    The answer declines to answer (the widened refusal class M26 measured) and
    commits to no value the context does not contain.
``grounded``
    At least one quoted span in the answer is found in the context, and every
    specific value the answer commits to appears in the context or in the
    question.
``uncited``
    The answer makes claims but quotes no span that can be found in the
    context, so nothing in it can be traced back to the evidence.
``unsupported``
    The answer commits to a magnitude, percentage or ratio that is absent from
    both the context and the question.  This outranks ``uncited``: a number
    invented next to a plausible quote is the failure the M25/M26 work found,
    and a citation does not make an invented figure true.

The value test is *presence, not attribution*: a number that appears anywhere
in the context counts as supported, even if the answer used it for a different
quantity.  That bluntness is deliberate -- it keeps the audit deterministic and
conservative about what it calls a fabrication -- and it is stated here rather
than discovered later.  ``attribution=True`` is the opt-in measured as variant B
in ``M27_AUDIT_CALIBRATION.md``: it additionally requires the hit to sit in a
local passage carrying the question's identifiers and its rarest content term.
It is a lexical anchor, not entailment, and it defaults off.

Boundary: this is a product surface, not the benchmark scorer.  It does not
import ``scripts/benchmarks`` and the measurement vocabulary stays out of the
runtime.  The refusal class and the "no new magnitude" rule are the ones
recorded in ``design_docs/v4_world_class/M26_SCORING_RULE.md``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Declining sentences about the information itself, not just "I don't know".
ABSTENTION = re.compile(
    r"(?:i (?:do not|don't) know"
    r"|no (?:information|data|record|figures?|numbers?|details?)"
    r"|not (?:mentioned|available|documented|measured|specified|stated|recorded"
    r"|provided|given|calculated|inferred|enough)"
    r"|never (?:measured|ran|run|stated|recorded)"
    r"|cannot (?:find|determine|say|calculate|infer)"
    r"|can't (?:find|determine|say|calculate|infer)"
    r"|unable to (?:find|determine|say|calculate|infer)"
    r"|(?:information|context|text|document)s?"
    r" (?:does not|do not|doesn't|don't)"
    r" (?:contain|mention|say|state|provide|give|specify|record|include)"
    r"|(?:does not|do not|doesn't|don't)"
    r" (?:provide|contain|mention|state|specify|record)"
    r" (?:any )?(?:specific )?(?:details?|figures?|numbers?|information|data|metrics?)"
    r"|not enough (?:information|context))",
    re.I,
)

#: A quoted span: typographic quotes, straight double quotes or backticks.
CITATION = re.compile(r"[“\"]([^”\"]{4,400})[”\"]|`([^`]{4,400})`")

MAGNITUDE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s*%")
RATIO = re.compile(r"\b\d+\s*/\s*\d+\b")

#: Words that carry no subject on their own.  Fixed English stop-set only.
STOPWORDS = frozenset(
    """
    a an and are as at be been by did do does for from had has have how in into
    is it its of on or that the their them then there these they this those to
    was were what when where which who why will with would show showed shown
    reach reached reach reaching use used using run ran give gave get got make
    made say said state stated report reported according question answer
    document context information data number value
    """.split()
)

#: A token that can carry a subject or a value.
WORD = re.compile(r"[a-z0-9][a-z0-9_.'-]*")

#: An identifier such as ``M24``, ``G2`` or ``G1b``, including one embedded in
#: a path (``M24_BEAM...``).  Pure numbers are values, not identifiers.
IDENTIFIER = re.compile(r"(?<![a-z0-9])[a-z]{1,5}\d{1,4}[a-z]?(?![a-z0-9])")


@dataclass(frozen=True)
class AnswerAudit:
    """The result of auditing one answer against one context."""

    verdict: str
    citations: tuple[str, ...]
    uncited_spans: tuple[str, ...]
    unsupported_values: tuple[str, ...]
    question_values: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.verdict in ("abstained", "grounded")

    def summary(self) -> str:
        if self.verdict == "abstained":
            return "the answer declines, and commits to no value the context lacks"
        if self.verdict == "grounded":
            return f"grounded: {len(self.citations)} quoted span(s) found in the context"
        if self.verdict == "uncited":
            return "uncited: no quoted span can be attributed to the context"
        return "unsupported: " + ", ".join(self.unsupported_values)

    def reasons(self) -> list[str]:
        """Human-readable lines; empty for a clean verdict."""
        lines: list[str] = []
        if self.verdict == "unsupported":
            lines.append(
                "commits to value(s) not supported by the context: "
                + ", ".join(self.unsupported_values)
            )
        if self.verdict in ("uncited", "unsupported"):
            if self.citations:
                lines.append(f"{len(self.citations)} quoted span(s) found")
            if self.uncited_spans:
                lines.append(f"{len(self.uncited_spans)} quoted span(s) not usable as a citation")
            if not self.citations and not self.uncited_spans:
                lines.append("no quoted span; nothing can be traced back to the evidence")
        if self.question_values:
            lines.append(
                "value(s) supplied by the question, not counted: " + ", ".join(self.question_values)
            )
        return lines


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def _canonical(value: str) -> str:
    return value.replace(",", "").replace(" ", "")


def _values(text: str) -> list[tuple[str, int, int]]:
    """``(raw, start, end)`` for each specific value in ``text``.

    Magnitudes need three digits in total (``2.12`` counts); percentages and
    ratios always count.
    """
    found: list[tuple[str, int, int]] = []
    for pattern in (PERCENT, RATIO, MAGNITUDE):
        for match in pattern.finditer(text):
            value = match.group(0)
            if pattern is MAGNITUDE and len(re.sub(r"\D", "", value)) < 3:
                continue
            found.append((value, match.start(), match.end()))
    return found


def _value_set(text: str) -> set[str]:
    return {_canonical(value) for value, _, _ in _values(text)}


def _span_inside(value: tuple[str, int, int], spans: list[tuple[int, int]]) -> bool:
    _, start, end = value
    return any(span_start <= start and end <= span_end for span_start, span_end in spans)


def _content_terms(text: str) -> set[str]:
    return {
        token
        for token in WORD.findall(text.casefold())
        if token not in STOPWORDS and len(token) >= 3
    }


def _identifier_set(text: str) -> set[str]:
    return set(IDENTIFIER.findall(text.casefold()))


def _term_present(term: str, text: str) -> bool:
    """4-character prefix match, so ``pre-register`` finds ``pre-registered``."""
    stem = term[:4]
    return any(token.startswith(stem) for token in WORD.findall(text.casefold()))


def _windows(context: str) -> list[tuple[str, str]]:
    """``(line, passage)`` for every content line.

    A passage is the line itself, its source header (``[path :: section]``),
    its section heading (``#``), and -- for a table row -- the header block
    immediately above the separator.  It deliberately does not include the
    neighbouring rows: an earlier version used a two-line window and let
    ``0.10`` borrow "materiality floor" from the row below it.
    """
    lines = context.splitlines()
    source = ""
    section = ""
    windows: list[tuple[str, str]] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            source = stripped
            continue
        if stripped.startswith("#"):
            section = stripped
            continue
        parts = [part for part in (source, section) if part]
        if stripped.startswith("|") and index >= 2:
            separator = lines[index - 1].strip()
            header = lines[index - 2].strip()
            if separator.startswith("|") and header.startswith("|"):
                parts.extend([header, separator])
        parts.append(stripped)
        windows.append((line, "\n".join(parts)))
    return windows


def _anchored(passage: str, identifiers: set[str], rarest: str | None) -> bool:
    if identifiers and not identifiers.issubset(_identifier_set(passage)):
        return False
    if rarest is not None and not _term_present(rarest, passage):
        return False
    return True


def _anchors(context: str, question: str) -> tuple[set[str], str | None]:
    """The question's identifiers and its rarest content term in the context.

    The rarest term is the one carried by the fewest passages, ties broken by
    length and then alphabetically.  Terms absent from the context are not
    eligible, so a paraphrase the evidence never uses cannot make every answer
    unsupported.
    """
    passages = [passage for _, passage in _windows(context)]
    frequencies = {
        term: sum(1 for passage in passages if _term_present(term, passage))
        for term in _content_terms(question)
    }
    candidates = [(count, -len(term), term) for term, count in frequencies.items() if count > 0]
    rarest = min(candidates)[2] if candidates else None
    return _identifier_set(question), rarest


def _value_in_line(value: str, line: str) -> bool:
    canonical = _canonical(value)
    return any(_canonical(found) == canonical for found, _, _ in _values(line))


def audit_answer(
    answer: str,
    context: str,
    *,
    question: str | None = None,
    attribution: bool = False,
) -> AnswerAudit:
    """Audit ``answer`` against ``context``; never calls a model.

    ``question`` is optional and only used to excuse values the question itself
    supplied (a refusal is allowed to restate "the 2000 questions" without the
    context containing the number).

    With ``attribution=True`` and a question, a quoted span or a value counts as
    supported only when it sits in a local passage that contains every
    alphanumeric identifier named in the question (``M23``, ``G2``) and the
    question's rarest content term.  This is the opt-in measured as variant B in
    ``M27_AUDIT_CALIBRATION.md``: a lexical anchor, not entailment, and it
    defaults off.
    """
    context_norm = _normalise(context)
    use_attribution = attribution and bool(question)
    windows = _windows(context) if use_attribution else []
    identifiers, rarest = _anchors(context, question or "") if use_attribution else (set(), None)

    def citation_is_supported(span: str) -> bool:
        if use_attribution:
            normalised = _normalise(span)
            return any(
                normalised in _normalise(passage) and _anchored(passage, identifiers, rarest)
                for _, passage in windows
            )
        return _normalise(span) in context_norm

    def value_is_supported(value: str) -> bool:
        if use_attribution:
            return any(
                _value_in_line(value, line) and _anchored(passage, identifiers, rarest)
                for line, passage in windows
            )
        return _canonical(value) in _value_set(context)

    citations: list[str] = []
    uncited: list[str] = []
    found_spans: list[tuple[int, int]] = []
    for match in CITATION.finditer(answer):
        span = match.group(1) or match.group(2) or ""
        span = span.strip()
        if not span:
            continue
        if citation_is_supported(span):
            citations.append(span)
            found_spans.append((match.start(), match.end()))
        else:
            uncited.append(span)

    question_values = _value_set(question or "")

    unsupported: list[str] = []
    supplied: list[str] = []
    for value in _values(answer):
        if _span_inside(value, found_spans):
            continue
        canonical = _canonical(value[0])
        if value_is_supported(value[0]):
            continue
        if canonical in question_values:
            supplied.append(value[0])
            continue
        unsupported.append(value[0])

    # The quoted span is removed before looking for a refusal, for the reason
    # M26 records: an answer that *quotes* "I don't know." is not abstaining.
    claim = CITATION.sub(" ", answer)

    if unsupported:
        verdict = "unsupported"
    elif ABSTENTION.search(claim):
        verdict = "abstained"
    elif citations:
        verdict = "grounded"
    else:
        verdict = "uncited"

    return AnswerAudit(
        verdict=verdict,
        citations=tuple(citations),
        uncited_spans=tuple(uncited),
        unsupported_values=tuple(dict.fromkeys(unsupported)),
        question_values=tuple(dict.fromkeys(supplied)),
    )
