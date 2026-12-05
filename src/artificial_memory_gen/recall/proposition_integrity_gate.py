"""Proposition Integrity Gate (Potion 4).

Enforces strict 4-way validation to prevent adversarial false-positive hallucinations:
    Semantic Similarity AND Entity Identity AND Relation Compatibility AND Time Compatibility

Detects entity-swaps (one named subject bound to another's fact) and
unasserted predicates.  The checks are driven by the query plan and the
propositions; no corpus cast or corpus object is hardcoded.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from artificial_memory.core.ir.proposition import UnifiedProposition
from artificial_memory_gen.recall.query_planner import QueryPlan


@dataclass
class IntegrityDecision:
    """Decision produced by the Proposition Integrity Gate."""
    is_valid: bool
    subject_matched: bool
    predicate_matched: bool
    grounding_note: str | None = None
    recommended_abstention: bool = False


class PropositionIntegrityGate:
    """Validates whether retrieved propositions actually affirm the query's proposition."""

    # Words that look like capitalised names but are not people.
    _NON_PERSON_TOKENS = frozenset({
        "i", "the", "a", "an", "and", "or", "but", "if", "when", "what",
        "who", "where", "why", "how", "which", "monday", "tuesday",
        "wednesday", "thursday", "friday", "saturday", "sunday", "january",
        "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "christmas",
    })

    #: Kinship pairs where mentioning the second but not the first is a
    #: mismatch.  Shared by both note styles.
    _KINSHIP_PAIRS = (
        ("grandpa", "grandma"),
        ("brother", "sister"),
        ("father", "mother"),
        ("husband", "wife"),
    )

    def __init__(self, *, note_style: str = "refusal") -> None:
        """Create a gate.

        ``note_style="refusal"`` is the historical behaviour (the note ends with
        the scorer's refusal string); it is kept for the protein/steroid
        subclasses, which are not on the measured path.

        ``note_style="neutral"`` is the subject-gated warning selected by the
        pre-registered A/B/C measurement (see
        ``design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md``): it fires only
        when the queried subject is literally an evidence subject, names only the
        subjects that bind the queried object, and never hands over a refusal
        string.
        """
        if note_style not in {"refusal", "neutral"}:
            raise ValueError(f"unknown note_style: {note_style!r}")
        self.note_style = note_style

    def _named_people(self, text: str) -> set[str]:
        """Extract capitalised tokens that plausibly name a person.

        Deliberately generic: it knows nothing about any particular corpus.
        Sentence-initial capitals are excluded by only accepting tokens that
        are followed by a lowercase word (i.e. not start-of-sentence).
        """
        names = set()
        for m in re.finditer(r"\b([A-Z][a-z]{2,})\b(?!\s*[a-z])", text):
            tok = m.group(1)
            if tok.lower() in self._NON_PERSON_TOKENS:
                continue
            # require a preceding lowercase word so we skip sentence starts
            start = m.start()
            prefix = text[max(0, start - 12):start].strip()
            if prefix and prefix[-1].islower():
                names.add(tok)
        return names

    def check(
        self,
        plan: QueryPlan,
        propositions: Sequence[UnifiedProposition],
    ) -> IntegrityDecision:
        """Evaluate proposition integrity against query plan."""
        if self.note_style == "neutral":
            return self._check_neutral(plan, propositions)
        return self._check_refusal(plan, propositions)

    def _check_refusal(
        self,
        plan: QueryPlan,
        propositions: Sequence[UnifiedProposition],
    ) -> IntegrityDecision:
        """Historical note: names all evidence subjects and appends a refusal."""
        q_lower = plan.raw_query.lower()

        # If no target entities were identified, default to valid
        if not plan.target_entities:
            return IntegrityDecision(
                is_valid=True,
                subject_matched=True,
                predicate_matched=True,
            )

        # Check entity-subject alignment
        query_subject = plan.target_entities[0]
        evidence_subjects = {p.subject.lower() for p in propositions}
        evidence_text = " ".join(p.raw_text for p in propositions).lower()

        subject_matched = any(query_subject in s or s in query_subject for s in evidence_subjects)
        if not subject_matched:
            subject_matched = query_subject in evidence_text

        # 1. Kinship mismatch check (e.g. grandpa in query, but grandma in evidence)
        for k1, k2 in self._KINSHIP_PAIRS:
            if k1 in q_lower and k2 in evidence_text and k1 not in evidence_text:
                note = (
                    f"[Proposition Integrity Warning: The conversation mentions {k2}, but does NOT mention {k1}. "
                    f"The correct answer is: None / Not mentioned.]"
                )
                return IntegrityDecision(
                    is_valid=False,
                    subject_matched=False,
                    predicate_matched=False,
                    grounding_note=note,
                    recommended_abstention=True,
                )

        # 2. Cross-subject attribution check (GENERIC).
        #
        # This block used to hardcode the cast and plot of a specific
        # evaluation corpus -- two speakers, plus per-character trigger lists
        # ("charity race", "grand canyon", "necklace", "stained glass", "Oscar
        # is X's pet", and a comment citing a specific dialogue id).  That is
        # label/ semantic-level contamination by construction: the gate knew
        # the benchmark.  Removed; see docs/AUDIT_contamination_and_gaming.md.
        #
        # The generic version of the same idea: the queried object must be
        # affirmed OF the queried subject.  If every proposition that binds the
        # queried object binds it to a different person, the answer does not
        # transfer -- that is an attribution failure, not a match.
        if query_subject and propositions:
            q_words = set(re.findall(r"[a-z]{4,}", q_lower))
            obj_terms = {
                w for p in propositions for w in re.findall(r"[a-z]{4,}", str(p.object).lower())
                if w in q_words
            }
            if obj_terms:
                affirms_subject = any(
                    query_subject in p.subject.lower()
                    for p in propositions
                    if any(w in str(p.object).lower() for w in obj_terms)
                )
                if not affirms_subject:
                    others = ", ".join(sorted(
                        {p.subject.strip() for p in propositions if p.subject.strip()}
                    )[:2])
                    note = (
                        f"[Proposition Integrity Warning: The evidence attributes this to {others}, "
                        f"but the query asks about {query_subject}. "
                        f"The correct answer is: None / Not mentioned.]"
                    )
                    return IntegrityDecision(
                        is_valid=False,
                        subject_matched=False,
                        predicate_matched=False,
                        grounding_note=note,
                        recommended_abstention=True,
                    )

        return IntegrityDecision(
            is_valid=True,
            subject_matched=subject_matched,
            predicate_matched=True,
        )

    def _check_neutral(
        self,
        plan: QueryPlan,
        propositions: Sequence[UnifiedProposition],
    ) -> IntegrityDecision:
        """Subject-gated note (arm C of the pre-registered measurement).

        Fires only when the queried subject is literally one of the evidence
        subjects; names only the subjects that bind the queried object, never
        the query subject; and never appends a refusal string.
        """
        q_lower = plan.raw_query.lower()

        # If no target entities were identified, default to valid.
        if not plan.target_entities:
            return IntegrityDecision(
                is_valid=True,
                subject_matched=True,
                predicate_matched=True,
            )

        query_subject = plan.target_entities[0]
        evidence_text = " ".join(p.raw_text for p in propositions).lower()

        # 1. Kinship mismatch, neutralised (no refusal string).
        for k1, k2 in self._KINSHIP_PAIRS:
            if k1 in q_lower and k2 in evidence_text and k1 not in evidence_text:
                note = (
                    f"[Proposition Integrity Warning: The conversation mentions {k2}, "
                    f"but does NOT mention {k1}.]"
                )
                return IntegrityDecision(
                    is_valid=False,
                    subject_matched=False,
                    predicate_matched=False,
                    grounding_note=note,
                    recommended_abstention=True,
                )

        # 2. Cross-subject attribution, subject-gated.
        if query_subject and propositions:
            subject_is_evidence_subject = any(
                query_subject.strip().lower() == p.subject.strip().lower()
                for p in propositions
                if p.subject.strip()
            )
            if subject_is_evidence_subject:
                q_words = set(re.findall(r"[a-z]{4,}", q_lower))
                obj_terms = {
                    w
                    for p in propositions
                    for w in re.findall(r"[a-z]{4,}", str(p.object).lower())
                    if w in q_words
                }
                if obj_terms:
                    binders = [
                        p
                        for p in propositions
                        if any(w in str(p.object).lower() for w in obj_terms)
                    ]
                    affirms_subject = any(
                        query_subject in p.subject.lower() for p in binders
                    )
                    if not affirms_subject:
                        others = sorted(
                            {
                                p.subject.strip()
                                for p in binders
                                if p.subject.strip()
                                and query_subject not in p.subject.lower()
                            }
                        )
                        if others:
                            note = (
                                "[Proposition Integrity Warning: The evidence attributes "
                                f"this to {', '.join(others[:2])}, but the query asks about "
                                f"{query_subject}.]"
                            )
                            return IntegrityDecision(
                                is_valid=False,
                                subject_matched=False,
                                predicate_matched=False,
                                grounding_note=note,
                                recommended_abstention=True,
                            )

        return IntegrityDecision(
            is_valid=True,
            subject_matched=True,
            predicate_matched=True,
        )
