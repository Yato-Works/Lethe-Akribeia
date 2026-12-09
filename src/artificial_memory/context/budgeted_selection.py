"""Budgeted context selection (candidate 5).

This is a product-side port of the frozen research compiler's
``BudgetedCognitiveCompiler`` (``artificial_memory_gen/compiler/budgeted_compiler.py``)
and its optional coverage term (``.../compile/selectors/coverage_selector.py``).
The selection rule is a deterministic greedy knapsack:

    density(c) = gain(c) / max(token_floor, tokens(c)) ** density_exponent
    gain(c)    = anchor_weight * anchor(c)
               + novelty_weight * |new query terms(c)|
               + session / coverage bonuses

Boundary
--------
The research version selects ``EvidenceBundle`` / ``EvidenceNode`` records that
carry session ids, entities and anchor scores.  A product ``Memory`` carries none
of those, so this module takes an explicit :class:`SelectionCandidate` input and
callers adapt their own records (:func:`memory_candidates` does the ``Memory``
case).  This keeps the algorithm reusable without widening ``Memory`` and keeps
the port honest about what it can see.

This module is product code: it must not import ``artificial_memory_gen``.  The
official 54.94% eval path calls the frozen gen compiler directly
(``compiler/eval/phase0_runner``) and never touches this module, so the eval
path is unaffected by construction.

Adoption status
---------------
Available for opt-in use; not wired into :class:`~artificial_memory.context.builder.EnhancedContextBuilder`'s
defaults.  ``coverage_signal`` defaults to ``0.0`` (pure relevance/novelty)
because the gen ``CoverageAwareSelector`` is a measured negative (Dev-250,
budget 1300: multi recall 37.4% vs the baseline 81.0%).  Enabling coverage is a
separate, measured decision.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from artificial_memory.core.text import STOPWORDS

_QUESTION_WORDS = frozenset({
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "did", "do", "does", "is", "are", "was", "were", "has", "have", "had",
    "can", "could", "would", "should", "will", "tell", "give", "please",
})

_ROOT_SUFFIXES = ("ing", "ed", "es", "s")


def _tokenize(text: str) -> set[str]:
    """Product tokenizer (Latin words + CJK bigrams).

    Imported lazily: ``artificial_memory.memory.__init__`` pulls the compiler,
    which imports the context package (import-cycle guard).
    """
    from artificial_memory.memory.evidence import tokenize

    return tokenize(text)


def _root(word: str) -> str:
    """Strip a common English suffix, mirroring the gen query expansion."""
    for suffix in _ROOT_SUFFIXES:
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _query_terms(question: str) -> set[str]:
    """Query terms after stop-word removal, with one level of root expansion."""
    raw = _tokenize(question) - STOPWORDS - _QUESTION_WORDS
    if not raw:
        raw = _tokenize(question)
    terms = set(raw)
    terms.update(_root(word) for word in raw)
    return terms


@dataclass(frozen=True)
class SelectionCandidate:
    """One budgetable unit of context.

    ``candidate_id`` must be unique within a selection pass.  ``session_id`` and
    ``entities`` are optional: leaving them empty disables the corresponding
    coverage terms, which is the default.  ``timestamp`` is a sortable string
    (ISO date or datetime); selected candidates are returned chronologically,
    matching the research compiler's "oldest evidence first" ordering.
    """

    candidate_id: int
    text: str
    tokens: int
    session_id: str = ""
    entities: tuple[str, ...] = ()
    timestamp: str = ""

    def __post_init__(self) -> None:
        if self.tokens < 0:
            raise ValueError(f"tokens must be non-negative, got {self.tokens}")


@dataclass
class SelectionResult:
    """The outcome of one budgeted selection pass."""

    selected: list[SelectionCandidate]
    total_tokens: int
    budget_limit: int
    utility_score: int
    provenance: list[str] = field(default_factory=list)
    effective_budget: int = 0

    def candidate_ids(self) -> list[int]:
        return [candidate.candidate_id for candidate in self.selected]


class BudgetedSelector:
    """Deterministic greedy knapsack selector over :class:`SelectionCandidate`.

    The default weights are copied from the research compiler (anchor 2.5,
    novelty 8.0, session bonus 6.0, exploration 2.0, density exponent 0.15,
    min effective budget 150, token floor 80).  They are constructor parameters
    so callers can measure alternatives without editing the algorithm.
    """

    def __init__(
        self,
        *,
        anchor_weight: float = 2.5,
        novelty_weight: float = 8.0,
        session_bonus: float = 6.0,
        explore_bonus: float = 2.0,
        density_exponent: float = 0.15,
        min_effective_budget: int = 150,
        token_floor: int = 80,
        session_weight: float = 40.0,
        entity_weight: float = 6.0,
    ) -> None:
        if anchor_weight < 0 or novelty_weight < 0 or session_bonus < 0:
            raise ValueError("weights must be non-negative")
        if explore_bonus < 0:
            raise ValueError("explore_bonus must be non-negative")
        if density_exponent < 0:
            raise ValueError("density_exponent must be non-negative")
        if min_effective_budget <= 0:
            raise ValueError("min_effective_budget must be positive")
        if token_floor <= 0:
            raise ValueError("token_floor must be positive")
        if session_weight < 0 or entity_weight < 0:
            raise ValueError("coverage weights must be non-negative")
        self.anchor_weight = anchor_weight
        self.novelty_weight = novelty_weight
        self.session_bonus = session_bonus
        self.explore_bonus = explore_bonus
        self.density_exponent = density_exponent
        self.min_effective_budget = min_effective_budget
        self.token_floor = token_floor
        self.session_weight = session_weight
        self.entity_weight = entity_weight

    # -- public API ---------------------------------------------------------

    def select(
        self,
        query: str,
        candidates: Sequence[SelectionCandidate],
        token_budget: int,
        *,
        cert_tokens: int = 0,
        anchor_scores: dict[int, float] | None = None,
        is_multi_session: bool = False,
        coverage_signal: float = 0.0,
        anchor_prefill: bool = True,
    ) -> SelectionResult:
        """Select ``candidates`` under ``token_budget``.

        ``cert_tokens`` are reserved for certificates/annotations before the body
        is filled (the research compiler subtracts them from the budget).  With
        ``coverage_signal == 0`` the rule is pure relevance/novelty; a positive
        signal enables the (measured-negative) session/entity coverage terms and
        also relaxes the novelty gate so a relevant candidate from a new session
        can compete.
        """
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if cert_tokens < 0:
            raise ValueError("cert_tokens must be non-negative")
        if coverage_signal < 0:
            raise ValueError("coverage_signal must be non-negative")

        candidates = list(candidates)
        effective_budget = max(self.min_effective_budget, token_budget - cert_tokens)
        if not candidates:
            return SelectionResult(
                selected=[],
                total_tokens=cert_tokens,
                budget_limit=token_budget,
                utility_score=0,
                provenance=[],
                effective_budget=effective_budget,
            )

        query_terms = _query_terms(query)
        anchor_scores = anchor_scores or {}
        # Keep first occurrence per id so a duplicated candidate cannot be paid
        # for twice.
        seen_ids: set[int] = set()
        unique: list[SelectionCandidate] = []
        for candidate in candidates:
            if candidate.candidate_id in seen_ids:
                continue
            seen_ids.add(candidate.candidate_id)
            unique.append(candidate)
        pool = [c for c in unique if c.tokens <= effective_budget]

        selected: list[SelectionCandidate] = []
        covered_terms: set[str] = set()
        covered_sessions: set[str] = set()
        covered_entities: set[str] = set()
        session_counts: dict[str, int] = {}
        current_tokens = 0

        if anchor_prefill and anchor_scores:
            prefill_budget = int(effective_budget * 0.85)
            prefills = sorted(
                (c for c in pool if self._anchor(c, anchor_scores) > 0.0),
                key=lambda c: self._anchor(c, anchor_scores),
                reverse=True,
            )
            prefilled: set[int] = set()
            for candidate in prefills:
                if current_tokens + candidate.tokens > prefill_budget:
                    continue
                selected.append(candidate)
                current_tokens += candidate.tokens
                prefilled.add(candidate.candidate_id)
                self._cover(
                    candidate,
                    covered_terms,
                    covered_sessions,
                    covered_entities,
                    session_counts,
                )
            if prefilled:
                pool = [c for c in pool if c.candidate_id not in prefilled]

        while pool:
            best: SelectionCandidate | None = None
            best_density = -1.0
            best_gain = 0.0

            for candidate in pool:
                if current_tokens + candidate.tokens > effective_budget:
                    continue

                candidate_terms = _tokenize(candidate.text)
                overlap = candidate_terms & query_terms
                anchor = self._anchor(candidate, anchor_scores)
                in_session = bool(
                    candidate.session_id
                    and candidate.session_id in covered_sessions
                )

                # A candidate must be relevant, continue an already-selected
                # session, or carry an anchor score.
                if not overlap and not in_session and anchor <= 0.0:
                    continue

                new_terms = overlap - covered_terms
                if coverage_signal <= 0.0:
                    # Budgeted mode (BCC): pure redundancy is not admitted.
                    if not in_session and not new_terms and anchor <= 0.0:
                        continue

                gain = (
                    self.anchor_weight * anchor
                    + self.novelty_weight * len(new_terms)
                )
                if is_multi_session:
                    if in_session:
                        count = max(
                            (session_counts.get(candidate.session_id, 0),), default=1
                        )
                        if not new_terms and anchor < 10.0:
                            gain = (
                                self.anchor_weight * anchor / (1.0 + 0.8 * count)
                                + self.novelty_weight * len(new_terms)
                            )
                    else:
                        gain += self.explore_bonus if anchor > 0.0 else (
                            self.explore_bonus / 3.0
                        )
                elif in_session:
                    gain += self.session_bonus

                if coverage_signal > 0.0:
                    new_session = 0.0 if in_session else 1.0
                    new_entities = len(set(candidate.entities) - covered_entities)
                    gain += coverage_signal * (
                        3.0 * self.session_weight * new_session
                        + self.entity_weight * new_entities
                    )

                # Novel-entity bonus (inert unless the caller supplies entities).
                gain += min(3.0, 0.1 * len(set(candidate.entities)))

                density = gain / (
                    max(self.token_floor, candidate.tokens) ** self.density_exponent
                )
                if density > best_density:
                    best_density = density
                    best = candidate
                    best_gain = gain

            if best is None or best_gain <= 0.0:
                break

            selected.append(best)
            current_tokens += best.tokens
            self._cover(
                best,
                covered_terms,
                covered_sessions,
                covered_entities,
                session_counts,
            )
            pool = [c for c in pool if c.candidate_id != best.candidate_id]

        selected.sort(
            key=lambda c: (c.timestamp, c.session_id, c.candidate_id)
        )
        return SelectionResult(
            selected=selected,
            total_tokens=current_tokens + cert_tokens,
            budget_limit=token_budget,
            utility_score=len(covered_terms & query_terms),
            provenance=[f"{c.candidate_id} ({c.tokens} tok)" for c in selected],
            effective_budget=effective_budget,
        )

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _anchor(
        candidate: SelectionCandidate, anchor_scores: dict[int, float]
    ) -> float:
        return anchor_scores.get(candidate.candidate_id, 0.0)

    def _cover(
        self,
        candidate: SelectionCandidate,
        covered_terms: set[str],
        covered_sessions: set[str],
        covered_entities: set[str],
        session_counts: dict[str, int],
    ) -> None:
        covered_terms.update(_tokenize(candidate.text))
        if candidate.session_id:
            covered_sessions.add(candidate.session_id)
            session_counts[candidate.session_id] = (
                session_counts.get(candidate.session_id, 0) + 1
            )
        covered_entities.update(candidate.entities)


def memory_candidates(
    memories: Iterable[object],
    *,
    token_counter: object | None = None,
    session_of: Callable[[object], object] | None = None,
    entities_of: Callable[[object], Iterable[str]] | None = None,
) -> list[SelectionCandidate]:
    """Adapt ``Memory`` records to :class:`SelectionCandidate`.

    ``session_of`` defaults to ``source_conversation_id`` (the closest product
    equivalent of a session).  ``entities_of`` defaults to none: the product has
    no NER, so the coverage term stays inert unless a caller supplies entities.
    """
    if token_counter is None:
        from artificial_memory.context.builder import TokenCounter

        token_counter = TokenCounter()

    counter = token_counter
    candidates: list[SelectionCandidate] = []
    for index, memory in enumerate(memories):
        memory_id = getattr(memory, "id", None)
        candidate_id = memory_id if memory_id is not None else -(index + 1)
        content = str(getattr(memory, "content", ""))
        if session_of is not None:
            session_id = str(session_of(memory))
        else:
            source_conversation_id = getattr(memory, "source_conversation_id", None)
            session_id = (
                str(source_conversation_id) if source_conversation_id is not None else ""
            )
        entities = (
            tuple(entities_of(memory)) if entities_of is not None else ()
        )
        stamp = (
            getattr(memory, "valid_from", None)
            or getattr(memory, "created_at", None)
        )
        candidates.append(
            SelectionCandidate(
                candidate_id=candidate_id,
                text=content,
                tokens=int(counter.count(content)),  # type: ignore[attr-defined]
                session_id=session_id,
                entities=entities,
                timestamp=stamp.isoformat() if stamp is not None else "",
            )
        )
    return candidates


def select_memories(
    query: str,
    memories: Sequence[object],
    token_budget: int,
    *,
    selector: BudgetedSelector | None = None,
    token_counter: object | None = None,
    session_of: Callable[[object], object] | None = None,
    entities_of: Callable[[object], Iterable[str]] | None = None,
    **select_kwargs: object,
) -> tuple[list[object], SelectionResult]:
    """Select ``memories`` under budget, returning the survivors and metadata.

    ``select_kwargs`` are forwarded to :meth:`BudgetedSelector.select`
    (``cert_tokens``, ``anchor_scores``, ``is_multi_session``,
    ``coverage_signal``, ``anchor_prefill``).
    """
    selector = selector or BudgetedSelector()
    candidates = memory_candidates(
        memories,
        token_counter=token_counter,
        session_of=session_of,
        entities_of=entities_of,
    )
    result = selector.select(query, candidates, token_budget, **select_kwargs)  # type: ignore[arg-type]

    lookup: dict[int, object] = {}
    for index, memory in enumerate(memories):
        memory_id = getattr(memory, "id", None)
        lookup[memory_id if memory_id is not None else -(index + 1)] = memory

    selected = [
        lookup[candidate.candidate_id]
        for candidate in result.selected
        if candidate.candidate_id in lookup
    ]
    return selected, result


__all__ = [
    "BudgetedSelector",
    "SelectionCandidate",
    "SelectionResult",
    "memory_candidates",
    "select_memories",
]
