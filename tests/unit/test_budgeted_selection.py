"""Budgeted context selection ported into ``context/`` (candidate 5).

The research ``BudgetedCognitiveCompiler`` selects evidence bundles under a
token budget with a deterministic greedy knapsack.  The product port runs on an
explicit ``SelectionCandidate`` so it does not widen ``Memory``, and the coverage
term is off by default because the gen ``CoverageAwareSelector`` is a measured
negative.  These tests pin the budget rule, the relevance/novelty gate, the
session/coverage terms, and the eval-path boundary.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from artificial_memory.context import budgeted_selection
from artificial_memory.context.budgeted_selection import (
    BudgetedSelector,
    SelectionCandidate,
    memory_candidates,
    select_memories,
)
from artificial_memory.core.models import Memory, MemoryType


def _candidate(
    candidate_id: int,
    text: str,
    tokens: int = 10,
    session_id: str = "",
    entities: tuple[str, ...] = (),
    timestamp: str = "",
) -> SelectionCandidate:
    return SelectionCandidate(
        candidate_id=candidate_id,
        text=text,
        tokens=tokens,
        session_id=session_id,
        entities=entities,
        timestamp=timestamp,
    )


def _ids(result) -> list[int]:
    return result.candidate_ids()


class _WordCounter:
    """Deterministic token counter (one token per whitespace word)."""

    def count(self, text: str) -> int:
        return len(text.split())


def test_select_respects_token_budget() -> None:
    candidates = [
        _candidate(1, "alpha", tokens=100),
        _candidate(2, "beta", tokens=100),
        _candidate(3, "gamma", tokens=100),
    ]

    result = BudgetedSelector().select(
        "alpha beta gamma", candidates, token_budget=250
    )

    assert result.total_tokens <= 250
    assert len(result.selected) == 2


def test_select_prefers_query_relevant_over_unrelated() -> None:
    candidates = [
        _candidate(1, "postgres database", tokens=10),
        _candidate(2, "weather sunny", tokens=10),
    ]

    result = BudgetedSelector().select(
        "database postgres", candidates, token_budget=15
    )

    assert _ids(result) == [1]


def test_select_requires_new_query_terms_in_budgeted_mode() -> None:
    candidates = [
        _candidate(1, "database", tokens=10),
        _candidate(2, "postgres", tokens=10),
        _candidate(3, "database backup", tokens=10),
    ]

    result = BudgetedSelector().select(
        "database postgres", candidates, token_budget=20
    )

    # 3 shares only an already-covered query term and has no new one, so the
    # budgeted gate rejects it even though budget would fit it.
    assert set(_ids(result)) == {1, 2}


def test_anchor_score_admits_a_candidate_without_query_overlap() -> None:
    candidates = [_candidate(7, "weather sunny", tokens=100)]

    result = BudgetedSelector().select(
        "unrelated question", candidates, token_budget=200, anchor_scores={7: 5.0}
    )

    assert _ids(result) == [7]


def test_selected_session_continues_with_a_redundant_turn() -> None:
    continuing = [
        _candidate(1, "database", tokens=10, session_id="s1"),
        _candidate(2, "unrelated chatter", tokens=10, session_id="s1"),
    ]

    result = BudgetedSelector().select("database", continuing, token_budget=30)
    assert set(_ids(result)) == {1, 2}

    stranger = [
        _candidate(1, "database", tokens=10, session_id="s1"),
        _candidate(2, "unrelated chatter", tokens=10, session_id="s2"),
    ]
    result = BudgetedSelector().select("database", stranger, token_budget=30)
    assert _ids(result) == [1]


def test_coverage_signal_is_off_by_default_and_opt_in() -> None:
    candidates = [
        _candidate(1, "database alpha", tokens=10, session_id="s1"),
        _candidate(2, "database beta", tokens=10, session_id="s2"),
    ]

    budgeted = BudgetedSelector().select("database", candidates, token_budget=30)
    assert _ids(budgeted) == [1]

    covered = BudgetedSelector().select(
        "database", candidates, token_budget=30, coverage_signal=1.0
    )
    assert set(_ids(covered)) == {1, 2}


def test_selected_candidates_are_chronological() -> None:
    candidates = [
        _candidate(1, "database newer", tokens=10, timestamp="2024-02-01"),
        _candidate(2, "cache older", tokens=10, timestamp="2024-01-01"),
    ]

    result = BudgetedSelector().select(
        "database cache", candidates, token_budget=30
    )

    assert _ids(result) == [2, 1]


def test_certificate_tokens_reduce_the_body_budget() -> None:
    candidates = [
        _candidate(1, "alpha", tokens=100),
        _candidate(2, "beta", tokens=100),
        _candidate(3, "gamma", tokens=100),
    ]

    without = BudgetedSelector().select(
        "alpha beta gamma", candidates, token_budget=300
    )
    assert len(without.selected) == 3

    with_cert = BudgetedSelector().select(
        "alpha beta gamma", candidates, token_budget=300, cert_tokens=200
    )
    assert len(with_cert.selected) == 1
    assert with_cert.total_tokens <= 300


def test_new_session_exploration_only_in_multi_session_mode() -> None:
    # c1 (anchor) prefills s1; with room for one more, single-session mode
    # rewards continuing s1 (c2), multi-session mode rewards the unseen s2 (c3).
    candidates = [
        _candidate(1, "database", tokens=100, session_id="s1"),
        _candidate(2, "database postgres", tokens=100, session_id="s1"),
        _candidate(3, "mysql cluster", tokens=100, session_id="s2"),
    ]
    anchors = {1: 5.0, 3: 1.0}

    single = BudgetedSelector().select(
        "database", candidates, token_budget=200, anchor_scores=anchors
    )
    multi = BudgetedSelector().select(
        "database",
        candidates,
        token_budget=200,
        anchor_scores=anchors,
        is_multi_session=True,
    )

    assert set(_ids(single)) == {1, 2}
    assert set(_ids(multi)) == {1, 3}


def test_selection_is_deterministic() -> None:
    candidates = [
        _candidate(1, "database postgres", tokens=10, session_id="s1"),
        _candidate(2, "database mysql", tokens=10, session_id="s2"),
    ]
    selector = BudgetedSelector()

    first = selector.select("database", candidates, token_budget=20)
    second = selector.select("database", candidates, token_budget=20)

    assert _ids(first) == _ids(second)


def test_empty_candidates_returns_empty_result() -> None:
    result = BudgetedSelector().select("anything", [], token_budget=100)

    assert result.selected == []
    assert result.utility_score == 0


def test_invalid_arguments_raise() -> None:
    selector = BudgetedSelector()
    with pytest.raises(ValueError):
        selector.select("q", [_candidate(1, "x")], token_budget=0)
    with pytest.raises(ValueError):
        selector.select("q", [_candidate(1, "x")], token_budget=10, cert_tokens=-1)
    with pytest.raises(ValueError):
        _candidate(1, "x", tokens=-1)


def test_memory_adapter_uses_conversation_as_session() -> None:
    memories = [
        Memory(
            id=11,
            topic_id=1,
            memory_type=MemoryType.SEMANTIC,
            content="database postgres",
            source_conversation_id=7,
            created_at=datetime(2024, 1, 1),
        ),
        Memory(
            id=12,
            topic_id=1,
            memory_type=MemoryType.SEMANTIC,
            content="weather sunny",
            source_conversation_id=8,
            created_at=datetime(2024, 1, 2),
        ),
    ]

    candidates = memory_candidates(memories, token_counter=_WordCounter())
    assert [c.candidate_id for c in candidates] == [11, 12]
    assert [c.session_id for c in candidates] == ["7", "8"]
    assert [c.tokens for c in candidates] == [2, 2]

    selected, result = select_memories(
        "database postgres",
        memories,
        token_budget=5,
        token_counter=_WordCounter(),
    )
    assert [memory.id for memory in selected] == [11]
    assert result.candidate_ids() == [11]


def test_module_does_not_import_the_frozen_gen_package() -> None:
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(budgeted_selection))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)

    assert imported
    assert all(
        not name.startswith("artificial_memory_gen") for name in imported
    )
