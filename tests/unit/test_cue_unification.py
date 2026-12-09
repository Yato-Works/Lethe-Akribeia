"""Single-source decision/important cues across the product compilers.

Decision and important cues used to be declared three times: in
``compiler/stages/fact_decision``, in ``context/ir_compiler``, and in
``compression/markers``.  These tests pin the delegation so the copies cannot
drift apart again.
"""

from __future__ import annotations

import pytest

from artificial_memory.compiler.stages.fact_decision import FactDecisionIntentStage
from artificial_memory.compression.markers import (
    DECISION_PATTERN,
    has_decision,
    has_important,
    has_reason,
)
from artificial_memory.context.ir_compiler import RuleBasedIRCompiler

DECISION_SAMPLES = [
    "We decided to ship on Friday.",
    "Let's adopt option B.",
    "Ship it, final answer.",
    "We finalized the migration plan.",
    "金曜日にリリースすると決定した。",
    "案Bを採用する。",
]

NON_DECISION_SAMPLES = [
    "The question is still undecided.",
    "I had eggs for breakfast.",
    "まだ決まっていない。",
]


@pytest.mark.parametrize("text", DECISION_SAMPLES)
def test_stage_decision_matches_markers(text: str) -> None:
    stage = FactDecisionIntentStage()
    assert stage._contains_decision(text) == has_decision(text)


@pytest.mark.parametrize("text", NON_DECISION_SAMPLES)
def test_stage_does_not_invent_decisions(text: str) -> None:
    stage = FactDecisionIntentStage()
    assert stage._contains_decision(text) is False


def test_stage_has_no_local_cue_tables() -> None:
    stage = FactDecisionIntentStage()
    assert not hasattr(stage, "decision_patterns")
    assert not hasattr(stage, "important_patterns")


def test_stage_important_still_includes_reasons() -> None:
    # The stage has always kept rationale-bearing turns as SEMANTIC memories.
    text = "We kept the beta window because it needs two weeks of soak time."
    stage = FactDecisionIntentStage()
    assert not has_important(text)
    assert has_reason(text)
    assert stage._contains_important_info(text) is True


def test_ir_compiler_reuses_markers_pattern() -> None:
    assert RuleBasedIRCompiler().patterns["decision"] is DECISION_PATTERN


def test_ir_compiler_decision_cue_has_word_boundaries() -> None:
    compiler = RuleBasedIRCompiler()
    assert compiler._extract_decisions("The question is still undecided.") == []
    units = compiler._extract_decisions("We finalized the migration plan.")
    assert [unit.ir_type for unit in units] == ["decision"]
