"""The proposition integrity gate must not know the benchmark.

Regression: ``PropositionIntegrityGate.check`` used to special-case a LoCoMo
question ("sculpture" in the query, "painting" in the evidence) and inject
``The correct answer is: None / Not mentioned.`` into the compiled context.  It
was live on the LoCoMo compile path (``msc_compiler.compile`` -> gate) and was
found by reading the code, not by a test.

Measured before removal: the frozen reader answered the affected question
identically with and without the note (3/3 refusals in both arms), so the
shortcut bought nothing.  A later full census found the *remaining* generic note
fires on 111/1,986 adapter questions, and a 3-arm ablation selected the no-note
arm (40 vs 44 vs 44 majority-correct; see
``design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md``).  The MSC compiler
therefore no longer calls the gate.  These tests pin the properties that keep
this class of bug out:

1. No question-content branch: ``check()`` may not compare a string literal
   against the question text.  Checks driven by the query plan are fine; a
   literal phrase lifted from a question is a benchmark fingerprint.
2. The affected LoCoMo question compiles without an injected answer.
3. A generic attribution firing compiles without a warning.
4. ``MinimumSufficientContextCompiler`` does not instantiate the gate.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from artificial_memory.core.ir.proposition import UnifiedProposition
from artificial_memory_gen.recall.proposition_integrity_gate import (
    PropositionIntegrityGate,
)
from artificial_memory_gen.recall.query_planner import QueryPlanner

REPO = Path(__file__).resolve().parents[2]
GATE = (
    REPO
    / "src"
    / "artificial_memory_gen"
    / "recall"
    / "proposition_integrity_gate.py"
)
DATASET = REPO / "datasets" / "external" / "locomo10.json"

#: Names that hold the question text in this module.
_QUESTION_NAMES = {"q", "ql", "q_lower", "question", "question_lower"}


def _literal_question_branches(tree: ast.AST) -> list[int]:
    """Line numbers of ``"some phrase" in <question>`` comparisons."""
    hits: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        left = node.left
        if not (isinstance(left, ast.Constant) and isinstance(left.value, str)):
            continue
        for op, comp in zip(node.ops, node.comparators):
            if (
                isinstance(op, ast.In)
                and isinstance(comp, ast.Name)
                and comp.id in _QUESTION_NAMES
            ):
                hits.append(node.lineno)
    return hits


def test_gate_has_no_question_content_branch() -> None:
    """A literal from a question's wording must not steer the gate."""
    tree = ast.parse(GATE.read_text(encoding="utf-8"))
    assert _literal_question_branches(tree) == []


def test_object_mismatch_gets_no_injected_answer() -> None:
    """The gate reports integrity; it does not hand over the answer."""
    gate = PropositionIntegrityGate()
    plan = QueryPlanner().plan(
        "What inspired Caroline's sculpture for the art show?"
    )
    proposition = UnifiedProposition(
        id="p1",
        subject="Caroline",
        predicate="painted",
        object="painting",
        raw_text=(
            "[D9:16] Caroline: I painted this after I visited an LGBTQ center."
        ),
    )

    decision = gate.check(plan, [proposition])
    note = decision.grounding_note or ""
    assert "None / Not mentioned" not in note
    assert "sculpture" not in note.lower()


@pytest.mark.skipif(not DATASET.exists(), reason="LoCoMo dataset not present")
def test_locomo_compile_does_not_inject_integrity_answer() -> None:
    """The affected question must compile without a gate-injected answer."""
    from artificial_memory.research.benchmarks.external.locomo_adapter import (
        LoCoMoAdapter,
    )

    adapter = LoCoMoAdapter()
    _, questions, records = adapter.load_conversation(0)
    question = next(
        q for q in questions if q.question_id.endswith("qa-173")
    )

    text = adapter.compiler.compile(question.question, records).context_text
    assert "Proposition Integrity Warning" not in text
    assert "None / Not mentioned" not in text


@pytest.mark.skipif(not DATASET.exists(), reason="LoCoMo dataset not present")
def test_generic_attribution_question_gets_no_warning() -> None:
    """A question the generic note used to fire on must compile clean.

    ``conv-26-qa-033`` is a category-2 question where the old attribution
    branch fired on every census compile.  The MSC compiler no longer calls the
    gate, so the warning cannot appear regardless of retrieval drift.
    """
    from artificial_memory.research.benchmarks.external.locomo_adapter import (
        LoCoMoAdapter,
    )

    adapter = LoCoMoAdapter()
    _, questions, records = adapter.load_conversation(0)
    question = next(
        q for q in questions if q.question_id.endswith("qa-033")
    )

    text = adapter.compiler.compile(question.question, records).context_text
    assert "Proposition Integrity Warning" not in text
    assert "None / Not mentioned" not in text


def test_msc_compiler_does_not_instantiate_the_gate() -> None:
    """The measured fix removes the gate from the MSC compiler, not just its note."""
    from artificial_memory_gen.context.msc_compiler import (
        MinimumSufficientContextCompiler,
    )

    compiler = MinimumSufficientContextCompiler()
    assert not hasattr(compiler, "integrity_gate")
