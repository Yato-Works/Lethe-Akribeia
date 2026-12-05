"""The proposition integrity gate must not know the benchmark, and the note it
injects must be the measured neutral one.

History: ``PropositionIntegrityGate.check`` used to special-case a LoCoMo
question ("sculpture" in the query, "painting" in the evidence) and inject
``The correct answer is: None / Not mentioned.`` into the compiled context.
That branch was removed.  A later 3-arm ablation on the 111 questions where the
remaining note fires selected the neutral, subject-gated note (arm C) under the
pre-registered rule: after the binary scorer's false-credit channels were fixed,
the 3-repeat majorities are A 40 / B 41 / C 42 (see
``design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md`` and
``SCORER_DEFECT_PROTOCOL.md``).  ``MinimumSufficientContextCompiler`` now calls
the gate with ``note_style="neutral"``.

These tests pin the properties that keep this class of bug out:

1. No question-content branch: ``check()`` may not compare a string literal
   against the question text.  Checks driven by the query plan are fine; a
   literal phrase lifted from a question is a benchmark fingerprint.
2. The affected LoCoMo question compiles without an injected answer.
3. A generic attribution firing never carries a refusal string and never lists
   the query subject among the "attributed to" subjects.
4. ``MinimumSufficientContextCompiler`` uses the neutral gate.
5. The neutral gate fires only when the query subject is an evidence subject.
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


def _prop(
    pid: str,
    subject: str,
    obj: str,
    raw_text: str,
    predicate: str = "relates_to",
) -> UnifiedProposition:
    return UnifiedProposition(
        id=pid,
        subject=subject,
        predicate=predicate,
        object=obj,
        raw_text=raw_text,
    )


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
    proposition = _prop(
        "p1",
        "Caroline",
        "painting",
        "[D9:16] Caroline: I painted this after I visited an LGBTQ center.",
        predicate="painted",
    )

    decision = gate.check(plan, [proposition])
    note = decision.grounding_note or ""
    assert "None / Not mentioned" not in note
    assert "sculpture" not in note.lower()


def test_default_gate_keeps_refusal_style() -> None:
    """The protein/steroid subclasses keep the historical refusal note."""
    gate = PropositionIntegrityGate()
    assert gate.note_style == "refusal"

    plan = QueryPlanner().plan("What does Melanie's necklace symbolize?")
    caroline = _prop(
        "p1", "Caroline", "necklace", "Caroline owns a necklace.", predicate="owns"
    )
    melanie = _prop(
        "p2", "Melanie", "Caroline", "Melanie talks to Caroline.", predicate="talks_to"
    )
    decision = gate.check(plan, [caroline, melanie])
    assert decision.recommended_abstention
    assert decision.grounding_note is not None
    assert "The correct answer is: None / Not mentioned." in decision.grounding_note


def test_neutral_gate_requires_exact_evidence_subject() -> None:
    """The neutral note stays silent when the query subject is not evidence."""
    plan = QueryPlanner().plan("What does Melanie's necklace symbolize?")
    caroline = _prop(
        "p1", "Caroline", "necklace", "Caroline owns a necklace.", predicate="owns"
    )

    neutral = PropositionIntegrityGate(note_style="neutral").check(plan, [caroline])
    assert neutral.grounding_note is None
    assert not neutral.recommended_abstention

    # The historical gate fired on the same input; this is the measured defect.
    legacy = PropositionIntegrityGate().check(plan, [caroline])
    assert legacy.recommended_abstention


def test_neutral_gate_silent_when_no_other_subject() -> None:
    """No "attributed to" subjects means no note."""
    plan = QueryPlanner().plan("What does Melanie's necklace symbolize?")
    evidence = _prop(
        "p1", "Melanie", "Caroline", "Melanie talks to Caroline.", predicate="talks_to"
    )
    anonymous = _prop("p2", "", "necklace", "The necklace is old.", predicate="owns")

    decision = PropositionIntegrityGate(note_style="neutral").check(
        plan, [evidence, anonymous]
    )
    assert decision.grounding_note is None
    assert not decision.recommended_abstention


def test_neutral_kinship_note_has_no_refusal() -> None:
    """The kinship branch is neutralised too."""
    plan = QueryPlanner().plan("What did John's grandpa give him?")
    evidence = _prop(
        "p1",
        "Maria",
        "watch",
        "Maria's grandma gave her a watch.",
        predicate="gave",
    )

    decision = PropositionIntegrityGate(note_style="neutral").check(plan, [evidence])
    assert decision.recommended_abstention
    assert decision.grounding_note is not None
    assert "grandma" in decision.grounding_note
    assert "grandpa" in decision.grounding_note
    assert "correct answer" not in decision.grounding_note.lower()


def test_unknown_note_style_rejected() -> None:
    with pytest.raises(ValueError):
        PropositionIntegrityGate(note_style="loud")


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
    assert "None / Not mentioned" not in text
    assert "correct answer" not in text.lower()


@pytest.mark.skipif(not DATASET.exists(), reason="LoCoMo dataset not present")
def test_generic_attribution_note_is_neutral() -> None:
    """A question the generic note fires on must compile with a neutral note.

    ``conv-26-qa-033`` is a category-2 question where the attribution branch
    fires.  The compiled context must never carry the refusal string, and any
    attribution note must not list the query subject as a different subject.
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
    assert "None / Not mentioned" not in text
    assert "correct answer" not in text.lower()

    notes = [
        line
        for line in text.splitlines()
        if line.startswith("[Proposition Integrity Warning")
    ]
    for note in notes:
        if "attributes this to " in note:
            listed = note.split("attributes this to ", 1)[1].split(
                ", but the query asks", 1
            )[0]
            assert "caroline" not in listed.lower()


def test_msc_compiler_uses_neutral_gate() -> None:
    """MSC calls the measured neutral gate, not the refusal-style one."""
    from artificial_memory_gen.context.msc_compiler import (
        MinimumSufficientContextCompiler,
    )

    compiler = MinimumSufficientContextCompiler()
    assert hasattr(compiler, "integrity_gate")
    assert compiler.integrity_gate.note_style == "neutral"
