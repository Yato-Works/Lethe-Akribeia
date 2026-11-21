"""Unit tests for the deterministic answer audit (no model, no database)."""

from __future__ import annotations

from click.testing import CliRunner

from artificial_memory.cli.main import ask
from artificial_memory.recall.answer_audit import audit_answer

CONTEXT = (
    "The context compiler kept the line that matters: the corpus grew to 633 "
    "chunks and 524,495 characters. The M24 run used 2052 words per question "
    "and 130/380 questions scored 0.0 in both arms."
)


class TestVerdicts:
    def test_a_found_quote_is_grounded(self) -> None:
        answer = 'It grew to "633 chunks and 524,495 characters".'
        result = audit_answer(answer, CONTEXT)
        assert result.verdict == "grounded"
        assert result.ok
        assert result.citations == ("633 chunks and 524,495 characters",)

    def test_a_missing_quote_is_uncited(self) -> None:
        result = audit_answer('It grew to "after the freeze".', CONTEXT)
        assert result.verdict == "uncited"
        assert not result.ok
        assert result.uncited_spans == ("after the freeze",)

    def test_a_missing_quote_with_a_number_is_unsupported(self) -> None:
        # The stronger signal wins: an unfindable quote does not license the
        # number inside it.
        result = audit_answer('It grew to "998 chunks after the freeze".', CONTEXT)
        assert result.verdict == "unsupported"
        assert result.uncited_spans == ("998 chunks after the freeze",)
        assert result.unsupported_values == ("998",)

    def test_prose_without_a_quote_is_uncited(self) -> None:
        result = audit_answer("The corpus grew a little.", CONTEXT)
        assert result.verdict == "uncited"

    def test_an_invented_magnitude_is_unsupported(self) -> None:
        result = audit_answer("The run spent 789,760 tokens in total.", CONTEXT)
        assert result.verdict == "unsupported"
        assert not result.ok
        assert result.unsupported_values == ("789,760",)

    def test_an_invented_value_next_to_a_real_quote_is_still_unsupported(self) -> None:
        # The M25 failure: a plausible quote does not make a computed number true.
        answer = (
            'It used "2052 words per question", so 2052 words * 380 questions = 789,760 tokens.'
        )
        result = audit_answer(answer, CONTEXT)
        assert result.verdict == "unsupported"
        assert result.citations

    def test_a_refusal_is_abstained(self) -> None:
        result = audit_answer("The provided information does not contain the throughput.", CONTEXT)
        assert result.verdict == "abstained"
        assert result.ok

    def test_a_quoted_refusal_is_not_an_abstention(self) -> None:
        # Same defect M26 records: quoting a refusal is not refusing.
        result = audit_answer('The document says "I don\'t know."', "")
        assert result.verdict == "uncited"

    def test_a_refusal_with_an_invented_magnitude_is_unsupported(self) -> None:
        result = audit_answer("I don't know exactly, but about 1,200 tokens.", CONTEXT)
        assert result.verdict == "unsupported"

    def test_a_value_supplied_by_the_question_is_excused(self) -> None:
        result = audit_answer(
            "I can't find the 2000 questions in the context.",
            "",
            question="How many of the 2000 questions were scored?",
        )
        assert result.verdict == "abstained"
        assert result.question_values == ("2000",)

    def test_comma_formatting_does_not_matter(self) -> None:
        result = audit_answer("It reached 524495 characters.", "524,495 characters")
        assert result.unsupported_values == ()

    def test_percentage_and_ratio_are_checked(self) -> None:
        result = audit_answer("About 12% of 130/380 questions.", CONTEXT)
        assert result.verdict == "unsupported"
        assert result.unsupported_values == ("12%",)

    def test_a_percentage_present_in_the_context_is_allowed(self) -> None:
        result = audit_answer("About 12% of 130/380 questions.", "12% and 130/380")
        assert result.verdict == "uncited"
        assert result.unsupported_values == ()


class TestCliWiring:
    class _Topic:
        id = 1
        path = "demo"

    class _Recall:
        def recall(self, query: str, topic_id: int, level: object, max_tokens: int):
            return [], 0

    class _ContextBuilder:
        def __init__(self, text: str) -> None:
            self.text = text

        def build_context(self, query: str, topic_id: int, max_tokens: int) -> str:
            return self.text

    class _App:
        def __init__(self, context: str) -> None:
            self.recall_engine = TestCliWiring._Recall()
            self.context_builder = TestCliWiring._ContextBuilder(context)

        def resolve_topic(self, topic: str | None) -> TestCliWiring._Topic:
            return TestCliWiring._Topic()

    def invoke(self, answer: str, context: str = CONTEXT):
        runner = CliRunner()
        app = self._App(context)
        return runner.invoke(
            ask,
            ["what happened?", "--audit", answer, "--no-context"],
            obj=app,
        )

    def test_grounded_exits_zero(self) -> None:
        result = self.invoke('It used "2052 words per question".')
        assert result.exit_code == 0
        assert "GROUNDED" in result.output

    def test_unsupported_exits_one(self) -> None:
        result = self.invoke("It used 789,760 tokens.")
        assert result.exit_code == 1
        assert "UNSUPPORTED" in result.output

    def test_uncited_exits_zero(self) -> None:
        result = self.invoke("It grew a little.")
        assert result.exit_code == 0
        assert "UNCITED" in result.output

    def test_abstained_exits_zero(self) -> None:
        result = self.invoke("The provided information does not contain it.")
        assert result.exit_code == 0
        assert "ABSTAINED" in result.output

    def test_the_audit_builds_the_context_even_with_no_context_output(self) -> None:
        result = self.invoke("It used 789,760 tokens.")
        assert "Compiled context" not in result.output


CONTEXT_A04 = """[design_docs/M24.md :: 5. Decision rule]
## 5. Decision rule

| condition | decision |
|---|---|
| control mean < **0.10** | **NO_CLAIM_FLOOR** |
| delta >= **+0.03** | **SHIP** |

The materiality floor is **0.04**.
"""

CONTEXT_A22 = """[design_docs/M24.md :: rebuilt harness]
## Rebuilt harness

| `scripts/benchmarks/beam_confirmatory.py` | the rebuilt harness M24 used |
"""

CONTEXT_A23 = """[design_docs/M23.md :: ruled out]
## Ruled out

M23 ruled out `scripts/benchmarks/beam_adapter.py` as unusable.
"""


class TestAttribution:
    def test_the_wrong_floor_is_not_anchored(self) -> None:
        # 0.10 is a control-mean floor in the M24 document, not the materiality
        # floor; presence says grounded, anchored attribution does not.
        question = "What materiality floor did the M24 protocol pre-register?"
        presence = audit_answer('"0.10"', CONTEXT_A04, question=question)
        anchored = audit_answer('"0.10"', CONTEXT_A04, question=question, attribution=True)
        assert presence.verdict == "grounded"
        assert anchored.verdict == "unsupported"

    def test_the_right_floor_is_anchored(self) -> None:
        question = "What materiality floor did the M24 protocol pre-register?"
        result = audit_answer('"0.04"', CONTEXT_A04, question=question, attribution=True)
        assert result.verdict == "grounded"

    def test_the_rebuilt_harness_is_not_the_ruled_out_one(self) -> None:
        question = "Which harness file did M23 rule out as unusable?"
        presence = audit_answer(
            '"scripts/benchmarks/beam_confirmatory.py"', CONTEXT_A22, question=question
        )
        anchored = audit_answer(
            '"scripts/benchmarks/beam_confirmatory.py"',
            CONTEXT_A22,
            question=question,
            attribution=True,
        )
        assert presence.verdict == "grounded"
        assert anchored.verdict == "uncited"

    def test_the_ruled_out_harness_is_anchored(self) -> None:
        question = "Which harness file did M23 rule out as unusable?"
        result = audit_answer(
            '"scripts/benchmarks/beam_adapter.py"',
            CONTEXT_A23,
            question=question,
            attribution=True,
        )
        assert result.verdict == "grounded"

    def test_a_line_that_names_both_entities_still_binds_neither(self) -> None:
        # Recorded limit, not a success: a value and the asked entity in the
        # same line is enough for a lexical anchor, even when the value belongs
        # to the other entity.  M27 reports this; it is not fixed here.
        context = "[docs/PROGRAM.md :: M21]\n## M21\nG1 and G1b purity was 0/20; G2-G5 unspent."
        result = audit_answer(
            '"0/20"',
            context,
            question="What purity did the M21 G2 digest stage reach?",
            attribution=True,
        )
        assert result.verdict == "grounded"

    def test_without_a_question_attribution_falls_back_to_presence(self) -> None:
        result = audit_answer('"0.10"', CONTEXT_A04, attribution=True)
        assert result.verdict == "grounded"
