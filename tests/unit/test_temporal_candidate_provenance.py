"""The date-anchor candidate must come from the record, not from the code.

Release blocker #1: ``temporal_certificate.py`` used to map keyword pairs to
literal LoCoMo answers.  Two of the three strings ("I signed a contract with my
first client.", "I got my own set of sculpting tools.") do not occur anywhere
in the corpus at all, so the engine could answer with text no record ever
contained.  The candidate is now the record's own sentence, and the reader
answers when no single sentence states the fact.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from artificial_memory.core.ir.structured import StructuredIR  # noqa: E402
from artificial_memory_gen.compiler.certificates.temporal_certificate import (  # noqa: E402
    TemporalCertificateEngine,
    sentence_with,
)


def _record(raw_content: str, time_scope: str = "2023-06-15") -> StructuredIR:
    return StructuredIR(
        entity="user",
        property="event",
        value="",
        time_scope=time_scope,
        source="user",
        raw_content=raw_content,
    )


class TestSentenceWith:
    def test_returns_the_record_sentence_that_holds_every_needle(self) -> None:
        text = (
            "No, I didn't make it. This is actually a pic from my cousin's "
            "wedding. It's super special."
        )
        assert sentence_with(text, "cousin", "wedding") == (
            "This is actually a pic from my cousin's wedding."
        )

    def test_returns_none_when_the_needles_are_in_different_sentences(self) -> None:
        text = "I signed a contract yesterday. My client called today."
        assert sentence_with(text, "contract", "client") is None

    def test_returns_none_when_a_needle_is_absent(self) -> None:
        assert sentence_with("I signed a contract yesterday.", "contract", "client") is None

    def test_collapses_whitespace_inside_the_sentence(self) -> None:
        text = "First line.   I got   my own set of   sculpting tools."
        assert sentence_with(text, "sculpting", "tools") == ("I got my own set of sculpting tools.")

    def test_empty_text_has_no_sentence(self) -> None:
        assert sentence_with("", "cousin") is None

    def test_no_needles_has_no_sentence(self) -> None:
        assert sentence_with("I signed a contract yesterday.") is None


class TestDateAnchorCandidate:
    def test_candidate_is_the_record_sentence_not_a_literal(self) -> None:
        raw = (
            "user: No, I didn't make it. This is actually a pic from my "
            "cousin's wedding. It's super special."
        )
        cert = TemporalCertificateEngine().generate(
            "What did I mention 1 day ago about my cousin's wedding?",
            [_record(raw)],
            "2023-06-16",
        )
        assert cert.has_certificate
        assert cert.query_type == "date_anchor"
        assert cert.direct_answer_candidate == ("This is actually a pic from my cousin's wedding.")

    def test_no_candidate_when_contract_and_client_are_not_one_sentence(self) -> None:
        cert = TemporalCertificateEngine().generate(
            "What did I mention 1 day ago about the contract and my client?",
            [_record("user: I signed a contract yesterday. My client called today.")],
            "2023-06-16",
        )
        assert cert.has_certificate
        assert cert.query_type == "date_anchor"
        assert cert.direct_answer_candidate is None

    def test_no_candidate_when_sculpting_and_tools_are_not_one_sentence(self) -> None:
        cert = TemporalCertificateEngine().generate(
            "What did I mention 1 day ago about sculpting tools?",
            [_record("user: I bought sculpting clay. The tools arrived later.")],
            "2023-06-16",
        )
        assert cert.has_certificate
        assert cert.query_type == "date_anchor"
        assert cert.direct_answer_candidate is None

    def test_the_planted_saplings_regex_path_is_unchanged(self) -> None:
        cert = TemporalCertificateEngine().generate(
            "What did I mention 1 day ago about the tomato plants?",
            [_record("user: I planted 12 new tomato saplings in the garden.")],
            "2023-06-16",
        )
        assert cert.has_certificate
        assert cert.query_type == "date_anchor"
        assert cert.direct_answer_candidate == "planted 12 new tomato saplings"
