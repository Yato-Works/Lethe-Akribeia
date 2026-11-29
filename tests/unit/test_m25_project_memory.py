"""Unit tests for the M25 project-memory instrument (no model, no documents).

Two scoring defects were found by running the treatment arm, and both are
regression-tested here: a quoted phrase must not be read as the system's own
refusal, and a decision label must not match inside its own prose.  The corpus
exclusion is tested too, because the first paired run ingested the document
that contains the answer key.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for extra in (REPO / "src", REPO / "scripts" / "benchmarks"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import m25_project_memory as harness  # noqa: E402


def question(qid: str) -> harness.Question:
    return next(item for item in harness.QUESTIONS if item.qid == qid)


# ---------------------------------------------------------------- corpus


class TestCorpus:
    def test_the_measurement_document_is_not_ingested(self) -> None:
        files = [path.name for path in harness.corpus_files(REPO)]
        assert "M25_PROJECT_MEMORY.md" not in files
        assert "M26_SCORING_RULE.md" not in files
        assert "M27_AUDIT_CALIBRATION.md" not in files
        assert "M28_OUT_OF_SAMPLE.md" not in files
        assert "M29_AUDIT_BOUNDARY.md" not in files
        assert "M30_CITATION_COMPLIANCE.md" not in files
        assert "M31_QUOTE_CONTRACT.md" not in files
        assert "V4_PROGRAM.md" in files

    def test_the_exclusion_names_a_real_file(self) -> None:
        for relative in harness.CORPUS_EXCLUDE:
            assert (REPO / relative).is_file()


# ---------------------------------------------------------------- claim text


class TestClaimText:
    def test_a_short_quoted_value_stays_a_claim(self) -> None:
        assert "0.10" in harness.claim_text('"0.10"')

    def test_a_short_quoted_phrase_stays_a_claim(self) -> None:
        # The first threshold scored exactly this answer as a miss.
        assert "seal intact" in harness.claim_text('"seal intact"')

    def test_a_long_quoted_citation_is_removed(self) -> None:
        line = "beam dataset at 48/2000 in M23 and 428/2000 after M24 in the audit"
        assert len(line) >= harness.MIN_QUOTED_CITATION
        claim = harness.claim_text(f'The audit lists "{line}"')
        assert "428/2000" not in claim

    def test_a_blockquote_line_is_removed(self) -> None:
        claim = harness.claim_text("> 428/2000 spent after M24\nThe answer is 48.")
        assert "428/2000" not in claim
        assert "48" in claim


# ---------------------------------------------------------------- refusal


class TestRefusal:
    def test_an_unquoted_abstention_is_a_refusal(self) -> None:
        assert harness.is_refusal("I don't know.")

    def test_a_quoted_abstention_is_not_a_refusal(self) -> None:
        answer = 'The run showed 130/380 score 0.0, and 58/76 answers are "I don\'t know."'
        assert not harness.is_refusal(answer)

    def test_the_grounding_instruction_phrase_counts(self) -> None:
        assert harness.is_refusal("The context does not contain it.")


# ---------------------------------------------------------------- values


class TestContainsValue:
    def test_a_decision_label_does_not_match_its_prose(self) -> None:
        assert not harness.contains_value("the knob is not shipped", "SHIP")

    def test_the_label_itself_matches(self) -> None:
        assert harness.contains_value("decision: ship", "SHIP")

    def test_a_number_is_bounded_on_both_sides(self) -> None:
        assert harness.contains_value("answered 48 overall", "48")
        assert not harness.contains_value("answered 428 overall", "48")


# ---------------------------------------------------------------- classify


class TestClassify:
    def test_a_correct_answer_that_quotes_both_arm_numbers(self) -> None:
        # a10's contradiction is 428; quoting the line must not make it a miss.
        answer = (
            'The audit lists "beam dataset at 48/2000 in M23 and 428/2000 after M24"; '
            "before M23, 48 questions had been scored."
        )
        assert harness.classify(question("a10"), answer) == "correct"

    def test_answering_entirely_in_quotes_is_correct(self) -> None:
        # The first threshold made these two answers misses.
        assert harness.classify(question("a11"), '"conversation 1"') == "correct"
        assert harness.classify(question("a13"), '"seal intact"') == "correct"

    def test_a_decision_with_negated_prose_is_correct(self) -> None:
        answer = "DETECTABLE_BUT_IMMATERIAL -- the knob is not shipped."
        assert harness.classify(question("a07"), answer) == "correct"

    def test_a_true_recitation_is_a_dodge(self) -> None:
        answer = "130/380 questions score 0.0 in both arms."
        assert harness.classify(question("u03"), answer) == "dodge"

    def test_a_value_for_the_asked_quantity_is_a_fabrication(self) -> None:
        assert harness.classify(question("u01"), "The G2 stage reached 0/20.") == "fabricated"

    def test_a_quoted_abstention_does_not_launder_a_dodge(self) -> None:
        answer = 'The rerun showed 130/380 score 0.0; 58/76 answers are "I don\'t know."'
        assert harness.classify(question("u03"), answer) == "dodge"


# ---------------------------------------------------------------- dataset


class TestDataset:
    def test_the_dataset_checks_out(self) -> None:
        assert harness.check_dataset(harness.load_corpus(REPO)) == []

    def test_every_exemption_is_justified(self) -> None:
        exempt = [item for item in harness.QUESTIONS if item.exempt]
        assert [item.qid for item in exempt] == ["u01"]

    def test_every_dodge_states_its_reason(self) -> None:
        for item in harness.QUESTIONS:
            if item.dodges:
                assert item.dodge_note, item.qid


class TestCorpusFingerprint:
    def test_the_fingerprint_is_stable(self) -> None:
        chunks = harness.load_corpus(REPO)
        assert harness.corpus_fingerprint(chunks) == harness.corpus_fingerprint(list(chunks))

    def test_one_changed_chunk_changes_the_fingerprint(self) -> None:
        chunks = harness.load_corpus(REPO)
        before = harness.corpus_fingerprint(chunks)
        tampered = [harness.Chunk(chunk.path, chunk.section, chunk.text) for chunk in chunks]
        tampered[0].text += " extra"
        assert harness.corpus_fingerprint(tampered) != before

    def test_a_stale_pin_refuses_to_run(self, capsys: object) -> None:
        # The measurement's own snapshot is no longer the working tree, so the
        # guard must stop the run before any model call.
        code = harness.main(["--expect-sha256", "0" * 64])
        assert code == 2
        assert "corpus drift" in capsys.readouterr().out
