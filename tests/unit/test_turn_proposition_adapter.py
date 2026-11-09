"""The Turn <-> UnifiedProposition bridge must be lossless.

The IR-stack engines consume ``UnifiedProposition`` while the frozen path
parses ``Turn`` objects.  If the adapter drops the speaker, timestamp, or
reply edge, the subject-binding guard loses its input, so these tests pin
round-trip equality rather than just field presence.
"""

from __future__ import annotations

from artificial_memory.core.ir.proposition import UnifiedProposition
from artificial_memory.skills.answer_committer import Turn, parse_turns
from artificial_memory.skills.turn_proposition_adapter import (
    proposition_from_turn,
    propositions_from_turns,
    turn_from_proposition,
)

CTX = "\n".join([
    '[D1:14 on 1:56 pm on 8 May, 2023] (In reply to Caroline: "Is this yours?") '
    "Melanie: Yeah, I painted that lake sunrise last year (2022)!",
    "[D2:1 on 1:14 pm on 25 May, 2023] "
    "Caroline: I ran a charity race for mental health last Saturday.",
    "[D3:2 on 3:00 pm on 2 July, 2023] Melanie: I adopted a dog.",
])


def test_round_trip_preserves_every_turn_field() -> None:
    for turn in parse_turns(CTX):
        assert turn_from_proposition(proposition_from_turn(turn)) == turn


def test_round_trip_keeps_the_reply_edge_out_of_the_speaker_text() -> None:
    turn = parse_turns(CTX)[0]
    recovered = turn_from_proposition(proposition_from_turn(turn))

    assert recovered.reply_speaker == "Caroline"
    assert recovered.reply_text == "Is this yours?"
    assert "Is this yours?" not in recovered.text


def test_proposition_carries_speaker_time_and_raw_text() -> None:
    turn = parse_turns(CTX)[0]
    proposition = proposition_from_turn(turn)

    assert proposition.subject == "Melanie"
    assert proposition.source == "Melanie"
    assert proposition.predicate == "said"
    assert proposition.object == turn.text
    assert proposition.raw_text == turn.text
    assert proposition.time_scope == "8 May, 2023"
    assert proposition.session_id == "D1"
    assert proposition.metadata["dia_id"] == "D1:14"
    assert proposition.metadata["header_date"] == "8 May, 2023"


def test_identity_is_deterministic_and_content_addressed() -> None:
    turn = Turn(dia_id="D9:1", header_date="2024/01/01", speaker="A", text="hello")

    first = proposition_from_turn(turn)
    second = proposition_from_turn(turn)
    changed = proposition_from_turn(
        Turn(dia_id="D9:1", header_date="2024/01/01", speaker="A", text="goodbye")
    )

    assert first.id == second.id
    assert first.id != changed.id


def test_propositions_preserve_dialogue_order() -> None:
    turns = parse_turns(CTX)
    propositions = propositions_from_turns(turns)

    assert [p.raw_text for p in propositions] == [t.text for t in turns]
    assert [turn_from_proposition(p) for p in propositions] == turns


def test_adapter_propositions_are_accepted_by_the_ir_answer_verifier() -> None:
    """End-to-end: a benchmark-style context feeds the IR consumer.

    The verifier's subject-binding guard must see the adapter's speakers and
    refuse content that the context attributes to Melanie when the question
    asks about Caroline.  This is the wiring the audit said was missing.
    """
    from artificial_memory_gen.recall.answer_verifier import AnswerVerifier

    propositions = propositions_from_turns(parse_turns(CTX))
    result = AnswerVerifier().verify(
        "What did Caroline paint?",
        "a lake sunrise",
        CTX,
        propositions,
        integrity_abstention_recommended=True,
    )

    assert result.hallucination_detected
    assert result.verified_answer == "None (not mentioned in conversation)."


def test_hand_built_proposition_falls_back_to_its_own_fields() -> None:
    proposition = UnifiedProposition(
        id="hand-built",
        subject="Ana",
        predicate="owns",
        object="a camera",
        time_scope="2023-01-08",
        source="Ana",
        raw_text="Ana owns a camera.",
    )

    turn = turn_from_proposition(proposition)

    assert turn.speaker == "Ana"
    assert turn.text == "Ana owns a camera."
    assert turn.header_date == "2023-01-08"
    assert turn.dia_id == ""
