"""Bridge dialogue turns into the unified proposition IR.

The frozen benchmark path parses a compiled context into :class:`Turn`
objects, while the IR-stack engines (``answer_verifier``, the sufficiency
gate, adaptive search) consume :class:`UnifiedProposition`.  The two data
models grew separately, so neither stack could call the other.  This module
is the missing adapter.

The mapping is deliberately **lossless**, not semantic: a turn becomes a
``subject=speaker, predicate="said", object=text`` proposition, and every
field the turn carried (``dia_id``, header date, reply edge) is preserved in
``metadata``.  Semantic triple extraction is a separate concern; if this
adapter dropped the speaker or timestamp, the subject-binding guard in
``answer_verifier`` would lose exactly the input it needs.

``turn_from_proposition`` is the inverse used by round-trip tests and by
harnesses that need to recover the original dialogue line.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable

from artificial_memory.core.ir.proposition import UnifiedProposition
from artificial_memory.skills.answer_committer import Turn

#: Stable namespace for turn identities.  Derived from the project URL so the
#: value is reproducible without hard-coding a random UUID in the source.
_TURN_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "https://github.com/Yato-Works/Lethe-Akribeia/turn"
)

#: Field separator that cannot occur in a parsed turn's text.
_KEY_SEP = "\x1f"


def _turn_key(turn: Turn) -> str:
    return _KEY_SEP.join(
        (turn.dia_id, turn.header_date, turn.speaker, turn.text,
         turn.reply_speaker, turn.reply_text)
    )


def _session_id(dia_id: str) -> str:
    """Return the session prefix of a dialogue id (``D4:5`` -> ``D4``).

    LongMemEval ids (``answer_280352e9``) have no session separator; the full
    id stays in metadata either way, so an empty prefix loses nothing.
    """
    return dia_id.split(":", 1)[0] if ":" in dia_id else ""


def proposition_from_turn(turn: Turn) -> UnifiedProposition:
    """Convert one :class:`Turn` into a lossless :class:`UnifiedProposition`."""
    return UnifiedProposition(
        id=str(uuid.uuid5(_TURN_NAMESPACE, _turn_key(turn))),
        subject=turn.speaker,
        predicate="said",
        object=turn.text,
        time_scope=turn.header_date or None,
        session_id=_session_id(turn.dia_id),
        source=turn.speaker,
        raw_text=turn.text,
        metadata={
            "turn_kind": "dialogue_turn",
            "dia_id": turn.dia_id,
            "header_date": turn.header_date,
            "reply_speaker": turn.reply_speaker,
            "reply_text": turn.reply_text,
        },
    )


def propositions_from_turns(turns: Iterable[Turn]) -> list[UnifiedProposition]:
    """Convert a dialogue in order, preserving the original turn sequence."""
    return [proposition_from_turn(turn) for turn in turns]


def turn_from_proposition(proposition: UnifiedProposition) -> Turn:
    """Recover the :class:`Turn` a proposition was built from.

    Falls back to the proposition's own fields for adapters that did not use
    :func:`proposition_from_turn`, so a hand-built proposition still yields a
    usable turn rather than raising.
    """
    metadata = proposition.metadata
    return Turn(
        dia_id=str(metadata.get("dia_id", "")),
        header_date=str(
            metadata.get("header_date", proposition.time_scope or "")
        ),
        speaker=proposition.source or proposition.subject,
        text=proposition.raw_text or proposition.object,
        reply_speaker=str(metadata.get("reply_speaker", "")),
        reply_text=str(metadata.get("reply_text", "")),
    )


__all__ = [
    "proposition_from_turn",
    "propositions_from_turns",
    "turn_from_proposition",
]
