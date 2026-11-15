"""M19 answer-side composition overlay: frozen prompt intact, opt-in only.

The reflection wall (V4_PROGRAM.md 4.26) is an abstraction step, not evidence
loss: all three planted observations sit at L8/L12/L16 of the context and the
reader still answers with one concrete tool name.  The priced lever is one
reader-side instruction, so these tests pin its boundaries:

* with no instruction the system prompt is byte-identical to the frozen one
  (the shipped prompt must never drift through this knob);
* the instruction is appended after the frozen rules, never substituted, and
  cannot change the user turn;
* the knob is off by default and only an explicit arm turns it on;
* the instruction text itself carries none of the arena's gold marker
  vocabulary -- otherwise the arm would be reading the scorer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
if str(_REPO / "scripts" / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_REPO / "scripts" / "benchmarks"))

from artificial_memory.research.benchmarks import llm  # noqa: E402
from artificial_memory.research.benchmarks.arena import (  # noqa: E402
    THEME_MARKERS,
)
from artificial_memory.research.benchmarks.scorer import (  # noqa: E402
    normalize_text,
    term_present,
)

QUERY = "What recurring preference does the user consistently show?"
CONTEXT = "the user always reverts the build configuration"


def _answerer(instruction: str | None = None) -> llm.OllamaAnswerer:
    """An answerer with no network client: only prompt building is exercised."""
    answerer = llm.OllamaAnswerer.__new__(llm.OllamaAnswerer)
    answerer.instruction = instruction
    return answerer


def test_default_system_prompt_is_the_frozen_one_byte_for_byte() -> None:
    messages = _answerer().build_answer_messages(QUERY, CONTEXT)
    assert messages[0]["content"] == llm.FROZEN_ANSWER_SYSTEM_PROMPT
    assert llm.sha256_of(messages[0]["content"]) == (
        llm.FROZEN_PROMPT_HASHES["answer_system_prompt_sha256"]
    )


def test_instruction_is_appended_after_every_frozen_rule() -> None:
    messages = _answerer(llm.ANSWER_COMPOSITION_INSTRUCTION).build_answer_messages(
        QUERY, CONTEXT
    )
    system = messages[0]["content"]
    assert system.startswith(llm.FROZEN_ANSWER_SYSTEM_PROMPT)
    # the abstention contract the frozen prompt owns is still in front
    assert llm.ABSTENTION_TEXT in system
    assert system.endswith(llm.ANSWER_COMPOSITION_INSTRUCTION + "\n")
    # and the frozen hash alone no longer describes the prompt
    assert llm.sha256_of(system) != llm.FROZEN_PROMPT_HASHES[
        "answer_system_prompt_sha256"]


def test_instruction_leaves_the_user_turn_untouched() -> None:
    without = _answerer().build_answer_messages(QUERY, CONTEXT)
    with_it = _answerer(
        llm.ANSWER_COMPOSITION_INSTRUCTION).build_answer_messages(QUERY, CONTEXT)
    assert without[1] == with_it[1]
    assert without[1]["content"] == llm.FROZEN_ANSWER_USER_TEMPLATE.format(
        context=CONTEXT, question_text=QUERY)


def test_answer_forwards_the_instruction_to_the_chat_call(monkeypatch) -> None:
    seen: dict = {}

    def fake_chat(self, messages, max_tokens, stop=None):
        seen["messages"] = messages
        seen["max_tokens"] = max_tokens
        return llm.LLMAnswer(
            text="ok", latency_ms=0.0, prompt_tokens=0, completion_tokens=0,
            total_tokens=0, messages=messages)

    monkeypatch.setattr(llm.OllamaAnswerer, "_chat", fake_chat)
    answerer = llm.OllamaAnswerer.__new__(llm.OllamaAnswerer)
    answerer.max_tokens = None
    answerer.stop = None
    answerer.instruction = None

    answerer.answer(QUERY, CONTEXT)
    assert seen["messages"][0]["content"] == llm.FROZEN_ANSWER_SYSTEM_PROMPT
    plain = seen["messages"][1]["content"]

    answerer.instruction = llm.ANSWER_COMPOSITION_INSTRUCTION
    answerer.answer(QUERY, CONTEXT)
    system = seen["messages"][0]["content"]
    assert llm.ANSWER_COMPOSITION_INSTRUCTION in system
    assert seen["messages"][1]["content"] == plain


def test_the_leak_boundary_signature_is_unchanged() -> None:
    """M19 must not widen the reader's input surface (test_no_label_leak)."""
    import inspect

    params = list(inspect.signature(llm.OllamaAnswerer.answer).parameters)
    assert params == ["self", "question_text", "context"]
    # the overlay rides an attribute, exactly like max_tokens/stop, and a fresh
    # answerer must carry no instruction at all
    answerer = llm.OllamaAnswerer()
    try:
        assert answerer.instruction is None
    finally:
        answerer.close()


def test_the_instruction_contains_no_gold_marker_vocabulary() -> None:
    from am_current_player import COMPOSITION_VARIANTS

    texts = [llm.ANSWER_COMPOSITION_INSTRUCTION, *COMPOSITION_VARIANTS.values()]
    markers = [marker for group in THEME_MARKERS for marker in group]
    for text in texts:
        normalized = normalize_text(text)
        hits = [marker for marker in markers
                if term_present(marker, normalized)]
        assert hits == [], (text, hits)


def test_the_instruction_names_no_category() -> None:
    from am_current_player import COMPOSITION_VARIANTS

    for text in [llm.ANSWER_COMPOSITION_INSTRUCTION, *COMPOSITION_VARIANTS.values()]:
        lowered = text.lower()
        for word in (
            "reflection", "temporal", "contradiction", "abstention",
            "distractor", "preference", "pattern", "project",
        ):
            assert word not in lowered, (text, word)


def test_the_instruction_hash_is_recorded_outside_the_frozen_set() -> None:
    assert llm.ANSWER_COMPOSITION_SHA256 == llm.sha256_of(
        llm.ANSWER_COMPOSITION_INSTRUCTION
    )
    assert llm.ANSWER_COMPOSITION_SHA256 not in llm.FROZEN_PROMPT_HASHES.values()


def test_player_knob_is_off_by_default_and_sets_the_overlay_when_asked() -> None:
    from am_current_player import COMPOSITION_VARIANTS, AMRuntimeConflictPlayer

    base = {
        "relevance_first_current": True,
        "relevance_first_binding": True,
        "conflict_surfacing": False,
    }
    plain = AMRuntimeConflictPlayer(dict(base), answerer=None)
    joint = AMRuntimeConflictPlayer(
        {**base, "answer_composition": "joint"}, answerer=None)
    common = AMRuntimeConflictPlayer(
        {**base, "answer_composition": "common"}, answerer=None)

    assert plain._answer_instruction is None
    assert joint._answer_instruction == llm.ANSWER_COMPOSITION_INSTRUCTION
    assert common._answer_instruction == COMPOSITION_VARIANTS["common"]
    assert joint._answer_instruction != common._answer_instruction
    assert plain.name == "AM runtime relevance bound"
    assert joint.name == "AM runtime relevance bound compose"
    assert common.name == "AM runtime relevance bound common"
    assert len({plain.name, joint.name, common.name}) == 3


def test_the_overlay_does_not_touch_the_context() -> None:
    """The arm must differ in the prompt only -- not in what was retrieved."""
    from am_current_player import AMRuntimeConflictPlayer

    base = {
        "relevance_first_current": True,
        "relevance_first_binding": True,
        "conflict_surfacing": False,
        "context_budget": 2000,
    }
    plain = AMRuntimeConflictPlayer(dict(base), answerer=None)
    composed = AMRuntimeConflictPlayer(
        {**base, "answer_composition": "joint"}, answerer=None)
    for player in (plain, composed):
        assert player.config.get("temporal_window", False) is False
        assert player.config.get("conflict_surfacing", False) is False
    assert composed._answer_instruction != plain._answer_instruction


@pytest.mark.parametrize(
    "arm, name, variant",
    [
        ("boundi", "AM runtime relevance bound compose", "joint"),
        ("boundj", "AM runtime relevance bound common", "common"),
    ],
)
def test_runner_arm_identity(arm, name, variant) -> None:
    import paired_relevance_first as prf
    from am_current_player import COMPOSITION_VARIANTS

    players = prf._make_players(None, 0.6, {arm})
    picked = [p for p in players if p.name == name]
    assert len(picked) == 1
    assert picked[0]._answer_instruction == COMPOSITION_VARIANTS[variant]
