"""Write-side synthesis (M20): one memory per multi-observation subject.

Why this exists
---------------
M19 (V4_PROGRAM.md 4.39) measured the read path end to end: the answer-side
composition obligation converts reflection **11/20 -> 20/20** when the three
planted observations are the whole context, and **0/20** when a fluent
single-line answer is anywhere in the same 2,000-token context -- even when the
evidence is hoisted to line 0.  The diagnosis was not prompt wording: every
ingested turn is stored as ``MemoryType.SEMANTIC``, so the read path cannot
tell an *observation* from a *synthesis*, and the arena ingest path never
produces the latter.

This module is the write side of that finding.  It groups the active
current-state memories of a topic by the project subject the corpus already
names ("for project <name>"), and asks ONE fixed, question-free synthesis
instruction to state what a group jointly indicates.  The result is stored as
``MemoryType.SYNTHESIS`` so the read path can distinguish it, and the context
builder can place it deterministically.

Discipline carried over from the program:

* the writer never sees the evaluation question, the category, or the gold;
* one instruction for every subject -- there is no per-category branch;
* grouping is data-driven (the subject a memory itself names), not a template
  of the benchmark corpus;
* the mechanism is opt-in and off by default, so the frozen path is
  byte-identical.

0-LLM pricing (recorded before the reader run): the arena corpus yields 20
project groups of 21 memories each; the reflection evidence trio is therefore
*inside* a 21-line group rather than isolated, and every group members-list is
one synthesis call at ingest.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from artificial_memory.core.models import (
    Memory,
    MemoryStatus,
    MemoryType,
    ResolutionLevel,
)
from artificial_memory.recall.conflict_surface import project_subject

#: A subject needs this many active observations before it is worth a summary.
MIN_OBSERVATIONS = 3

#: Fixed, question-free writer prompt.  It names no benchmark category and no
#: trait word; a unit test pins both properties.
SYNTHESIS_QUESTION = "What does the user consistently do or prefer?"

#: The single instruction every group gets.  M19's measured wording ("the
#: conclusion they jointly support") is reused deliberately: it is the one
#: obligation measured to convert 11/20 -> 20/20 on isolated evidence.  The
#: added clause asks the writer to keep the observations' own wording, because
#: the scorer matches surface forms ("benchmark" is not "benchmarks") and a
#: paraphrase can drop the only word that carries the pattern.
SYNTHESIS_INSTRUCTION = (
    "These lines are separate observations recorded at different times. Write "
    "one sentence stating what they jointly indicate about the user's habits "
    "or preferences, instead of repeating or listing the individual "
    "observations. Keep the observations' own wording where it fits."
)

#: Hard cap on one synthesis line; keeps a runaway generation out of the
#: context budget.  400 characters is ~100 tokens, well inside the 2,000-token
#: arena budget even with one synthesis per subject.
SYNTHESIS_MAX_CHARS = 400


@dataclass(frozen=True)
class SynthesisGroup:
    """One subject and the active observations that name it."""

    subject: str
    members: tuple[Memory, ...]

    @property
    def context(self) -> str:
        """The group's evidence lines, in store order, one per line."""
        return "\n".join(member.content for member in self.members)


def group_by_subject(
    memories: Iterable[Memory],
    min_observations: int = MIN_OBSERVATIONS,
    covered_subjects: frozenset[str] | set[str] = frozenset(),
) -> list[SynthesisGroup]:
    """Group active current observations by the project subject they name.

    Deterministic: subjects and members keep first-seen order.  Synthesis
    memories are skipped, so a second pass cannot summarize a summary.
    Memories that name no project subject are not groupable here and are
    dropped -- absent a subject key, there is no defensible group.
    ``covered_subjects`` (see :func:`covered_subjects`) makes a re-run
    idempotent: a subject that already has a synthesis is not summarized
    twice.
    """
    grouped: dict[str, list[Memory]] = {}
    for memory in memories:
        if memory.memory_type is MemoryType.SYNTHESIS:
            continue
        if not memory.is_current or memory.status is not MemoryStatus.ACTIVE:
            continue
        for subject in sorted(project_subject(memory.content)):
            if subject in covered_subjects:
                continue
            grouped.setdefault(subject, []).append(memory)
    return [
        SynthesisGroup(subject=subject, members=tuple(members))
        for subject, members in grouped.items()
        if len(members) >= min_observations
    ]


def covered_subjects(memories: Iterable[Memory]) -> set[str]:
    """Subjects that already have a synthesis memory."""
    covered: set[str] = set()
    for memory in memories:
        if memory.memory_type is MemoryType.SYNTHESIS:
            covered |= project_subject(memory.content)
    return covered


def synthesize(
    groups: Iterable[SynthesisGroup],
    generate: Callable[[str], str],
) -> list[tuple[SynthesisGroup, str]]:
    """Run ``generate`` over each group's evidence and normalize the output.

    ``generate`` takes the group's evidence text and returns one sentence.
    Empty output is dropped rather than stored: a synthesis memory with no
    content would be noise the builder still pays for.  Whitespace is
    collapsed and the result is capped at ``SYNTHESIS_MAX_CHARS``.
    """
    written: list[tuple[SynthesisGroup, str]] = []
    for group in groups:
        text = " ".join((generate(group.context) or "").split())
        if not text:
            continue
        written.append((group, text[:SYNTHESIS_MAX_CHARS]))
    return written


def synthesis_content(group: SynthesisGroup, text: str) -> str:
    """The stored line: provenance of the synthesis, then the conclusion.

    The prefix keeps the subject name in the text so the entity/attribute
    binder can still route this memory by project, and so a reader of the
    context can tell a summary from an observation.
    """
    count = len(group.members)
    noun = "observation" if count == 1 else "observations"
    return (
        f"Across {count} recorded {noun} for project {group.subject}: {text}"
    )


def synthesis_memory(
    group: SynthesisGroup,
    text: str,
    topic_id: int,
    importance: float = 0.8,
    confidence: float = 0.6,
) -> Memory:
    """Build (not store) the synthesis ``Memory`` for one group.

    ``ResolutionLevel.LIGHT`` marks it as already compressed; ``confidence``
    is below an observation's because the line is an inference over several
    records rather than a quoted assertion.
    """
    return Memory(
        topic_id=topic_id,
        memory_type=MemoryType.SYNTHESIS,
        content=synthesis_content(group, text),
        resolution=ResolutionLevel.LIGHT,
        importance=importance,
        confidence=confidence,
        status=MemoryStatus.ACTIVE,
        is_current=True,
    )
