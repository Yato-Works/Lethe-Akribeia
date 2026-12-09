from __future__ import annotations

import re
from datetime import datetime

from artificial_memory.compiler.pipeline import (
    BaseStage,
    CompilerContext,
    Diagnostic,
    DiagnosticSeverity,
    provisional_memory_id,
)
from artificial_memory.core.ir import (
    AssociationRef,
    AssociationType,
    LifecycleState,
    MemoryIR,
    MemoryType,
)

# ``artificial_memory_gen``'s supersession protein groups records by an explicit
# ``(entity, property)`` pair.  ``MemoryIR`` has no such fields, so the product
# uses a deliberately narrower gate: a later decision supersedes an earlier one
# only when (a) the later decision contains an explicit change cue and (b) the
# two share a salient subject token.  This keeps unrelated decisions in one
# conversation from being silently retired.
_CHANGE_CUE_PATTERN = re.compile(
    r"\b(?:"
    r"switch(?:ed|ing)?\s+(?:to|from)|"
    r"chang(?:e|ed|ing)\s+(?:to|from)|"
    r"mov(?:e|ed|ing)\s+to|"
    r"migrat(?:e|ed|ing)\s+to|"
    r"replac(?:e|ed|ing)|"
    r"instead\s+of|"
    r"no\s+longer|"
    r"now\s+(?:use|using)|"
    r"updated?\s+to|"
    r"supersed(?:e|ed)|"
    r"revised?\s+to"
    r")\b",
    re.IGNORECASE,
)

_CHANGE_CUES_JA: tuple[str, ...] = (
    "変更", "切り替え", "切り替わ", "代わりに", "ではなく",
    "移行", "更新", "廃止", "中止", "採用し直",
)

# Tokens that say *how* a decision was made rather than *what* it is about.
# Excluding them makes a shared token a meaningful subject signal.
_SUBJECT_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "for", "to", "of", "in", "on", "at",
    "with", "by", "as", "if", "all", "any", "some", "more", "most", "very",
    "just", "only", "also", "than", "then", "there", "here", "what", "which",
    "who", "how", "why", "when", "about", "into", "from", "is", "are", "was",
    "were", "be", "been", "being", "we", "you", "i", "it", "its", "this",
    "that", "these", "those", "our", "your", "their", "them", "us",
    "let", "lets", "use", "using", "used", "adopt", "adopted", "adopting",
    "choose", "chooses", "chose", "chosen", "choosing", "select", "selected",
    "selecting", "decision", "decisions", "decide", "decided", "deciding",
    "final", "finally", "reason", "reasons", "because", "since", "due",
    "good", "better", "best", "new", "now", "need", "needs", "needed",
    "will", "would", "should", "can", "could", "may", "might", "must",
    "have", "has", "had", "do", "does", "did", "not", "no", "yes",
    "work", "works", "working", "support", "supports", "supported",
    "option", "options", "project", "projects", "system", "systems",
    "production", "local", "dev", "development", "app", "application",
    "service", "code", "team", "time", "day", "week", "month", "year",
    "today", "tomorrow", "yesterday", "probably", "maybe", "really",
    "actually", "basically", "simply", "quite", "rather", "though",
    "although", "however", "therefore", "thus", "hence", "okay", "ok",
    "sure", "get", "got", "make", "made", "per", "via", "vs", "versus",
})

_TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_+#]*|[ァ-ヶー]{2,}|[一-龠々]{2,}")


class TemporalLinkingStage(BaseStage):
    """Temporal linking: valid_from/valid_until, supersession chains."""

    def __init__(self):
        super().__init__("temporal_linking")

    def process(self, ctx: CompilerContext) -> CompilerContext:
        now = datetime.now()

        for mem in ctx.memory_ir_list:
            # Set valid_from to conversation start if not set
            if mem.temporal_scope.valid_from is None:
                mem.temporal_scope.valid_from = ctx.conversation.started_at

            # Set created_at/updated_at
            mem.temporal_scope.created_at = mem.temporal_scope.created_at or now
            mem.temporal_scope.updated_at = now

            # Set default valid_until for CURRENT type (never expires)
            if mem.type is MemoryType.CURRENT:
                mem.temporal_scope.valid_until = None

        self._link_supersession(ctx, now)

        return ctx

    def _link_supersession(self, ctx: CompilerContext, now: datetime) -> None:
        """Retire decisions that a later, explicit change replaces.

        Only decisions from this conversation are considered; cross-conversation
        supersession stays with ``memory.supersession.SupersessionManager``.
        """
        decisions = [
            (index, mem)
            for index, mem in enumerate(ctx.memory_ir_list)
            if mem.type is MemoryType.DECISION
        ]
        if len(decisions) < 2:
            return

        for position, (index, older) in enumerate(decisions[:-1]):
            for later_index, newer in decisions[position + 1:]:
                if not self._is_state_change(older, newer):
                    continue

                # Provisional ids live on the IR (not on list position): a later
                # stage may deduplicate and shift indices, but the relation must
                # still point at the same memory.
                target = self._provisional_id(older, index)
                self._provisional_id(newer, later_index)

                transition = (
                    newer.temporal_scope.valid_from
                    or newer.source.source.timestamp
                    or now
                )
                older.temporal_scope.valid_until = transition
                older.lifecycle_state = LifecycleState.ARCHIVED
                self._retire_same_source(ctx, older, transition)
                already_linked = any(
                    rel.association_type is AssociationType.SUPERSEDES
                    and rel.target_memory_id == target
                    for rel in newer.relations
                )
                if not already_linked:
                    newer.relations.append(AssociationRef(
                        target_memory_id=target,
                        association_type=AssociationType.SUPERSEDES,
                        strength=0.9,
                    ))
                # The nearest later decision is the chain successor.
                break

    @staticmethod
    def _provisional_id(mem: MemoryIR, index: int) -> int:
        if mem.identity.memory_id == 0:
            mem.identity.memory_id = provisional_memory_id(index)
        return mem.identity.memory_id

    @staticmethod
    def _retire_same_source(
        ctx: CompilerContext, decision: MemoryIR, transition: datetime
    ) -> None:
        """Retire sibling memories derived from the same message.

        A decision turn also yields a SEMANTIC (and sometimes EPISODE) memory
        with the same text.  Leaving those current would let the superseded
        statement resurface through recall, so they share the decision's
        validity end.  Conversation-level summaries (``message_id is None``)
        are intentionally left alone: they cover both states.
        """
        message_id = decision.source.source.message_id
        if message_id is None:
            return
        for mem in ctx.memory_ir_list:
            if mem is decision:
                continue
            if mem.source.source.message_id != message_id:
                continue
            if mem.type not in (MemoryType.SEMANTIC, MemoryType.EPISODE):
                continue
            mem.temporal_scope.valid_until = transition
            mem.lifecycle_state = LifecycleState.ARCHIVED

    def _is_state_change(self, older: MemoryIR, newer: MemoryIR) -> bool:
        """True when ``newer`` explicitly changes the state ``older`` recorded."""
        if self._normalize(older.semantic_content.content) == self._normalize(
            newer.semantic_content.content
        ):
            return False
        if not self._has_change_cue(newer.semantic_content.content):
            return False
        return bool(self._subject_tokens(older) & self._subject_tokens(newer))

    @staticmethod
    def _has_change_cue(text: str) -> bool:
        lowered = text.lower()
        if any(cue in lowered for cue in _CHANGE_CUES_JA):
            return True
        return _CHANGE_CUE_PATTERN.search(text) is not None

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().split())

    def _subject_tokens(self, mem: MemoryIR) -> set[str]:
        tokens = {
            match.group(0).lower()
            for match in _TOKEN_PATTERN.finditer(mem.semantic_content.content)
        }
        return {token for token in tokens if token not in _SUBJECT_STOPWORDS}

    def validate_output(self, ctx: CompilerContext) -> list[Diagnostic]:
        diagnostics = []
        for mem in ctx.memory_ir_list:
            if mem.temporal_scope.valid_from is None:
                diagnostics.append(Diagnostic(
                    stage=self.name, severity=DiagnosticSeverity.WARNING,
                    message=f"Memory {mem.identity.memory_id} missing valid_from",
                ))
        return diagnostics
