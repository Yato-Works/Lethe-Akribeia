from __future__ import annotations

import importlib.util
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, cast

from artificial_memory.core.interfaces import ContextBuilder, MemoryStore
from artificial_memory.core.ir import (
    BudgetAllocation,
    ContextIR,
    ContextPart,
    ContextProvenance,
    ContextStats,
    PriorityTier,
)
from artificial_memory.core.models import Memory, RecallLevel
from artificial_memory.core.text import (
    content_fingerprint,
    fingerprints_are_paraphrases,
)
from artificial_memory.core.tokens import bpe_tokens
from artificial_memory.recall.engine import BasicRecallEngine

logger = logging.getLogger(__name__)

EmbeddingFn = Callable[[str], Sequence[float]]


def is_paraphrase_duplicate(left: str, right: str) -> bool:
    """True when two memory bodies are conservative paraphrases of each other.

    This is intentionally stricter than "share a topic". It merges subset /
    superset restatements (``"User lives in Kyoto"`` vs
    ``"The user lives in Kyoto, Japan"``) and near-identical wordings, but not
    two different facts with the same sentence shape
    (``"Alice lives in Kyoto"`` vs ``"Alice lives in Osaka"``). Candidates that
    differ in length by more than 30% are never merged, so extra information is
    not discarded.
    """
    return fingerprints_are_paraphrases(
        content_fingerprint(left), content_fingerprint(right)
    )


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity with a safe zero-vector result."""
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def sentence_transformer_embedding(model_name: str) -> EmbeddingFn:
    """Lazy sentence-transformers embedding function.

    Importing torch and loading weights is deferred until the first call, so a
    deployment that never enables semantic dedupe does not pay the cost.
    """
    model: Any = None

    def embed(text: str) -> Sequence[float]:
        nonlocal model
        if model is None:
            from artificial_memory.memory.embeddings import get_sentence_transformer

            model = get_sentence_transformer(model_name)
        encoded = model.encode(text, normalize_embeddings=True)
        return cast("list[float]", encoded.tolist())

    return embed


class SemanticDuplicateIndex:
    """Cosine-similarity duplicate index for context candidates.

    Vectors are cached by body, so the same memory is embedded once per context
    build. The index is per-build, not global: enabling semantic dedupe must not
    make one query's candidate set affect another.
    """

    def __init__(
        self,
        embedding_fn: EmbeddingFn,
        threshold: float = 0.9,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self.embedding_fn = embedding_fn
        self.threshold = threshold
        self._cache: dict[str, Sequence[float]] = {}
        self._vectors: list[Sequence[float]] = []

    def _embed(self, text: str) -> Sequence[float]:
        vector = self._cache.get(text)
        if vector is None:
            vector = self.embedding_fn(text)
            self._cache[text] = vector
        return vector

    def is_duplicate(self, text: str) -> bool:
        vector = self._embed(text)
        return any(
            cosine_similarity(vector, previous) >= self.threshold
            for previous in self._vectors
        )

    def add(self, text: str) -> None:
        self._vectors.append(self._embed(text))


class TokenCounter:
    """Token counter (core.tokens: bpe_tokens for cl100k_base)."""

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name
        self._encoding: Any = None

    @property
    def encoding(self) -> Any:
        """The tiktoken encoding, created on first explicit access."""
        if self._encoding is None:
            from artificial_memory.core.tokens import get_encoding

            self._encoding = get_encoding(self.encoding_name)
        return self._encoding

    def count(self, text: str) -> int:
        if self.encoding_name == "cl100k_base":
            return bpe_tokens(text)
        return len(self.encoding.encode(text))

    def count_messages(self, messages: list[dict]) -> int:
        """Count tokens for chat messages (OpenAI format)."""
        total = 0
        for msg in messages:
            total += 4  # message overhead
            for key, value in msg.items():
                total += self.count(str(value))
        total += 2  # reply priming
        return total


class BudgetManager:
    """Manages context token budget with priority tiers."""

    DEFAULT_RATIOS = {
        PriorityTier.HIGH: 0.50,
        PriorityTier.MEDIUM: 0.35,
        PriorityTier.LOW: 0.15,
    }

    def __init__(self, max_tokens: int, ratios: dict[PriorityTier, float] | None = None):
        self.max_tokens = max_tokens
        self.ratios = ratios or self.DEFAULT_RATIOS
        self.allocation = self._calculate_allocation()
        self.used = {tier: 0 for tier in PriorityTier}

    def _calculate_allocation(self) -> BudgetAllocation:
        allocation = BudgetAllocation()
        for tier, ratio in self.ratios.items():
            setattr(allocation, tier.value, int(self.max_tokens * ratio))
        return allocation

    def can_fit(self, tier: PriorityTier, tokens: int) -> bool:
        available = self.allocation.get_for_tier(tier) - self.used[tier]
        return tokens <= available

    def allocate(self, tier: PriorityTier, tokens: int) -> bool:
        if self.can_fit(tier, tokens):
            self.used[tier] += tokens
            return True
        return False

    def get_remaining(self, tier: PriorityTier) -> int:
        return self.allocation.get_for_tier(tier) - self.used[tier]

    def get_total_remaining(self) -> int:
        return sum(self.get_remaining(tier) for tier in PriorityTier)

    def get_usage_stats(self) -> dict:
        return {
            "max_tokens": self.max_tokens,
            "allocation": {tier.value: self.allocation.get_for_tier(tier) for tier in PriorityTier},
            "used": {tier.value: self.used[tier] for tier in PriorityTier},
            "remaining": {tier.value: self.get_remaining(tier) for tier in PriorityTier},
            "total_used": sum(self.used.values()),
            "total_remaining": self.get_total_remaining(),
        }


class EnhancedContextBuilder:
    """Enhanced context builder with priority-based budget management."""

    def __init__(
        self,
        store: MemoryStore,
        recall_engine: BasicRecallEngine,
        encoding_name: str = "cl100k_base",
        budget_ratios: dict[PriorityTier, float] | None = None,
        conflict_surfacing: bool = False,
        conflict_fill_ablation: bool = False,
        relevance_first_current: bool = False,
        relevance_first_diversity: float = 0.0,
        relevance_first_binding: bool = False,
        relevance_first_bridge: bool = False,
        temporal_window: bool = False,
        semantic_dedupe: bool = False,
        semantic_threshold: float = 0.9,
        embedding_fn: EmbeddingFn | None = None,
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.store = store
        self.recall_engine = recall_engine
        self.token_counter = TokenCounter(encoding_name)
        self.budget_ratios = budget_ratios
        self.semantic_threshold = semantic_threshold
        self.embedding_fn = embedding_fn
        if semantic_dedupe and self.embedding_fn is None:
            if importlib.util.find_spec("sentence_transformers") is None:
                logger.warning(
                    "Semantic dedupe was requested but sentence-transformers is "
                    "not installed; falling back to lexical dedupe. Install the "
                    "[vector] extra or pass an embedding_fn."
                )
                semantic_dedupe = False
            else:
                self.embedding_fn = sentence_transformer_embedding(embedding_model)
        self.semantic_dedupe = semantic_dedupe
        # Opt-in conflict surfacing (V4 4.24): one NOTE line naming both
        # conflicting values with provenance, added only when the query names
        # the (entity, property) key.  Purely additive; no value is merged.
        self.conflict_surfacing = conflict_surfacing
        # Opt-in fill ablation (M15.3): when the annotation fires, the
        # query-unrelated recency fill (measured 92% / ~1168 tokens of a
        # ~1270-token context, with the note at ~93% position) is REMOVED
        # -- the conflict part already carries the planted pair.  Fires
        # only where the annotation fires, so non-contradiction contexts
        # are structurally untouched.
        self.conflict_fill_ablation = conflict_fill_ablation
        # Opt-in relevance-first current allocation (Phase 4 / M16): the
        # current-state pool arrives newest-first, so when the HIGH tier fills
        # the oldest members lose a fixed-budget race regardless of whether the
        # query names them.  Measured on reflection-reinterpretation: the
        # oldest of three observations is dropped 10/20, purely as a function
        # of its lexical position.  Ranking the pool by query relevance before
        # allocation retains it (0-LLM: evidence 10/20 -> 20/20) with no
        # change to contradiction co-presence (20/20) or off-category note
        # firing (0/180).  Default off until a paired reader run confirms no
        # answer regressions.
        self.relevance_first_current = relevance_first_current
        # Optional guard for the above (default 0.0 = no change): MMR over the
        # ranked head, so one template shape cannot own the top of the context.
        self.relevance_first_diversity = relevance_first_diversity
        # M16.1 entity/attribute binding (default off): promote the memories
        # that carry the query's named entity (attribute matches first) and
        # leave everything else in recency order.  Not combined with the
        # rejected diversity guard.
        self.relevance_first_binding = relevance_first_binding
        # M17 one-hop bridge (default off; needs binding): insert up to two
        # project-less facts that share a distinctive term with the binders,
        # so a chained question can reach its companion fact.  Order only.
        self.relevance_first_bridge = relevance_first_bridge
        # M18 state-at-date note (default off): when the question names an ISO
        # date, the entity's dated assertions are ordered by when they were
        # reported and the one in force at that date is surfaced as a NOTE.
        # Inert without date-bearing questions (0/180 on the other categories)
        # and inert when provenance cannot order the candidates.
        self.temporal_window = temporal_window
        self._stats = ContextStats()

    def _determine_tier(self, priority: float) -> PriorityTier:
        if priority >= 0.7:
            return PriorityTier.HIGH
        elif priority >= 0.3:
            return PriorityTier.MEDIUM
        return PriorityTier.LOW

    def _get_memory_priority(self, memory: Memory, base_priority: float) -> float:
        return base_priority * memory.importance * memory.confidence

    def _build_context_parts(
        self,
        query: str,
        topic_id: int | None,
        max_tokens: int,
        current_memories: list[Memory] | None,
        owner_id: int | None = None,
    ) -> tuple[list[ContextPart], BudgetManager, ContextStats]:
        """Internal method to build context parts and return raw data."""
        # Relevance-first current allocation (opt-in): reorder the fixed pool
        # so query-relevant current memories win the tier budget before
        # unrelated recency fill.  Membership is unchanged; only the order
        # differs, and only when the knob is on (off = byte-identical).
        if self.relevance_first_current and current_memories:
            if self.relevance_first_binding:
                current_memories = self.recall_engine.rank_for_query(
                    query,
                    current_memories,
                    binding=True,
                    bridge=self.relevance_first_bridge,
                )
            elif self.relevance_first_diversity > 0.0:
                current_memories = self.recall_engine.rank_for_query(
                    query,
                    current_memories,
                    diversity=self.relevance_first_diversity,
                )
            else:
                current_memories = self.recall_engine.rank_for_query(
                    query, current_memories
                )
        budget = BudgetManager(max_tokens, self.budget_ratios)
        parts = []

        self._stats = ContextStats()
        self._stats.budget_allocation = budget.allocation

        # Deduplicate across the resolution ladder. The same memory record can
        # be returned by several recall levels, and different resolutions can
        # carry byte-identical or paraphrased text; both used to be appended
        # twice and paid for twice out of the same token budget.
        #
        # Three rules, in increasing cost:
        #   1. the same memory id is kept once;
        #   2. whitespace-normalized exact text is kept once;
        #   3. conservative paraphrase restatements of comparable length are
        #      kept once (``is_paraphrase_duplicate``). A candidate that carries
        #      materially more text is kept, because dropping it would lose the
        #      extra information.
        seen_ids: set[int] = set()
        seen_content: set[str] = set()
        seen_fingerprints: list[frozenset[str]] = []
        semantic_index = (
            SemanticDuplicateIndex(self.embedding_fn, self.semantic_threshold)
            if self.semantic_dedupe and self.embedding_fn is not None
            else None
        )

        def already_present(mem: Memory) -> bool:
            if mem.id is not None and mem.id in seen_ids:
                return True
            normalized = " ".join(mem.content.split())
            if normalized in seen_content:
                return True
            fingerprint = content_fingerprint(mem.content)
            if any(
                fingerprints_are_paraphrases(fingerprint, previous)
                for previous in seen_fingerprints
            ):
                return True
            return semantic_index is not None and semantic_index.is_duplicate(mem.content)

        def remember(mem: Memory) -> None:
            if mem.id is not None:
                seen_ids.add(mem.id)
            seen_content.add(" ".join(mem.content.split()))
            seen_fingerprints.append(content_fingerprint(mem.content))
            if semantic_index is not None:
                semantic_index.add(mem.content)

        # 0. Conflict surfacing (opt-in, V4 4.24, measured on the product
        # path): the NOTE is detected over the current-state memories and
        # its tokens are reserved BEFORE the current-state and recall
        # parts compete for the tier budget.  The first product-path
        # pricing run measured the opposite order: with a 400+-memory
        # candidate pool the annotation lost the budget race and fired on
        # 0/320 contexts -- invisible to the reader even though the flag
        # was on.  Reserving first is what makes the annotation reachable.
        conflict_reserved = False
        if self.conflict_surfacing and current_memories:
            conflict_reserved = self._append_conflict_parts(budget, query, parts, [
                mem for mem in current_memories
                if mem.is_current and mem.status.value == "active"
            ])

        # 0b. State-at-date note (opt-in, M18): same reservation rule as the
        # conflict note.  A question that names an ISO date and an entity gets
        # one line stating the state at that date, resolved from the entity's
        # dated assertions and their reported-at timestamps.  Inert otherwise.
        if self.temporal_window and current_memories:
            self._append_temporal_part(budget, query, parts, [
                mem for mem in current_memories
                if mem.is_current and mem.status.value == "active"
            ])

        # 1. Current state memories (HIGH priority).  With the M15.3 fill
        # ablation, a fired conflict part removes the unrelated fill:
        # the context then carries the annotation and its evidence only.
        fill_ablated = self.conflict_fill_ablation and conflict_reserved
        if current_memories and not fill_ablated:
            for mem in current_memories:
                if mem.is_current and mem.status.value == "active" and not already_present(mem):
                    tokens = self.token_counter.count(mem.content)
                    priority = 1.0
                    tier = PriorityTier.HIGH

                    if budget.allocate(tier, tokens):
                        parts.append(ContextPart(
                            content=mem.content,
                            tokens=tokens,
                            priority=priority,
                            source=f"current:{mem.memory_type.value}",
                            tier=tier,
                            memory_id=mem.id,
                        ))
                        remember(mem)
                        self._stats.parts_count += 1
                        self._stats.tier_distribution[tier.value] = \
                            self._stats.tier_distribution.get(tier.value, 0) + 1
                    else:
                        self._try_lower_tiers(budget, mem, tokens, 0.9)

        # 2. Recall relevant memories at progressive levels
        recall_configs = [
            (RecallLevel.CURRENT_ONLY, 0.9, PriorityTier.HIGH),
            (RecallLevel.LONG_TERM_SUMMARY, 0.7, PriorityTier.HIGH),
            (RecallLevel.EPISODE, 0.5, PriorityTier.MEDIUM),
            (RecallLevel.LIGHT_COMPRESSION, 0.3, PriorityTier.MEDIUM),
        ]

        for level, base_priority, default_tier in recall_configs:
            memories, _ = self.recall_engine.recall(
                query, topic_id, level, max_tokens=max_tokens // 2,
                owner_id=owner_id,
            )
            for mem in memories:
                # Current-state memories are owned by step 1 (including the
                # fill-ablation case, where they must not reappear via recall).
                if current_memories and any(m.id == mem.id for m in current_memories):
                    continue
                if already_present(mem):
                    continue

                tokens = self.token_counter.count(mem.content)
                priority = self._get_memory_priority(mem, base_priority)
                tier = self._determine_tier(priority)

                if budget.allocate(tier, tokens):
                    parts.append(ContextPart(
                        content=mem.content,
                        tokens=tokens,
                        priority=priority,
                        source=f"recall:{level.name}:{mem.memory_type.value}",
                        tier=tier,
                        memory_id=mem.id,
                    ))
                    remember(mem)
                    self._stats.parts_count += 1
                    self._stats.tier_distribution[tier.value] = \
                        self._stats.tier_distribution.get(tier.value, 0) + 1
                else:
                    self._try_lower_tiers(budget, mem, tokens, priority)

        # 3. Sort by priority
        parts.sort(key=lambda p: (-p.priority, p.tier.value))

        return parts, budget, self._stats

    def _append_conflict_parts(
        self,
        budget: BudgetManager,
        query: str,
        parts: list,
        candidates: list[Memory],
    ) -> bool:
        """Append conflict-surfacing NOTE parts; True if any were reserved.

        M15.1: the note part CARRIES its source assertion lines.  The
        audit measured why note-only composition failed: the product
        window is recency-ordered (``ORDER BY updated_at DESC``), so the
        pair's own lines lose the tier race for every conflict planted
        in an earlier scenario, and the builder's recall dedupe cannot
        resurface them (they are already current-pool members).  Bounding
        the pair lines to the annotation travels, one immutable HIGH
        part per key -- the same composition the benchmark compile
        surrounds its NOTE with.
        """
        from artificial_memory.recall.conflict_surface import (
            conflict_entries,
            detect_conflicts,
            note_line,
            query_gated_keys,
        )

        def _label(mem: Memory) -> str:
            stamp = mem.valid_from or mem.created_at
            return stamp.strftime("%Y-%m-%d") if stamp else "undated"

        documents = [(mem.content, _label(mem)) for mem in candidates]
        conflicts = detect_conflicts(documents)
        entries = conflict_entries(documents)
        fired = False
        for proj, prop in query_gated_keys(query, conflicts):
            note = note_line(
                f"project {proj}", prop,
                conflicts[(proj, prop)],
            )
            lines = [note]
            for value, label, idx in entries.get((proj, prop), []):
                content = documents[idx][0]
                lines.append(f"- {content} ({label})")
            combined = "\n".join(lines)
            tokens = self.token_counter.count(combined)
            if not budget.allocate(PriorityTier.HIGH, tokens):
                continue
            # Placement is deliberate and measured: at 0.9 the note sorts after
            # every current memory (priority 1.0), so it is the LAST part the
            # reader sees -- present in 20/20 contradiction contexts, not lost.
            # M17.1 tested the "tokens reserved but unreachable" reading by
            # tying it at 1.0 (first line): 0/60 conversions over three
            # repeats, the same as bound, versus 3/20 in a single run at 0.9.
            # Position is therefore not the bottleneck and 1.0 bought nothing,
            # so the incumbent end placement stays.  Keep this line honest: a
            # future answer-side obligation experiment may re-open placement,
            # but it must be measured paired, not assumed.
            parts.append(ContextPart(
                content=combined,
                tokens=tokens,
                priority=0.9,
                source="conflict:note",
                tier=PriorityTier.HIGH,
                memory_id=None,
            ))
            self._stats.parts_count += 1
            fired = True
            self._stats.tier_distribution[PriorityTier.HIGH.value] = (
                self._stats.tier_distribution.get(PriorityTier.HIGH.value, 0) + 1
            )
        return fired

    def _append_temporal_part(
        self,
        budget: BudgetManager,
        query: str,
        parts: list,
        candidates: list[Memory],
    ) -> bool:
        """Append the state-at-date NOTE; True if it was reserved.

        The note is a single line and carries the source assertion verbatim,
        so the reader can answer from it without comparing the asked date
        against the assertion dates itself.  Same placement as the conflict
        note (priority 0.9): M17.1 measured that moving a reserved note to
        line 0 does not change conversion, so placement is not re-litigated
        here.
        """
        from artificial_memory.recall.temporal_window import (
            dated_assertions,
            note_line,
            query_date,
            state_at,
        )

        when = query_date(query)
        if when is None:
            return False
        resolved = state_at(dated_assertions(query, candidates), when)
        if resolved is None:
            return False
        active, following = resolved
        content = note_line(active, following, when)
        tokens = self.token_counter.count(content)
        if not budget.allocate(PriorityTier.HIGH, tokens):
            return False
        parts.append(ContextPart(
            content=content,
            tokens=tokens,
            priority=0.9,
            source="temporal:note",
            tier=PriorityTier.HIGH,
            memory_id=None,
        ))
        self._stats.parts_count += 1
        self._stats.tier_distribution[PriorityTier.HIGH.value] = (
            self._stats.tier_distribution.get(PriorityTier.HIGH.value, 0) + 1
        )
        return True

    def _try_lower_tiers(self, budget: BudgetManager, mem: Memory, tokens: int, priority: float):
        for tier in [PriorityTier.MEDIUM, PriorityTier.LOW]:
            priority * (0.7 if tier == PriorityTier.MEDIUM else 0.3)
            if budget.allocate(tier, tokens):
                return True
        return False

    def _select_within_budget(
        self,
        parts: list[ContextPart],
        max_tokens: int
    ) -> tuple[list[str], ContextStats, int]:
        """Select parts within token budget."""
        selected = []
        total_tokens = 0

        for part in parts:
            if total_tokens + part.tokens <= max_tokens:
                selected.append(part.content)
                total_tokens += part.tokens
                self._stats.selected_parts += 1
                self._stats.priority_distribution[part.tier.value] = \
                    self._stats.priority_distribution.get(part.tier.value, 0) + 1
            else:
                remaining = max_tokens - total_tokens
                if remaining > 100 and part.tokens > remaining:
                    char_budget = remaining * 3
                    if char_budget > 100:
                        truncated_content = part.content[:char_budget] + "... [truncated]"
                        selected.append(truncated_content)
                        total_tokens += self.token_counter.count(truncated_content)
                        self._stats.truncated_parts += 1
                        self._stats.selected_parts += 1
                break

        # Update final stats
        raw_tokens = sum(p.tokens for p in parts)
        effective_tokens = self.token_counter.count("\n\n---\n\n".join(selected))

        self._stats.raw_tokens = raw_tokens
        self._stats.effective_tokens = effective_tokens
        self._stats.compression_ratio = raw_tokens / effective_tokens if effective_tokens > 0 else 0.0
        self._stats.parts_count = len(parts)

        return selected, self._stats, total_tokens

    def build_context(
        self,
        query: str,
        topic_id: int | None = None,
        max_tokens: int = 8000,
        current_memories: list[Memory] | None = None,
        owner_id: int | None = None,
    ) -> str:
        """Build optimized context for LLM (backward compatible - returns string)."""
        parts, budget, stats = self._build_context_parts(
            query, topic_id, max_tokens, current_memories, owner_id
        )
        selected, _, _ = self._select_within_budget(parts, max_tokens)
        return "\n\n---\n\n".join(selected)

    def build_context_ir(
        self,
        query: str,
        topic_id: int | None = None,
        max_tokens: int = 8000,
        current_memories: list[Memory] | None = None,
        owner_id: int | None = None,
    ) -> ContextIR:
        """Build optimized context and return ContextIR with full provenance."""
        parts, budget, stats = self._build_context_parts(
            query, topic_id, max_tokens, current_memories, owner_id
        )
        selected, final_stats, total_tokens = self._select_within_budget(parts, max_tokens)

        # Build provenance
        provenance = ContextProvenance(
            parts_provenance=[
                {
                    "memory_id": p.memory_id,
                    "source": p.source,
                    "tier": p.tier.value,
                    "priority": p.priority,
                    "tokens": p.tokens,
                    "selected": p.content in selected,
                    "selection_reason": f"priority={p.priority:.2f}, tier={p.tier.value}"
                }
                for p in parts
            ],
            total_memories_considered=len(parts),
            total_memories_selected=len(selected),
        )

        # Build system prompt
        system_prompt = self.build_system_prompt("General")

        # Extract BudgetAllocation from BudgetManager
        budget_allocation = budget.allocation

        context_ir = ContextIR(
            query=query,
            budget=budget_allocation,
            parts=parts,
            stats=final_stats,
            provenance=provenance,
            system_prompt=system_prompt,
        )

        return context_ir

    def optimize_context(
        self,
        context_parts: list[tuple[str, int, float]],
        max_tokens: int,
    ) -> str:
        """Legacy optimize_context for compatibility."""
        sorted_parts = sorted(context_parts, key=lambda x: -x[2])

        selected = []
        total_tokens = 0

        for content, tokens, priority in sorted_parts:
            if total_tokens + tokens <= max_tokens:
                selected.append(content)
                total_tokens += tokens
            else:
                if tokens > max_tokens * 0.3 and total_tokens < max_tokens * 0.5:
                    remaining = max_tokens - total_tokens
                    char_budget = remaining * 3
                    if char_budget > 100:
                        truncated = content[:char_budget] + "... [truncated]"
                        selected.append(truncated)
                        total_tokens += self.token_counter.count(truncated)
                break

        return "\n\n---\n\n".join(selected)

    def count_tokens(self, text: str) -> int:
        return self.token_counter.count(text)

    def get_context_stats(self) -> ContextStats:
        return self._stats

    def get_budget_usage(self) -> dict:
        if hasattr(self, '_last_budget'):
            return self._last_budget.get_usage_stats()
        return {}

    def build_system_prompt(self, topic_name: str = "General") -> str:
        return f"""You are an AI assistant with access to a cognitive memory system for the topic: {topic_name}.

Your memory system provides you with:
- **Current State**: What is true right now
- **Timeline**: How we got here (key events)
- **Decisions**: What was decided and why
- **Episodes**: What happened in past conversations
- **Semantic Memory**: Key insights and patterns

The context you receive is already optimized and prioritized. Higher priority information appears first.

When answering:
1. Use the memory context as your knowledge base
2. If memory shows conflicting information, acknowledge it
3. If you need more detail, you can request recall at higher resolution
4. Maintain conversation continuity with the user

Current date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d')}"""


def create_context_builder(
    store: MemoryStore,
    recall_engine: BasicRecallEngine,
    encoding_name: str = "cl100k_base",
    budget_ratios: dict[PriorityTier, float] | None = None,
) -> ContextBuilder:
    return EnhancedContextBuilder(store, recall_engine, encoding_name, budget_ratios)


# Backward compatibility
BasicContextBuilder = EnhancedContextBuilder
TokenCounter = TokenCounter
