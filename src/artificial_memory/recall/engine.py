from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from datetime import datetime

from artificial_memory.core.interfaces import MemoryStore, RecallEngine
from artificial_memory.core.models import (
    Memory,
    MemoryStatus,
    RecallEvent,
    RecallLevel,
    ResolutionLevel,
)
from artificial_memory.core.text import content_fingerprint
from artificial_memory.core.tokens import estimate_tokens

# MMR guard for relevance-first allocation (Phase 4 / M16 follow-up).
#
# Hypothesis: ranking the current-state pool by query relevance floods the top
# of the context with one template shape ("For project X ..." lines), which
# cost distractor_resistance on the paired reader.  The guard re-orders only
# the first _DIVERSITY_POOL ranks with a maximal marginal relevance step: each
# pick subtracts ``diversity`` x its highest Jaccard overlap with the previous
# _DIVERSITY_WINDOW picks.  Membership and the un-diversified tail are
# unchanged, so the guard can only change order.
#
# Measured and REJECTED (kept as an auditable negative result, default 0.0):
# 0-LLM shape audit shows the guard does not reduce template mass and buries
# the answer (distractor gold L2.9 -> L72.2), and a paired 3-arm reader run
# scores off 41.2% / on 42.5% / guarded 21.2% (McNemar p=0.0052), with
# knowledge_updates 70% -> 55% -> 15%.  Do not enable without new evidence.
_DIVERSITY_POOL = 120
_DIVERSITY_WINDOW = 24

# Entity/attribute binding for relevance-first allocation (M16.1).
#
# Measured failure of plain relevance-first: on abstention questions the reader
# reports a concrete tool instead of abstaining, because the ranking promotes a
# fact that matches only *one* slot of the query -- either the attribute on a
# different entity ("For project <decoy>, ... set the debugger to procs") or
# the queried entity on a different attribute ("For project <X>, ... pinned the
# file search tool").  Promotion is what makes the wrong fact salient.
#
# A fact binds when it carries the query's named entity AND at least one of the
# query's attribute terms.  Entity terms are content words that follow the
# literal anchor ``project`` in the question ("for project X", "of project X"),
# which is how this runtime writes project-scoped facts; a question with no such
# anchor (e.g. "what is the user's editor?") has no entity constraint and falls
# back to plain relevance.  Attribute terms are the remaining content stems
# minus structural words every stored fact shares ("for", "project", "the",
# "user", ...).  A fact that names its own project subject must match the entity
# in that slot, so a tool that happens to share the project's name cannot spoof
# the binding.
#
# Only the *order* of the fixed current pool changes.  Promotion has two tiers:
# entity+attribute facts lead in relevance order, same-entity facts without the
# attribute follow them, and everything about another entity keeps the caller's
# recency order.  The second tier is measured, not decorative: a strict
# single-tier gate put the abstention support line at L0 but dropped reflection
# evidence to 0/20, because an abstraction question's trait is not a token any
# stored fact carries.  For the same reason an attribute that no pool memory
# voices is dropped from the constraint (it cannot discriminate) and binding
# falls back to the entity alone.  Membership is untouched, so abstention
# questions still see the same unsupportive corpus the recency-first arm sees.
_BINDING_ANCHOR = "project"
_BINDING_STOPWORDS = frozenset(
    {
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as",
        "at", "been", "before", "being", "but", "by", "currently", "did", "do",
        "does", "for", "from", "had", "has", "have", "her", "his", "how", "in",
        "into", "is", "it", "its", "long", "many", "much", "not", "now", "of",
        "on", "only", "or", "project", "projects", "some", "such", "than",
        "that", "the", "their", "then", "there", "these", "they", "this", "to",
        "user", "users", "was", "were", "what", "when", "where", "which", "who",
        "whom", "whose", "why", "with",
    }
)

# One-hop bridge for chained questions (M17).
#
# An indirect question needs two facts that no single member answers: "which
# city hosts the machine that runs project atlas's daily driver?" is answered by
# the pair (atlas -> ripgrep) + (workstation in Porto runs ripgrep).  The second
# fact names no project, so entity binding never promotes it; measured on the
# product path it sits at L96-L156.  The bridge tier inserts that companion
# fact directly behind the entity+attribute facts that share a distinctive term
# with it.  Order only, at most two lines, membership unchanged.
#
# Two-character tool names (`fd`, `sd`, `xh`) are invisible to ``_terms`` (its
# stemmer keeps tokens longer than two characters), so the bridge uses a
# literal tokenisation instead: this is a membership test on a name, not
# scoring, and the ranked half still uses the same scorer as recall.
_BRIDGE_SPLIT = re.compile(r"[^a-z0-9+_.\-]+")
_BRIDGE_LINKS = 2


def literal_terms(text: str) -> set[str]:
    """Lower-case tokens with punctuation removed, two characters or more."""
    return {
        token
        for token in _BRIDGE_SPLIT.split(text.lower())
        if len(token) >= 2 and token not in _BINDING_STOPWORDS
    }


def query_focus(query: str) -> tuple[set[str], set[str]]:
    """Return ``(entity_terms, attribute_terms)`` for a question.

    The entity is read from the project anchor ("... for project atlas?"), the
    attribute from what remains after dropping structural words.  Both are
    stemmed with the same tokeniser the lexical ranker uses, so the two paths
    cannot disagree about whether a term is present.
    """
    words = [word.strip(",.?!;:\"'()") for word in query.lower().split()]
    entity: set[str] = set()
    for index, word in enumerate(words):
        if word != _BINDING_ANCHOR:
            continue
        for follow in words[index + 1:]:
            if follow in {"the", "named", "called"}:
                continue
            entity |= BasicRecallEngine._terms(follow)
            break
    content = BasicRecallEngine._terms(query)
    return entity, content - entity - _BINDING_STOPWORDS


def project_subjects(text: str) -> set[str]:
    """Project names this memory is *about* ("for project <name>, ...").

    Token presence alone cannot tell "For project delta, ... to delta" (the
    tool happens to share the project's name) from a fact about delta, so a
    memory that names its own project subject must match the queried entity in
    the subject slot.  Memories with no project subject fall back to token
    presence.
    """
    words = [word.strip(",.?!;:\"'()") for word in text.lower().split()]
    subjects: set[str] = set()
    for index, word in enumerate(words):
        if word != _BINDING_ANCHOR or index + 1 >= len(words):
            continue
        subjects |= BasicRecallEngine._terms(words[index + 1])
    return subjects


class BasicRecallEngine:
    """Basic recall engine for MVP - levels 0-2."""

    def __init__(
        self,
        store: MemoryStore,
        lexical: bool = False,
        lexical_candidate_limit: int = 1000,
    ):
        self.store = store
        # LEXICAL CHANNEL (off by default; byte-identical when off).
        #
        # Measured on the controlled arena: the runtime answered 13.5% of 200
        # planted-fact questions because the candidate pool was query-independent
        # (40 episodes + 20 semantic of 440 facts) and the ranking was unweighted
        # word overlap.  An IDF-weighted lexical ranker reaches the gold in the
        # top 20 for 80-100% of the retrieval-shaped categories.  See
        # design_docs/v4_world_class/V4_PROGRAM.md 4.12.
        self.lexical = lexical
        self.lexical_candidate_limit = lexical_candidate_limit

    @staticmethod
    def _stem(word: str) -> str:
        for suffix in ("ing", "ed", "es", "s", "e"):
            if len(word) > len(suffix) + 3 and word.endswith(suffix):
                return word[: -len(suffix)]
        return word

    @classmethod
    def _terms(cls, text: str) -> set[str]:
        return {cls._stem(w) for w in re.findall(r"[a-z0-9]{3,}", text.lower())}

    def _lexical_scores(self, query: str, memories: list[Memory]) -> dict[int, float]:
        """IDF-weighted overlap: a rare shared term counts, 'the user' does not."""
        docs = [self._terms(m.content) for m in memories]
        df: Counter = Counter()
        for doc in docs:
            df.update(doc)
        n = max(1, len(docs))
        query_terms = self._terms(query)
        scores: dict[int, float] = {}
        max_idf = sum(math.log((n + 1) / (df[t] + 1)) for t in query_terms) or 1.0
        for memory, doc in zip(memories, docs):
            shared = query_terms & doc
            raw = sum(math.log((n + 1) / (df[t] + 1)) for t in shared)
            scores[memory.id] = raw / max_idf
        return scores

    def recall(
        self,
        query: str,
        topic_id: int | None = None,
        level: RecallLevel = RecallLevel.CURRENT_ONLY,
        max_tokens: int = 4000,
        owner_id: int | None = None,
    ) -> tuple[list[Memory], int]:
        """Recall memories based on query and level.

        ``owner_id`` restricts the candidate pool to that user's topics, so a
        topic-less recall cannot rank another owner's memories.
        """
        start_time = time.time()

        # Get candidate memories based on level
        candidates = self._get_candidates(query, topic_id, level, owner_id)

        # Lexical channel: the level-based pool is query-independent and capped,
        # so on a large topic the answer may never be a candidate at all.  Pull
        # the topic's active memories in and let the IDF ranking decide.
        if self.lexical:
            seen = {m.id for m in candidates}
            for memory in self.store.get_memories(
                topic_id=topic_id,
                status=MemoryStatus.ACTIVE,
                limit=self.lexical_candidate_limit,
                owner_id=owner_id,
            ):
                if memory.id not in seen:
                    seen.add(memory.id)
                    candidates.append(memory)

        # Rank by relevance (simple scoring for MVP)
        ranked = self._rank_memories(query, candidates)

        # Select within token budget
        selected, total_tokens = self._select_within_budget(ranked, max_tokens)

        # Vector rerank (optional, opt-in)
        vector_rerank_level = os.getenv("LETHE_VECTOR_RERANK", "0")
        if vector_rerank_level == "1" and selected:
            selected = self._vector_rerank(query, selected, vector_rerank_level)

        # Update access stats
        for memory in selected:
            memory.touch()
            self.store.update_memory(memory)

        # Log recall event
        latency_ms = int((time.time() - start_time) * 1000)
        recall_event = RecallEvent(
            query=query,
            topic_id=topic_id,
            recall_level=level,
            memories_retrieved=len(selected),
            tokens_returned=total_tokens,
            latency_ms=latency_ms,
        )
        self.store.log_recall(recall_event)

        return selected, total_tokens

    def _get_candidates(
        self,
        query: str,
        topic_id: int | None,
        level: RecallLevel,
        owner_id: int | None = None,
    ) -> list[Memory]:
        """Get candidate memories based on recall level."""
        candidates = []

        if level == RecallLevel.CURRENT_ONLY:
            # Level 0: Current state only
            memories = self.store.get_memories(
                topic_id=topic_id,
                is_current=True,
                status=MemoryStatus.ACTIVE,
                limit=50,
                owner_id=owner_id,
            )
            candidates.extend(memories)

        elif level == RecallLevel.LONG_TERM_SUMMARY:
            # Level 1: Long-term summary (semantic + longterm resolutions)
            for res in [ResolutionLevel.SEMANTIC, ResolutionLevel.LONG_TERM, ResolutionLevel.DEEP_LONG_TERM]:
                memories = self.store.get_memories(
                    topic_id=topic_id,
                    resolution=res,
                    status=MemoryStatus.ACTIVE,
                    limit=30,
                    owner_id=owner_id,
                )
                candidates.extend(memories)

        elif level == RecallLevel.EPISODE:
            # Level 2: Episode memories
            memories = self.store.get_memories(
                topic_id=topic_id,
                resolution=ResolutionLevel.EPISODE,
                status=MemoryStatus.ACTIVE,
                limit=40,
                owner_id=owner_id,
            )
            candidates.extend(memories)
            # Also include semantic for context
            semantic = self.store.get_memories(
                topic_id=topic_id,
                resolution=ResolutionLevel.SEMANTIC,
                status=MemoryStatus.ACTIVE,
                limit=20,
                owner_id=owner_id,
            )
            candidates.extend(semantic)

        elif level == RecallLevel.LIGHT_COMPRESSION:
            # Level 3: Light compression
            memories = self.store.get_memories(
                topic_id=topic_id,
                resolution=ResolutionLevel.LIGHT,
                status=MemoryStatus.ACTIVE,
                limit=30,
                owner_id=owner_id,
            )
            candidates.extend(memories)
            # Include episode and semantic
            for res in [ResolutionLevel.EPISODE, ResolutionLevel.SEMANTIC]:
                memories = self.store.get_memories(
                    topic_id=topic_id,
                    resolution=res,
                    status=MemoryStatus.ACTIVE,
                    limit=15,
                    owner_id=owner_id,
                )
                candidates.extend(memories)

        elif level == RecallLevel.RAW:
            # Level 4: Raw conversation (would need conversation store)
            # For MVP, return light + episode
            for res in [ResolutionLevel.LIGHT, ResolutionLevel.EPISODE, ResolutionLevel.SEMANTIC]:
                memories = self.store.get_memories(
                    topic_id=topic_id,
                    resolution=res,
                    status=MemoryStatus.ACTIVE,
                    limit=20,
                    owner_id=owner_id,
                )
                candidates.extend(memories)

        # Deduplicate by memory ID
        seen = set()
        unique = []
        for m in candidates:
            if m.id not in seen:
                seen.add(m.id)
                unique.append(m)

        return unique

    def rank_for_query(
        self,
        query: str,
        memories: list[Memory],
        diversity: float = 0.0,
        binding: bool = False,
        bridge: bool = False,
    ) -> list[Memory]:
        """Public, side-effect-free relevance order for an existing list.

        The context builder uses this when ``relevance_first_current`` is on:
        the caller's current-state pool is already fixed, but its *order*
        decides which members win a tier budget.  Ranking by the same scorer
        recall uses keeps the two paths consistent.  No memory is touched.

        ``binding`` applies the M16.1 entity/attribute gate described at module
        level: memories that carry the query's named entity are promoted, with
        those that also match an attribute term first; everything else keeps
        recency order.  ``bridge`` (only meaningful with ``binding``) inserts up
        to two project-less facts that share a distinctive term with those
        binders, which is what a chained question needs.

        ``diversity`` (> 0) applies the MMR guard described at module level:
        relevance still decides the first pick, and every later pick pays a
        penalty proportional to its lexical overlap with recent picks.  The
        returned list is a permutation of ``memories``; nothing is dropped.
        """
        if binding:
            return self._bind_order(query, memories, bridge=bridge)
        ranked = self._rank_memories(query, memories)
        if diversity <= 0.0 or len(ranked) < 3:
            return ranked
        return self._diversify(ranked, diversity)

    def _bind_order(
        self, query: str, memories: list[Memory], bridge: bool = False
    ) -> list[Memory]:
        """Promote binders in two tiers; keep everything else recency-first.

        Tier A (entity + attribute) leads by relevance -- that is the M16 gain.
        Tier B (entity only) follows, so same-subject context still reaches the
        budget for abstraction and abstention questions.  With ``bridge``, up to
        two project-less facts that share a distinctive term with a tier-A fact
        sit between the tiers (M17): a chained answer needs the companion fact,
        which the entity tier cannot promote.  The remaining memories keep the
        caller's original order, which is the recency arm the abstention
        behaviour was measured on.  Nothing is dropped, so a caller that ignores
        order is unaffected.
        """
        entity, attribute = query_focus(query)
        if not entity:
            # No named entity ("what is the user's editor?"): nothing to bind,
            # so fall back to the plain relevance order the M16 arm uses.
            return self._rank_memories(query, memories)

        if attribute:
            # An attribute the corpus never voices cannot discriminate: an
            # abstraction question ("what recurring preference...?") asks for a
            # trait no stored fact states, so requiring it would drop the
            # evidence the reflection category exists to test.  Bind on the
            # entity alone in that case; a live attribute (debugger, database,
            # file search tool) stays required.
            pool_terms: set[str] = set()
            for memory in memories:
                pool_terms |= self._terms(memory.content)
            if not (attribute & pool_terms):
                attribute = set()

        def entity_ok(memory: Memory) -> bool:
            subjects = project_subjects(memory.content)
            if subjects:
                # A fact that names its project subject is about that project
                # only (a shared tool name must not spoof the entity).
                return subjects <= entity
            return entity <= self._terms(memory.content)

        def attribute_ok(memory: Memory) -> bool:
            return not attribute or bool(attribute & self._terms(memory.content))

        ranked = self._rank_memories(query, memories)
        # Two promotion tiers keep both measured properties:
        #   A  entity + attribute  -> the answer fact leads (distractor, update)
        #   B  entity only         -> same-subject context leads, so an
        #                             abstraction question still reaches its
        #                             observations and an abstention question
        #                             still sees the "never a X" support line
        # Everything about another entity stays in recency order behind them.
        strong = [m for m in ranked if entity_ok(m) and attribute_ok(m)]
        weak = [
            m for m in ranked
            if entity_ok(m) and not attribute_ok(m)
        ]
        rest = [m for m in memories if not entity_ok(m)]

        links: list[Memory] = []
        if bridge and strong:
            links = self._bridge_links(query, memories, strong, entity)
            if links:
                linked = {id(memory) for memory in links}
                rest = [m for m in rest if id(m) not in linked]
        # The bridge belongs with the fact it bridges from: right behind the
        # top-ranked binder, not behind every binder.
        return strong[:1] + links + strong[1:] + weak + rest

    def _bridge_links(
        self,
        query: str,
        memories: list[Memory],
        seeds: list[Memory],
        entity: set[str],
    ) -> list[Memory]:
        """Project-less companions of the tier-A facts, best first (max 2).

        A chained question's second fact (``Porto ... ripgrep``) names no
        project, so the entity tiers cannot promote it.  It is admitted only
        when it shares a *distinctive* literal term with a tier-A fact: a term
        the question does not ask for, that at least one other memory uses, and
        that no more than ~5% of the pool uses.  Ranking is by summed IDF of the
        shared terms, so a rare tool name beats a template word.
        """
        query_terms = literal_terms(query)
        doc_terms = [literal_terms(memory.content) for memory in memories]
        frequency: Counter[str] = Counter()
        for terms in doc_terms:
            frequency.update(terms)
        cap = max(4, len(memories) // 20)
        candidates = {
            term
            for seed in seeds
            for term in literal_terms(seed.content) - query_terms
            if 2 <= frequency[term] <= cap
        }
        if not candidates:
            return []

        scored: list[tuple[float, Memory]] = []
        for memory, terms in zip(memories, doc_terms):
            if project_subjects(memory.content):
                continue
            if entity <= terms:
                # Already reachable through the entity tier.
                continue
            shared = terms & candidates
            if not shared:
                continue
            weight = sum(math.log(len(memories) / frequency[term]) for term in shared)
            scored.append((weight, memory))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [memory for _weight, memory in scored[:_BRIDGE_LINKS]]

    def _diversify(self, ranked: list[Memory], diversity: float) -> list[Memory]:
        """Maximal marginal relevance over the head, stable tail unchanged."""
        head = ranked[:_DIVERSITY_POOL]
        tail = ranked[_DIVERSITY_POOL:]
        last_rank = max(1, len(ranked) - 1)
        relevance = [1.0 - index / last_rank for index in range(len(head))]
        fingerprints = [content_fingerprint(memory.content) for memory in head]

        order: list[int] = []
        remaining = list(range(len(head)))
        while remaining:
            best_index = remaining[0]
            best_value = -math.inf
            for index in remaining:
                candidate = fingerprints[index]
                similarity = 0.0
                for chosen in order[-_DIVERSITY_WINDOW:]:
                    other = fingerprints[chosen]
                    union = candidate | other
                    if union:
                        overlap = len(candidate & other) / len(union)
                        if overlap > similarity:
                            similarity = overlap
                value = relevance[index] - diversity * similarity
                if value > best_value:
                    best_value = value
                    best_index = index
            order.append(best_index)
            remaining.remove(best_index)
        return [head[index] for index in order] + tail

    def _rank_memories(self, query: str, memories: list[Memory]) -> list[Memory]:
        """Simple relevance ranking for MVP."""
        query_words = set(query.lower().split())
        lexical = self._lexical_scores(query, memories) if self.lexical else {}

        scored = []
        for memory in memories:
            score = 0.0

            # Content overlap
            content_words = set(memory.content.lower().split())
            overlap = len(query_words & content_words)
            score += overlap * 0.5

            # Lexical channel: IDF-weighted, so a shared rare term ("atlas")
            # outweighs a shared common one ("the user").  Normalised to 0..1.
            if lexical:
                score += lexical.get(memory.id, 0.0) * 2.0

            # Importance boost
            score += memory.importance * 0.3

            # Confidence boost
            score += memory.confidence * 0.2

            # Recency boost (more recent = higher)
            if memory.updated_at:
                days_old = (datetime.now() - memory.updated_at).days
                recency_score = max(0, 1.0 - days_old / 365)
                score += recency_score * 0.2

            # Access count boost (frequently accessed = more relevant)
            if memory.access_count > 0:
                score += min(memory.access_count * 0.05, 0.3)

            scored.append((memory, score))

        scored.sort(key=lambda x: -x[1])
        return [m for m, _ in scored]

    def _select_within_budget(
        self,
        ranked_memories: list[Memory],
        max_tokens: int
    ) -> tuple[list[Memory], int]:
        """Select memories within token budget."""
        # Estimation is canonical (core.tokens: estimate_tokens).

        selected = []
        total_tokens = 0

        for memory in ranked_memories:
            mem_tokens = estimate_tokens(memory.content)
            if total_tokens + mem_tokens <= max_tokens:
                selected.append(memory)
                total_tokens += mem_tokens
            else:
                break

        return selected, total_tokens

    def expand_resolution(self, memory: Memory, target_resolution: ResolutionLevel) -> Memory | None:
        """Expand memory to higher resolution (lower resolution number)."""
        if target_resolution.value >= memory.resolution.value:
            return None  # Already at or below target resolution

        # Special case: expanding to RAW returns original content
        if target_resolution == ResolutionLevel.RAW:
            expanded = Memory(
                id=memory.id,
                topic_id=memory.topic_id,
                memory_type=memory.memory_type,
                content=memory.content,  # Original content is RAW
                resolution=ResolutionLevel.RAW,
                importance=memory.importance,
                confidence=memory.confidence,
                status=memory.status,
                valid_from=memory.valid_from,
                valid_until=memory.valid_until,
                is_current=memory.is_current,
                source_conversation_id=memory.source_conversation_id,
                source_message_id=memory.source_message_id,
                created_at=memory.created_at,
                updated_at=datetime.now(),
            )
            return expanded

        # Check if version exists
        version = self.store.get_memory_version(memory.id, target_resolution)
        if version:
            # Create expanded memory from version
            expanded = Memory(
                id=memory.id,
                topic_id=memory.topic_id,
                memory_type=memory.memory_type,
                content=version.content,
                resolution=target_resolution,
                importance=memory.importance,
                confidence=memory.confidence,
                status=memory.status,
                valid_from=memory.valid_from,
                valid_until=memory.valid_until,
                is_current=memory.is_current,
                source_conversation_id=memory.source_conversation_id,
                source_message_id=memory.source_message_id,
                created_at=memory.created_at,
                updated_at=datetime.now(),
            )
            return expanded

        return None

    def get_memory_provenance(self, memory: Memory) -> list[Memory]:
        """Get provenance chain: memory -> episode -> raw."""
        chain = [memory]

        # Get versions at lower resolutions (higher detail)
        for res in ResolutionLevel:
            if res.value < memory.resolution.value:
                version = self.store.get_memory_version(memory.id, res)
                if version:
                    chain.append(Memory(
                        id=memory.id,
                        topic_id=memory.topic_id,
                        memory_type=memory.memory_type,
                        content=version.content,
                        resolution=res,
                        importance=memory.importance,
                        confidence=memory.confidence,
                        status=memory.status,
                        valid_from=memory.valid_from,
                        valid_until=memory.valid_until,
                        is_current=memory.is_current,
                        source_conversation_id=memory.source_conversation_id,
                        source_message_id=memory.source_message_id,
                        created_at=memory.created_at,
                        updated_at=datetime.now(),
                    ))

        return chain

    def get_full_provenance(self, memory: Memory) -> dict:
        """Get full provenance including source conversation and messages."""
        result = {
            "memory": memory,
            "versions": self.get_memory_provenance(memory),
            "source_conversation": None,
            "source_messages": [],
        }

        # Get source conversation
        if memory.source_conversation_id:
            conv = self.store.get_conversation(memory.source_conversation_id)
            result["source_conversation"] = conv

            # Get source messages
            if conv:
                messages = self.store.get_messages(conv.id)
                result["source_messages"] = messages

        # If specific source message, highlight it
        if memory.source_message_id:
            for msg in result["source_messages"]:
                if msg.id == memory.source_message_id:
                    result["exact_source_message"] = msg
                    break

        return result

    def search_by_keywords(self, keywords: list[str], topic_id: int | None = None, limit: int = 20) -> list[Memory]:
        """Search memories by keywords."""
        all_memories = self.store.get_memories(topic_id=topic_id, limit=200)

        keyword_set = set(k.lower() for k in keywords)
        scored = []

        for memory in all_memories:
            content_lower = memory.content.lower()
            matches = sum(1 for kw in keyword_set if kw in content_lower)
            if matches > 0:
                score = matches * 0.5 + memory.importance * 0.3
                scored.append((memory, score))

        scored.sort(key=lambda x: -x[1])
        return [m for m, _ in scored[:limit]]

    def search_by_time_range(
        self,
        start: datetime,
        end: datetime,
        topic_id: int | None = None,
        limit: int = 20
    ) -> list[Memory]:
        """Search memories by time range."""
        all_memories = self.store.get_memories(topic_id=topic_id, limit=200)

        filtered = [
            m for m in all_memories
            if m.created_at >= start and m.created_at <= end
        ]

        filtered.sort(key=lambda m: m.created_at, reverse=True)
        return filtered[:limit]

    def search_associations(self, memory: Memory, max_depth: int = 2, min_strength: float = 0.3) -> list[Memory]:
        """Search associated memories via association graph."""
        visited = set()
        results = []
        current_level = [memory]

        for depth in range(max_depth):
            next_level = []
            for mem in current_level:
                if mem.id in visited:
                    continue
                visited.add(mem.id)

                related = self.store.get_related_memories(mem.id, min_strength)
                for related_mem, assoc in related:
                    if related_mem.id not in visited:
                        results.append(related_mem)
                        next_level.append(related_mem)

            current_level = next_level
            if not current_level:
                break

        return results


    def _vector_rerank(
        self, query: str, memories: list[Memory], level: str
    ) -> list[Memory]:
        """Reorder ``memories`` by embedding similarity (opt-in).

        ``level`` is the ``LETHE_VECTOR_RERANK`` setting. Only ``"1"`` (a
        sentence-transformer bi-encoder) is implemented; any other value and
        a missing optional dependency leave the ranking untouched. The model
        is loaded through the shared cache, and every memory is kept so the
        token budget computed by the caller stays valid.
        """
        if level != "1" or not memories:
            return memories
        try:
            import numpy as np

            from artificial_memory.memory.embeddings import get_sentence_transformer
        except ImportError:
            return memories

        model_name = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")
        model = get_sentence_transformer(model_name)

        query_embedding = np.asarray(model.encode(query), dtype=float)
        memory_embeddings = np.asarray(
            [model.encode(m.content) for m in memories], dtype=float
        )
        if memory_embeddings.ndim == 1:
            memory_embeddings = memory_embeddings.reshape(1, -1)

        dot = memory_embeddings @ query_embedding
        norms = np.linalg.norm(memory_embeddings, axis=1) * np.linalg.norm(query_embedding)
        similarities = np.divide(
            dot, norms, out=np.zeros_like(dot, dtype=float), where=norms > 0
        )
        order = np.argsort(similarities)[::-1]
        return [memories[int(i)] for i in order]


def create_recall_engine(store: MemoryStore) -> RecallEngine:
    """Factory function to create recall engine."""
    return BasicRecallEngine(store)
