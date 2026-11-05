"""Cross-resolution deduplication in the context builder.

The four recall levels return overlapping candidates. Before dedup, the same
memory id could be appended once per level and paid for out of the same token
budget. On a real two-turn topic the measured overlap was 20 rows -> 15 repeated
ids and 1 repeated content body. These tests pin the exact-id and
whitespace-normalized-content rules.
"""

from __future__ import annotations

import pytest

from artificial_memory.context.builder import (
    EnhancedContextBuilder,
    SemanticDuplicateIndex,
    cosine_similarity,
    is_paraphrase_duplicate,
)
from artificial_memory.core.models import Memory, MemoryType


class _RecallEngine:
    def __init__(self, by_level):
        self.by_level = by_level

    def recall(self, query, topic_id, level, max_tokens=4000, owner_id=None):
        return self.by_level.get(level, []), 0


def _memory(memory_id: int, content: str) -> Memory:
    return Memory(
        id=memory_id,
        topic_id=1,
        memory_type=MemoryType.EPISODE,
        content=content,
        importance=0.8,
        confidence=0.9,
    )


def test_same_memory_id_is_kept_once_across_levels() -> None:
    from artificial_memory.core.models import RecallLevel

    m1 = _memory(1, "The release is September 30.")
    m2 = _memory(2, "The beta needs two weeks.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [m1],
            RecallLevel.LONG_TERM_SUMMARY: [m1, m2],
            RecallLevel.EPISODE: [m2],
            RecallLevel.LIGHT_COMPRESSION: [m1, m2],
        }
    )
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("release", 1, 8000, None)

    assert [part.memory_id for part in parts] == [1, 2]


def test_identical_content_from_different_ids_is_kept_once() -> None:
    from artificial_memory.core.models import RecallLevel

    raw = _memory(10, "The release is September 30.")
    # Same text, different record: a duplicate for context purposes.
    semantic = _memory(11, "The   release is September 30.  ")
    other = _memory(12, "The beta needs two weeks.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [],
            RecallLevel.LONG_TERM_SUMMARY: [semantic],
            RecallLevel.EPISODE: [raw, other],
            RecallLevel.LIGHT_COMPRESSION: [semantic, other],
        }
    )
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("release", 1, 8000, None)

    assert len(parts) == 2
    assert {" ".join(part.content.split()) for part in parts} == {
        "The release is September 30.",
        "The beta needs two weeks.",
    }
    assert sorted(part.memory_id for part in parts) == [11, 12]


def test_paraphrase_of_a_fact_is_kept_once_across_levels() -> None:
    from artificial_memory.core.models import RecallLevel

    # SEMANTIC compresses "The user lives in Kyoto, Japan." to a shorter form.
    semantic = _memory(20, "User lives in Kyoto.")
    raw = _memory(21, "The user lives in Kyoto, Japan.")
    other = _memory(22, "The beta needs two weeks.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [],
            RecallLevel.LONG_TERM_SUMMARY: [semantic],
            RecallLevel.EPISODE: [raw, other],
            RecallLevel.LIGHT_COMPRESSION: [semantic],
        }
    )
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("where", 1, 8000, None)

    # The first (higher-resolution) candidate wins; the paraphrase is dropped.
    assert [part.memory_id for part in parts] == [20, 22]


def test_same_sentence_shape_with_different_facts_is_not_merged() -> None:
    from artificial_memory.core.models import RecallLevel

    kyoto = _memory(30, "Alice lives in Kyoto.")
    osaka = _memory(31, "Alice lives in Osaka.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [kyoto],
            RecallLevel.LONG_TERM_SUMMARY: [osaka],
            RecallLevel.EPISODE: [],
            RecallLevel.LIGHT_COMPRESSION: [],
        }
    )
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("where", 1, 8000, None)

    assert sorted(part.memory_id for part in parts) == [30, 31]


def test_templated_facts_with_different_entities_are_not_merged() -> None:
    from artificial_memory.core.models import RecallLevel

    # Only the project id differs. A character-similarity matcher merges these;
    # the token-overlap rule must not, because they are 40 distinct facts.
    first = _memory(50, "For project rush0, the sprint plan was settled on.")
    second = _memory(51, "For project rush1, the sprint plan was settled on.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [first, second],
            RecallLevel.LONG_TERM_SUMMARY: [],
            RecallLevel.EPISODE: [],
            RecallLevel.LIGHT_COMPRESSION: [],
        }
    )
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("sprint", 1, 8000, None)

    assert sorted(part.memory_id for part in parts) == [50, 51]


def test_materially_longer_candidate_is_not_treated_as_a_duplicate() -> None:
    from artificial_memory.core.models import RecallLevel

    short = _memory(40, "The release is September 30.")
    longer = _memory(
        41,
        "The release is September 30 and the beta needs two weeks of QA.",
    )
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [short],
            RecallLevel.LONG_TERM_SUMMARY: [longer],
            RecallLevel.EPISODE: [],
            RecallLevel.LIGHT_COMPRESSION: [],
        }
    )
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("release", 1, 8000, None)

    # Dropping the longer body would lose the QA deadline.
    assert sorted(part.memory_id for part in parts) == [40, 41]


class TestParaphraseHelper:
    def test_exact_and_whitespace_variants_match(self) -> None:
        assert is_paraphrase_duplicate(
            "The release is September 30.",
            "The   release is September 30.  ",
        )

    def test_subset_restatement_matches(self) -> None:
        assert is_paraphrase_duplicate(
            "User lives in Kyoto.",
            "The user lives in Kyoto, Japan.",
        )

    def test_different_entities_do_not_match(self) -> None:
        assert not is_paraphrase_duplicate(
            "Alice lives in Kyoto.",
            "Bob lives in Kyoto.",
        )
        assert not is_paraphrase_duplicate(
            "Alice lives in Kyoto.",
            "Alice lives in Osaka.",
        )

    def test_unrelated_sentences_do_not_match(self) -> None:
        assert not is_paraphrase_duplicate(
            "The release is September 30.",
            "The beta needs two weeks.",
        )

    def test_very_short_content_is_never_merged(self) -> None:
        assert not is_paraphrase_duplicate("Kyoto", "Kyoto, Japan")
        assert not is_paraphrase_duplicate("", "")
        assert not is_paraphrase_duplicate("ok", "okay")


_SEMANTIC_VECTORS = {
    "Alice lives in Kyoto.": [1.0, 0.0],
    "Alice resides in Kyoto.": [0.98, 0.1],
    "Alice lives in Osaka.": [0.0, 1.0],
    "The beta needs two weeks.": [0.0, 1.0],
}


def _semantic_embedding(text: str) -> list[float]:
    return _SEMANTIC_VECTORS[text]


def test_semantic_dedupe_merges_a_lexically_different_paraphrase() -> None:
    from artificial_memory.core.models import RecallLevel

    # Lexical dedupe cannot match lives/resides; the embedding index can.
    first = _memory(60, "Alice lives in Kyoto.")
    paraphrase = _memory(61, "Alice resides in Kyoto.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [first],
            RecallLevel.LONG_TERM_SUMMARY: [paraphrase],
            RecallLevel.EPISODE: [],
            RecallLevel.LIGHT_COMPRESSION: [],
        }
    )
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,
        semantic_dedupe=True,
        embedding_fn=_semantic_embedding,
    )

    parts, _, _ = builder._build_context_parts("where", 1, 8000, None)

    assert [part.memory_id for part in parts] == [60]


def test_semantic_dedupe_is_off_by_default() -> None:
    from artificial_memory.core.models import RecallLevel

    first = _memory(62, "Alice lives in Kyoto.")
    paraphrase = _memory(63, "Alice resides in Kyoto.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [first],
            RecallLevel.LONG_TERM_SUMMARY: [paraphrase],
            RecallLevel.EPISODE: [],
            RecallLevel.LIGHT_COMPRESSION: [],
        }
    )
    builder = EnhancedContextBuilder(store=object(), recall_engine=engine)  # type: ignore[arg-type]

    parts, _, _ = builder._build_context_parts("where", 1, 8000, None)

    assert sorted(part.memory_id for part in parts) == [62, 63]


def test_semantic_dedupe_does_not_merge_unrelated_facts() -> None:
    from artificial_memory.core.models import RecallLevel

    kyoto = _memory(64, "Alice lives in Kyoto.")
    osaka = _memory(65, "Alice lives in Osaka.")
    engine = _RecallEngine(
        {
            RecallLevel.CURRENT_ONLY: [kyoto],
            RecallLevel.LONG_TERM_SUMMARY: [osaka],
            RecallLevel.EPISODE: [],
            RecallLevel.LIGHT_COMPRESSION: [],
        }
    )
    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=engine,
        semantic_dedupe=True,
        embedding_fn=_semantic_embedding,
    )

    parts, _, _ = builder._build_context_parts("where", 1, 8000, None)

    assert sorted(part.memory_id for part in parts) == [64, 65]


def test_semantic_dedupe_falls_back_when_sentence_transformers_is_absent(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "artificial_memory.context.builder.importlib.util.find_spec",
        lambda name: None,
    )

    builder = EnhancedContextBuilder(
        store=object(),  # type: ignore[arg-type]
        recall_engine=_RecallEngine({}),
        semantic_dedupe=True,
    )

    assert builder.semantic_dedupe is False


class TestSemanticIndex:
    def test_cosine_similarity_handles_zero_vectors(self) -> None:
        assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0

    def test_threshold_must_be_a_probability(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            SemanticDuplicateIndex(_semantic_embedding, threshold=1.5)

    def test_index_caches_and_detects_duplicates(self) -> None:
        index = SemanticDuplicateIndex(_semantic_embedding, threshold=0.9)
        assert not index.is_duplicate("Alice lives in Kyoto.")
        index.add("Alice lives in Kyoto.")
        assert index.is_duplicate("Alice resides in Kyoto.")
        assert not index.is_duplicate("Alice lives in Osaka.")
