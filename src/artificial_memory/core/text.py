"""Deterministic, dependency-free text fingerprinting.

The context builder uses these helpers to merge paraphrase duplicates, and the
recall engine uses the same fingerprint for MMR diversity.  Keeping one
definition here avoids two tokenisations drifting apart (and avoids the recall
layer importing the context layer).
"""

from __future__ import annotations

import re

# Words that carry little discriminative content. They are ignored only for the
# paraphrase/diversity overlap test; the original text still reaches the
# context verbatim.
STOPWORDS = frozenset({
    "a", "about", "all", "also", "an", "and", "any", "are", "as", "at", "be",
    "been", "being", "but", "by", "can", "could", "did", "do", "does", "each",
    "every", "for", "from", "had", "has", "have", "he", "her", "here", "him",
    "his", "i", "if", "in", "into", "is", "it", "its", "just", "may", "me",
    "might", "more", "most", "not", "of", "on", "or", "other", "our", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "to", "very", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
})

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def content_fingerprint(text: str) -> frozenset[str]:
    """Return the discriminative token set used for overlap matching.

    Punctuation and stopwords are dropped. Japanese text becomes character
    runs, which is enough to detect near-identical restatements without a
    morphological analyzer.
    """
    words = _WORD_RE.findall(text.lower())
    return frozenset(
        word for word in words if len(word) > 1 and word not in STOPWORDS
    )


def fingerprints_are_paraphrases(
    left: frozenset[str],
    right: frozenset[str],
) -> bool:
    if len(left) < 2 or len(right) < 2:
        return False

    smaller, larger = sorted((len(left), len(right)))
    # A much longer candidate may carry additional facts. Keeping both is the
    # safe default: this pass only merges restatements of comparable size.
    if smaller / larger < 0.7:
        return False

    intersection = len(left & right)
    containment = intersection / smaller
    jaccard = intersection / len(left | right)
    return containment >= 0.9 or jaccard >= 0.85
