"""Canonical token counting & estimation utilities.

Every token/cost estimate in the runtime path must be a named function from
this module. Inline re-implementations (`len(text) // 3`,
`len(text.split()) * 4 // 3`, ...) are banned — grep for them in the
hygiene tests.

The module preserves the exact formulas of each historically shipped
estimate class (byte-equivalent), grouped and annotated:

``bpe``
    Real BPE counting (tiktoken ``cl100k_base``). Used for persisted usage
    metrics and context budgets.

``cjk``
    Char-based estimate calibrated for Japanese text
    (``1 token ≈ 3 chars``). Used by recall-side budget cuts.

``en4``
    Char-based estimate for English text (``1 token ≈ 4 chars``). Used by
    provider fallbacks and packers.

``words``
    Whitespace-word based estimates historically tuned per compiler
    generation. Variants differ in multiplier / overhead / floor.

No function here changes observable values relative to the formulas each
call site previously used; the module exists so the semantics live in ONE
auditable place.
"""

from __future__ import annotations

import os
import threading
import warnings
from typing import Any

# ---------------------------------------------------------------------------
# bpe — real BPE token counts (cl100k_base)
# ---------------------------------------------------------------------------

_LOCK = threading.Lock()
_encoding = None
_encoding_unavailable = False


def _strict_tokens() -> bool:
    """Whether tokenization failures should raise instead of fall back."""
    return os.environ.get("LETHE_STRICT_TOKENS", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _get_encoding() -> Any:
    """Return the cached cl100k_base encoding, or ``None`` if unavailable.

    ``tiktoken`` normally downloads the BPE ranks on first use. In an offline
    environment that download fails, and the old eager construction in
    ``ConversationLogger`` / ``RuleBasedCompressor`` / ``TokenCounter`` turned
    an unrelated test or CLI start into a hard failure. The encoding is now
    lazy here and the failure is cached, so the runtime keeps working with a
    documented deterministic estimate (``len(text) // 4``).

    Set ``LETHE_STRICT_TOKENS=1`` to restore fail-fast behaviour when exact
    counts are required (for example in a benchmark harness).
    """
    global _encoding, _encoding_unavailable
    enc = _encoding
    if enc is not None:
        return enc
    if _encoding_unavailable:
        return None
    with _LOCK:
        if _encoding is not None:
            return _encoding
        if _encoding_unavailable:
            return None
        try:
            import tiktoken

            _encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            if _strict_tokens():
                raise
            _encoding_unavailable = True
            warnings.warn(
                "tiktoken cl100k_base is unavailable (offline first run or "
                "missing BPE data); falling back to the deterministic "
                "len(text)//4 estimate. Set LETHE_STRICT_TOKENS=1 to fail "
                "instead.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        return _encoding


def get_encoding(encoding_name: str) -> Any:
    """Return a named tiktoken encoding, imported lazily.

    Use this instead of a module-level ``import tiktoken`` so merely importing
    a storage or context module does not touch the tokenizer data.
    """
    import tiktoken

    return tiktoken.get_encoding(encoding_name)


def bpe_tokens(text: str) -> int:
    """Exact BPE token count (cl100k_base).

    Args:
        text: The text to count tokens for

    Returns:
        Number of BPE tokens

    Raises:
        TypeError: If text is not a string
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    if not text:
        return 0
    enc = _get_encoding()
    if enc is None:
        # Offline fallback: same shape as ``estimate_tokens_en`` but never 0
        # for non-empty text, so persisted usage counters stay monotonic.
        return max(1, len(text) // 4)
    return len(enc.encode(text))


# ---------------------------------------------------------------------------
# cjk — char/3 estimates used by recall-side budgets
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Japanese-calibrated char estimate: ``max(1, len(text) // 3)``.

    Args:
        text: The text to estimate tokens for

    Returns:
        Estimated number of tokens (always at least 1)

    Raises:
        TypeError: If text is not a string
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    return max(1, len(text) // 3)


def estimate_tokens_raw(text: str) -> int:
    """Same as :func:`estimate_tokens` but without the floor (may return 0).

    Args:
        text: The text to estimate tokens for

    Returns:
        Raw char/3 estimate (may be 0 for short strings)

    Raises:
        TypeError: If text is not a string
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    return len(text) // 3


# ---------------------------------------------------------------------------
# en4 — char/4 estimates used by provider fallbacks and packers
# ---------------------------------------------------------------------------

def estimate_tokens_en(text: str) -> int:
    """English-calibrated char estimate: ``len(text) // 4``.

    Args:
        text: The text to estimate tokens for

    Returns:
        Estimated number of English tokens

    Raises:
        TypeError: If text is not a string
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    return len(text) // 4


# ---------------------------------------------------------------------------
# words — whitespace-word based estimates (per compiler-generation tuning)
# ---------------------------------------------------------------------------

def word_tokens_floored(text: str, floor: int = 10) -> int:
    """Word estimate ``max(floor, len(text.split()) * 4 // 3)``.

    Args:
        text: The text to estimate tokens for
        floor: Minimum token count (default 10)

    Returns:
        Word-based token count, at least floor

    Raises:
        TypeError: If text is not a string
        ValueError: If floor is negative
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    if floor < 0:
        raise ValueError(f"floor must be non-negative, got {floor}")
    return max(floor, len(text.split()) * 4 // 3)


def word_tokens_43(text: str) -> int:
    """Word estimate ``len(text.split()) * 4 // 3`` (no floor).

    Args:
        text: The text to estimate tokens for

    Returns:
        Word-based token count using 4/3 multiplier

    Raises:
        TypeError: If text is not a string
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    return len(text.split()) * 4 // 3


def word_tokens_13(text: str, overhead: int = 0) -> int:
    """Word estimate ``int(len(text.split()) * 1.3) + overhead``.

    Args:
        text: The text to estimate tokens for
        overhead: Additional tokens to add (default 0)

    Returns:
        Word-based token count with 1.3 multiplier and overhead

    Raises:
        TypeError: If text is not a string
        ValueError: If overhead is negative
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    if overhead < 0:
        raise ValueError(f"overhead must be non-negative, got {overhead}")
    return int(len(text.split()) * 1.3) + overhead


def word_tokens(text: str) -> int:
    """Bare whitespace word count used as a token proxy.

    Args:
        text: The text to count words for

    Returns:
        Number of whitespace-delimited words

    Raises:
        TypeError: If text is not a string
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text)}")
    return len(text.split())
