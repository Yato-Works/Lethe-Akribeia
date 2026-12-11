"""Unit tests for token counting edge cases.

These tests pin the exact formulas of the canonical estimators in
``artificial_memory.core.tokens``. Assertions are exact wherever the formula is
deterministic; the real BPE counter is pinned against known ``cl100k_base``
values rather than only checking ``> 0``.
"""

from __future__ import annotations

import warnings

import pytest

from artificial_memory.core import tokens
from artificial_memory.core.tokens import (
    bpe_tokens,
    estimate_tokens,
    estimate_tokens_en,
    estimate_tokens_raw,
    word_tokens,
    word_tokens_13,
    word_tokens_43,
    word_tokens_floored,
)

ALL_COUNTERS = (
    bpe_tokens,
    estimate_tokens,
    estimate_tokens_raw,
    estimate_tokens_en,
    word_tokens,
    word_tokens_43,
)


class TestBpeTokens:
    """Exact BPE token counts using the cl100k_base encoding."""

    @pytest.fixture(autouse=True)
    def require_bpe_data(self) -> None:
        """Exact-value checks need the optional first-use BPE data cache."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                encoding = tokens._get_encoding()
        except Exception as exc:
            pytest.skip(f"cl100k_base data is unavailable: {exc}")
        if encoding is None:
            pytest.skip("cl100k_base data is unavailable; fallback has separate tests")

    def test_empty_string(self) -> None:
        assert bpe_tokens("") == 0

    def test_simple_word(self) -> None:
        assert bpe_tokens("hello") == 1

    def test_japanese_character(self) -> None:
        assert bpe_tokens("あ") == 1

    def test_punctuation_is_counted(self) -> None:
        assert bpe_tokens("Hello, world!") == 4

    def test_long_text(self) -> None:
        text = "This is a test sentence with some words in it."
        assert bpe_tokens(text) == 11


class TestEstimateTokens:
    """Japanese-calibrated ``max(1, len(text) // 3)`` estimates."""

    def test_single_character_is_floored_to_one(self) -> None:
        assert estimate_tokens("あ") == 1

    def test_five_characters_still_floor_to_one(self) -> None:
        # 5 // 3 == 1
        assert estimate_tokens("あいうえお") == 1

    def test_six_characters_are_two(self) -> None:
        # 6 // 3 == 2
        assert estimate_tokens("あいうえおか") == 2

    def test_empty_string_still_returns_the_floor(self) -> None:
        # The documented contract is max(1, len // 3), so "" is 1, not 0.
        assert estimate_tokens("") == 1


class TestEstimateTokensRaw:
    """Raw ``len(text) // 3`` estimates without the floor."""

    def test_empty_string(self) -> None:
        assert estimate_tokens_raw("") == 0

    def test_two_characters_round_down_to_zero(self) -> None:
        assert estimate_tokens_raw("hi") == 0

    def test_three_characters_are_one(self) -> None:
        assert estimate_tokens_raw("abc") == 1

    def test_medium_text(self) -> None:
        assert estimate_tokens_raw("hello world") == 3


class TestEstimateTokensEn:
    """English-calibrated ``len(text) // 4`` estimates."""

    def test_empty_string(self) -> None:
        assert estimate_tokens_en("") == 0

    def test_three_characters_round_down_to_zero(self) -> None:
        assert estimate_tokens_en("abc") == 0

    def test_four_characters_are_one(self) -> None:
        assert estimate_tokens_en("abcd") == 1

    def test_english_text(self) -> None:
        text = "Hello world this is a test"  # 26 chars
        assert estimate_tokens_en(text) == 6


class TestWordTokens:
    """Whitespace-word counts."""

    def test_basic_text(self) -> None:
        assert word_tokens("Hello world this is a test") == 6

    def test_empty_string(self) -> None:
        assert word_tokens("") == 0

    def test_multiple_spaces(self) -> None:
        assert word_tokens("Hello    world") == 2

    def test_tabs_and_newlines_are_separators(self) -> None:
        assert word_tokens("Hello\tworld\nagain") == 3

    def test_leading_and_trailing_whitespace_is_ignored(self) -> None:
        assert word_tokens("  Hello world  ") == 2


class TestWordTokensFloored:
    """``max(floor, len(text.split()) * 4 // 3)``."""

    def test_below_floor(self) -> None:
        # 2 * 4 // 3 == 2, floor=10 wins.
        assert word_tokens_floored("hi", floor=10) == 10

    def test_above_floor(self) -> None:
        # 7 * 4 // 3 == 9, which is above floor=5.
        assert word_tokens_floored("Hello world this is a test sentence", floor=5) == 9

    def test_floor_zero_is_allowed(self) -> None:
        assert word_tokens_floored("Hello world", floor=0) == 2

    def test_empty_text_returns_the_floor(self) -> None:
        assert word_tokens_floored("", floor=3) == 3

    def test_negative_floor_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="floor must be non-negative"):
            word_tokens_floored("hello", floor=-1)


class TestWordTokens43:
    """``len(text.split()) * 4 // 3``."""

    def test_two_words(self) -> None:
        assert word_tokens_43("Hello world") == 2

    def test_four_words(self) -> None:
        # 4 * 4 // 3 == 5
        assert word_tokens_43("one two three four") == 5

    def test_empty(self) -> None:
        assert word_tokens_43("") == 0


class TestWordTokens13:
    """``int(len(text.split()) * 1.3) + overhead``."""

    def test_without_overhead(self) -> None:
        assert word_tokens_13("Hello world") == 2

    def test_with_overhead(self) -> None:
        assert word_tokens_13("Hello world", overhead=5) == 7

    def test_zero_overhead_is_allowed(self) -> None:
        assert word_tokens_13("Hello world", overhead=0) == 2

    def test_empty(self) -> None:
        assert word_tokens_13("") == 0

    def test_negative_overhead_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="overhead must be non-negative"):
            word_tokens_13("hello", overhead=-1)


class TestTypeValidation:
    """Every public counter rejects non-string input instead of coercing it."""

    @pytest.mark.parametrize("counter", ALL_COUNTERS)
    @pytest.mark.parametrize("bad_value", [None, 123, b"bytes"])
    def test_non_string_input_raises_type_error(self, counter, bad_value) -> None:
        with pytest.raises(TypeError):
            counter(bad_value)

    @pytest.mark.parametrize("bad_value", [None, 123, b"bytes"])
    def test_floored_counter_rejects_non_string(self, bad_value) -> None:
        with pytest.raises(TypeError):
            word_tokens_floored(bad_value)

    @pytest.mark.parametrize("bad_value", [None, 123, b"bytes"])
    def test_overhead_counter_rejects_non_string(self, bad_value) -> None:
        with pytest.raises(TypeError):
            word_tokens_13(bad_value)
