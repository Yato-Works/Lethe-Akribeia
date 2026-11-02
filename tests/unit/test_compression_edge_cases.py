"""Unit tests for compression edge cases."""
from __future__ import annotations

import pytest

from artificial_memory.compression.compressor import RuleBasedCompressor
from artificial_memory.compression.markers import (
    detect_language,
    has_decision,
    has_important,
    has_reason,
    labels_for,
)


class TestCompressorEdgeCases:
    def test_empty_text(self) -> None:
        compressor = RuleBasedCompressor()
        result, meta = compressor.compress_semantic("", {})
        assert result == ""
        assert meta["compression_ratio"] == 1.0

    def test_whitespace_only(self) -> None:
        compressor = RuleBasedCompressor()
        result, meta = compressor.compress_semantic("   \n\t  ", {})
        assert isinstance(result, str)


class TestMarkerEdgeCases:
    def test_detect_language_mixed(self) -> None:
        assert detect_language("Hello world") == "en"
        assert detect_language("こんにちは") == "ja"
        assert detect_language("12345") == "en"

    def test_has_decision_boundary_cases(self) -> None:
        # Clear decision markers fire
        assert has_decision("We decided to ship.")
        assert has_decision("Let's adopt option B.")
        # "Undecided" in "undecided" should NOT fire (word boundary check)
        assert not has_decision("The question is still undecided.")
        # Known limit: negation is not modelled, so "chosen" still fires
        assert has_decision("Nothing has been chosen yet.")
        # Positive decision statement fires
        assert has_decision("We made a decision yesterday.")

    def test_has_reason_boundary_cases(self) -> None:
        assert has_reason("Because it was raining.")
        assert not has_reason("The cat sat on the mat.")
        # "reason" as a standalone word fires the reason marker

    def test_has_important_boundary_cases(self) -> None:
        assert has_important("This is a critical system failure.")
        assert not has_important("I had eggs for breakfast.")
        assert has_important("予算は重要です。")

    def test_labels_for(self) -> None:
        content = "We decided to target September 30."
        labels = labels_for(content)
        assert isinstance(labels, dict)
        assert len(labels) > 0


class TestCompressionBilingualParity:
    def test_english_decision_markers_present(self) -> None:
        assert has_decision("We decided to target September 30.")
        assert has_decision("Let's adopt option B.")

    def test_japanese_decision_markers_unchanged(self) -> None:
        assert has_decision("9月30日にリリースすることを決めた。")
        assert has_decision("案Bを採用する。")

    def test_english_reason_markers_present(self) -> None:
        assert has_reason("Because the beta needs two weeks of soak time.")
        assert has_reason("The reason is future extensibility.")

    def test_japanese_reason_markers_unchanged(self) -> None:
        assert has_reason("なぜなら検証に2週間必要だからだ。")

    def test_semantic_compression_english_labels(self) -> None:
        content = (
            "We decided to target September 30 for the release. "
            "Because the beta needs two weeks of soak time. "
            "The budget is 30 dollars per run."
        )
        compressor = RuleBasedCompressor()
        compressed, meta = compressor.compress_semantic(content, {})
        assert "**Decisions:**" in compressed
        assert "**Reasons:**" in compressed
        assert "**Key points:**" in compressed
        assert meta["decisions_found"] == 1
        assert meta["reasons_found"] == 1

    def test_semantic_compression_japanese_labels(self) -> None:
        content = (
            "リリースは9月30日に決定した。\n"
            "なぜならベータ版に2週間の検証が必要だからだ。\n"
            "予算は1回30ドル。\n"
        )
        compressor = RuleBasedCompressor()
        compressed, meta = compressor.compress_semantic(content, {})
        assert "**決定事項:**" in compressed
        assert "**理由:**" in compressed
        assert meta["decisions_found"] == 1
        assert meta["reasons_found"] == 1


class TestLightCompressionEdgeCases:
    def test_only_fillers(self) -> None:
        compressor = RuleBasedCompressor()
        compressed, _ = compressor.compress_light("um um um", {})
        lowered = compressed.lower()
        assert "um" not in lowered

    def test_mixed_fillers_and_content(self) -> None:
        compressor = RuleBasedCompressor()
        compressed, _ = compressor.compress_light(
            "Um, we decided to ship. You know, it is fine.", {}
        )
        lowered = compressed.lower()
        assert "um" not in lowered
        assert "you know" not in lowered
        assert "decided to ship" in lowered


class TestCompressionDeterminism:
    def test_same_input_same_output(self) -> None:
        compressor = RuleBasedCompressor()
        content = "We decided to target September 30 because the beta needs two weeks of soak time."
        
        result1, meta1 = compressor.compress_semantic(content, {})
        result2, meta2 = compressor.compress_semantic(content, {})
        
        assert result1 == result2
        assert meta1 == meta2

    def test_different_input_different_output(self) -> None:
        compressor = RuleBasedCompressor()
        
        result1, _ = compressor.compress_semantic("We decided to ship.", {})
        result2, _ = compressor.compress_semantic("We decided to launch.", {})
        
        assert result1 != result2

    def test_japanese_only_no_english(self) -> None:
        compressor = RuleBasedCompressor()
        compressed, _ = compressor.compress_light(
            "金曜日にリリースすると決定した。", {}
        )
        assert isinstance(compressed, str)
