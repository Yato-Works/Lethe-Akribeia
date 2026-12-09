"""Offline-safety tests for the canonical token counter.

`tiktoken` downloads its BPE ranks on first use. A fresh machine without
network access used to fail inside ``ConversationLogger.__init__`` (and two
other constructors) before any memory was touched. These tests pin the lazy
initialisation and the documented fallback so that failure mode cannot come
back silently.
"""

from __future__ import annotations

import warnings

import pytest

from artificial_memory.core import tokens

pytestmark = pytest.mark.offline


def _reset_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokens, "_encoding", None)
    monkeypatch.setattr(tokens, "_encoding_unavailable", False)


def _fail_get_encoding(*args: object, **kwargs: object) -> None:
    raise RuntimeError("offline: BPE data unavailable")


def test_bpe_tokens_falls_back_without_tiktoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reset_tokens(monkeypatch)
    monkeypatch.setattr("tiktoken.get_encoding", _fail_get_encoding)

    with pytest.warns(RuntimeWarning, match="falling back"):
        assert tokens.bpe_tokens("abcdefgh") == 2

    # The failure is cached: the next call must not warn or retry.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert tokens.bpe_tokens("abcdefghijkl") == 3
    assert caught == []


def test_empty_text_never_touches_the_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reset_tokens(monkeypatch)
    monkeypatch.setattr("tiktoken.get_encoding", _fail_get_encoding)

    assert tokens.bpe_tokens("") == 0


def test_strict_mode_restores_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_tokens(monkeypatch)
    monkeypatch.setenv("LETHE_STRICT_TOKENS", "1")
    monkeypatch.setattr("tiktoken.get_encoding", _fail_get_encoding)

    with pytest.raises(RuntimeError, match="offline"):
        tokens.bpe_tokens("hello")


def test_constructors_do_not_initialize_tiktoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing/constructing storage and compression must stay offline-safe."""
    monkeypatch.setattr("tiktoken.get_encoding", _fail_get_encoding)

    from artificial_memory.compression.compressor import RuleBasedCompressor
    from artificial_memory.context.builder import TokenCounter
    from artificial_memory.storage.conversation_logger import ConversationLogger

    ConversationLogger(object())  # type: ignore[arg-type]
    RuleBasedCompressor()
    TokenCounter()
