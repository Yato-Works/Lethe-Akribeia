"""Artificial Memory / Context Runtime Package.

Model and interface exports are resolved lazily via PEP 562 so importing any
submodule (for example ``artificial_memory.cli.main``) does not build the
model/interface graph up front. ``from artificial_memory import Project`` and
``from artificial_memory import *`` keep working unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.3.3"
__author__ = "Artificial Memory Project"

if TYPE_CHECKING:
    from artificial_memory.core.interfaces import (
        Compressor,
        ContextBuilder,
        ContextIRCompiler,
        MemoryCompiler,
        MemoryStore,
        RecallEngine,
        TopicClassifier,
    )
    from artificial_memory.core.models import (
        Association,
        AssociationType,
        CompressionEvent,
        CompressionMethod,
        ContextIRRecord,
        Conversation,
        ConversationStatus,
        Decision,
        IRType,
        Memory,
        MemoryStatus,
        MemoryType,
        MemoryVersion,
        Message,
        MessageRole,
        Project,
        RecallEvent,
        RecallLevel,
        ResolutionLevel,
        TokenUsage,
        Topic,
    )

__all__ = [
    # Models
    "Project", "Topic", "Conversation", "Message", "Memory",
    "MemoryVersion", "Decision", "Association", "RecallEvent",
    "CompressionEvent", "ContextIRRecord", "TokenUsage",
    # Enums
    "MemoryType", "MemoryStatus", "ResolutionLevel", "RecallLevel",
    "AssociationType", "ConversationStatus", "MessageRole", "IRType",
    "CompressionMethod",
    # Interfaces
    "MemoryStore", "TopicClassifier", "Compressor", "RecallEngine",
    "ContextBuilder", "MemoryCompiler", "ContextIRCompiler",
]

_LAZY_EXPORTS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    """Resolve model/interface exports on first use (PEP 562)."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from artificial_memory.core import interfaces, models

    source = models if hasattr(models, name) else interfaces
    value = getattr(source, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS)
