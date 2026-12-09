"""Runtime package with lazy facade exports.

``RuntimeConfig`` is lightweight, so it is imported eagerly for config-only
callers. The facade (and its result types) is loaded on first attribute access
via PEP 562, keeping the engine graph out of ``import artificial_memory.runtime``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from artificial_memory.runtime.config import RuntimeConfig

if TYPE_CHECKING:
    from typing import Any

    from artificial_memory.runtime.facade import (
        ArtificialMemoryRuntime,
        ChatResult,
        MemoryInspection,
        RecallExplanation,
        RecallResult,
        TimelineResult,
        create_runtime,
    )

__all__ = [
    "ArtificialMemoryRuntime",
    "RuntimeConfig",
    "ChatResult",
    "RecallResult",
    "TimelineResult",
    "RecallExplanation",
    "MemoryInspection",
    "create_runtime",
]

_LAZY_EXPORTS = frozenset(__all__) - {"RuntimeConfig"}


def __getattr__(name: str) -> Any:
    """Resolve facade exports on first use (PEP 562)."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from artificial_memory.runtime import facade

    value = getattr(facade, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_EXPORTS)
