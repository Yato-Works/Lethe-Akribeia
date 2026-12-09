"""Result dataclasses returned by the runtime facade.

Kept in a separate module so the facade mixins can import the types without
importing ``facade`` itself (which would create a cycle).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from artificial_memory.core.ir import ContextIR, MemoryIR
from artificial_memory.core.models import Conversation, RecallLevel


@dataclass
class ChatResult:
    response: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str
    context_used: bool
    topic_id: int | None
    context_ir: ContextIR | None = None
    deterministic: bool = False
    deterministic_detail: str | None = None
    deterministic_source: str | None = None
    deterministic_confidence: float | None = None


@dataclass
class RecallResult:
    query: str
    level: RecallLevel
    memories_retrieved: int
    tokens: int
    memories: list[MemoryIR]
    context_ir: ContextIR | None = None


@dataclass
class TimelineResult:
    topic: str
    events: list[dict[str, Any]]


@dataclass
class RecallExplanation:
    query: str
    mode: str
    resolution: str
    confidence: float
    memories_retrieved: int
    reasoning: str
    adaptations: list[dict[str, Any]]


@dataclass
class MemoryInspection:
    memory_id: int
    memory_ir: MemoryIR
    provenance_chain: list[MemoryIR]
    source_conversation: Conversation | None
    source_messages: list[Any]
    exact_source_message: Any | None
