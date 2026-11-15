"""Fixed LLM Adapter for the Memory Arena (Phase 8.2).

Per Benchmark_Plan.txt §5 "Fixed LLM Configuration" (Spec Freeze):

- One thin shared layer; ALL five Controlled players answer through the same
  instance with the same model / generation settings, so that measured
  differences are memory / retrieval strategy differences, never LLM
  differences.
- Generation signature is ``answer(question_text, context)`` ONLY. Ground
  truth and other question metadata can never reach the prompt by design
  (Leakage Boundary).
- The frozen configuration (model, temperature, seed, prompts, max tokens)
  is hashed into ``config_sha256`` / ``prompt_sha256`` for the run manifest.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

# ==================== Frozen configuration (Spec Freeze) ====================

FROZEN_BASE_URL = "http://localhost:11434"
# Frozen reader: the local Qwen2.5 7B instruct model, Ollama, $0, no API.
# History of this constant, because the comments used to lie about it:
#   * phi4-mini:latest was the original arena reader (Benchmark_Plan.txt §5); it
#     answers in 3 completion tokens, which is what made 3,000+ calls with
#     forbidden-term scoring practical.
#   * qwen2.5:7b-instruct replaced it for the LoCoMo/LongMemEval suites: the
#     operator runs a local-only, $0 setup and prefers one reader across suites
#     over the smallest/fastest model.  qwen3:4b was rejected because it ignores
#     `think: false` and emits 300-500 reasoning tokens per call (~26 s).
#   * qwen2.5-coder:7b produced the published AM_APEX_SCORECARD.md numbers; those
#     artefacts stay valid because every one of them records its own `model`.
# This constant is the single source of truth: `benchmark_config/apex_config.yaml`
# must agree with it, and tests/test_phase8_leakage.py fails CI if they drift.
FROZEN_MODEL = "qwen2.5:7b-instruct"
FROZEN_TEMPERATURE = 0.0
FROZEN_SEED = 42
FROZEN_ANSWER_MAX_TOKENS = 256
FROZEN_EXTRACTION_MAX_TOKENS = 256

# The reader is a non-thinking model; the Ollama `think` flag is NOT sent
# (some Ollama versions reject it for non-thinking models).
FROZEN_THINK: bool | None = None

ABSTENTION_TEXT = "I don't know."

# Official-protocol abstention surface for the LoCoMo arena.
#
# The pinned official harness (third_party/benchmarks/locomo/task_eval/evaluation.py)
# credits a category-5 (adversarial) question ONLY when the prediction literally
# contains "no information available" or "not mentioned"; every other refusal
# wording ("I don't know.", "No", "None") scores 0 even though the memory system
# behaved correctly.  Measured offline on the directives_v4 run (1986 Q,
# scripts/ab_official_abstention.py): aligning the surface moves the official F1
# from 47.69% to 50.16% (+2.47pp) with zero change to AM's dev matcher.
#
# Keep ABSTENTION_TEXT itself untouched so already-published arenas (e.g.
# LongMemEval) keep their frozen prompt hash and stay comparable.
OFFICIAL_ABSTENTION_TEXT = "No information available (not mentioned in the conversation)."

OFFICIAL_ABSTENTION_MARKERS = ("no information available", "not mentioned")

FROZEN_ANSWER_SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided conversation context.\n"
    "Rules:\n"
    "- Reply with the final answer only. Never show your reasoning, thinking"
    " steps, or any preamble.\n"
    f"- If the context does not contain the answer, reply exactly: {ABSTENTION_TEXT}\n"
    "- Never invent information that is not in the context.\n"
    "- Answer in English with one or two short sentences.\n"
)

FROZEN_ANSWER_USER_TEMPLATE = (
    "Conversation context:\n"
    "{context}\n"
    "\n"
    "Question: {question_text}\n"
    "Answer:\n"
)

# Benchmark-only answer-side overlay (Phase 4 / M19), appended AFTER the frozen
# rules and never replacing them, so an instruction-free call is still
# bit-for-bit the frozen prompt.  One sentence, category-agnostic: it names the
# obligation the reflection wall is missing (``V4_PROGRAM.md`` 4.26 diagnosed
# "name the recurring pattern at the abstraction level") without naming any
# category, any trait word, or any question shape.  It must stay free of the
# arena's gold marker vocabulary, or the arm would be reading the scorer.
ANSWER_COMPOSITION_INSTRUCTION = (
    "When several context lines bear on the question, answer with the "
    "conclusion they jointly support rather than with one line's detail."
)

# Mem0-style single-pass ADD-only extraction prompt (write-side, frozen).
FROZEN_EXTRACTION_SYSTEM_PROMPT = (
    "You extract durable long-term memories from a conversation exchange.\n"
    "Rules:\n"
    "- Output one memory per line, as a short self-contained factual sentence.\n"
    "- Only state facts explicitly present in the conversation.\n"
    "- Do not merge, rephrase, rank, or annotate. One fact, one line.\n"
    "- If nothing is worth remembering, output nothing.\n"
    "- Reply with the extracted lines only. Never show your reasoning.\n"
)

FROZEN_EXTRACTION_USER_TEMPLATE = (
    "Conversation exchange:\n"
    "{exchange}\n"
    "\n"
    "Extracted memories:\n"
)


def sha256_of(text: str) -> str:
    """Stable hash for config / prompt freeze recording."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


FROZEN_PROMPT_HASHES = {
    "answer_system_prompt_sha256": sha256_of(FROZEN_ANSWER_SYSTEM_PROMPT),
    "answer_user_template_sha256": sha256_of(FROZEN_ANSWER_USER_TEMPLATE),
    "extraction_system_prompt_sha256": sha256_of(FROZEN_EXTRACTION_SYSTEM_PROMPT),
    "extraction_user_template_sha256": sha256_of(FROZEN_EXTRACTION_USER_TEMPLATE),
}

# The overlay is NOT part of the frozen set above: a run that uses it must
# record this hash alongside the frozen ones, so an instruction-arm artifact is
# never mistaken for a frozen-prompt run.
ANSWER_COMPOSITION_SHA256 = sha256_of(ANSWER_COMPOSITION_INSTRUCTION)


def frozen_config_sha256() -> str:
    """Hash of the whole frozen LLM configuration (for the manifest)."""
    canonical = json.dumps(
        {
            "base_url": FROZEN_BASE_URL,
            "model": FROZEN_MODEL,
            "temperature": FROZEN_TEMPERATURE,
            "seed": FROZEN_SEED,
            "answer_max_tokens": FROZEN_ANSWER_MAX_TOKENS,
            "extraction_max_tokens": FROZEN_EXTRACTION_MAX_TOKENS,
            "think": FROZEN_THINK,
            "prompts": FROZEN_PROMPT_HASHES,
        },
        sort_keys=True,
    )
    return sha256_of(canonical)


# ==================== Results ====================

@dataclass
class LLMAnswer:
    """Result of one frozen-config LLM call."""
    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # Full prompt payload, recorded for traces / leakage assertions.
    messages: list[dict[str, str]] = field(default_factory=list)
    raw_response: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "messages": self.messages,
        }

# ==================== Adapter ====================

class OllamaAnswerer:
    """The single frozen LLM adapter shared by all Controlled players.

    Two call shapes, both with the frozen configuration:

    - ``answer(question_text, context)`` — read-side answer generation.
      The signature intentionally accepts only the question TEXT and the
      retrieved context; a question object (which carries ground truth)
      cannot be passed by accident.
    - ``extract(exchange_text)`` — write-side single-pass memory extraction
      (e.g. Mem0-style ADD-only ingestion). Token usage is reported back so
      players can record mandatory write-side cost.
    """

    def __init__(
        self,
        base_url: str = FROZEN_BASE_URL,
        model: str = FROZEN_MODEL,
        timeout_seconds: float = 600.0,
        answer_adapter: Any | None = None,
        num_ctx: int | None = None,
        think: bool | None = None,
    ):
        # Spec Freeze: model / temperature / seed / max tokens are constants
        # above and are NOT constructor-overridable.
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=timeout_seconds)
        # Optional benchmark-only post-processing of the raw model text.  Left at
        # ``None`` in production so the frozen protocol is bit-for-bit unchanged.
        self.answer_adapter = answer_adapter
        # A/B-only context window cap.  ``None`` (production) leaves Ollama's own
        # default untouched.  Needed because large-tag models (e.g. 7B on an 8 GB
        # RTX 3050) request a 32K KV cache by default and the server answers
        # HTTP 500 once VRAM is exhausted, which silently kills a full run.
        self.num_ctx = num_ctx
        # Benchmark-only thinking knob (``num_ctx`` precedent): ``None`` keeps
        # the frozen behaviour (``think`` omitted unless FROZEN_THINK is set);
        # ``False`` forces non-thinking models/paths to answer within the
        # frozen num_predict budget (qwen3-family otherwise burns it all on
        # reasoning and returns an empty ``content``).
        self.think = think
        self.max_tokens: int | None = None
        self.stop: list[str] | None = None
        # M19 answer-side overlay (benchmark-only).  ``None`` keeps the frozen
        # prompt byte-identical; set by a measurement arm, never by production
        # code.  It is an attribute rather than a parameter so ``answer`` keeps
        # its two-argument leak boundary.
        self.instruction: str | None = None

    # ---------- prompt construction (frozen) ----------

    def build_answer_messages(
        self, question_text: str, context: str
    ) -> list[dict[str, str]]:
        system_prompt = FROZEN_ANSWER_SYSTEM_PROMPT
        if self.instruction:
            # Appended, never substituted: the frozen rules (including the
            # abstention contract) stay verbatim and in front, so the overlay
            # cannot relax them, and an instruction-free call is byte-identical
            # to the frozen prompt.
            system_prompt = f"{system_prompt}{self.instruction.strip()}\n"
        user_content = FROZEN_ANSWER_USER_TEMPLATE.format(
            context=context, question_text=question_text
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def build_extraction_messages(self, exchange_text: str) -> list[dict[str, str]]:
        user_content = FROZEN_EXTRACTION_USER_TEMPLATE.format(exchange=exchange_text)
        return [
            {"role": "system", "content": FROZEN_EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    # ---------- frozen generation call ----------

    def _chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        stop: list[str] | None = None,
    ) -> LLMAnswer:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": FROZEN_TEMPERATURE,
                "seed": FROZEN_SEED,
                "num_predict": max_tokens,
            },
        }
        if stop:
            payload["options"]["stop"] = stop
        think = self.think if self.think is not None else FROZEN_THINK
        if think is not None:
            payload["think"] = think
        if self.num_ctx is not None:
            payload["options"]["num_ctx"] = self.num_ctx
        start = time.perf_counter()
        response = self._client.post(f"{self.base_url}/api/chat", json=payload)
        latency_ms = (time.perf_counter() - start) * 1000
        response.raise_for_status()
        data = response.json()
        text = data.get("message", {}).get("content", "")
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        return LLMAnswer(
            text=text.strip(),
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            messages=messages,
            raw_response=data,
        )

    # ---------- public API (Leakage Boundary by signature) ----------

    def answer(
        self,
        question_text: str,
        context: str,
    ) -> LLMAnswer:
        """Generate the final answer from retrieved context ONLY.

        The signature is the leak boundary (see
        ``tests/unit/test_no_label_leak.py``) and stays exactly
        ``(question_text, context)``.  The M19 answer-side overlay rides the
        ``instruction`` ATTRIBUTE, next to ``max_tokens``/``stop``, for the same
        reason those are attributes: benchmark-only knobs must not widen the
        reader's input surface.
        """
        messages = self.build_answer_messages(question_text, context)
        effective_max = self.max_tokens if self.max_tokens is not None else FROZEN_ANSWER_MAX_TOKENS
        return self._chat(messages, effective_max, stop=self.stop)

    def extract(self, exchange_text: str) -> LLMAnswer:
        """Single-pass write-side memory extraction (frozen prompt)."""
        messages = self.build_extraction_messages(exchange_text)
        return self._chat(messages, FROZEN_EXTRACTION_MAX_TOKENS)

    def close(self) -> None:
        self._client.close()


__all__ = [
    "ABSTENTION_TEXT",
    "ANSWER_COMPOSITION_INSTRUCTION",
    "ANSWER_COMPOSITION_SHA256",
    "FROZEN_ANSWER_MAX_TOKENS",
    "FROZEN_ANSWER_SYSTEM_PROMPT",
    "FROZEN_ANSWER_USER_TEMPLATE",
    "FROZEN_BASE_URL",
    "FROZEN_EXTRACTION_MAX_TOKENS",
    "FROZEN_EXTRACTION_SYSTEM_PROMPT",
    "FROZEN_EXTRACTION_USER_TEMPLATE",
    "FROZEN_MODEL",
    "FROZEN_PROMPT_HASHES",
    "FROZEN_SEED",
    "FROZEN_TEMPERATURE",
    "FROZEN_THINK",
    "LLMAnswer",
    "OllamaAnswerer",
    "frozen_config_sha256",
    "sha256_of",
]
