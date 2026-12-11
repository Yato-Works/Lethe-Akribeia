<div align="center">

<img src="docs/assets/lethe_hero_banner.jpg" alt="Lethe Akribeia Banner" width="100%" />

# Lethe Akribeia

**An experimental long-term memory runtime for AI agents**

[ **English** | [日本語](README.ja.md) ]

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: experimental](https://img.shields.io/badge/status-experimental-orange.svg)](#status-and-roadmap)
[![Unit tests: 1552 passing](https://img.shields.io/badge/unit%20tests-1552%20passing-brightgreen.svg)](#reproduction)
[![Coverage: 57%](https://img.shields.io/badge/coverage-57%25-yellow.svg)](#reproduction)

> *“Forgetting is not deletion. It is loss of resolution.”*

A memory system that treats forgetting as progressive resolution loss rather than deletion.
*Deterministic memory compilation · temporal reasoning · evidence provenance · MCP native*
*(Formerly: Artificial Memory / `lethe-akribeia`)*

<br />

<img src="docs/assets/lethe_runtime_demo.gif" alt="Lethe Runtime Terminal Demo" width="92%" />

<br />

</div>

---

## What you can do today

A local, auditable memory layer you can put behind an agent:

- **Remember with provenance.** Store turns and facts, then recall them together
  with the conversation and message they came from.
- **Forget by resolution, not deletion.** Six levels, from verbatim `RAW` to
  `DEEP_LONG_TERM`; retrieval expands only when it needs more detail.
- **Ingest without an LLM.** The write path makes zero LLM calls: regex,
  syntactic parsing, and a token inverted index.
- **Check your model's answer.** `lethe ask --audit` verifies that quoted spans
  trace back to the context the model was given.
- **Embed it anywhere.** CLI, MCP server, and a FastAPI service share the same
  core.

The offline quickstart is next; the full command surface follows below.

### MCP server

```bash
python -m artificial_memory.mcp
```

Tools: `memory_remember`, `memory_recall`, `memory_expand`, `memory_trace`,
`memory_timeline`, `memory_explain`, `memory_inspect`, `memory_forget`.
`memory_forget` removes a derived memory from recall; original conversation messages remain stored.

CI currently covers Windows with CPython 3.11 (primary target) and Ubuntu with
CPython 3.11/3.12. macOS paths are implemented but not covered by CI. MCP stdio
is tested automatically; named clients' UI and tool selection are not certified
until the manual check is recorded.

### CLI

After the quickstart install:

```bash
lethe start "Project/Akribeia"
lethe user "We decided to target 9/30 for the initial release."
lethe assistant "Understood. The release deadline is set to September 30."
lethe end
lethe recall "When is the release scheduled?"     # works in a new process
lethe ask "When is the release scheduled?"        # evidence + compiled context
lethe resume "Project/Akribeia"                   # continue the same topic
lethe timeline
```

`ask` returns what the agent would send to its model: the matching memories, their
provenance, and the compiled MSC context. It does not call an LLM, so it is not a
generated answer. `recall`/`timeline` no longer require an active conversation; they
fall back to the most recent topic unless `--topic` is given.

When your own model writes the answer, hand it back for a deterministic check:

```bash
lethe ask "When is the release scheduled?" \
  --audit "It is set to September 30, per the team note."
```

`--audit` reports `grounded` (a quoted span is found in the context the model
was given), `abstained` (it declines and invents no value), `uncited` (nothing
traces back to the evidence), or `unsupported` (it commits to a number,
percentage or ratio the context does not contain; exit code 1). Lethe still
makes no LLM call: the model writes, Lethe checks.

`grounded` means *traceable*, not *correct*: a quote can be real and still be
the wrong fact, as M27 measured on two of the stored answers. `uncited` means
*not traceable*, not *false*: an answer can be right and quote nothing, or
phrase the evidence differently. The audit checks attribution to the context,
not truth, relevance or completeness.

---

## Quickstart: run it offline in about a minute

No LLM, no API key, no network. This stores two memories in SQLite and asks
for one back through the deterministic retrieval/context path.

```bash
git clone https://github.com/Yato-Works/Lethe-Akribeia.git
cd Lethe-Akribeia
python -m venv .venv
.venv/Scripts/activate          # Windows; use source .venv/bin/activate elsewhere
pip install -e .

python examples/quickstart.py
```

Expected output:

```text
retrieved 2 memories
- The initial release is scheduled for 2026-09-30.
- Alice owns the release checklist.
```

The same path from Python:

```python
import asyncio
from artificial_memory.runtime import RuntimeConfig, create_runtime

async def main() -> None:
    runtime = create_runtime(RuntimeConfig(database_path="memory.db"))
    try:
        await runtime.remember("The release is 2026-09-30.", topic="Project/Akribeia")
        result = await runtime.recall("When is the release?", topic="Project/Akribeia")
        for memory in result.memories:
            print(memory.semantic_content.content)
    finally:
        runtime.close()

asyncio.run(main())
```

The CLI is the same core:

```bash
lethe start "Project/Akribeia"
lethe user "We decided to target 9/30 for the initial release."
lethe end
lethe recall "When is the release scheduled?"
lethe ask "When is the release scheduled?"   # evidence + compiled context, still no LLM call
```

`lethe ask` does **not** generate an answer; it returns the evidence and the
compiled context your model would receive. Generation is opt-in (`lethe chat`
with a configured Ollama/OpenAI provider). See
[`docs/QUICKSTART.md`](docs/QUICKSTART.md) for the offline/optional-dependency
matrix and [`examples/quickstart.py`](examples/quickstart.py) for the script
above.

> [!NOTE]
> `tiktoken` normally downloads its BPE ranks on first use. If that download
> fails (offline machine), the runtime falls back to a deterministic
> `len(text)//4` estimate and warns once instead of failing at startup. Set
> `LETHE_STRICT_TOKENS=1` when exact counts are mandatory.

---

## Known limitations

These are current, measured, and mostly queued for the next milestones. The
numbers below are unpacked in the measurement section that follows.

- **Memory quality on real dialogue is modest.** 54.94% official F1, with the
  single-hop and adversarial categories carrying most of the loss.
- **Recall is tuned on a synthetic arena, not on your token bill.** The lexical
  channel is on by default because it is the measured-better configuration
  (11.5% → 53.0%), but it reads roughly 3× the tokens. Disable it with
  `--no-lexical` or `LETHE_LEXICAL_RECALL=0` when budget matters more.
  Conflict surfacing remains off; its product-path transfer is still partial.
- **No paraphrase resolution.** Evidence binding is clause-local: if the duration
  and the event sit in different comma-clauses, or the question paraphrases the
  event ("creating art" vs "painting"), the engine declines rather than guesses.
  This is covered by two explicit tests (one pass, one strict xfail).
- **Cue detection does not model negation.** "Nothing has been chosen yet" still
  registers as a decision cue, in Japanese and English alike. The markers are
  deterministic word matches, not a parser.
- **Test coverage is 60.06%.** Many research modules (`artificial_memory_gen`,
  `compiler/eval`) are exercised only by benchmark scripts, not by CI. The CI
  floor stays at 55% in `pyproject.toml`, and it is a floor, not a target.
- **Type checking is not clean.** `mypy` reports 1,034 findings (baseline 1,079), dominated by
  untyped third-party decorators and missing stubs. A committed baseline and
  `scripts/check_mypy_ratchet.py` make **regressions blocking** while the existing
  debt stays visible; the baseline is lowered whenever the count drops. Ruff is
  clean and blocking.
- **Two stacks, one repo.** `artificial_memory` and `artificial_memory_gen` are not
  merged. The 99-method (92 public) runtime API is now split across five mixins
  (`facade_memory`, `facade_beliefs`, `facade_integrity`, `facade_temporal`,
  `facade_research`), component wiring lives in `runtime/composition.py` as
  ordered phase functions, and `RuntimeConfig` lives in `runtime/config.py`.
  `facade.py` is ~110 lines and the public API is unchanged.
  All 10 `compiler/stages` classes are wired into the default pipeline — measured,
  not dead — so the remaining work is consolidation, not deleting stage modules.
  The dependency is one-way and enforced: the product runtime never imports
  `artificial_memory_gen` (only `research/**` and `compiler/eval/**` may), and the
  research package is frozen so the published measurements stay reproducible.
  A physical package merge is deferred;
  `tests/unit/hygiene/test_package_boundary.py` is the contract.
- **API defaults are loopback-only, but the service is not a production deployment
  target.** CORS defaults to localhost origins; `LETHE_ALLOW_ORIGINS="*"` is
  accepted only with credentials disabled. `python -m artificial_memory.api.server`
  binds `127.0.0.1`; the Docker image binds `0.0.0.0` only inside the container,
  and both compose files publish on `127.0.0.1:8000` (change the mapping
  explicitly to expose a LAN). The image runs a single uvicorn process. A
  pre-registered load test of the application process measured **1,490 RPS at
  C=16** and **1,391 RPS at C=64** on one worker, and a second worker raised
  throughput **1.68×/1.88×** (median paired ratio, p99 not worse); the container
  image itself is **unmeasured** (Docker is unavailable here), so it remains not
  a production deployment target. Artifact
  `benchmark_results/load_test/20261204_133137_api_load_v2.json`; protocol
  `design_docs/v4_world_class/LOAD_TEST_PROTOCOL_V2.md`.
  `LETHE_ENABLE_AUTH=1` now actually enforces a session or
  API key on every non-public route (before this change the flag protected
  nothing). `/ws` now enforces the same check on the handshake (headers, or
  `?token=` / `?api_key=` for browsers, which cannot set WebSocket headers).
  Optional hardening exists: `LETHE_RATE_LIMIT=<requests/minute>` enables an
  in-process sliding-window limiter (per worker, not distributed), and
  `LETHE_SSL_CERTFILE` + `LETHE_SSL_KEYFILE` make uvicorn serve TLS. Projects and
  topics carry an `owner_id` with owner-scoped uniqueness, and authenticated
  requests are scoped on both topic-path and direct-id routes (conversations,
  memories, associations, confidence). Global metrics/consolidation/vector-index
  endpoints require an admin, and topic-less recall/context/confidence ranks
  only the caller's topics while auth is on. Vector retrieval filters by owner
  before `LIMIT`, though the FAISS/pgvector index itself is still global rather
  than one index per user. Auth tables and owner-scoped
  projects/topics are dialect-aware on SQLite and PostgreSQL; scripted-SQL unit
  tests cover both, and a live suite (`LETHE_POSTGRES_TEST_DSN`) was run against
  PostgreSQL 18.6 and is wired into the Linux CI job with a PostgreSQL 16 +
  pgvector service. TLS/rate limiting are still not exercised against a real
  deployment in CI.
- **Benchmark scripts need local models** (Ollama, a reader model, optionally
  embeddings). CI runs unit tests only; it does not reproduce the tables.

---

## Measurement status — read this before quoting any number

> [!WARNING]
> **This project is not state of the art, and several numbers published in earlier
> releases were re-scored and came out lower.** The paragraphs below say which
> numbers survive, which do not, and what the difference is. Every claim links to
> the artifact or program document that produced it.

Current measured baseline and phase progress live in
[`docs/STATUS.md`](docs/STATUS.md); update that file instead of restating
figures here.

**1. LoCoMo, official token F1 (pinned upstream scorer, 1,986 questions).**
The originally published pipeline measures **37.41%** (categories 1–4: **48.24%**).
Two measured changes move it: emitting the benchmark's canonical refusal form
(`not mentioned`) gives **49.91%** — a format fix, not a capability gain — and the
answer-provenance refusal gate plus turning the deterministic committer off gives
**54.94%**. The last figure is a composition of paired deltas (53.77% with the gate,
+1.16pt from removing the committer), not a single stored run. The v0.3.0 artifact
re-scored on the same protocol is **51.89%**. Source:
[`design_docs/v4_world_class/V4_PROGRAM.md`](design_docs/v4_world_class/V4_PROGRAM.md) §2, §4.9, §4.17;
artifacts in [`benchmark_results/official_locomo_score_v4r7_aligned.json`](benchmark_results/official_locomo_score_v4r7_aligned.json),
[`..._v4r7_refusal_form.json`](benchmark_results/official_locomo_score_v4r7_refusal_form.json),
[`..._v030_rules_commit.json`](benchmark_results/official_locomo_score_v030_rules_commit.json).

**2. The binary `65.26%` is not an official F1 and is not comparable to one.**
It comes from an in-house deterministic matcher, and for LoCoMo category 5 the old
harness used `adversarial_answer` as gold. That means 126 category-5 answers were
scored "correct" for matching the distractor; the official scorer gives that
category **0.00%**. The 65.26% figure is categories 1–4 only. Source: V4_PROGRAM §3.1.

**3. LongMemEval numbers (98.20% oracle recall, 83.40% end-to-end) are v0.3.0
artifacts.** They come from one 500-question run with a local 7B reader and an
in-house scorer. Published LongMemEval results in the 95%+ range use different
answerers and LLM judges; no head-to-head under a shared harness exists here.

**4. BEAM `20/20 at 500K` is a needle-in-haystack probe, not a BEAM leaderboard
result.** Published BEAM numbers use LLM judges. This is an in-house binary
matcher over 20 questions at 500K tokens.

**5. The shipped runtime's default configuration scored 11.5% on the controlled
200-question arena.** An IDF-weighted lexical recall channel lifts it to **53.0%**
(Simple RAG 51.0%, Mem0-style 42.5%, Zep-style 35.0%, HippoRAG-style 26.0%) at roughly
3× the read tokens. That channel is now **on by default** (`--no-lexical` or
`LETHE_LEXICAL_RECALL=0` disables it); it was not reachable from the CLI/MCP path when
the arena was measured. Source: V4_PROGRAM §4.12–§4.14.

**6. A holdout leak is recorded, not hidden.** An inverted `--scope` filter caused
one run of the provenance gate to measure only the 499 held-out questions. That
gate's holdout is therefore no longer clean and cannot be cited as validation. The
separate 553-question holdout has not been spent. Source: V4_PROGRAM §4.17.

**7. The tag `v4-r8.1-perfect-score` is a development-set artifact, not a result.**
It records 250/250 on LongMemEval dev-250, produced with 56 deterministic
overrides (22.4% of answers), and it is not part of the V4 measurement log. Dev
saturation is not held-out accuracy and must not be cited. Three of those
overrides came from literal strings in `temporal_certificate.py`, and each of
the three is the LongMemEval dev-250 gold answer for its question
(`gpt4_4929293b`, `eac54add`, `6e984302`): the stored 250/250 contains **3**
gold-matching canned answers, excluding those rows leaves **247/250**, and the
fixed system's score on those questions has not been measured. The 250/250 is
therefore not reproducible with the current code and is not evidence of
extraction. The same three strings are not LoCoMo gold (0 matches in
`locomo10.json`), and the LoCoMo path does not reach this module.

If you only remember one thing: the honest headline is **54.94% official LoCoMo F1**
with two non-default settings, and **53.0% vs 51.0% for Simple RAG** on one
200-question synthetic arena — not "Apex", not "state of the art", not "100%".

---

## How to read our numbers: three layers

High retrieval recall does not imply high end-to-end accuracy, so we report them
separately and never multiply them into one headline.

```
  Layer 1 (Oracle Recall)  ── did the pipeline retrieve/compile the gold evidence turns?
  Layer 2 (Reader on Hits) ── given that evidence, did the Reader answer correctly?
  Layer 3 (End-to-End)     ── final pipeline accuracy (query -> retrieval -> reader -> answer)
```

### v0.3.0 release artifacts (as published at v0.3.0)

These are the numbers that were published with v0.3.0. Read the warning above first:
the binary column is an in-house matcher, and the official F1 for the same LoCoMo
artifact is 51.89%, not 65.26%.

| Benchmark / slice | N | Layer 1: Oracle Recall | Layer 2: Reader on Hits | Layer 3: End-to-End (binary, in-house) |
|:---|:---:|:---:|:---:|:---:|
| LongMemEval (6 capabilities) | 500 | 98.20% (491/500) | 82.08% (403/491) | 83.40% (417/500; baseline 81.60%) |
| BEAM needle-in-haystack **probe** (500K tokens) | 20 | 100% (20/20) | 100% | 100% (in-house binary matcher — not LLM-judged) |
| LoCoMo single-hop (cat 4) | 841 | 83.71% (704/841) | 86.51% (609/704) | 77.76% (654/841) |
| LoCoMo temporal (cat 2) | 321 | 81.62% (262/321) | 56.87% (149/262) | 50.16% (161/321) |
| LoCoMo multi-hop (cat 1) | 282 | 78.37% (221/282) | 60.18% (133/221) | 53.90% (152/282) |
| LoCoMo open-domain (cat 3) | 96 | 57.29% (55/96) | 58.18% (32/55) | 39.58% (38/96) |
| LoCoMo full, non-adversarial (cats 1–4) | 1,540 | 80.65% (1,242/1,540) | 74.32% (923/1,242) | 65.26% (1,005/1,540) binary; **51.89% official F1** |

On the temporal slice, the autonomous committer's own claims were **70.64% precise
(77/109)** on the frozen run and **68.89% (124/180)** on a later offline sweep. It
was subsequently A/B'd and made opt-in, because the reader scored **+10.31pt** higher
on the same 312 claims.

### Current status on the official protocol

Pinned upstream LoCoMo scorer (`task_eval/evaluation.py`, `metric=f1`), 1,986 questions:

| Variant | Adversarial (cat 5) | Categories 1–4 | All 1,986 |
|:---|:---:|:---:|:---:|
| As originally measured | 0.00% | 48.24% | **37.41%** |
| Canonical refusal form (`not mentioned`) | 55.61% | 48.27% | **49.91%** |
| + answer-provenance gate | — | — | **53.77%** |
| + deterministic committer off (current best) | — | — | **54.94%** |

Two caveats that matter for reproducibility: the 54.94% figure is a composition of
paired deltas rather than one stored run, and the refusal-form gain is a format fix.
Neither is a new reasoning capability.

### Controlled arena (200 planted-fact questions)

All players share one frozen answer LLM, one frozen extraction LLM, one embedding
model, a 2,000-token budget and one scorer:

| Player | Accuracy | Read tokens | Notes |
|:---|:---:|:---:|:---|
| **Simple RAG** | **51.0%** | 485k | The baseline that wins on cost |
| Lethe runtime, default config | 11.5% | 431k | Candidate pool is query-independent |
| Lethe runtime + lexical channel | 53.0% | 1,463k | +41.5pt, ~3× tokens |
| Lethe runtime + lexical + hybrid fill | 54.0% | — | +1.0pt paired |
| Lethe conflict surfacing (player-side) | 60.0% | — | +6pt; 12/20 contradictions, 0 losses |
| Mem0-style | 42.5% | — | Reimplementation, same budget |
| Zep-style | 35.0% | — | Reimplementation, same budget |
| HippoRAG-style | 26.0% | — | Reimplementation, same budget |

The arena is synthetic, plants facts, and was run once per player at n=200. The
60.0% conflict-surfacing row is a **player-side** measurement; the same mechanism in
the shipped product path moved 40.0% → 42.0% on a paired 50-question run with one
contradiction conversion out of five. It is not yet a default. Source: V4_PROGRAM
§4.12–§4.21, §4.24–§4.30.

---

## What is measured as *not* working

Keeping this list is the point of the project. Each row was implemented or priced
and then rejected on measurement.

| Direction | Measurement | Verdict |
|:---|:---|:---|
| Deterministic refusal/attribution string gates | −1.11 to −5.34pt | Rejected |
| Reader-side support verifier (one extra call) | +0.45pt at scale, 77 won / 113 lost | Rejected |
| Deterministic date binding | Ceiling 23% vs a 61% pipeline | Rejected by its own ceiling |
| Hybrid fill from the runtime's own recall stack | 44.0% vs 54.0% | Rejected; reachability ≠ conversion |
| Temporal anchor injection in the reader prompt | 70.8% → 50.0% on 24 cat-2 questions; 5 broken / 0 fixed, all interval-gold | Rejected; the reader already reproduces the construction |
| Removing unrelated recency fill mass (M15.3) | 42.0% (1/5) → 40.0% (0/5) | Inverted; knob stays off |
| R8.1 LongMemEval dev 250 | 250/250 with 56 overrides | Dev saturation, not citable |

---

## Core mechanics

### Forgetting = loss of resolution, not deletion

The runtime defines six resolution levels; the default pipeline writes the lower
ones and consolidates upward as memory ages and is re-used.

| Level | Name | Content |
|:---:|:---|:---|
| 0 | `RAW` | Verbatim conversation turns |
| 1 | `LIGHT` | Fillers removed, structure preserved |
| 2 | `EPISODE` | What happened, in condensed form |
| 3 | `SEMANTIC` | Key decisions and outcomes |
| 4 | `LONG_TERM` | Highly abstract durable summary |
| 5 | `DEEP_LONG_TERM` | Deep-archive summary for rarely used memories |

Decay is triggered by turn age, access recency/frequency, and a Utility/Token budget
score. Retrieval starts at low resolution and expands only when needed.

### Zero-LLM ingestion and deterministic co-processors

- **Write LLM calls = 0.** Ingestion and indexing are regex, syntactic parsing and a
  token inverted index.
- **Temporal co-processor**: calendar arithmetic, relative expressions resolved
  against message timestamps.
- **Aggregation co-processor**: counting, lists, frequencies.
- **Answer committer**: a strict answer contract. Measured to *cost* points on
  LoCoMo, so it is opt-in, not default.
- **Evidence binding**: a clause-local contract that refuses to attach a value to an
  event it cannot see. It deliberately does not resolve paraphrase — see limitations.

### Context as an intermediate representation (MSC)

Rather than dumping raw text into the prompt, memories compile into a structured
Memory State Context:

```text
[TEMPORAL_ANCHOR] Reference Date: 2023-05-14
[VERIFIED_STATE] User lives in Kyoto (as of 2022-10)
[DETERMINISTIC_TIMELINE]
 - 2023-01-10: Visited Paris
 - 2023-03-04: Switched job to Researcher
[EVIDENCE_CHAIN (Provenance)]
 - [conv_3:turn_12] User: "I am taking the exam next month..."
```

### Vocabulary governance

Every knowledge table (person rosters, nickname maps, synonym expansions, query
patterns, duration anchors) lives in `src/artificial_memory/ontology/` as versioned
YAML with a `_meta.origin` field separating world knowledge (`generic`) from
corpus-derived tuning (`benchmark_tuned`). A CI leak guard
(`tests/unit/hygiene/`) scans runtime code in **both** `artificial_memory` and
`artificial_memory_gen` for benchmark fingerprints; comments and docstrings are
exempt, executable code is not, and the shrinking allowlist is itself tested. A
second guard (`test_research_canned_answers.py`) enforces a shrinking allowlist
for hard-coded corpus answers. Together they make "no benchmark vocabulary in
engine logic" a checked property rather than a claim.

---

## What this repository is

Two Python packages, a CLI, an MCP server, and the benchmark harnesses that produced
the numbers above.

| Path | What it is | Maturity |
|:---|:---|:---|
| `src/artificial_memory/` | The product runtime: SQLite/Postgres store, resolution tiers, MSC context compiler, deterministic co-processors, CLI (`lethe`), MCP server, FastAPI service. | Works; default configuration is conservative (see limitations) |
| `src/artificial_memory_gen/` | The research compiler (R6/R7/V4): query analyzer, closure engine, operators, P2 arena players. | Research code; **not merged** with the product package |
| `scripts/benchmarks/` | Scorers, arena, registry verifier, reproduction entry points. | Required a local Ollama + reader model for most runs |
| `tests/unit/` | The CI gate. | 1552 pass, 9 skipped (optional BPE cache, `[vector]` extra / faiss, or live PostgreSQL unavailable), 2 xfail (documented non-capabilities), 2 xpass (rejected experiments that already pass) |

There is no training code and no model weights in this repository. All ingestion is
deterministic; models are used at answer time and, in some research paths, for
retrieval assistance.

---

## Smoke check (one command)

Before and after any pipeline change, run the pinned smoke set. It sends real
LoCoMo questions end to end through the same frozen path as the full benchmark
and shows you exactly what the reader was given:

```bash
# 18 pinned cases, real 7B reader (needs a local Ollama)
python scripts/benchmarks/locomo_smoke.py

# a few cases only
python scripts/benchmarks/locomo_smoke.py -n 4

# no reader at all: 0 LLM calls, still verifies retrieval + context compilation
# run and shows how much evidence each case would receive
python scripts/benchmarks/locomo_smoke.py --no-llm
```

Output lands in `benchmark_results/smoke/<stamp>/`: `report.md` (per-case table,
category rollup, failures in detail, the exact reader input), `results.json`,
`reader_inputs/`, and `run.log`. The case set is pinned in
[`benchmark_config/smoke_manifest.json`](benchmark_config/smoke_manifest.json) and
excludes conv-48, the strict clean holdout. **These numbers are a plumbing
signal, not a benchmark score**; publishable numbers stay in
[`benchmark_results/RESULTS_REGISTRY.md`](benchmark_results/RESULTS_REGISTRY.md).

### Comparing two runs

`--compare` diffs two finished run folders: which cases got fixed, which broke,
the per-case token delta and the mean context change. It reads the artifacts, so
it works on any two runs of the same case set, including one made before a change
you are evaluating.

```bash
python scripts/benchmarks/locomo_smoke.py                                  # baseline
python scripts/benchmarks/locomo_smoke.py --rerank ollama                  # same cases
python scripts/benchmarks/locomo_smoke.py --compare \
    benchmark_results/smoke/<baseline> benchmark_results/smoke/<second-run>
```

### Re-ranking (`--rerank`, off by default)

`--rerank` re-orders the retrieved candidate pool with a learned relevance model
before the budgeted compiler selects evidence:

| backend | model | needs |
|---|---|---|
| `ollama` | `qwen2.5:7b-instruct`, listwise JSON scores | the Ollama server every run already needs |
| `cross-encoder` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | the `[vector]` extra (torch + sentence-transformers) |

Both fail before the first question if their model is absent. A batch whose reply
cannot be parsed keeps its retrieval order and is counted in the manifest's
`rerank_failures`, so a run cannot silently claim it re-ranked anything.

**Measured 2026-10-28 on the 18 pinned dev cases (`ollama` backend): 10 -> 9
correct, 1 fixed / 2 broken, mean context 1410 -> 1258 tokens.** Both arms were
re-run and reproduced identically (temperature 0, seed 42), so the -1 is a real
effect on these 18 cases, not sampling noise — but 18 cases cannot settle the
method, and the smaller context is the only structural effect. One of the two
breaks is the attribution pair itself: `lc_conv-43_178` ("which team did *Tim*
sign with", gold: not mentioned) returned `Minnesota Wolves`, i.e. John's
answer, where the un-reranked run refused. The cross-encoder was never measured
here (no PyPI access on the development machine), so the stronger instrument is
untested, not refuted.

---

## Reproduction

```bash
# 1. Unit tests (1552 pass, 9 skipped, 2 xfail, 2 xpass; offline Windows run, 2026-12-11)
pytest tests/unit/

# 2. Coverage (measured 56.08%; CI floor 55%)
pytest tests/unit/ --cov=artificial_memory --cov=artificial_memory_gen

# 3. Lint
ruff check src/ tests/

# 3b. mypy regression ratchet (committed baseline: 1,079 findings; currently 1,068)
python scripts/check_mypy_ratchet.py

# 4. Verify the 21 canonical v0.3.0 metrics and their artifacts
python scripts/benchmarks/verify_registry.py

# 5. Re-score a stored LoCoMo run with the pinned upstream scorer
python scripts/benchmarks/score_locomo_run_json.py \
  --results benchmark_results/locomo1540/locomo_1540_improved2.json

# 6. Three-layer decomposition
python scripts/benchmarks/three_layer_report.py
```

Frozen context caches (`benchmark_results/frozen_ctx/`) and verifier verdicts
(`benchmark_results/support_verifier/`) are generated inputs and are gitignored;
regenerate them with the `--freeze-contexts` / `--out` commands named in
V4_PROGRAM before running the attribution scripts. The two arena runs cited in
V4_PROGRAM §4.21 are committed; 13 other timestamped local runs are not.

The authoritative measurement log, including the negative results, is
[`design_docs/v4_world_class/V4_PROGRAM.md`](design_docs/v4_world_class/V4_PROGRAM.md).
The 21 frozen v0.3.0 metrics are in
[`benchmark_results/RESULTS_REGISTRY.md`](benchmark_results/RESULTS_REGISTRY.md).

---

## Status and roadmap

**Current: v0.3.3, experimental.** The V3 three-layer diagnostic standard and the V4
measurement correction are both done. This branch also closes the product-wiring gap
that the arena exposed:

- the measured recall configuration is now the default (`--lexical/--no-lexical`,
  `LETHE_LEXICAL_RECALL`);
- `lethe ask` and `lethe resume` exist, and `recall`/`timeline` no longer require an
  active conversation;
- decision/reason/timeline cues are bilingual (Japanese and English);
- the embedding model loads lazily instead of on every CLI invocation;
- cross-resolution duplicates are removed from the context: same memory id, same
  body after whitespace normalization, and conservative paraphrase restatements of
  comparable length (token containment ≥ 0.9 or Jaccard ≥ 0.85). A body carrying
  materially more text is retained, so extra facts are not discarded. Measured on a
  two-turn topic: 20 recall rows across four levels contained 15 repeated ids and 1
  repeated body; the compiled context is now 4 parts;
- optional embedding-based dedupe (`LETHE_SEMANTIC_DEDUPE=1`, requiring the
  `[vector]` extra). Vectors are computed per context build and cached by body;
  the threshold defaults to cosine 0.9. It is off by default, and if
  `sentence-transformers` is missing the builder logs a warning and stays lexical;
- the API is loopback-only by default (the Docker image binds `0.0.0.0` only
  inside the container; compose publishes `127.0.0.1:8000`) and
  `LETHE_ENABLE_AUTH=1` now actually
  enforces a session/API key (before this change the flag protected nothing). `/ws`
  enforces the same credential on the handshake, via headers or `?token=` /
  `?api_key=` for browser clients. `LETHE_RATE_LIMIT` and the TLS cert/key variables
  are available as opt-in hardening.

Still queued:

1. Merge the research and product packages; shrink the 95-method facade. (Measured
   note: all 10 `compiler/stages` classes are wired into the default pipeline; no
   dead stage module was found.)
2. **Per-user isolation.** Rate limiting, auth, and TLS are per-process. Topic-path
   and direct-id routes are owner-scoped, and the auth tables plus owner migration
   are dialect-aware on SQLite and PostgreSQL. A live test was run against
   PostgreSQL 18.6 and now runs in the Linux CI job.
3. **Live deployment verification.** Static tests validate the CRD layout,
   handler naming, and Helm value references, and a local test completes a TLS
   handshake, but the manifests have not been applied to a real cluster and TLS
   and rate limiting have not been load-tested.

No accuracy promise is attached to any of these. Each will be accepted or rejected
on the paired measurement described in V4_PROGRAM, not on a demo.

---

## Why release now

I wanted to find out how far a structured, local memory system could go when hardware
and models were small: an RTX 3050 (8 GB VRAM), a 7B q4 reader, nothing else.
This is a working, auditable checkpoint with measurable strengths and measurable
weaknesses. The re-scoring in V4 made the weaknesses visible; that is why the numbers
here are lower than the ones in the v0.3.0 release notes.

I still want to find out how far this architecture can go.

---

## Citation

```bibtex
@software{lethe_akribeia_2026,
  title = {Lethe Akribeia: An Experimental Cognitive Long-Term Memory System for AI},
  author = {Yato-Works},
  year = {2026},
  version = {0.3.3},
  url = {https://github.com/Yato-Works/Lethe-Akribeia}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
