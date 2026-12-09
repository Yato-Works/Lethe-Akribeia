# Quickstart and dependency tiers

This page is the shortest path from a clone to a working memory. The README
carries the measurement caveats; this page only covers running the code.

## Tier 0: core (offline, no extras)

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; source .venv/bin/activate elsewhere
pip install -e .
python examples/quickstart.py
```

What works with the core install:

| Capability | Entry point |
|:---|:---|
| SQLite store, resolution tiers | `RuntimeConfig(database_path=...)` |
| Deterministic ingestion | `runtime.remember(...)` |
| Lexical recall + compiled context | `runtime.recall(...)`, `lethe ask` |
| Provenance / timeline / explain | `runtime.trace`, `runtime.timeline`, `runtime.explain` |
| CLI | `lethe ...` / `am ...` |
| MCP server | `python -m artificial_memory.mcp` |

No model is called. `lethe ask` returns evidence and context, not an answer.

## Tier 1: optional runtime extras

```bash
pip install -e ".[llm]"        # Ollama / OpenAI providers, lethe chat
pip install -e ".[vector]"     # FAISS + sentence-transformers
pip install -e ".[postgres]"   # PostgreSQL + pgvector store
pip install -e ".[web]"        # FastAPI service
pip install -e ".[mcp]"        # MCP server package
```

These are independent. A missing extra degrades to a null implementation where
the code supports it (for example vector search falls back to `NullVectorSearchEngine`),
and raises an import error where it does not.

## Tier 2: research / benchmarks

```bash
pip install -e ".[benchmarks]" # NLTK + scipy for the official scorers
pip install -e ".[nli]"        # transformers + torch (heavy)
```

Research code lives in `src/artificial_memory_gen/` and `scripts/benchmarks/`.
It is **not** merged into the product package, and most benchmark runs need a
local Ollama reader. Treat every number as a development measurement unless
`docs/STATUS.md` says otherwise.

## Configuration flags

| Variable | Default | Effect |
|:---|:---|:---|
| `LETHE_LEXICAL_RECALL` | `1` | IDF-weighted lexical channel (measured better; ~3x read tokens) |
| `LETHE_CONFLICT_SURFACING` | `0` | Contradiction NOTE in context |
| `LETHE_RELEVANCE_FIRST_CURRENT` | `0` | Relevance-ordered current-state pool (M16) |
| `LETHE_RELEVANCE_FIRST_BINDING` | `0` | Entity/attribute binding (M16.1) |
| `LETHE_RELEVANCE_FIRST_BRIDGE` | `0` | One-hop companion bridge (M17) |
| `LETHE_TEMPORAL_WINDOW` | `0` | State-at-date NOTE (M18) |
| `LETHE_SYNTHESIS_MEMORY` | `0` | Write-side synthesis (M20) |
| `LETHE_STRICT_TOKENS` | `0` | Fail instead of falling back when tiktoken is unavailable |

The defaults are the shipped product configuration. The opt-in flags are
measured experiments; enabling them is a release decision, not a quickstart.

## Tests

The CI gate is the unit suite:

```bash
pytest tests/unit -q
```

A fast preflight that pins the offline contract (no network, no optional
extras, including the tiktoken fallback) is:

```bash
pytest tests/unit -q -m offline
```

The full suite additionally runs the legacy root-level tests:

```bash
pytest -q
```

Marker vocabulary: `offline`, `network`, `postgres`, `vector`, `llm`, `slow`
(registered in `pyproject.toml`). The suite is mostly offline today; the
markers exist so environment-dependent tests can be selected explicitly.

Expected counts and the last measured date live in `docs/STATUS.md`; do not
copy them into a second place.

### When a test fails

| Symptom | Likely cause |
|:---|:---|
| `tiktoken` download error | First run offline. The runtime now falls back and warns; set `LETHE_STRICT_TOKENS=1` to make it fatal. |
| PostgreSQL tests skipped | No `LETHE_POSTGRES_TEST_DSN`; that is expected in CI without the service. |
| Vector tests skipped | `[vector]` extra (faiss) not installed. |
| `Ollama` connection refused | A research test or `lethe chat`; core recall/ask never calls it. |
| `nltk`/`scipy` import error | Only the `[benchmarks]` extra; install it before running scorers. |

## Troubleshooting

**`lethe: command not found`** — activate the venv, or run
`python -m artificial_memory.cli.main`.

**The database is in the wrong place** — `RuntimeConfig.database_path` and the
`lethe --db` option are independent; the CLI flag wins for CLI commands.

**You want an answer, not context** — configure a provider (`OLLAMA_BASE_URL`,
`OLLAMA_MODEL`, or `OPENAI_API_KEY`) and use `lethe chat`. `lethe ask` is
deliberately model-free so the audit (`--audit`) can check what your model wrote.
