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

## Connect a local agent with MCP

### Supported environments

| Environment | Verification level |
|---|---|
| Windows, CPython 3.11 | Primary target; unit tests and installed-wheel/MCP smoke are configured in CI |
| Ubuntu, CPython 3.11 and 3.12 | Unit tests run in CI; the installed-wheel smoke is Windows-only |
| macOS | The path resolver supports macOS conventions, but macOS is not currently in CI |
| MCP clients | The stdio protocol is exercised with the official MCP Python client; UI behavior in named clients is not yet certified |

The Cline and Claude Desktop examples below show configuration shapes. Keep
the client check in `docs/mcp-agent-testing.md` as the manual acceptance run
before describing a specific client version as verified.

The MCP server uses stdio and SQLite by default. New installs keep data in
your OS-standard user data folder, so it remains available if the agent starts
the server from a different working directory. Existing `memory.db` and
`memory_files/` in the current directory are retained automatically. Install
the MCP extra in the same Python environment that will run the server:

```bash
python -m pip install "lethe-akribeia[mcp]"
```

For a source checkout, use `python -m pip install -e ".[mcp]"` instead. Run
`lethe setup` in that same environment. It prints an MCP configuration entry
with the active Python executable and absolute data paths; copy it into your
MCP client's configuration. If MCP support is missing, the command prints the
install command for the current Python environment.

Claude Desktop (`claude_desktop_config.json`) accepts an entry shaped like:

```json
{
  "mcpServers": {
    "lethe-akribeia": {
      "command": "C:/Users/you/Lethe-Akribeia/.venv/Scripts/python.exe",
      "args": ["-m", "artificial_memory.mcp"],
      "env": {
        "DATABASE_PATH": "C:/Users/you/.lethe-akribeia/memory.db",
        "MEMORY_FILES_PATH": "C:/Users/you/.lethe-akribeia/files",
        "VECTOR_INDEX_PATH": "C:/Users/you/.lethe-akribeia/vector-index"
      }
    }
  }
}
```

On macOS/Linux, set `command` to the virtual environment's
`.venv/bin/python` and use absolute POSIX paths. If installed into a dedicated
environment, use that environment's Python executable. Restart the MCP client
after editing its configuration. Then call `memory_remember` with a durable
fact and the same `topic` in `memory_recall`; the recalled result should
include the stored fact. The database persists across client restarts. Set all
three absolute paths so saved data does not depend on the MCP client's working
directory.

The server exposes `memory_remember`, `memory_recall`, `memory_expand`,
`memory_trace`, `memory_explain`, `memory_timeline`, `memory_inspect`, and `memory_forget`.
`memory_forget` deletes the derived memory record used by recall; original conversation messages remain stored.
Keep the database path private to your account: local MCP tools can read and
write that memory store.

## Back up and restore local data

The CLI can create a consistent SQLite backup while the database is open.
Use the same `--db` value you use for normal CLI commands:

```bash
lethe backup backups/lethe-2026-12-11.db
lethe restore backups/lethe-2026-12-11.db
```

These commands use the same default database as the other CLI commands.
Restore checks SQLite integrity and asks before replacing the active database.
Pass `--yes` only when you intend to skip that confirmation. Keep backups in a
separate location (ideally another drive); the backup contains the full local
memory database. These commands currently support SQLite, not PostgreSQL.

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

**The database is in the wrong place** — new installs use the OS user data
directory (`%LOCALAPPDATA%/Lethe-Akribeia` on Windows,
`~/Library/Application Support/Lethe-Akribeia` on macOS, and
`$XDG_DATA_HOME/lethe-akribeia` or `~/.local/share/lethe-akribeia` on Linux).
Set `DATABASE_PATH` for MCP and CLI, or pass `--db` to the CLI; an explicit
`--db` takes precedence. Existing `memory.db` in the current directory remains
the default until you choose another path.

**You want an answer, not context** — configure a provider (`OLLAMA_BASE_URL`,
`OLLAMA_MODEL`, or `OPENAI_API_KEY`) and use `lethe chat`. `lethe ask` is
deliberately model-free so the audit (`--audit`) can check what your model wrote.
