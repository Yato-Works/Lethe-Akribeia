# Contributing to Lethe-Akribeia

Thank you for contributing to an **experimental cognitive memory runtime**! This
document explains how to set up, develop, test, and submit changes.

## Development Setup

```bash
# Clone & install (Python 3.11+)
git clone https://github.com/Yato-Works/Lethe-Akribeia.git
cd Lethe-Akribeia
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS
pip install -e ".[dev]"

# Optional extras
pip install -e ".[llm]"       # Ollama / OpenAI providers
pip install -e ".[vector]"    # faiss + sentence-transformers
pip install -e ".[mcp]"       # MCP server interface
pip install -e ".[nli]"       # DeBERTa-v3-base semantic verification (optional)
pip install -e ".[web]"       # FastAPI REST/WebSocket service
pip install -e ".[benchmarks]" # benchmark scoring tooling (nltk/scipy)
```

## Project Structure

```
src/artificial_memory/
├── compiler/      # Deterministic conversation -> MemoryIR pipeline (10 stages)
├── core/          # Domain models + Memory IR / Context IR (strict Pydantic)
├── memory/        # Evolution, belief engine, contradictions, healing
├── recall/        # Adaptive recall engines
├── context/       # Context IR builder & budget allocation
├── temporal/      # Time-travel & belief history
├── runtime/       # Public facade (all interfaces go through this)
├── storage/       # SQLite / PostgreSQL stores
├── mcp/           # MCP interface (priority: MCP -> SDK -> REST)
├── ontology/      # Versioned YAML knowledge tables (runtime data)
└── ...
src/artificial_memory_gen/   # Frozen research compiler (see Package Boundary)
```

## Package Boundary

`artificial_memory` is the product package; `artificial_memory_gen` is a
**frozen research compiler** kept so the published measurements stay
reproducible. The dependency is one-way and enforced by
`tests/unit/hygiene/test_package_boundary.py`:

- **The product runtime must not import `artificial_memory_gen`.** Only
  `artificial_memory/research/**` and `artificial_memory/compiler/eval/**`
  may, because they are benchmark/evaluation code.
- **`artificial_memory_gen` may import only the product kernel**:
  `core.ir`, `core.tokens`, `ontology`, `recall.temporal_resolver`,
  `recall.hierarchical_evidence_index`, and `temporal.temporal_compiler`.
- **New product capabilities belong in `artificial_memory/compiler/stages`**,
  not in the research package. Do not add a new product dependency on gen.

## Ground Rules

1. **All new capabilities go through the Runtime Facade**
   (`src/artificial_memory/runtime/facade.py`). Do not expose internals via
   CLI/REST/MCP directly.
2. **Determinism matters.** Compiler stages must be pure functions. No
   randomness without an injectable, seedable source.
3. **Memory is never deleted** — status/resolution transitions only.
4. **Evidence ≠ Belief.** Beliefs are mutable interpretations; evidence
   (memories) is immutable and versioned.
5. **Every meaningful memory change persists an EvolutionEvent.**
6. **Version your algorithms.** Compression/recall changes must update
   `policy_version` / `algorithm_version` on `MemoryVersion`.

## Testing

```bash
pytest tests/unit/ -q           # CI gate (859 pass, 2 skipped, 2 xfail, 2 xpass)
ruff check src/ tests/          # lint (clean and blocking)
python scripts/check_mypy_ratchet.py   # fail if mypy findings grow past the baseline
```

Tests must pass on Windows and Linux. Use `tempfile.TemporaryDirectory()`
context managers (not bare `NamedTemporaryFile`) to avoid Windows cleanup
flakiness.

mypy is not clean: it reports 1,087 findings, dominated by untyped third-party
decorators and missing stubs. The ratchet makes **new findings blocking** while the
existing debt stays recorded in `mypy_baseline.json`. Do not raise the baseline to
land a change; lower it when your change removes findings. Do not introduce new Ruff
findings, and do not claim a clean type check in a PR description.

Coverage is enforced at the measured 53% floor (`[tool.coverage.report]`; 53.34%
measured on 2026-11-02). New
behavior needs tests; if the total rises, raise the floor in the same PR.

## Pull Requests

1. Fork / branch from `main` (`feat/<topic>` or `fix/<topic>`).
2. Add tests for any behavior change (unit + integration where relevant).
3. Run `pytest tests/unit/` and `ruff check src/ tests/`. Run mypy for information,
   but it is not currently clean.
4. Update documentation (README / docstrings) for public API changes.
5. Keep PRs focused; one logical change per PR.

## Commit Messages

Use conventional prefixes: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`,
`chore:`.

## Code of Conduct

By participating you agree to the
[Contributor Covenant](CODE_OF_CONDUCT.md).
