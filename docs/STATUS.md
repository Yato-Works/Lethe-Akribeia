# Project Status

Single source of truth for measured numbers and phase progress. Update this
file in the same change that moves a number; README, SPEC, and the V4 program
log should link here instead of restating figures.

Last updated: 2026-11-09 (Phase 1 complete, version `0.3.3`).

## Measured baseline

| Signal | Value | How to reproduce |
|---|---|---|
| Full test suite | **1378 passed, 20 skipped, 2 xfailed, 2 xpassed** | `pytest -q` |
| Unit suite (CI scope) | **966 passed** | `pytest tests/unit -q` |
| Coverage (CI condition) | **56.06%** | `pytest tests/unit -q --cov=artificial_memory --cov=artificial_memory_gen` |
| Coverage floor | **55%** (`pyproject.toml`) | 1.06pt margin |
| Ruff (CI scope) | **clean** | `ruff check src/ tests/` |
| mypy ratchet | **1064 errors ≤ 1079 allowed** | `python scripts/check_mypy_ratchet.py` |
| Tracked repository size | ~64 MB | dominated by `benchmark_results/` (562 files) and `scripts/` (416) |

The 626 ruff findings outside CI come from `scripts/`, which the workflow does
not check. Treat that as debt, not a passing signal.

## Phase progress

| Phase | State | Notes |
|---|---|---|
| 0 — Stabilize | **Done** | API server corruption restored; 4 commits; tree clean |
| 1 — Boundary | **Core done** | Research platform lazily composed; `Turn → UnifiedProposition` adapter + round-trip and verifier integration tests. Full memory/temporal/governance sub-facade split remains. |
| 2 — Parity | Not started | M14/M15 product-vs-bench gap (40→42% vs 54→60%); reflection 0/20 |
| 3 — Measurement infra | Partial | Diff coverage, nightly benchmark reproduction, and the `artificial_memory_gen` leak-guard extension are still open |
| 4 — Research holdout | Not started | **553 questions unspent**; M9 holdout validation pending |
| 5 — Productization/OSS | Not started | Release blockers below |

## Research state (from `design_docs/v4_world_class/V4_PROGRAM.md`)

- Best official LoCoMo F1: **54.94%**.
- Product parity M14/M15: **40% → 42%** vs benchmark **54% → 60%**.
- Reflection: **0/20** for every player (structurally ineffective; decide keep-or-drop with evidence).
- `forb_hit`: falsified; do not use as a success metric.
- Learned reranker: weak negative (n=18). Cross-encoder: unmeasured.
- The 553-question holdout must not be consumed until the evaluation protocol is frozen.

## Release blockers

1. **Canned answers and persona triggers in `artificial_memory_gen`** — e.g.
   `compiler/certificates/temporal_certificate.py` hardcodes `"my cousin's
   wedding"`, `"I signed a contract with my first client."`, and
   `"I got my own set of sculpting tools."`. The leak guard currently scans
   only `src/artificial_memory` and excludes comments/docstrings.
2. **Undocumented `/ui`** — `static/index.html` (35 KB) is served although
   `SPEC.md` says no web UI ships.
3. **Docker binds `0.0.0.0:8000`** while documentation describes a loopback
   default; no worker/load test exists.
4. **Repository bloat** — benchmark result artifacts and one-off scripts are
   tracked; move results to artifacts or a separate repository.
5. **Unused dependencies** — `sqlite-utils` and `pydantic-settings` have zero
   imports in `src/`.

## Known test-environment noise

`PytestCacheWarning: could not create cache path ... .pytest_cache` appears on
Windows when the cache directory is locked. It does not affect results.
