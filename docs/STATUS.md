# Project Status

Single source of truth for measured numbers and phase progress. Update this
file in the same change that moves a number; README, SPEC, and the V4 program
log should link here instead of restating figures.

Last updated: 2026-11-11 (Phase 4 reader gate measured, version `0.3.3`).

## Measured baseline

| Signal | Value | How to reproduce |
|---|---|---|
| Full test suite | **1391 passed, 20 skipped, 2 xfailed, 2 xpassed** | `pytest -q` |
| Unit suite (CI scope) | **979 passed** | `pytest tests/unit -q` |
| Coverage (CI condition) | **56.08%** | `pytest tests/unit -q --cov=artificial_memory --cov=artificial_memory_gen` |
| Coverage floor | **55%** (`pyproject.toml`) | 1.08pt margin |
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
| 2 — Parity | **Measured (0-LLM)** | M14 flag-on conflict fires 20/20 vs 0/20 off, other 9 categories 0/180; M15.1 NOTE + both evidence 20/20. Reflection product path **drops the oldest observation 10/20** — abstraction cannot be tested until evidence is complete. |
| 3 — Measurement infra | **Done** | `run_research_smoke.py` reproduces all 0-LLM claims and exits 1 on drift; nightly workflow uploads the 3 artifacts; leak guard now scans both packages (0 gen hits); canned-answer guard + shrinking allowlist added. |
| 4 — Research holdout | **Reader gate measured** | M16 relevance-first fixes the reflection evidence lottery (**10/20 → 20/20**) and lifts the paired arena **41.5% → 51.5%** (+10pp, p=0.0037), but **distractor_resistance falls 75% → 40%** (-35pp, p=0.039). Knob stays **default off**; a guarded variant is the next experiment. **553 questions still unspent**; M9 holdout validation pending. |
| 5 — Productization/OSS | Not started | Release blockers below |

## Research state (from `design_docs/v4_world_class/V4_PROGRAM.md`)

- Best official LoCoMo F1: **54.94%**.
- Product parity M14/M15: **40% → 42%** vs benchmark **54% → 60%**.
- M14 0-LLM product path: conflict NOTE fires **20/20** flag-on vs **0/20** flag-off; all other 9 categories **0/180** (no off-path collateral).
- M15.1 composition: NOTE + both planted values co-present **20/20**; mean context ~1282 tokens.
- Reflection: **0/20** for every player. On the product path the **oldest of the three observations is missing 10/20** (all 10 failures miss exactly the oldest), so the abstraction step cannot be tested until evidence is complete. When the trait word is a broad cue (`revert`, `dependency`) it is already present 20/20; the canonical trait label (`stability`/`minimal`/`measurement`) is present only 6/20 and only because it appears in the observation text — no deterministic observation→trait lexicon is added (it would hard-code the scorer's vocabulary).
- M16 (Phase 4, 0-LLM + paired reader E2E): **`relevance_first_current`** reorders the fixed current-state pool by query relevance before tier allocation. 0-LLM: reflection evidence **10/20 → 20/20**, oldest-missing **10/20 → 0/20**; contradiction co-presence **20/20**; off-category note firing **0/180**; membership unchanged (reorder only). Paired reader (`qwen2.5:7b-instruct`, 200 questions, same frozen reader): **41.5% → 51.5%** (+10pp, 95% CI [+3.5, +16], McNemar p=0.0037; 32 conversions vs 12 regressions). But **distractor_resistance 75% → 40%** (-35pp, p=0.039; 8 regressions vs 1 conversion) — that category is designed so similarity-only ranking retrieves the wrong project's record. Therefore the knob **stays default off** (`LETHE_RELEVANCE_FIRST_CURRENT=1` to opt in); the next experiment is a guarded variant that preserves project/entity attribution. Reflection stays **0/20** on both arms even with evidence 20/20: the reader generalises to a concrete fact (`ripgrep`/`bat`/`just`), not the trait (`stability`), so the abstraction wall is now isolated and testable.
- `forb_hit`: falsified; do not use as a success metric.
- Learned reranker: weak negative (n=18). Cross-encoder: unmeasured.
- The 553-question holdout must not be consumed until the evaluation protocol is frozen.

### Determinism fix (Phase 2 finding)

The 0-LLM audits regenerated non-identically across processes (±1–3 tokens in
one row) even though every headline count was stable. Root cause: `touch()`
stamps every memory selected by one recall with `datetime.now()`, and on coarse
clocks (Windows ~1 ms) a whole recall batch shares one timestamp. Measured on
the 520-memory arena after 20 questions: **8 tie groups, largest 39 rows**.
`get_memories` ordered by `updated_at DESC` alone, so the tie group came back
in an unspecified order and paged reads / borderline budget allocations drifted.

Fix, in two layers:

1. `ORDER BY updated_at DESC, id DESC` — a deterministic tiebreak for equal
   stamps.
2. **`monotonic_now()`** — a process-wide strictly-increasing stamp used by
   `Memory.touch()` and `SQLiteMemoryStore.update_memory()`.  The tiebreak
   alone was not enough: when a batch ties, `id DESC` orders by id, but when
   the same batch gets distinct stamps it orders by true touch order, and the
   two can disagree (observed: 2 distinct outputs in 5 runs).  Strict
   monotonicity makes the relative order equal the touch order every time.

Verified stable across 5 composition runs and 3 reflection runs; all smoke
headline numbers unchanged. Regression tests:
`tests/unit/test_store_ordering_determinism.py`.

## Release blockers

1. **Canned answers in `artificial_memory_gen`** — e.g.
   `compiler/certificates/temporal_certificate.py` hardcodes `"my cousin's
   wedding"`, `"I signed a contract with my first client."`, and
   `"I got my own set of sculpting tools."`. Both guards now cover the package:
   the watched-token leak guard scans `artificial_memory` **and**
   `artificial_memory_gen` (0 hits), and `test_research_canned_answers.py`
   enforces a **shrinking allowlist** (`research_canned_answer_allowlist.yaml`)
   so the debt is visible and must be removed before release. The allowlist
   entry is the remaining blocker.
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
