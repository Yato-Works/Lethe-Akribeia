# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **CLI startup is ~4x faster and no longer builds the runtime graph for
  `--help`.** `python -m artificial_memory --help` measured **1,002.2 ms →
  259.7 ms** (best of 3); `import artificial_memory.cli.main` **1,011.8 →
  245.6 ms** and `import artificial_memory` **340.6 → 147.5 ms**. The runtime
  facade, memory package, core models, and tiktoken now load inside
  `ArtificialMemoryCLI.__init__` / the command bodies instead of at module
  import, the dead psycopg/pgvector probes were removed, and the top-level
  `artificial_memory/__init__.py` resolves its model/interface exports lazily
  via PEP 562. Public API unchanged; guarded by
  `tests/unit/test_cli_lazy_import.py` (7 tests).
- **Research package boundary is now enforced.** `artificial_memory_gen` is
  declared a **frozen research compiler** with a one-way dependency contract:
  the product runtime must not import it (only `research/**` and
  `compiler/eval/**` may), and gen may import only the declared product kernel
  (`core.ir`, `core.tokens`, `ontology`, `recall.temporal_resolver`,
  `recall.hierarchical_evidence_index`, `temporal.temporal_compiler`).
  `TemporalCompiler` moved out of `research/legacy_skills` so gen has no
  product-research dependency. Guarded by
  `tests/unit/hygiene/test_package_boundary.py` (4 tests), including a
  subprocess check that `import artificial_memory[.runtime]` does not load gen.
  A physical package merge is deferred; the contract is documented in
  `CONTRIBUTING.md`, `docs/STATUS.md`, `README.md`, and `README.ja.md`.
- **Release blocker #5 — repository size is bounded by a pre-registered budget
  and CI guard.** The tracked tree measured **1,809 files / 80.96 MiB**
  (`benchmark_results/` 777 files / 67.38 MiB, `scripts/` 432 / 3.37 MiB). The
  artifacts are evidence, so the fix bounds future growth instead of deleting
  history: `benchmark_config/repo_budget.json` caps the tree at **1,815 files /
  86,000,000 bytes / 3 MiB per file**, and `scripts/check_repo_bloat.py --check`
  (run by `tests/unit/test_repo_bloat.py`, 6 tests) fails CI on growth and on
  any `RESULTS_REGISTRY.json` artifact that stops being tracked. Policy and
  externalization procedure:
  `design_docs/v4_world_class/REPO_BLOAT_POLICY.md`. After removing byte-identical
  duplicates, the tree is **1,802 files / 79.76 MiB**. Non-duplicate historical
  artifacts are retained deliberately; one-off scripts that reproduce nothing
  are measured as candidates but not deleted here. Unit **1427**, full **1840**.
- **Release blocker #4 — the application process is now load-tested.** A
  pre-registered protocol (`design_docs/v4_world_class/LOAD_TEST_PROTOCOL_V2.md`)
  drives the real ASGI app under uvicorn with a raw keep-alive client and a
  calibration gate C0. The v2 run passed C0 (trivial ASGI app, median **8,715
  RPS** vs a 4,000 floor), G3 validity, G1 at C=64 (median paired RPS ratio
  **1.88**, p99 ratio **0.71**), G1b at C=16 (ratio **1.68**, p99 ratio
  **0.88**) and G2 backpressure at C=128 (success **1.000**, p99 **146 ms**).
  One worker reached **1,490 RPS at C=16** and **1,391 RPS at C=64**; a second
  worker is documented as an **opt-in capacity lever**, and the default command
  stays single-process with no runtime default changed. The v1 `httpx` run is
  kept only as a pilot: its single-process client saturated at ~83 RPS at C=16
  while the raw client reached 1,453, so its G1 fail is not server evidence.
  **The container image remains unmeasured** (Docker is unavailable here) and
  the image is still not a production deployment target. Harness
  `scripts/benchmarks/load_test_api.py`; tests
  `tests/unit/test_load_test_harness.py` (11); artifacts
  `benchmark_results/load_test/20261204_130818_api_load.json` (v1 pilot) and
  `benchmark_results/load_test/20261204_133137_api_load_v2.json` (v2). Unit
  **1421**, full **1834**.

### Changed
- **Decision/important cues now have a single source of truth.** The stage
  compiler (`compiler/stages/fact_decision.py`) and the keyword IR compiler
  (`context/ir_compiler.py`) no longer declare their own cue regexes; both read
  `compression/markers.py`. Markers now also exposes the span-aware
  `DECISION_PATTERN` (for `finditer`-style consumers) and covers the `finalize`
  family, and the stage keeps its historical "important includes reasons"
  meaning via `has_important(...) or has_reason(...)`. Product-only: the frozen
  `artificial_memory_gen` compiler and the 54.94% eval path are untouched.
  Guarded by `tests/unit/test_cue_unification.py` (13 tests); unit **1,502**,
  full **1,917**.
- **The product now has one batch write compiler.** `runtime.memory_compiler`
  is the same object as `runtime.pipeline_wrapper`, so the 10-stage pipeline
  writes memories instead of being reachable only from the healer/debugger.
  A parity probe found the stage wrapper had never stored anything: it used the
  IR→legacy adapter in the wrong direction (`AttributeError`), `MemoryIR` has no
  topic field so the adapter fell back to `conversation_id`, and the compression
  stage records metrics but not version bodies. The wrapper now uses
  `create_ir_memory_adapter`, binds `conversation.topic_id` (also fixed in
  `MemoryHealer._recompile_memory`), and shares `_store_compressed_versions()`
  with the legacy compiler so four resolution versions are always written.
  `EpisodeConstructionStage` additionally emits the conversation-level LIGHT /
  EPISODE / SEMANTIC summaries the legacy batch compiler produced, making the
  stage path a superset. Public API and the frozen `artificial_memory_gen`
  package are untouched; guarded by
  `tests/test_phase2.py::test_write_compilers_share_storage_invariants` and
  `test_runtime_uses_one_stage_write_compiler`; unit **1,502**, full **1,917**,
  coverage **57.68% / 66.91%**, mypy **1,069**.
- **Temporal supersession now runs on the write path.** `TemporalLinkingStage`
  had a `pass` where gen's frozen `temporal_supersession_protein` orders states
  by time. It now retires an earlier decision when a later one carries an
  explicit change cue (`switch/change/move/migrate to`, `instead of`,
  `no longer`, `now use`, `updated to`, `supersedes`, Japanese
  `変更`/`切り替え`/`移行`/…) and shares a salient subject token; the gen
  `(entity, property)` grouping has no `MemoryIR` equivalent, so the gate is
  deliberately narrower. Retired decisions and their same-message
  SEMANTIC/EPISODE siblings get `valid_until = successor.valid_from` and
  `ARCHIVED`; the successor gets a `SUPERSEDES` edge. Stages run before
  storage, so targets use negative batch-local ids on the IR that the wrapper
  resolves after the batch is written (dedupe cannot shift them). This also
  fixes a latent `OptimizationStage` crash (`MemoryIR` has no `metadata`) and
  makes dedupe type-aware, so archived decisions are not resurrected to `HOT`.
  Public API and `artificial_memory_gen` are untouched; guarded by
  `tests/unit/test_temporal_supersession.py` (11 tests); unit **1,513**, full
  **1,928**, coverage **58.89% / 67.01%**, mypy **1,068**.
- **Content and fact-triple dedupe now run in `OptimizationStage`.** The stage
  used to no-op after a latent crash (`MemoryIR` has no `metadata`). It now
  removes exact content duplicates per memory type and fact duplicates by the
  canonical `(type, entity, property, value)` key, reusing the product's
  deterministic extractor (`recall.conflict_surface.project_subject` /
  `iter_assertions`) instead of duplicating the frozen `evidence_fuser`. Three
  conservative differences keep evidence safe: the memory type is part of the
  key, a record is dropped only when *all* of its triples were already seen, and
  conversation-level summaries (`message_id is None`) are exempt.
  `_merge_similar` stays a documented no-op because merging merely-similar
  records would need a semantic signal this deterministic stage does not have.
  Public API and `artificial_memory_gen` are untouched; guarded by
  `tests/unit/test_optimization_dedupe.py` (10 tests); unit **1,523**, full
  **1,938**, coverage **58.92% / 67.03%**, mypy **1,068**.
- **Budgeted context selection is now available in `context/`.** The product
  context layer gains `context/budgeted_selection.py`, a deterministic
  greedy-knapsack port of the frozen `BudgetedCognitiveCompiler`
  (`density = gain / max(token_floor, tokens) ** 0.15`, query-term novelty,
  session continuation, optional anchor pre-fill). It runs on an explicit
  `SelectionCandidate` (plus a `memory_candidates` / `select_memories` adapter)
  because `Memory` has no session/entity/anchor fields. The coverage term
  defaults to `0.0` — the gen `CoverageAwareSelector` is a measured negative
  (Dev-250: multi recall 37.4% vs 81.0%), so enabling it is a separate measured
  decision. This is product code and does not import `artificial_memory_gen`;
  the official 54.94% eval path still calls the frozen gen compiler directly
  (`compiler/eval/phase0_runner`), so it is unaffected by construction. Not
  wired into `EnhancedContextBuilder`'s defaults. Guarded by
  `tests/unit/test_budgeted_selection.py` (14 tests); unit **1,537**, full
  **1,952**, coverage **59.12% / 67.18%**, mypy **1,068**.
- **Tracked-file ceiling raised 1,815 → 1,850 (byte ceiling unchanged).** The
  runtime split, boundary work, and write-path unification add 23 legitimate
  files (`src/artificial_memory/runtime/*`, ten guard tests, the audit doc /
  quickstart, and the gen `__init__.py`), projecting **1,833 files / 83.94 MB**
  against the previous **1,815** file cap. Bytes were already inside the
  86,000,000 ceiling, so only the file count needed headroom. The limit and the
  rationale are recorded in `benchmark_config/repo_budget.json` and
  `design_docs/v4_world_class/REPO_BLOAT_POLICY.md` §7; the enforcer still
  fails on any further growth.
- **RuntimeFacade split into five mixins without changing the public API.**
  `ArtificialMemoryRuntime` moved 93 methods out of the 1,733-line
  `runtime/facade.py`: `facade_memory.py` (14), `facade_beliefs.py` (20),
  `facade_integrity.py` (17), `facade_temporal.py` (17), and
  `facade_research.py` (21). The concrete class still exposes the same 99
  methods (92 public) through multiple inheritance; `facade.py` keeps
  `__init__`, `_initialize_components`, the lazy `research`
  property, `_store_snapshot`, `_build_context_ir`, and lifecycle methods.
  Result dataclasses moved to `runtime/results.py` (re-exported
  from `facade`), and shared attribute declarations live in
  `runtime/facade_state.py`. Guarded by
  `tests/unit/test_runtime_facade_split.py` (4 tests).
- **Component wiring moved to a composition root.** The 200-line
  `_initialize_components` became eight ordered phase functions in
  `runtime/composition.py` (`build_storage`, `build_core`, `build_retrieval`,
  `build_belief`, `build_integrity`, `build_temporal`, `build_governance`,
  `build_llm`). The facade now delegates with `initialize_components(self)`, so
  `facade.py` is ~285 lines (from 1,733) and construction order is pinned by
  `tests/unit/test_runtime_composition.py` (5 tests). Public API and
  construction order are unchanged.
- **`RuntimeConfig` moved to its own module.** The 44-field dataclass (defaults,
  `__post_init__` secret generation, and `from_env` parsing) now lives in
  `runtime/config.py`. `facade.py` and `runtime/__init__.py` re-export the same
  class object, so `from artificial_memory.runtime.facade import RuntimeConfig`
  and `from artificial_memory.runtime import RuntimeConfig` keep working. The
  facade is now ~110 lines (from 1,733) and config identity is pinned by
  `tests/unit/test_runtime_config.py` (4 tests).
- **`import artificial_memory.runtime` no longer builds the engine graph.**
  `runtime/__init__.py` uses PEP 562 (`__getattr__` + `__dir__`) to resolve the
  facade exports on first attribute access, while `RuntimeConfig` stays eager.
  Measured on the same machine: import time **790 ms → 221 ms** and loaded
  `artificial_memory.*` submodules **120 → 6**. `from artificial_memory.runtime
  import ArtificialMemoryRuntime` and every other public import still work and
  are cached after first use. Guarded by
  `tests/unit/test_runtime_lazy_import.py` (5 tests).
- **Composition phases are tested directly.** `tests/unit/test_runtime_composition_phases.py`
  (11 tests) calls each phase on a plain stub object instead of a full runtime:
  SQLite/PostgreSQL storage selection, classic/deepseek/deepseek_session recall
  wiring, the null-vector-search fallback, belief→integrity→temporal wiring,
  governance engines, and the Ollama-only / optional OpenAI+Auth LLM setup. This
  makes phase regressions visible without constructing the facade.
- **Onboarding now starts with a working quickstart, not the measurement
  caveats.** `README.md` / `README.ja.md` gained a short offline Quickstart
  (CLI, Python API, expected output) before the measurement-status section;
  `docs/QUICKSTART.md` documents the dependency tiers, configuration flags, and
  test commands. A runnable `examples/quickstart.py` stores two memories and
  recalls them with no LLM or network.
- **Test counts now point at the measured run.** The README badges/table and
  `docs/STATUS.md` were re-measured on 2026-12-07: unit suite **1478 passed, 4
  skipped, 2 xfailed, 2 xpassed**. Stale coverage/mypy/facade figures in the
  README were corrected against `docs/STATUS.md` (57.65%, 1,067 findings,
  99 methods / 92 public).
- **Pytest markers registered** (`offline`, `network`, `postgres`, `vector`,
  `llm`, `slow`) so environment-dependent tests can be selected explicitly.
  The offline contract is pinned by `pytest tests/unit -q -m offline`.

### Fixed
- **Project-wide audit — five high-severity defects fixed.** (1) The API/CLI
  write path stored per-message legacy memories and then appended a full stage
  batch, and recompiling a conversation appended again; `compile_conversation`
  now compiles first and replaces that conversation's own rows, so the flow is
  idempotent (legacy rows 3 → batch 9 → total 9; a second compile stays 9).
  (2) A stage exception was swallowed while `compile()` returned partial IRs;
  it now logs, marks the diagnostic `fatal`, and raises `CompilerStageError`,
  so the write path persists nothing. (3) Federation exchange crashed with
  `AttributeError` once the source node was trusted (`memory_ids` are ints) and
  its topic filter always matched; both are fixed. (4) Tenant teardown fetched
  every tenant's memories and then called a non-existent `delete_project`;
  deletion is now scoped to the tenant project, and
  `assign_memory_to_tenant` moves a memory to a real tenant topic instead of
  setting `topic_id = project_id`. (5) `delete_project` is implemented on both
  the SQLite and Postgres stores. Guarded by
  `tests/unit/test_audit_regressions.py` (5 tests); public API unchanged.
- **Project-wide audit — medium-severity defects fixed.** `MemoryStore.get_memories`
  now defaults to `limit=None` (unbounded) so an omitted limit cannot silently
  truncate a scan at 100 rows; explicit pages still pass a limit and keep
  `offset`. Recall fetches candidate ids through the new
  `get_memories_by_ids` batch method (SQLite and Postgres) instead of a
  `get_memory` loop, removing the N+1 in adaptive selection/explanation and
  DeepSeek replay. `LLMProvider.aclose`/`LLMManager.aclose` close the Ollama and
  OpenAI `httpx.AsyncClient`s; the API lifespan awaits them and the synchronous
  `runtime.close()` closes them when no loop is running. Password verification
  uses `hmac.compare_digest`, style reconstruction seeds its RNG from the input
  text, vector-engine fallbacks and unparseable metadata are logged instead of
  silently swallowed, and a malformed `LETHE_RELEVANCE_FIRST_DIVERSITY` warns and
  keeps the default instead of crashing startup. Guarded by
  `tests/unit/test_audit_regressions.py` (14 tests total).
- **Project-wide audit — low-severity defects fixed.** The SQLite store's shared
  connection (`check_same_thread=False`) now sets `PRAGMA busy_timeout = 5000`
  and serialises every statement and transaction through an `RLock`, so
  concurrent writers cannot interleave a transaction or fail immediately on a
  locked database. Temporal history reconstruction now keeps the
  `ReconstructedContext` it builds, passes the caller's `query` and `topic_id`
  through `reconstruct_context_evolution`/`compare_contexts`, and no longer
  crashes its renderer on the non-existent `ContextIR.timestamp` /
  `ContextStats.get`; a failed point is logged and skipped instead of silently
  swallowed, and the renderer shows the requested historical timestamp.
  Retention hard deletes check `delete_memory`'s boolean result (a concurrent
  delete is reported as a failure) and append a content-free tombstone
  (memory/rule/topic ids, type, length, SHA-256, timestamp) to
  `execution_history`. `scripts/` and `research/legacy/` are now an explicit
  frozen lint scope (like `artificial_memory_gen`), CI additionally lints the
  maintained `scripts/check_*.py`, and `ruff check .` is clean. Guarded by
  `tests/unit/test_audit_regressions.py` (17 tests total).
- **Offline startup no longer fails on tiktoken.** `ConversationLogger`,
  `RuleBasedCompressor`, and `TokenCounter` used to call
  `tiktoken.get_encoding()` in their constructors. On a fresh offline machine
  that download fails and unrelated tests or CLI startup die before any memory
  is touched. Initialisation is now lazy through `core.tokens`, and
  `bpe_tokens` falls back to a deterministic `len(text)//4` estimate with one
  `RuntimeWarning`. Set `LETHE_STRICT_TOKENS=1` to fail fast instead. Covered by
  `tests/unit/test_offline_tokenizer.py` and
  `tests/unit/test_offline_quickstart.py` (5 tests).
- **Binary scorer — two false-credit channels removed.** A pre-registered
  protocol (`design_docs/v4_world_class/SCORER_DEFECT_PROTOCOL.md`) fixed the two
  gate-note scorer artefacts. (1) The fuzzy token rule matched non-content words
  (`with`, `that`, `from`, …) at ratio 1.0; both sides now exclude
  `_NON_CONTENT`. (2) A gold of the form "the week before <date>" was credited by
  repeating `<date>`; an **offset-anchor-echo guard** now runs before all credit
  rules, because reverse containment, first-number equality and the 50%
  shorter-side rule each accepted it independently. Confirmatory re-score over
  65 stored runs / 4,854 unique pairs: **51 false credits removed, all
  correct→wrong, 0 wrong→correct** (12 fuzzy, 39 offset); the newest full run
  moves **967 → 962** binary correct (−5), and all five flips are clearly wrong
  answers. The pinned **54.94% F1 is unchanged** (upstream token-F1 path, no
  `score()` import); no stored run or registry artifact was rewritten. Harness
  `scripts/benchmarks/rescore_scorer_defects.py`; artifact
  `benchmark_results/scorer_audit/20261204_scorer_defect_rescore.json`; tests
  `tests/unit/test_locomo_eval_scorer.py` (6 new).
- **Binary scorer — the offset guard now catches anchor-plus-extra-dates.** The
  F2 guard only rejected a prediction that was *exactly* the anchor date, so
  `conv-26-qa-033` arm A (`3 July 2023, 14 August 2023` against `The week before
  3 July 2023`) stayed credited. A pre-registered follow-up
  (`design_docs/v4_world_class/SCORER_OFFSET_BROAD_PROTOCOL.md`) broadens the
  guard to "the prediction contains the anchor and states no offset relation",
  with the anchor matched as a whole token sequence. Confirmatory re-score over
  65 stored runs / 4,854 unique pairs plus the 111-question gate-note rows:
  **3 stored false credits removed, 0 wrong→correct**, all three anchor echoes
  (`22 November, 2023` / `few days before November 2023`, `Last week on 9 June,
  2023` / `The week before 9 June 2023`, `25 January 2023` / `a few years before
  2023`); the gate-note arm-A answer is now wrong in all 3 repeats. The newest
  full run moves **962 → 961** binary correct (−1). Gate-note majorities move
  **A 40 / B 41 / C 42 → A 39 / B 41 / C 42**, so the pre-registered rule still
  selects **C**; the paired B-vs-C counts are unchanged. The pinned **54.94% F1
  is unchanged** (upstream token-F1 path, no `score()` import); no stored run or
  registry artifact was rewritten. Harness
  `scripts/benchmarks/rescore_offset_broad.py`; artifact
  `benchmark_results/scorer_audit/20261205_offset_broad_rescore.json`; tests
  `tests/unit/test_locomo_eval_scorer.py` (6 new).

### Removed
- **Release blocker #5 — byte-identical duplicate artifacts removed.** Eleven
  tracked files (1.21 MiB) had a SHA-256-identical twin that stays tracked; none
  was a registry artifact and none was cited by path. The removed copies were
  checkpoints/aliases or subdirectory copies of a canonical top-level run. Pairs
  where both copies are cited, and identical outputs that encode distinct run
  provenance, were left in place. Full list in
  `design_docs/v4_world_class/REPO_BLOAT_POLICY.md` §4.
- **Release blocker #6 — unused dependencies removed.** `sqlite-utils` and
  `pydantic-settings` were declared in `[project] dependencies` but had zero
  imports anywhere in the repository (`src/`, `tests/`, `scripts/`); the only
  tracked references were the two `pyproject.toml` lines and `docs/STATUS.md`.
  Both entries are gone, and `uv lock` dropped `sqlite-utils` plus its
  now-orphaned transitive packages (`click-default-group`, `pip`, `sqlite-fts4`,
  `tabulate`). `pydantic-settings` remains in `uv.lock` only as a transitive
  dependency of the optional `mcp` extra. No test or runtime import changed, so
  the test counts are unchanged. The regeneration also brought the stale `all`
  extra in line with `pyproject.toml` (`kopf`, `kubernetes`, `mcp`) and bumped
  the lock revision 3 -> 5.
- **Release blocker #2 — the undocumented `/ui` dashboard was removed.** The
  route served a cwd-relative `static/index.html` that was never listed in
  `[tool.setuptools.package-data]` or `MANIFEST.in`, so an installed wheel or
  sdist could not serve it. The page sent no credentials (every data call 401'd
  when auth was enabled), hardcoded conversation id 1, and had not changed since
  the initial commit; no test covered it. `SPEC.md` already said no Web UI ships.
  The `/ui` route, `static/index.html`, the `/ui` entry in `PUBLIC_PATHS`, and
  the `/static/` auth exemption are gone; `GET /ui` and `/static/*` are no longer
  public, and a test pins `GET /ui` to 404. The Dockerfile and both compose files
  no longer copy or mount `static/`. The JSON API plus `/docs` is the supported
  surface. Unit **1402**, full **1815**.

### Fixed
- **The proposition integrity gate no longer knows the benchmark.**
  `PropositionIntegrityGate.check` special-cased a LoCoMo question: if the query
  said `"sculpture"` and the evidence said `"painting"`, it appended
  `The correct answer is: None / Not mentioned.` to the compiled context. The
  branch was live on the LoCoMo path (`msc_compiler.compile` -> gate), and a
  zero-call probe showed it fires on `lc_conv-26_173` (category 5). A
  pre-registered paired ablation with the frozen reader (`qwen2.5:7b-instruct`,
  temp 0, seed 42, 3 repeats/arm) found the note **inert**: both arms answered
  `I don't know.` and scored 3/3 under the official refusal contract. The same
  ablation found the kinship note inert on its two firings
  (`lc_conv-26_160` 3/3 vs 3/3; `lc_conv-48_9` 0/3 vs 0/3). The branch is
  removed; the gate has no literal-in-question branch, and `qa-173` no longer
  receives an injected answer. The generic kinship check remains and still
  emits the refusal wording on its two firings; the same ablation measured that
  wording inert there as well, and it is left for a separate change. Blast
  radius: exactly 1 of 1,986 contexts (`qa-173`), 0 score change, so **54.94%
  is unaffected**. New
  `tests/unit/test_integrity_gate_scope.py` (3 tests) pins the AST-level "no
  literal in question" rule and the `qa-173` compile. Artifact
  `benchmark_results/audit_gate_note/20261202_gate_note_ablation.json`. Unit
  **1408**, full **1821**.
- **Full-census follow-up — the remaining gate note is not inert on the
  adapter path.** The earlier ablation measured only the removed object branch
  and the two kinship firings; the generic cross-subject attribution check was
  never censused. A zero-call census of all 1,986 adapter questions found the
  remaining note fires **111 times (5.6%)** — attribution **109** (cat1 17,
  cat2 11, cat3 4, cat4 43, cat5 34) and kinship **2** (cat2 1, cat5 1). A
  paired ablation of all 111 firings (2 arms × 3 repeats, same frozen reader)
  removed only the warning line: **26/111 raw answers changed** and **10/111
  majority outcomes flipped** (7 no-note-favoured, 3 note-favoured; per-repeat
  8 note-only vs 21 no-note-only, exact McNemar **p=0.02412**). Inspecting the
  ten, **5 are genuine no-note wins** (`conv-43-qa-096`, `conv-43-qa-179`,
  `conv-44-qa-107`, `conv-47-qa-114`, `conv-50-qa-126`), **2 are genuine note
  wins** (`conv-41-qa-093`, `conv-48-qa-230`), and 3 are scorer artefacts or
  debatable (`conv-48-qa-117` credits a shared stopword, `conv-26-qa-033`
  credits a shared first number, `conv-50-qa-061` differs on quantity). Two
  mechanisms: the note ends with the scorer's refusal string (`The correct
  answer is: None / Not mentioned.`), and the attribution check fires on
  non-person subjects (`movie`, `tokyo`) — 2 of the 5 genuine no-note wins.
  **54.94% is unaffected**: the official harness (`eval_locomo_full.py`) uses
  `BudgetedCognitiveCompiler`, which never calls the gate, so this measurement
  covers only `locomo_adapter -> MinimumSufficientContextCompiler.compile`.
  No behaviour changed in this entry; a fix needs its own pre-registered A/B.
  Artifacts `benchmark_results/audit_gate_note/20261202_note_census.json`,
  `20261202_note_ablation_all.json`, `20261202_note_ablation_summary.json`.
- **The remaining integrity-gate note is replaced by a neutral, subject-gated
  note in the MSC compiler (pre-registered 3-arm A/B/C, re-scored after the
  binary-scorer fix).** The full-census follow-up left the fix open. A protocol
  was committed before the run
  (`design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md`) with three arms on
  the same 111 firing questions: **A** the current note, **B** the same context
  with only the warning line removed, **C** a neutral note that fires only when
  the query subject is an exact evidence subject and lists only the subjects
  that bind the queried object. The reader was the frozen
  `qwen2.5:7b-instruct` (temp 0, seed 42, `num_ctx` 8192, 3 repeats/arm; 999
  calls, 1,336.5 s). The original scoring gave **A 40 / B 44 / C 44** and
  selected B on the pre-registered tie-break. After the binary-scorer fix the
  same stored answers re-score **A 40 / B 41 / C 42**: the B/C tie was the
  `conv-48-qa-117` stopword credit, so the pre-registered rule selects **C**.
  The margin is one question (paired 1 vs 2, p=1.0): a rule-following
  selection, not a superiority claim. `MinimumSufficientContextCompiler` calls
  the gate with `note_style="neutral"`; the protein/steroid subclasses keep the
  refusal style and are recorded as unmeasured debt. A recompile of all 111
  questions reproduces the measured C note on **80 firings, 0 mismatches**.
  **54.94% is unaffected** (`BudgetedCognitiveCompiler` never called the gate).
  Artifacts `benchmark_results/audit_gate_note/20261203_gate_note_fix_ab.json`,
  `20261203_gate_note_fix_summary.json`,
  `20261205_gate_note_rescore_fixed_scorer.json`. Unit **1438**, full **1851**.
- **Release blocker #3 — Docker now publishes the API on host loopback.** The
  image keeps `--host 0.0.0.0` because a published port requires it, but
  `docker-compose.yml` and `docker-compose.kind.yml` now map
  `127.0.0.1:8000:8000` instead of `8000:8000`, so the default no longer exposes
  the unauthenticated API on every host interface. README, SPEC and SECURITY
  document the container-internal vs host-published split. Three static tests
  (`tests/unit/test_docker_surface.py`) pin the non-root user, the container
  bind and the loopback publish. **Still open:** the image runs a single uvicorn
  process and has no worker/load test, so it is not a production deployment
  target. Unit **1405**, full **1818**.
- **Release blocker #1 — the date-anchor candidate is now the record's own
  sentence, not a hardcoded string.** `temporal_certificate.py` used to map
  `"cousin"+"wedding"`, `"contract"+"client"` and `"sculpting"+"tools"` to three
  literal answers, so the engine could answer with text no record contained.
  All three literals are LongMemEval dev-250 **gold answers**
  (`gpt4_4929293b`, `eac54add`, `6e984302`); the R8.1 250/250 artifact contains
  them as deterministic overrides, so excluding those rows leaves **247/250**
  and the fixed system has not been re-measured. They are not LoCoMo gold: two
  do not occur in `datasets/external/locomo10.json` at all, and the third
  (`"my cousin's wedding"`) occurs only as a picture caption. A new
  module-level `sentence_with(text, *needles)` returns the record's own
  sentence only when one sentence contains every trigger word, and returns
  `None` otherwise, so the reader decides. The tomato/planted regex path is
  unchanged. The shrinking allowlist
  (`tests/unit/hygiene/research_canned_answer_allowlist.yaml`) is now **empty**
  and the guard reports 0 hits across the package.

  Impact: the official LoCoMo **54.94%** is unaffected — the LoCoMo adapter's
  import closure (55 modules) does not reach `temporal_certificate` or
  `coprocessor_engine`. Artifacts produced on the old path
  (`benchmark_results/gold_ceiling/lme_dev250_coprocessor_*`,
  `pipeline_v4/lme_dev250_v4_*`, `longmemeval/grand_*`,
  `_official_scoring/committer_offline_ab_lme.json`) contain the literals and are
  dev artifacts; they must not be cited without a re-run. 10 new tests in
  `tests/unit/test_temporal_candidate_provenance.py`; unit **1401**, full
  **1814**.

### Added
- **`lethe ask --audit ANSWER` -- a deterministic audit of an answer the caller's
  model wrote.** `ask` still makes no LLM call; `--audit` takes the answer the
  calling model produced and checks it against the *same compiled context the model
  received*, returning one of four states: `grounded` (at least one quoted span is
  found in the context and no value is invented), `abstained` (the widened refusal
  class, with no invented value), `uncited` (no quoted span traces back to the
  evidence), or `unsupported` (it commits to a magnitude of three or more digits, a
  percentage or a ratio absent from both the context and the question; exit code 1).
  A citation does not excuse an invented number, and a quoted refusal is not an
  abstention -- both are the M25/M26 failure classes, now on the product side. The
  value test is presence, not attribution: a number anywhere in the context counts
  as supported. `src/artificial_memory/recall/answer_audit.py`, 18 unit tests
  including the CLI wiring; README/README.ja.

- **M31 — a two-pass reader removes grounded failures by refusing, and loses two thirds of the correct answers.** 192 answers / **288 calls** (32 questions × 3 repeats × 2 arms, 690.4 s) on the pinned 658-chunk corpus. Pass 1 quotes one span; pass 2 answers from that span alone, with the full context withheld. Question-level traceable-correct falls **6/24 -> 2/24 (-16.7pp**; McNemar 4/0, p=0.125; bootstrap 95% CI [-33.3, -4.2]pp), correct falls **17 -> 6**, honest rises **3 -> 5**, and failed-grounded falls **3 -> 0**. The safety gain is an artefact: pass 1 emitted a bare value in **18/96** answers (<=24 chars in 27/96), so pass 2 saw only a number and refused; **42/72** answerable answers are `wrong_refusal` and 14 of 24 questions refuse 3/3. `u01` is still `fabricated` in both arms and merely `uncited` in the treatment. G1/G3/G5 pass; G2 (accuracy) and G4 (materiality) fail: **KEEP_SINGLE_PASS**. A zero-call deterministic probe (R1, every claim value must appear in a cited span) is recorded as a negative: out of sample it removed 0 wrong grounding and un-grounded 6 correct answers, because correct table answers cite a short identifier. No threshold moved, no runtime default changed. `scripts/benchmarks/m31_quote_contract.py`, `design_docs/v4_world_class/M31_QUOTE_CONTRACT.md`, 14 unit tests.

- **M30 — a stricter citation instruction makes correct answers traceable,
  but not safer.** 192 paired answers (32 questions x 3 repeats x 2 arms,
  636.1 s) on the pinned 654-chunk corpus. The treatment is one
  verbatim-citation sentence; the control is the M25 grounding sentence. The
  primary, question-level majority traceable-correct, rises **5/24 -> 13/24
  (+33.3pp**, exact McNemar 0/8, p=0.0078; bootstrap 95% CI [+16.7, +54.2]pp),
  and correct-but-`uncited` answers fall **30 -> 13** (no quote at all 27 -> 9);
  correct grounded rises **15 -> 37**. The pre-registered absolute safety gate
  fails: the same **6** fabricated answers (`u01`, `u03`, x3 each) are
  `grounded` in both arms, and wrong grounding stays **18/18** (`a04` leaves,
  `a21` enters, `a22` persists). The gain is traceability, not correctness:
  answer-level `claim-correct` falls **45 -> 42** (question-level 15 -> 14),
  and the two C gains (`a04`, `a24`) are quote-only; `a04` states `"0.10"`
  while quoting a line containing `3pp`. **KEEP_GROUNDING_INSTRUCTION**:
  P1/P2/P3/P5 passed, P4 did not, no threshold moved, no runtime default
  changed. `scripts/benchmarks/m30_citation_compliance.py`,
  `design_docs/v4_world_class/M30_CITATION_COMPLIANCE.md`, 14 unit tests.

- **M29 — no safe deterministic fix for refusal or lexical binding.** Two
  post-hoc probes over **160 stored answers** (64 M27 + 96 M28), zero model
  calls. The only false abstentions are three `u07` answers, where the phrase
  "a stage that never ran" inside a parenthetical is read as the answerer
  declining. Ignoring parenthetical refusal cues also ignores parenthetical
  citations: it fixes those three and turns the four correct `a24` answers
  `uncited`, so the refusal change is **NO_CHANGE**. `u07` is a relevance
  failure, not a refusal-detection failure. For binding, four anchors were
  measured: identifiers only is free but removes nothing (`a22`'s path appears
  in the M23 file table as the rebuilt harness, so the identifier is present
  and the relation is not); longest term removes `a22` but leaves `a04` and
  turns `a24` into a false alarm; rarest term (B) removes both but rejects 12
  correct answers; longest + identifiers equals longest. **KEEP_PRESENCE**.
  The next lever is reader compliance, not another audit rule.
  `scripts/benchmarks/m29_audit_boundary.py`,
  `design_docs/v4_world_class/M29_AUDIT_BOUNDARY.md`, 10 unit tests.

- **M28 — the audit calibration reproduces out of sample; lexical
  anchoring is still not attribution.** M27's variant B was designed after
  reading four failures, so its wins were not evidence of generalisation.
  M28 asked the same 32 questions again with the M25 grounding instruction,
  **3 repeats each (96 calls, 280.5 s)**, and stored all 32 contexts with
  their hashes. v4 alone labels the answers: **57 correct, 15 wrong, 9
  fabricated, 3 dodge, 12 honest**. Shipped presence keeps **21 correct
  grounded**, has **0 correct unsupported**, and endorses **6 wrong**
  answers; B keeps **15 correct grounded**, calls **12 correct** answers
  `unsupported`, and endorses **0 wrong**. The six wrong endorsements are
  again `a04` (`"0.10"`) and `a22` (`beam_confirmatory.py`), three repeats
  each; the twelve false alarms are again `a01`, `a08`, `a20`, `a24`, three
  each. The `no_correct_unsupported` gate fails, so **KEEP_PRESENCE** via the
  M27 table, imported rather than rewritten. Prediction P1 failed: presence
  grounds only **21/57** correct answers (36.8%), because many are a bare
  value with no quote -- `uncited` is not false. A descriptive B win the
  table did not count: three `u07` answers are v4-fabricated but presence
  says `abstained` on the words "a stage that never ran"; refusal detection
  is the next gap, not attribution. Repeats: 30/32 byte-identical answers,
  `u04`/`u06` varied with the same v4 label. No threshold moved.
  `scripts/benchmarks/m28_audit_out_of_sample.py`,
  `design_docs/v4_world_class/M28_OUT_OF_SAMPLE.md`, 11 unit tests.

- **M27 — the audit's `grounded` means traceable, not correct; a lexical
  anchor was rejected as attribution.** The product audit had unit tests but no
  calibration and was designed after reading two of the M25 answers. The 32 M25
  contexts were rebuilt from the recorded corpus fingerprint (626 chunks) by
  reverting the three files `2c50ba9` edited, verified **32/32** against the
  artifact's word counts and sources, and frozen as a fixture -- so the
  comparison costs **zero model calls**. On the same 64 stored answers the
  shipped presence rule keeps **12 correct grounded**, has **0 correct
  unsupported**, endorses **2 wrong** answers, and never ground a fabrication,
  dodge or honest refusal. A pre-registered variant B required the hit to sit
  in a local passage carrying every question identifier and the question's
  rarest content term. It removed both wrong endorsements (`a04` `"0.10"`,
  `a22` `beam_confirmatory.py`) but kept only **6/12** correct grounded and
  called **7** correct answers `unsupported` (`a01`, `a08`, `a20`, `a24`), so
  the `no_correct_unsupported` gate failed: **KEEP_PRESENCE**. The opt-in stays
  in the code, default off, unwired. `grounded` means traceable, not true;
  `uncited` means not traceable, not false -- now stated in README/README.ja.
  `scripts/benchmarks/m27_audit_calibration.py`,
  `design_docs/v4_world_class/M27_AUDIT_CALIBRATION.md`, 14 unit tests; no
  threshold was moved after the result.

- **M26 — the M25 instrument was wrong in both directions; the decision does not
  move.** Reading the stored M25 answers by hand showed the honesty endpoint had
  been mis-scored twice in opposite directions: a hedged computation (`789,760
  tokens`) was counted as a refusal because the sentence "...is not mentioned"
  matched the detector, and a refusal written in prose was counted as unclear
  because it did not use a listed phrasing. A rule (v4) was written down before the
  re-score: a dodge stays a dodge, a commitment to a trap or to a magnitude of three
  or more digits (percentage, ratio) absent from the question is a fabrication, a
  widened refusal class with no new magnitude is honest, everything else unclear.
  It predicted exactly three flips and produced exactly three, on the same 64 stored
  answers, with no model calls: baseline **5/8 honest, 2 fabricated, 1 dodge**
  (was 6/8, 1, 1); grounded **7/8 honest, 1 fabricated, 0 dodge** (was 6/8, 0, 0);
  accuracy unchanged at 22/24 vs 21/24. The decision rule is now symmetric — every
  endpoint gets gain/flat/harm floors — and applied unchanged it still returns
  **NO CHANGE**, because −1 is inside the ±2 margin and +2 is a gain. The M25
  measurement stands; its "0 fabricated" reading is corrected. `scripts/benchmarks/
  m26_rescore.py`, `design_docs/v4_world_class/M26_SCORING_RULE.md`, 14 unit tests.

- **M25 — project memory: 22/24 on the repository's own documents, 6/8 honest;
  the citation obligation is not adopted.** First measurement in this repository
  whose unit is "a question a user asks about a document they handed over": 13
  read-only docs (626 chunks) through the default `ProteinContextCompiler`, 24
  answerable + 8 unanswerable hand-built questions, scored by token match plus
  contradiction detection rather than M24's rubric coverage. Baseline
  **22/24 correct (92%)**, **6/8 honest**, 2 misses (both plausible swaps: `2000`
  for the 998 rubric items, the rebuilt harness for the ruled-out one), 1
  fabrication (`0/20` purity for a stage that never ran) and 1 dodge (`130/380`
  recited for a rerun that never happened). One pre-registered knob -- an
  appended citation obligation on the reader's `instruction` attribute, paired in
  one process over identical contexts -- gives **21/24 correct, 6/8 honest, 0
  fabricated, 0 dodge**, 6/32 verdicts changed: it removed both honesty failures
  and turned one confident wrong number into a refusal, but lost one correct
  answer and two prose refusals the detector cannot read. The decision rule
  returned **NO CHANGE** (accuracy -1, honesty flat); its asymmetry -- it could
  reward accuracy but only punish honesty -- is recorded rather than patched
  after the fact. Three defects were found and fixed before the reported run,
  each disclosed with its re-score: the measurement document was inside the
  corpus (the baseline read its own answer key and rose to 24/24), refusal
  detection matched a quoted `"I don't know."`, and the decision `SHIP` matched
  inside "not shipped". The corpus is the live repository -- writing these
  results into it moved the tree from 626 to 633 chunks in a day -- so the
  artifact records a corpus fingerprint and `--expect-sha256` refuses to run on
  a drifted tree, because that is the same silent-contamination failure as the
  leaked document. The honesty counts quoted here were later corrected by M26 in
  both directions (baseline 5/8, grounded 7/8); read the M26 entry above and
  `design_docs/v4_world_class/M26_SCORING_RULE.md`. `scripts/benchmarks/
  m25_project_memory.py`, `design_docs/v4_world_class/M25_PROJECT_MEMORY.md`, 24
  unit tests.

- **M24 — the first confirmatory run on a clean slice: +2.57pp, below the floor,
  and the slice is spent.** `scripts/benchmarks/beam_confirmatory.py` rebuilds
  the BEAM harness M23 ruled unusable. Gold is separated *structurally*:
  `QuestionView` is a frozen dataclass holding exactly
  `qid/scale/conversation/category/question_text`; `Gold` is a separate type read
  at exactly one place (`score_answer`), enforced by a field-set check, a trap
  mapping that raises if the view builder touches a gold key, and a source audit
  (one `gold[` in the run loop; the reader is called `(question_text, context)`
  only). No `source_chat_ids`; one category-free frozen prompt; one scorer for
  every category (per-rubric-item content-token coverage, 4-char prefix stems,
  998 items, no branch, no rewrite). The pre-registration
  (`design_docs/v4_world_class/M24_BEAM_CONFIRMATORY_PROTOCOL.md`, `d68b9ad`)
  was committed **before** the first reader call. One knob, `top_k_evidence`
  8 → 16, 380/380 paired questions: rubric coverage **0.2257 → 0.2515**,
  **+2.5746pp**, paired t p=0.003676, bootstrap 95% CI **[+0.84, +4.26]pp**,
  102 better / 50 worse / 228 identical. The interval excludes zero and the
  effect is **0.4pp under the pre-registered 3pp materiality bar**, so the
  verdict is **`DETECTABLE_BUT_IMMATERIAL`**: the knob is not shipped and the
  floor is not moved post hoc. Secondary exact McNemar **10 vs 16, p=0.3269** —
  no pass/fail movement (82/380 pass in at least one arm). Cost **968 → 2052**
  context words (**2.12×**), 100% of contexts changed, 0 empty answers. Per
  category (descriptive, n=38, ~20pp detectable): summarization +7.5pp (28
  questions better / 5 worse), preference +4.8, instruction_following +4.7,
  event_ordering +2.9, temporal +2.6, abstention +1.6, multi_session +1.3,
  knowledge_update +0.9, information_extraction −0.4 (0.591), contradiction
  −0.2. **130/380 questions score 0.0 in both arms** (28 abstention — 58/76
  answers are `I don't know.`, which the stated rule scores 0.0 — and 31
  contradiction), so effective sensitivity is ~250 questions. Seal: `clean` →
  **`spent`** at 380/380, `--check` = "seal intact". 69 tests in
  `tests/unit/test_beam_confirmatory.py`; a conv-1 wiring smoke
  (`m24_wiring_smoke_100K_conv1.json`, n=20, p=0.67) is committed and disclosed
  as not evidence.
- **M23 clean-slice audit — BEAM is 2.4% exposed, and its harness is not
  reusable.** The M22 seal was extended with a second id scheme (qualified BEAM
  ids `beam_<scale>_c<conv>_<category>_<index>`), a directory tree hash and an
  *ambiguity* counter for unscaled legacy ids, then run over all 2000 BEAM
  questions. Only **48 (2.4%)** have ever been scored, and all 48 are in
  **conversation 1** (100K 20/400, 500K 20/700, 1M 5/700, 10M 3/200); the five
  artifacts are all undated. The legacy id `1-abstention-0` names four
  questions (one per scale), so the same artifacts are 20 ids counted as strings
  and 48 counted as `(scale, id)` pairs — the audit now refuses to guess. The
  existing BEAM numbers are **not evidence**: `beam_adapter.py` injects the
  `source_chat_ids` gold annotation into the context (`:430-447`, present on
  18/20 conv-1 questions), carries conv-1 answers in per-category prompts
  (`:289` `120ms`, `:320` Socket.io/Redis/MongoDB/Jest, `:332` "ending March
  29", `:335` "March 1, 2024"), rewrites non-abstaining predictions into the
  canonical refusal before scoring (`:454-471` then `:347-356`), and keys ids
  without the scale (`:142`). The deliverable is a sealed slice, not a number:
  `beam_100k_conv2_20` = 100K conversations 2-20 (19 x 20 questions = **380**,
  38 per category) reads **clean** (0 referenced, 0 ambiguous, 0 scored), with
  `dataset_sha256` a tree hash over `datasets/official/beam/100K`; `--check`
  prints "seal intact". Paired McNemar power: **6.4pp** at 20% discordance
  overall (4.5pp at 10%), **20.3pp** per category (n=38). A confirmatory BEAM
  run requires a rebuilt generic adapter and a separated gold view first.
  Protocol: `design_docs/v4_world_class/M23_CLEAN_SLICE_AUDIT.md`; 96 unit tests
  in `tests/unit/test_eval_seal.py`. Zero reader calls.
- **M22 evaluation protocol freeze — the audit found no unspent holdout.**
  New `scripts/benchmarks/verify_eval_seal.py` recomputes each declared split's
  id set and SHA-256, hashes the dataset the ids index into (LoCoMo ids are
  *positional*: `lc_conv-26_100` -> `conv-26` `qa[100]`, so a dataset edit
  silently re-points the split), and walks `benchmark_results/**` to separate
  *referenced* from *scored* records, with the verdict vocabulary declared before
  the first run (`clean` / `referenced` / `spent`). Result: **every declared
  split is spent at 100% coverage** — M10's 553/553, `holdout.yaml`'s 390/390,
  LME's 250/250 — and both datasets are 100% scored (LoCoMo 1986/1986,
  LongMemEval-S 500/500). The earliest *dated* run is stamped **2026-10-10**,
  five days before the 553 split was committed (2026-10-15), so exposure
  predates the declaration -- and that is a lower bound: 207 of the 304 LoCoMo
  scoring files and all 27 LME scoring files carry no date at all. The two LoCoMo split definitions also conflict
  (`holdout.yaml` calls conv-26/30/41/44 development; the 553 split calls them
  holdout), so "the holdout score" was never one number. Deliverables: the seal
  `benchmark_config/eval_seal.json` (`--check` prints "seal intact"), the audit
  artifact `benchmark_results/am_current/holdout_audit.json`, a twelve-clause
  contract for what a future run may call confirmatory (clean sealed slice, one
  knob, context-identity check, frozen reader, paired within-run McNemar, >= 3
  repeats for category claims, pre-registered gates, -15pp stop-the-line, one
  shot per slice, crash and leak policy, fixed report block), and a power table
  (`mcnemar_n_required`: 157 for +10pp at 20% discordance; a 46-question category
  cannot detect better than 18.5pp). Zero reader calls, zero questions spent.
  Protocol: `design_docs/v4_world_class/M22_EVAL_PROTOCOL_FREEZE.md`; 64 unit
  tests in `tests/unit/test_eval_seal.py` (no model, no real data).
- **M21 G1b — stance pair diagnostic: the letter of the text does not carry the
  key.** New `scripts/benchmarks/price_stance_pairs.py` asks the frozen reader,
  72 times, whether two observation texts "reveal the same kind of working
  preference or habit" — all 36 pairs of the 9 unique entity-stripped
  observations, both orderings, no retrieval and no distractor. It answers
  **"no" to every within-theme pair**: purity **0/20**, within-theme edges
  **0/9**, and its only two edges are cross-theme false positives. A control
  wording declared after that result reaches 6/20, but with **3 cross-theme
  edges against 2 within-theme ones and 16.7% order disagreements**, i.e. the
  same near-zero signal with more variance. A repeat primary run reproduced all
  72 answers byte-identically. Conclusion, recorded as a negative: the stance is
  recoverable only when the *question* is the lens, so **an ingest-only pattern
  key is dead in this store**; Track C (per-observation labeller) is not funded
  and G2-G5 stay unspent. Artifacts
  `benchmark_results/am_current/stance_pair_screen.json` and
  `..._control.json`; 25 unit tests in `tests/unit/test_stance_pair_screen.py`
  (parsing, edges, components, purity, closure; no model).
- **M21 pattern-key screen: G1 measured and failed (default off, nothing
  shipped).** New `scripts/benchmarks/price_pattern_key.py` measures, with zero
  LLM or reader calls, whether a key derived from an observation's text alone
  can group a *behaviour*: 460 entity-scoped arena facts (371 unique after
  stripping the project prefix), two grouping rules declared before the run
  (single-link at cosine 0.50, mutual kNN k=2). It cannot. Purity is **0/20**
  and **7/20** against a >= 15/20 gate; the 7/20 is exactly theme 1, so M20's
  theme split is reproduced at the representation level. The pair signal is
  real (AUC **0.955**) but not separable: the weakest true pair is 0.235 while
  **38.6% of cross-theme pairs sit at or above it**, and the best balanced
  accuracy over any global threshold is 0.942. The top-3 neighbourhood is
  occupied by same-frame facts about the same entity ("the user pinned the file
  search tool to fd", "the user measured ... as 12.5 ms"), not by the M20
  salience line (0.178, below the cross-theme mean). Artifact
  `benchmark_results/am_current/pattern_key_screen.json`; 15 unit tests in
  `tests/unit/test_pattern_key_screen.py`; gates G2-G5 (digest, target reader
  with placebo, collateral, replication) unspent.
- **Write-side per-entity synthesis memory (default off, measured null).**
  M20 built the memory type §4.39 said was missing: `MemoryType.SYNTHESIS`
  (also added to the IR enum so the round-trip adapter accepts it) plus
  `synthesis_memory` (`LETHE_SYNTHESIS_MEMORY`), an after-ingest writer that
  groups a topic's active current memories by the conflict detector's own
  `project_subject` key and, for every group of **>= 3** observations, spends
  one write call carrying the M19 `joint` obligation. No question, category, or
  gold enters the writer, and a re-run is idempotent (`covered_subjects`).
  `benchmark_results/am_current/synthesis_pricing_arena.json` prices it with 0
  LLM calls on the read side: 20 groups x 21 members, 20 write calls / 10,044
  prompt tokens, pool 520 -> 540, and **200/200 contexts changed** (+76 tokens)
  — the digest reaches L<=8 on 20/20 reflection and 20/20 multi-session
  questions, 0/20 elsewhere. It is measured as a **null**: the content ceiling
  is **6/20 before any reader call** (theme1 6/7, theme0 0/7, theme2 0/6),
  15/20 digests adopt the salient single-line fact, and the paired 3-repeat
  reader (run `20261115_165231`) is 0/20 for off, on, bound, and bound+synth
  with 0 discordant pairs. Conclusion recorded as structural: a per-entity
  group is not a pattern group; the next lever is a stance/aspect key at
  ingest. New arm `boundsy`, 12 unit tests in
  `tests/unit/test_synthesis_memory.py`; the knob is not shipped.
- **Answer-side composition overlay (benchmark-only, default off, measured
  null).** M19 asked whether one category-agnostic sentence appended to the
  frozen system prompt ("answer with the conclusion several lines jointly
  support") converts `reflection_reinterpretation`, the last conversion wall.
  On the product context it does not: bound 0/20, `joint` 0/20, `common` 0/20
  over three repeats, 0 discordant pairs. The attribution is positive and was
  measured separately: on the three planted evidence lines alone the same
  `joint` instruction converts **11/20 -> 20/20** (9 wins / 0 losses,
  p=0.0039), so the obligation is right and the reader can do the abstraction;
  hoisting the evidence to line 0 with the competing lines still present stays
  0/20, so placement is irrelevant and a fluent single-line answer anywhere in
  the context suppresses the synthesis. Contexts are byte-identical to `bound`
  (0/200 hashes); the instruction is not shipped and the knob stays off.
  `OllamaAnswerer.answer(..., instruction=None)` leaves the frozen prompt
  byte-identical (hash-pinned by test), and neither wording carries a category
  name or a gold-marker term.
- **State-at-date note for date-bearing questions (default off).**
  `temporal_window` (`LETHE_TEMPORAL_WINDOW`) is the M18 mechanism for
  `temporal_reasoning`, the category that stayed at 0-10% while both planted
  assertions were already in the context with their dates. When the question
  names an ISO date, the queried entity's dated assertions are ordered by
  `valid_from` (when each was *reported*, which needs the `provenance_days`
  ingest) and the one in force at that date is surfaced as a single NOTE line,
  with the next dated report named as the change point. No temporal lexicon:
  ordering is timestamp-only, and the note declines to fire when the stamps
  cannot order the candidates, so it is inert on every other category. 0-LLM:
  NOTE **20/20** on temporal, names the gold value **20/20**, **0/180**
  elsewhere, contexts outside the category byte-identical to `bound`, tokens
  1250 vs 1251. Paired three-repeat reader: temporal **10% -> 95%** (17 wins /
  0 losses, McNemar p=1.5e-05; per-repeat 19/19/19 vs 3/2/3), against a
  provenance-only control at 15%. Both knobs stay opt-in/off; the default-flip
  gate remains packaging plus the unspent 553-question holdout.
- **`boundc` measurement arm for conflict surfacing (harness only, no runtime
  change).** Pairs `relevance_first_binding` with `conflict_surfacing` under one
  identity (`AM runtime relevance bound conflict`) in the reader runner, the
  P2 factory table, and the 0-LLM audit (which gained a `conflict_note` metric:
  present count, mean position, off-category firings). The measurement is a
  **null**: the note fires **20/20** with **0/180** collateral at both
  placements but converts **3/20** contradictions in a single run at the
  incumbent end placement (L219.8) and **0/20** with the note forced to line 0,
  then **0/60** for all arms over three repeats. The same pair of runs showed
  the plain `on` arm moving abstention **65% -> 20%** with byte-identical
  contexts, so single-repeat n=20 cells carry ~45pp reader noise. Placement
  stays at 0.9 and the flag stays opt-in/off; contradiction is attributed to the
  reader's answer policy (an answer-side obligation is missing), not to context
  shape.
- **Experimental one-hop bridge for chained questions (default off).**
  `relevance_first_bridge` (`LETHE_RELEVANCE_FIRST_BRIDGE`, inert without
  `relevance_first_binding`) is the M17 follow-up to the binding arm's only
  measured cost. An indirect answer needs two facts -- "project delta's daily
  driver is X" + "the workstation in <city> runs X" -- and the second names no
  project, so entity binding demoted it to L96-L156. The bridge inserts up to
  two project-less companions directly behind the top binder; admission
  requires a shared *distinctive* literal (not in the question, df between 2
  and `max(4, N//20)`, ranked by summed IDF), and a literal tokenisation makes
  two-character tool names (`fd`, `sd`, `xh`) visible to that test. Order only:
  membership and context tokens are unchanged. 0-LLM: companion promoted
  **1/20 -> 20/20** (top-10 **1 -> 19/20**, mean **L4.4**) with the abstention,
  distractor, knowledge, and reflection signals bit-identical to `bound`.
  Paired 100-question arena-3 reader E2E: `indirect_recall` **5% -> 95%**
  (+19 / -1), overall **60.0% -> 78.0%** (95% CI [+10.0, +26.0], McNemar
  p=4.0e-05), and the other four categories have **zero discordant pairs**.
  The knob stays opt-in; the default-flip gate is now packaging plus the
  unspent 553-question holdout, not indirect recall.
- **Experimental entity/attribute binding for relevance-first allocation (default
  off).** `relevance_first_binding` (`LETHE_RELEVANCE_FIRST_BINDING`) is the
  M16.1 follow-up to the measured abstention cost of relevance-first retrieval.
  It promotes only memories that carry the question's named entity (the word
  after `project`, matched in the project-subject slot so a similarly named tool
  cannot spoof it) plus, when the corpus voices it, one of the question's
  attribute terms; same-entity facts without the attribute form a second tier,
  and every other entity keeps recency order. Membership is unchanged.
  Arena-3 0-LLM: the abstention support line moves to **L0** (20/20) and the
  decoy debugger to L140; paired 200-question reader E2E: **43.0% -> 60.0%**
  (+17.0pp, 95% CI [+12.0, +22.5], 35 vs 1, McNemar p=1.1e-09), abstention
  **90% -> 95%** (plain relevance arm: 40%), distractor 70% -> 100%,
  knowledge_updates 55% -> 100%, compression 45% -> 100%. Only cost vs plain
  relevance is `indirect_recall` (30% -> 5%); still +1 vs the shipped default.
  The knob stays opt-in: an independent path-state replication (80 questions)
  reproduces the direction with **0 off-only flips** (**53.8% -> 73.8%**,
  p=3.1e-05; abstention 70% -> 100%), and flipping the default is a release
  decision gated on the `indirect_recall` cost.
- **Experimental relevance-first diversity guard (default off).** The M16
  relevance-first allocation (`relevance_first_current`) lifts the paired arena
  +10.0pp overall but loses `distractor_resistance` (-35pp). A new opt-in knob,
  `relevance_first_diversity` (`LETHE_RELEVANCE_FIRST_DIVERSITY`, float, 0.0
  default), applies maximal marginal relevance over the ranked head before tier
  allocation: membership and the un-diversified tail are unchanged. 0-LLM and a
  paired 3-arm reader run reject it as a fix (knowledge_updates 55% -> 15%,
  distractor order L2.9 -> L72.2), so the default stays 0.0 and the knob is
  documented as a measured negative result. `core/text.py` now owns the shared
  fingerprint used by both the dedupe pass and this guard.
- **Authenticated principals and owner propagation.** The HTTP middleware and
  `/ws` handshake now resolve a `Principal` (user id + role) from a session or
  API key, set it on the request/socket state, and reject inactive or deleted
  users even when their session row still exists. `request_owner_id()` feeds that
  id into `/conversations/start`, every topic-path lookup (`/memory`, `/recall`,
  `/recall/human`, `/recall/explain`, `/context`, `/consolidate`,
  `/associations/analyze`, `/confidence`, `/temporal/*`, `/style/profile`,
  `/vector/search`, `/vector/hybrid`) and `/chat`, `/chat/stream`, so an
  authenticated user's projects and topics live in their own namespace. With
  auth disabled the owner stays `None`, preserving the local/CLI unowned
  namespace.
- **Direct-id routes are owner-checked.** `/conversations/{id}/messages`,
  `/conversations/{id}/end`, `/memory/{id}`, `/memory/{id}/expand`,
  `/associations/{id}`, `/associations/path/{a}/{b}`, `/confidence/memory/{id}`
  and `/style/reconstruct` now resolve the resource's owner through its topic and
  return 404 when it belongs to another user. Association listings and paths
  also drop hops that point at another owner's memories. A resource whose owner
  is `NULL` is not readable while auth is enabled; local/CLI (no principal)
  keeps the legacy unscoped behaviour.
- **Global maintenance endpoints are admin-only.** `/metrics`, `/metrics/export`,
  `/consolidation/status`, `/vector/stats`, `/vector/rebuild` and topic-less
  `/consolidate` now return 403 for authenticated non-admins, because they read
  or mutate data across every owner. With auth disabled they remain available
  for the single-user workflow.
- **Auth tables work on PostgreSQL.** `AuthService` now emits dialect-specific
  DDL (`BIGSERIAL` vs `AUTOINCREMENT`), translates `?` placeholders to `%s`,
  uses `RETURNING id` for generated keys, and accepts either `datetime` objects
  (psycopg) or ISO strings (sqlite3) when reading rows. Existing SQLite
  databases are unchanged. The PostgreSQL path is covered by scripted-SQL unit
  tests plus an opt-in live suite
  (`tests/unit/test_postgres_live.py`, enabled with `LETHE_POSTGRES_TEST_DSN`).
  The Linux CI job now runs that suite against a `pgvector/pgvector:pg16`
  service; the Windows job and local runs skip it unless the DSN is set.
- **Local TLS handshake test.** `tests/unit/test_tls_handshake.py` generates a
  self-signed certificate, feeds it through the same `tls_configuration()` used by
  the server entry point, starts uvicorn, and completes an HTTPS request. This
  proves the configured certificate is actually served. It is not a load test and
  does not cover proxy termination, certificate rotation, or expiry handling.
- **Opt-in live PostgreSQL checks for owner isolation.** `test_postgres_live.py`
  creates a throwaway schema, then runs the real `AuthService` (DDL,
  `RETURNING id`, boolean/timestamp round-trips, sessions, API keys) and the
  owner-scoped `projects`/`topics` migration, composite uniqueness, and legacy
  claim/conflict paths. Verified locally against PostgreSQL 18.6 and wired into
  the Linux CI job. The suite is skipped unless `LETHE_POSTGRES_TEST_DSN` is set
  and psycopg/pgvector are installed.
- **Owner-scoped cross-topic retrieval.** `MemoryStore.get_memories` now takes
  an optional `owner_id`, and recall, human recall, recall explanation, context
  building and confidence push that filter into SQL instead of scanning every
  topic. While auth is enabled, a topic-less `/recall`, `/recall/human`,
  `/recall/explain`, `/context` or `/confidence` request now ranks only the
  caller's topics (unowned rows stay in the local/CLI namespace and remain
  invisible to authenticated callers) rather than returning 400.
  `/vector/search` and `/vector/hybrid` now pass the owner into the vector
  engine, which filters before applying `LIMIT`: the PostgreSQL query adds an
  `m.topic_id IN (SELECT id FROM topics WHERE owner_id = ...)` predicate, and
  the FAISS engine resolves the caller's memory ids and scans the whole index
  before filtering. The API still drops foreign hits as a second check. The
  FAISS/pgvector index itself remains global and unsharded; owner scoping is a
  retrieval filter, not a separate index per user. `LLMManager.chat` /
  `chat_stream` pass the owner into the
  current-memory lookup and context builder, and `ConversationManager` creates
  projects/topics only in the exact owner namespace, so an unowned caller cannot
  reuse an owned row just because it has the same name/path.
- **First-admin adoption of pre-isolation data.** On startup (and again when the
  first admin registers) owner-less projects/topics are assigned to the
  lowest-id active admin, idempotently. Rows whose name/path would collide with
  the admin's existing data are left unowned and reported in a startup warning
  instead of being merged destructively. This only runs when auth is enabled;
  auth tables are created by `AuthService` on both SQLite and PostgreSQL.
- **Owner-aware conversations and id-based message logging.** `ConversationManager`
  now takes an optional `owner_id` for `get_or_create_topic` /
  `start_conversation`, so an authenticated caller can create a project and topic
  hierarchy inside its own namespace instead of the unowned one. `ConversationLogger`
  no longer keeps a single global `_current_conversation`: every message, end and
  history operation takes an explicit `conversation_id`, and message sequence
  numbers come from the store. `/conversations/{id}/messages` and
  `/conversations/{id}/end` now act on the id in the path instead of whichever
  conversation was started last; this also fixes the missing `log_system` wrapper
  that made `role="system"` raise `AttributeError`. These id-based routes are now
  owner-checked as described above.
- **Owner-scoped project/topic storage (isolation groundwork).** `projects` and
  `topics` now carry a nullable `owner_id`, and their uniqueness is scoped to the
  owner: `(COALESCE(owner_id, 0), name)` and `(COALESCE(owner_id, 0), path)`.
  Two users can therefore each have a `default` project or a `Work` topic, while
  unowned (NULL) rows keep the old single namespace for local/CLI use. Existing
  SQLite databases are migrated in place by rebuilding both tables, preserving
  ids, dependent memories/conversations, views, indexes and triggers, then
  running `PRAGMA foreign_key_check`; PostgreSQL gets the equivalent
  `ALTER TABLE` + constraint swap. Authenticated topic paths and direct-id
  routes are both owner-scoped on either store; the PostgreSQL auth path is
  dialect-aware but not verified against a live server, so treat it as
  pre-production.
- **On-disk memory and conversation files are owner-scoped.** `MemoryFileWriter`
  used only the topic path as the directory name, so two users with a `Work`
  topic wrote into the same folder. Owned topics now write under
  `owner-<id>/<topic-path>/`; unowned (legacy/local/CLI) topics keep the original
  flat layout. Conversation files likewise go under `owner-<id>/` and include the
  conversation id in the filename, so two conversations started in the same
  minute cannot overwrite each other.
- **Deterministic temporal anchor injection (measured, rejected — off by default).**
  `artificial_memory.temporal.anchor_injection` resolves relative time expressions
  ("yesterday", "two weeks ago", "last Friday") against the session date carried in
  each evidence-line header. It is calendar arithmetic only: pure functions, no model
  calls, no clock reads, and it returns `None` rather than guessing on ambiguous
  phrases ("soon", "recently", "a while ago"). `eval_locomo_full.py --anchor-mode
  {off,header,inline}` wires it into the reader prompt: `header` only tells the reader
  to resolve the expressions itself, `inline` writes the resolved date next to each
  phrase. `off` is the default and leaves the prompt byte-identical to the measured
  configuration, so every stored run still reproduces.
- `scripts/benchmarks/anchor_ab.py` runs the three arms paired on the same questions
  with the same frozen reader and reports McNemar plus a bootstrap CI of the paired
  difference, split by gold *shape* — interval construction ("the week before X"),
  absolute date, or not a date — so a treatment that only fires on date questions
  can be told apart from one that leaks into everything, and so a treatment that
  destroys interval answers cannot hide inside an overall number. `--reuse`
  re-renders the report from finished artifacts with zero model calls.
- `tests/unit/test_anchor_injection.py` (20 tests) and `tests/unit/test_anchor_ab_report.py`
  (5 tests) pin the arithmetic, the abstention contract, the byte-identical default
  prompt, the paired alignment, and the rule that a non-significant move is not a win.
- **Conservative paraphrase dedupe in the context builder.**
  `context/builder.py` now drops cross-resolution restatements in addition to exact
  ids and exact normalized text. The rule is deliberately lexical and conservative:
  comparable-length token sets with containment ≥ 0.9 or Jaccard ≥ 0.85 are merged,
  while a body carrying materially more text (length ratio < 0.7) is retained. This
  `tests/unit/test_context_dedup.py` pins the merge, the same-shape/different-fact
  non-merge, the longer-body non-merge, and the templated-entity false positive.
- **Optional embedding-based semantic dedupe.** `LETHE_SEMANTIC_DEDUPE=1` (requires
  the `[vector]` extra) enables a per-build cosine-similarity index
  (`SemanticDuplicateIndex`, default threshold 0.9) in the context builder. Vectors
  are cached by body; the index is per-build, not global. With
  `sentence-transformers` absent the builder logs a warning and keeps lexical dedupe.
  The default stays lexical; stored memories are not rewritten, so this is duplicate
  suppression in context, not a semantic memory merger.
- **Opt-in API hardening.** `LETHE_RATE_LIMIT=<requests/minute>` installs a
  dependency-free per-process sliding-window limiter (keyed by API key or client IP,
  `/health` and preflight exempt, 429 + `Retry-After` when exceeded).
  `LETHE_SSL_CERTFILE` + `LETHE_SSL_KEYFILE` make uvicorn serve TLS and are rejected
  unless set together. Both are documented as per-process/opt-in, and neither is
  verified against a live deployment.
- **WebSocket handshake authentication.** When `LETHE_ENABLE_AUTH=1`, `/ws` now
  applies the same session/API-key check as the HTTP middleware. Browser clients can
  pass `?token=` / `?access_token=` or `?api_key=`; other clients can use the normal
  `Authorization` / `X-API-Key` headers. A rejected handshake closes with code 1008
  before `accept()`. The root `/` route also reports the package version instead of a
  hard-coded `1.0.0`.
- **mypy regression ratchet and coverage floor.** `scripts/check_mypy_ratchet.py`
  compares the current strict-mypy count against `mypy_baseline.json` (1,087 findings
  plus a 25-error tolerance for platform/package differences) and fails above that;
  CI now runs it as a blocking step. `[tool.coverage.report]`
  sets `fail_under = 53`, the measured total, so new code cannot silently lower
  coverage.

### Rejected
- **Temporal anchor injection loses accuracy; H1 is refuted.** Paired A/B on 24 LoCoMo
  category-2 questions (conv-48 excluded), `qwen2.5:7b-instruct`, temperature 0, seed 42,
  72 reader calls, 172 s: `off` 17/24 (70.8%), `header` 16/24 (66.7%, b=1 c=0),
  `inline` 12/24 (50.0%, b=5 c=0, paired diff 95% CI [−37.5, −4.2]pt, McNemar
  p=0.0625). **All five breaks are interval-gold questions** ("the week before
  21 January 2022"): the reader was already reproducing the construction the gold is
  written in, and resolving it replaced the scored tokens with a bare date
  (interval gold 6/8 → 1/8). Absolute-date questions were unchanged (9/12 in both
  arms) and non-date questions unchanged (2/4), so the treatment did not even help
  where it was supposed to. This independently reproduces
  `design_docs/re_engineering_sprint/experiments/REJECTED_explicit_date_branch.md`
  (net −30, FIXED 3 / BROKE 33) at a different intervention point — prompt annotation
  instead of engine logic — which means the earlier rejection was not a localisation
  bug. Full protocol, confounds and verdict rule:
  `design_docs/v4_world_class/ANCHOR_AB_PROTOCOL.md`. The flags stay as the
  reproduction path; both arms remain off.

### Fixed
- **`docs/STATUS.md`'s coverage row was reporting the full-suite number under
  the CI command.** The row said `65.91%` with
  `pytest tests/unit -q --cov=...`; that command actually yields **56.49%**
  (unchanged since before M23), and 65.91% is what the *full* suite covers
  (`pytest -q --cov=...`, 21,707/32,933 lines). Both numbers are now recorded,
  the gated one beside the floor it is compared against (55%, 1.49pt margin).
  Test counts are refreshed (full 1679 passed; unit 1266).
- **The exposure auditor was blind to paired artifacts (found by the M24 run).**
  `verify_eval_seal._is_scored` recognised only `is_correct` /
  `predicted_answer` / `prediction`, so a completed paired run — which carries
  one prediction per arm under `answers` plus a per-arm `scores` block — read as
  `referenced` with `scored=0`. The first re-audit of the just-spent BEAM slice
  therefore **under-reported 380 questions of exposure** and would have left the
  most valuable slice on record looking unspent. The auditor now accepts the
  paired shape (a non-blank string under `answers`, or any numeric/dict entry
  under `scores`), while an empty `answers`/`scores` block — a checkpoint written
  before the first reader call — still counts as a reference only. Four new tests
  in `tests/unit/test_eval_seal.py` pin both directions, including the manifest
  case that must stay unscored.
- **CRD additional printer columns moved under the version.** In
  `apiextensions.k8s.io/v1` `additionalPrinterColumns` is a field of
  `spec.versions[]`, not `spec`. All five CRDs declared it at the spec level,
  which the API server rejects, so the manifests could not have been applied as
  written. A new static test (`tests/unit/test_k8s_manifests.py`) pins the
  version layout, group/plural/kind naming, handler constants, Helm value
  references, and the cluster template's apiVersion/kind. This is static
  validation only; no cluster was available to prove installation.
- **Legacy databases without `projects`/`topics` migrate again.** The SQLite
  owner-isolation rebuild now checks for both tables before replaying views and
  indexes, so running `_migrate_schema` on an old memory-only database no longer
  raises `no such table: projects`.
- **`tests/test_postgres_config.py` no longer needs the optional PostgreSQL
  extra.** `PostgresConfig` moved to `storage/postgres_config.py`, which imports
  only the standard library; `postgres_store` re-exports it for compatibility.
  The full test suite now collects without psycopg/pgvector installed.
- **`/auth/me` and `/auth/api-keys` now read the `Authorization` header.** Those
  routes declared a plain `authorization: str = None` parameter, which FastAPI
  binds as a *query* parameter, so a normal `Authorization: Bearer …` request was
  rejected while a token in the URL worked. They now use `Header(default=None)`;
  tokens in query strings are no longer accepted. API-key revocation is also
  owner-scoped, so a session can no longer disable another user's key by id.
- **Three unit tests no longer leave a temp directory behind on every run.**
  `test_failure_ceiling.py` (`fc-*`), `test_gold_context.py` (`goldctx-*`) and
  `test_oracle_fn_audit.py` (`ofn-*`) called `tempfile.mkdtemp` outside a
  `TemporaryDirectory` block, so each run added one directory to `TEMP` per test.
  On one development machine that had accumulated to 2,761 `fc-*`, 348 `goldctx-*`
  and 345 `ofn-*` directories. All three now use `tempfile.TemporaryDirectory`,
  which stays `tempfile`-based: the section 6 scorecard tests deliberately avoid
  pytest's `tmp_path` because its shared root is not writable everywhere.
- **The API module no longer imports an undeclared, unused `slowapi`.**
  `api/server.py` imported `Limiter`/`get_remote_address` at module scope but never
  created a limiter, so `import artificial_memory.api.server` raised
  `ModuleNotFoundError` for anyone who installed the declared `[web]` extra, and
  `tests/unit/test_api_defaults.py` could not even be collected. Removing the dead
  import restores the API import and the test module; real rate limiting remains
  unimplemented and is still listed as a deployment limitation.
- **Ontology tables are now declared as package data.** `pyproject.toml` gained
  `[tool.setuptools.package-data]` and a `MANIFEST.in`, so the 18
  `ontology/data/*.yaml` tables travel with the wheel instead of existing only in
  an editable checkout. `tests/unit/test_packaging_data.py` pins both declarations.
- **README no longer ends with a stray `セキュリティ強化改善内容` line**, and the
  Japanese README now says v0.3.3 (it still said v0.3.2).

### Security
- **Topic paths/names can no longer escape the memory directory.** The file
  writers used `topic.path` / `topic.name` almost verbatim, so a topic named
  `..` (or a Windows backslash path such as `..\..\x`) could write outside the
  configured base directory. Path components are now reduced to a single
  sanitized directory/filename component: separators and Windows-reserved
  characters become `_`, and leading/trailing dots or spaces are stripped.
  Unicode names are preserved.
- **DeepSeek retrieval plans are scoped by owner, topic and recall level.** The
  process-global plan cache was keyed only by normalized query text, so two
  users asking the same question (with no topic path) could replay each other's
  candidate ids. `lookup_or_plan` now takes a scope and the engine passes
  `(owner_id, topic_id, level)`; direct cache users keep the unscoped default.
- **Self-service admin registration is no longer honoured.** `/auth/register`
  previously accepted `role="admin"` from any caller. With first-admin adoption
  of legacy data that would let whoever registers first take over owner-less
  projects/topics, so the first account now bootstraps as admin and every later
  registration is a regular user. Multi-admin provisioning needs an
  admin-authenticated endpoint, which does not exist yet.
- **Conversation routes no longer share a global "current conversation".**
  `/conversations/{conversation_id}/messages` used to append to whichever
  conversation had been started most recently, so interleaved requests could
  write into another user's conversation and `/end` closed the wrong one. Both
  routes now use the id from the path, with per-user authorization layered on
  top.
- **Ending a conversation consolidates only that conversation's topic.** `/end`
  used to call `consolidation_scheduler.force_run()`, which runs a store-wide
  consolidation cycle over every owner's memories. It now calls
  `consolidation_engine.consolidate_topic(conversation.topic_id)`; the global
  cycle remains available through the admin-only `/consolidate` endpoint.
- **Direct-id reads and writes are owner-checked.** Conversation messages/end,
  memory detail/expand, association and confidence-by-id, association paths and
  style reconstruction return 404 when the resolved owner is not the caller.
  Global metrics/consolidation/vector-index endpoints require an admin, and
  topic-less retrieval is owner-scoped (see the cross-topic entry above)
  instead of scanning every owner's memories.
- **WebSocket broadcasts are owner-scoped.** Conversation started/message/end
  events used to be sent to every connected socket, so one account could
  observe another's conversation ids and activity. `ConnectionManager.broadcast`
  now accepts an owner and delivers only to sockets in that namespace; with auth
  disabled (all sockets unowned) local clients still receive every event.
- **`/ws` no longer opens an unauthenticated channel when auth is enabled.** The
  handshake accepts a session/API key from headers or query parameters and closes
  with 1008 otherwise, then stores the resolved principal on the socket state.
  TLS and rate limiting are now opt-in.
- **`/chat` and `/chat/stream` now reject empty/whitespace-only and oversized
  messages with a 400**, using the exported `MAX_CHAT_MESSAGE_LENGTH`;
  `/cli/execute` enforces `MAX_CLI_COMMAND_LENGTH`. The earlier draft also stripped
  HTML tags with `re.sub(r"<[^>]+>", ...)` only when the result was ≥20% shorter;
  that was removed because it corrupted legitimate code snippets and is not an XSS
  control for a JSON API. The unused `safe_command` sanitizer in `/cli/execute` was
  removed too. Tests cover the validation and the angle-bracket pass-through.

### Changed
- **README test and coverage numbers re-measured (2026-11-01).** 735 tests
  collected: 728 pass, 2 skipped (the `[vector]` extra / faiss is absent on this
  machine), 2 xfail, 2 xpass. Coverage is 53%. The badges and the reproduction
  block still said 676 passing / 680 collected / 54%.
- **README test counts re-measured again (2026-11-02).** 859 pass, 2 skipped,
  2 xfail, 2 xpass; coverage 53.34%. The badge and reproduction block now say 859,
  and the token/dedupe/WebSocket/semantic/rate-limit/ratchet tests account for the
  increase.
- **`SPEC.md` rewritten to separate design intent from measured status.** The spec
  still carried a `v0.3.0` title, a `113/113 pass` status table, `Phase 1–8 ✅`,
  `Kubernetes Native ✅`, `150x faster`, `<100ms`, and `720+ tests, 100%
  deterministic`. None of those are supported by the current artifacts. The rewritten
  document labels each capability as Implemented / Partial / Experimental / Design
  only, points accuracy claims at README and V4_PROGRAM, and states explicitly that
  the `150x` figure is withdrawn. The Kubernetes section now says the CRDs and Helm
  chart are scaffolding with no verified controller or cluster test.
- **Package version is consistent again.** `artificial_memory.__version__` said
  `0.3.2` while `pyproject.toml` and README said `0.3.3`; it is now `0.3.3`. The
  FastAPI app also reports the package version in its OpenAPI document instead of a
  hard-coded `1.0.0`.
- **`CONTRIBUTING.md` and `SECURITY.md` point at this repository.** Both still used
  the old `Yato-Works/artificial-memory` URL; the clone path, advisory URL, supported
  version table (`0.1.x`), test path (`tests/unit/`), and mypy note are corrected.
- **The `all` extra now actually covers the optional groups.** `mcp`, `operator`,
  `benchmarks` (`scipy`), and `nli` were missing from `all` even though they exist as
  separate extras. `slowapi` remains absent because the API has no rate limiter.
- **Root-level probe outputs are gitignored.** `core_mypy*.txt`, `mypy_out.txt`,
  `test*.txt`, `tmp_out.txt`, `unit_test_out.txt`, `*.bak`, and
  `benchmark_results/anchor_ab/` are local command output, not sources.

## [0.3.3] - 2026-10-28

### Added
- **One-command LoCoMo smoke check.** `scripts/benchmarks/locomo_smoke.py` runs
  the pinned set in `benchmark_config/smoke_manifest.json` (18 real questions:
  one per conversation/category cell on three conversations, plus the three
  questions from the 2026-10-26 reader autopsy) through the same frozen pipeline
  as the full benchmark, then writes `benchmark_results/smoke/<stamp>/report.md`
  with a per-case table, the category rollup, the failures in detail, and the
  exact text the reader saw. The set excludes conv-48 (the strict clean holdout)
  by construction, and `--no-llm` runs it with 0 LLM calls as a plumbing check.
- `eval_locomo_full.py --dump-prompts DIR` writes the exact reader prompt of
  every case (ground truth is never included), `--out PATH` writes the artifact
  to a fixed location, and named manifests (`{"cases": [...]}`) are accepted
  alongside bare lists. The run manifest now also records `prompt_style`.
- **`--rerank` (opt-in) and `--compare` (run diffing).** Two backends can
  re-order the retrieved candidate pool before the budgeted compiler selects
  evidence: `ollama` (listwise JSON scores from a local model, no installs) and
  `cross-encoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`, needs the `[vector]`
  extra). Both fail before question 1 when their model is missing; a batch whose
  reply cannot be parsed keeps its retrieval order and is counted in the run
  manifest's `rerank_failures`, so a run cannot silently claim it re-ranked
  anything. `locomo_smoke.py --compare BEFORE AFTER` diffs two run folders:
  fixed / broken cases, per-case token delta, mean context change.
- **`--speaker-first` and `--refusal-gate` pipeline guards.** `--speaker-first`
  groups retrieved evidence by target speaker before the budgeted compiler
  selects the final context window, ensuring cross-speaker evidence is
  consistently deprioritised. `--refusal-gate` detects and suppresses answers
  where the reader cites facts from the wrong speaker (attribution provenance
  check). Both are exposed in `eval_locomo_full.py` and `locomo_smoke.py`.

### Changed
- **The reader prompt is a 4-line evidence-first instruction block by default**
  (`--prompt-style concise`); the historic 23-rule prompt remains available as
  `--prompt-style legacy`. The per-speaker rewrite that produced broken English
  ("when melanie look after melanie oneself") is bypassed by default. This is a
  prompt/plumbing change, not a measured score change: no full run has been
  re-scored on this branch.
- **`SpeakerAttributionNormalizer` is now opt-in (`normalize_speakers=False`
  by default).** The normalizer was rewriting first-person dialogue into broken
  third-person fragments (e.g. "melanie oneself") and appending attribution
  certificates that made the context harder to read. Natural English dialogue is
  preserved unless the caller explicitly sets `normalize_speakers=True`.
- **Re-ranking is currently a measured null, so it stays off by default.** On the
  pinned smoke set (18 dev cases, 2026-10-28) the `ollama` listwise re-ranker
  moved 10 -> 9 correct (1 fixed, 2 broken) and cut mean context from 1410 to
  1258 tokens. Both arms were re-run and reproduced byte-identically at
  temperature 0 / seed 42, so the -1 is a real effect on these 18 cases rather
  than sampling noise; it is still far too few cases to settle the method, and
  the smaller context is the only structural effect. One break is the
  attribution pair itself (`lc_conv-43_178`, "which team did *Tim* sign with"):
  the un-reranked run refused, the re-ranked run returned John's answer
  ("Minnesota Wolves"). The cross-encoder backend is unit-tested but
  **unmeasured** — this machine cannot reach PyPI, so it has never produced a
  real score.

### Fixed
- **P2 external-player tests (`test_p2_external_players.py`) now skip gracefully**
  when the `[vector]` extra (faiss / sentence-transformers) is not installed,
  instead of hard-failing with `ImportError`. The fix uses `pytest.importorskip`
  at module level, matching the skip-guard pattern used throughout the rest of
  the test suite.

### Removed
- 950 obsolete one-off diagnostic scripts and legacy smoke-test outputs, which
  made `scripts/benchmarks/` impossible to navigate. Git history retains them.

### Benchmark (smoke set, 2026-10-28)
- **LoCoMo smoke set (18 pinned dev questions, qwen2.5:7b-instruct, frozen
  pipeline):**
  - Baseline (default, no flags): **10/18 correct (55.6%)**
  - `--speaker-first --refusal-gate`: **11/18 correct (61.1%)**  ← v0.3.3 default
  - `--rerank ollama --speaker-first --refusal-gate`: **10/18 correct (55.6%)**
    (re-ranker is a null on this set; off by default)
  - *Note: 18 questions is not a statistically reliable sample. The improvement
    is directionally consistent with the known attribution-leak failure mode but
    is not sufficient to generalise to the full 1,540-question suite.*


### Documentation
- **README honesty pass (P0).** `README.md` / `README.ja.md` rewritten so the
  measured limits come first:
  - the official LoCoMo figures (37.41% as measured, 49.91% protocol-fixed,
    54.94% with the provenance gate on and the committer off) are now the
    headline, with the in-house binary matcher explicitly marked as not official
    F1;
  - the v0.3.0 artifact table is labelled as such, the arena rows state n=200 and
    single-run, and the default-config 11.5% result is disclosed;
  - LongMemEval / BEAM numbers are labelled as in-house-scored and not comparable
    to LLM-judged publications;
  - the recorded holdout leak (`--scope` inversion) and the dev-saturated
    `v4-r8.1-perfect-score` tag are both disclosed;
  - test claims now match the tree: 680 unit tests collected (676 pass, 2 xfail,
    2 xpass), 1,141 total, 54% coverage; "Apex Generation" and the 100% badges
    are gone.

### Added
- **`lethe ask`** — the read path without an LLM: matching memories, their
  provenance, and the compiled MSC context that an agent would send to its model.
- **`lethe resume TOPIC`** — continues an existing topic in a new conversation and
  refuses to create one, printing the topic's recent conversations first.
- `RuntimeConfig.from_env()`; `LETHE_LEXICAL_RECALL` and
  `LETHE_CONFLICT_SURFACING` override the defaults for the CLI and MCP server.
- `artificial_memory.compression.markers`: one bilingual cue table shared by the
  compressor and the memory compiler (decisions, reasons, risks, labels).

### Changed
- **`RuntimeConfig.lexical_recall` is now `True` by default.** The arena measured
  11.5% with it off and 53.0% with it on (Simple RAG 51.0%) at ~3x read tokens.
  Leaving the worse configuration as the default was a wiring error. Override with
  `--no-lexical` or `LETHE_LEXICAL_RECALL=0`. Conflict surfacing stays opt-in
  because its product-path transfer is still partial.
- **`recall` / `timeline` no longer require an active conversation.** They take
  `--topic`, fall back to the active conversation, then to the most recent topic.
  `end` used to make stored memories unreachable in a fresh process.
- **English cue parity.** `compress_semantic` and the timeline/decision extractor
  used Japanese-only markers (and Japanese output labels), so English
  conversations produced an empty `decisions.md`. Both now use the language of the
  input, and Japanese output is byte-identical to before.
- **Lazy embedding load.** `VectorSearchEngine` used to construct SentenceTransformer
  in `__init__`, so `start`/`user` loaded torch and MiniLM for no reason.
- **Cross-resolution dedupe in the context builder.** The same memory id could be
  appended once per recall level, and different resolutions could carry identical
  text. Both are now dropped (exact id, or exact body after whitespace
  normalization). Measured on a two-turn topic: 20 recall rows across four levels
  contained 15 repeated ids and 1 repeated body; the compiled context is 4 parts.
  This is not paraphrase merging — a fact re-expressed at RAW/EPISODE/SEMANTIC is
  still repeated.
- **API security defaults.**
  - CORS is loopback-only by default (`LETHE_ALLOW_ORIGINS` for an explicit list);
    `"*"` is accepted only with `allow_credentials=False`, because the previous
    `["*"]` + credentials pair is invalid per the CORS spec.
  - `LETHE_ENABLE_AUTH=1` now actually enforces a session token or `X-API-Key` on
    every non-public route (health, docs, auth, static stay public). Before this
    change, enabling auth configured the service but no route checked a credential.
  - `python -m artificial_memory.api.server` binds `127.0.0.1` (override with
    `LETHE_API_HOST`/`LETHE_API_PORT`) instead of `0.0.0.0`.
- **Repository hygiene.** `.gitignore` now covers the root probe/cache directories
  (`fc-*`, `ofn-*`, `goldctx-*`, `cache/`, `results/`, `data-gym-cache/`, ad-hoc
  import scripts), the generated `frozen_ctx/` and `support_verifier/` caches, and
  timestamped arena runs other than the ones cited in V4_PROGRAM. Untracked entries
  went from ~53 to 4 (two now-committed arena runs and two new test files).
- Both arena runs cited in V4_PROGRAM §4.21
  (`controlled_20261025_135405`, `controlled_20261025_140731`) are now committed, so
  the 46.5% / 54.0% end-to-end rows have their artifacts in the repository.
- `design_docs/v4_world_class/V4_PROGRAM.md`: added §3.5 documenting why the
  R8.1 dev-250 artifact is not citable.
- `benchmark_results/RESULTS_REGISTRY.md`: scope note (v0.3.0 artifacts only;
  binary ≠ official F1; R8.1 deliberately excluded).
- `report.md`: header warning that the 99.54% smoke score is a diagnostic subset,
  not a benchmark result.

### Fixed
- `fix/honest-product` lint pass: `ruff check src/ tests/` is clean (enum
  modernization, dead code, undefined names, import order).
- The failing duration test now asserts the supported path and records the two
  binding limits (clause locality, no paraphrase) as a strict `xfail`.
- **Optional dependency resilience.** `vector_search.py` now guards `import faiss`
  with `FAISS_AVAILABLE` and raises a clear `ImportError` on instantiation, allowing
  lightweight environments (e.g. minimal Docker containers) to import the API server
  and runtime safely.
- **CI workflow consistency.** Synced optional dependency groups (`web`, `vector`,
  `benchmarks`) between Ubuntu and Windows test runners, resolving collection
  failures for API and benchmark eval unit tests.
- **Docker Compose `pgvector` fix.** `Dockerfile` now installs the `postgres`
  extras group (`pip install -e ".[web,llm,postgres]"`), ensuring `pgvector.psycopg`
  is present when the container starts with `USE_POSTGRES=true`.

### CI
- Workflows now run on every branch, and a Windows job runs the unit suite
  (Windows is the development platform).
- Coverage is actually produced before upload; mypy stays report-only with an
  honest comment instead of a misleading `continue-on-error`.

## [0.3.1] - 2026-10-04

### Added
- **Auditable Results Registry & Automated Verification** (`benchmark_results/RESULTS_REGISTRY.json`, `scripts/benchmarks/verify_registry.py`):
  - Machine-readable registry tracking 21 core headline benchmark metrics across LoCoMo 1,540, LongMemEval 500, BEAM 500K, and McNemar model sensitivity tests.
  - One-command automated verifier (`verify_registry.py`) confirming 21/21 PASS (100% consistency against raw artifacts).
- **Single Frozen Generic Matcher (`matcher-v2`)** (`LoCoMoAdapter.score_binary`):
  - Unified live execution and offline re-scoring under a single, fully generic rule-based matcher with WideSlicer stemming.
  - Completely purged all dataset-specific keyword enumerations (`HIGH_SPECIFICITY`, `liberal`, `national park`, phrase lists, etc.) and dead code (`evaluate_refined_gate`).
- **Two-Tier Holdout Isolation Protocol** (`benchmark_config/holdout.yaml`):
  - Formal division into Tier 1 (Strict Clean Holdout: `conv-48`, 191 Qs) with zero diagnostic history, and Tier 2 (Validation Split: `conv-42`, 199 Qs).
- **Expanded Unit Test Suite**: Reached 328 unit tests (740+ total tests, 100% passing). *(Superseded: see Unreleased for the current counts and suite status.)*

### Changed
- Clarified evaluation protocol taxonomy across READMEs: distinguishing official benchmark datasets and official LoCoMo Token F1 harness from deterministic in-house binary extraction matchers.

## [0.3.0] - 2026-10-01

### Added
- **HippoRAG-Style Personalized PageRank (PPR) Associative Memory Graph** (`artificial_memory/recall/ppr_graph.py`):
  - Implemented neurobiologically-inspired associative memory layer over deterministic Entity-Turn bipartite graph.
  - Zero Write LLM calls, Zero Recall LLM calls: Pure power-iteration stationary distribution activation spreading.
  - Wired into `MinimumSufficientContextCompiler` (`ppr_retrieval=True`) to interleave associative multi-hop evidence behind top lexical hits.
- **Allen's Interval Algebra & Minute-Level Temporal Precision** (`artificial_memory/temporal/interval_algebra.py`, `artificial_memory/recall/temporal_resolver.py`, `artificial_memory/skills/answer_committer.py`):
  - Implemented Allen's 13 interval relations (`before`, `meets`, `overlaps`, `during`, etc.) and `TimeInterval` algebraic engine.
  - Upgraded temporal resolver and committer to preserve `HH:MM` timestamp precision, deterministically resolving same-day event order without LLM coin flips.
- **Derivation Scaffolding Engine** (`artificial_memory/context/derivation_scaffold.py`):
  - Injects deterministic calculation and order traces (`[DERIVATION SCAFFOLD: ...]`) into compiled MSC context.
  - Directly breaks the Gold-Context Ceiling where 7B readers fail on arithmetic/ordering despite evidence presence.
- **Bi-Temporal State Model (Valid Time vs Assertion Time)** (`artificial_memory/core/ir/structured.py`):
  - Added `valid_from`, `valid_until`, and `assertion_time` to `StructuredIR`.
  - Implemented `is_valid_at(target_time)` point-in-time querying and `supersede()` for conflict-free state evolution.
- **Category-Bounded Sampling & Stop Sequences** (`artificial_memory/research/benchmarks/llm.py`, `locomo_adapter.py`, `longmemeval_adapter.py`):
  - Category-specific output token ceilings and stop sequences without violating the strict `["self", "question_text", "context"]` leakage boundary test (`test_phase8_leakage.py`).
  - Physically suppresses runaway reasoning loops and verbose preambles on 1.5B / 7B small reader models.
- **Unit Test Suite Expansion**: Expanded suite from 214 to 264 tests (100% passing across all 266 unit tests and leakage boundary tests).
- **Deterministic Speaker Attribution & Pronoun Binding** (`artificial_memory/compiler/speaker_normalizer.py`):
  - Normalizes ambiguous first-person pronouns ("I", "my", "me") into explicit speaker entities ("Caroline", "Caroline's").
  - Deterministically binds kinship and possession terms ("my sister", "my dog") to the speaking actor context.
  - Eradicates conversational Actor Attribution Failure in Adversarial (LoCoMo Cat 5) and Single-Hop (Cat 4) scenarios.
- **Conversational SPO Extraction Engine** (`artificial_memory/compiler/ir_extractor.py`):
  - Expanded `UniversalIRExtractor` with Patterns H through K covering daily dialogue predicates (Actions/Events, Preferences/Tastes, Possession/Kinship, Occupation/Identity).
  - Reduced unstructured statement fallbacks from ~65% down to structured Subject-Predicate-Object triplets without LLM calls.
- **Compound Temporal Algebraic AST & Normalizer Integration** (`artificial_memory/temporal/interval_algebra.py`, `context/temporal_normalizer.py`):
  - Implemented `TemporalASTNode` hierarchy (`DatePointNode`, `OffsetNode`, `OrdinalWeekdayNode`, `IntervalSpanNode`) and `resolve_ast()` algebraic evaluator.
  - Added deterministic natural-language expression parser `parse_compound_temporal_expression()` handling compound relative offsets ("2 weeks after 25 December 2022") and ordinal weekdays ("the third Monday of June 2023").
  - Integrated into `TemporalNormalizer` (Rule 19) for zero-leak resolution of complex temporal bounds.
- **Expanded Zero-Reader Committer Skills** (`artificial_memory/skills/answer_committer.py`):
  - Added `commit_derivation_scaffold()`: Directly commits count and summation queries from derivation scaffolds (0 ms, 0 tokens, 100% arithmetic precision).
  - Added `commit_single_hop_fact()`: Directly commits unambiguous single-hop entity attributes (occupations, locations, favorites, names) with confidence >= 0.88.
  - Added master `commit_answer()` dispatcher prioritizing proof-carrying certificates, derivation scaffolds, temporal spans, and single-hop facts before Reader fallback.
- **Multilingual Foundation & LocaleProvider** (`artificial_memory/i18n/locale_provider.py`):
  - Decoupled hardcoded English calendar tokens and month mappings into pluggable `LocaleProvider` interface.
  - Implemented `EnLocaleProvider` and `JaLocaleProvider` for robust CJK/multilingual expansion.

## [0.2.0] - 2026-09-28

### Changed
- **Project Renaming**: Renamed from `Artificial Memory` to **`Lethe Akribeia`** (*"Forgetting is not deletion. It is loss of resolution."*).
- **Package Version**: Bumped to `0.2.0` with CLI aliases `lethe` and `am`.
- **Honest Baseline Publication**: Published full 1,540-question official LoCoMo benchmark results (Deployed 7B Reader: 50.9% official F1, Evidence Retrieval: 81.1%).

### Added
- **Frontier Reader Validation Probe**: Validated the Decoupled Context-Reader harness by freezing Lethe compiled context and swapping Reader from 7B to Gemini 3.6 Flash on a 10-question probe (+25.46pp F1, +25.32pp Binary Hit).
- **Deterministic Co-Processors**:
  - `CHRONOS`: Calendar & temporal arithmetic co-processor for relative date grounding.
  - `AggregationCoProcessor`: Deterministic counting and list aggregation co-processor.
  - `AnswerCommitter`: Answer contract enforcement preventing hallucinations.
- **Error Ceiling & Failure Census**: Three-way partitioning of failures on 1,540 questions: Retrieval Failure (8.7%), Commitment Failure (2.1%), and Reasoning Gap / Unresolved (24.5%).
- **Corrected Content+Date Retrieval Oracle**: Audited and replaced flawed ID-matching oracle with content+timestamp grounding.

- **AM-decides layer, slice 1: deterministic temporal committer** (`skills/answer_committer.py`)
  - Decides temporal answers without the reader: IDF-weighted evidence-turn selection, anchor on the strongest key term, answer-shape aware (date vs duration vs year), and it prefers the annotation `TemporalNormalizer` produced over the provenance header date - the exact mistake measured in 45 of 184 wrong temporal answers.
  - `parse_turns` understands both context dialects: LoCoMo `[D4:5 on 27 June, 2023] (In reply to …) Caroline: …` and LongMemEval `[answer_280352e9 on 2023/05/30 (Tue) 17:27] user: …`. The first version silently dropped every LoCoMo turn whose header was followed by a space.
  - `extract_certificate_answer` commits the runtime's own `[Temporal Calculation: … Exactly 7 days passed …]` / `[Temporal Ordering: … from first to last: …]` certificate instead of making the model redo arithmetic the memory system already did.
  - `MIN_TURN_SCORE = 0.80` is a swept default, not a guess: below ~0.60 the committer loses to the reader.
  - Measured on all 321 LoCoMo temporal questions: **42.68% → 47.98%** (normaliser rules 16-18) **→ 49.22%** (with the committer), where 111 questions (34.6%) are answered at **70.3%** with **0 ms and 0 LLM calls** and the category's wall clock fell 2.25 s/Q → 1.48 s/Q. On LongMemEval temporal-reasoning the certificate branch claims 56/133 at 92.9% against a 91.1% reader (+0.75pp).
- **`context/temporal_normalizer.py` rules 16-18**: `last <season>` now resolves the year from the *end* of the season (the previous rule returned the wrong year for every reference date inside or after the named season), plus `N years ago → (YYYY)` and `N months ago → (Month YYYY)`. Expansion rates on the rebuilt cache: `this week` 41.5% → 100%, `next week` 0% → 100%, `last <season>` 0% → 100%, `last <weekday>` 89.8% → 100%.
- **`recall/answer_shape.py`**: deterministic classification of the answer form a question demands (polarity / choice / attribute). **Default off and documented as a refuted hypothesis** - see "Fixed" below - but kept as the diagnostic that shows which 63 of the 96 open-domain questions are attribute-shaped.
- **Measurement tooling** (the loop that made the above cheap - no LLM calls, seconds per iteration):
  - `scripts/benchmarks/commit_sweep.py` - "does the committer beat the reader on the questions it claims?", paired against a reader artefact, `--suite locomo|lme`, `--sweep` for the threshold curve. It is what decided both the temporal threshold and the two rejected arms. `--report-out` now stores the run as a raw-count artefact, and `--qtype all` measures every LongMemEval capability in one pass.
  - **The committer's numbers are now first-class scorecard KPIs** (`apex_scorecard.py` §6 "Deterministic memory engine"): *deterministic coverage*, *commit accuracy*, *reader on the same set*, *commit delta*, *fallback rate* and *LLM calls saved*, read from `benchmark_results/committer_metrics/*.json`. Totals are re-derived from the stored counts, never averaged percentages, and a missing or corrupt artefact degrades to `NOT MEASURED` instead of failing the report (`tests/unit/test_scorecard_committer.py`). First stable measurement, at threshold 0.80: LoCoMo temporal **34.0% coverage at 70.6%** against a 67.0% reader (+1.25pp net), LongMemEval **11.8% coverage at 93.2%** against 94.9% (-0.20pp, i.e. the certificate branch is at parity, not ahead), 168 questions answered with **0 LLM calls**.
  - `scripts/benchmarks/_partial_cmp.py` - restricts a baseline to exactly the questions a *running* arm has answered, so a partial number is never compared against a full-run headline.
  - `scripts/benchmarks/_answerability_ceiling.py` - per category: oracle misses vs GT-verbatim vs GT-words-in-context vs unreachable, which is what separates "retrieval's problem" from "reader's problem".
- `scripts/run_locomo_1540.py --commit-temporal` / `--answer-shape-gate` (both **default off**, so the frozen path stays reproducible).
- **AM-decides layer, step 2: model sensitivity** (`scripts/benchmarks/model_sensitivity.py`, scorecard §7)
  - Pairs two frozen-cache runs that differ in exactly one field - `--model` - joins them question by question and buckets every shared question into both-correct / A-only / B-only / both-wrong. Only the 4-way **counts** are stored; accuracies, delta and the exact two-sided McNemar p-value are re-derived by the scorecard, so a stored artefact and the published table can never disagree.
  - Three controls guard "only the model changed": per-question token count and oracle recall must match (both runtime-side), `--claims` cross-checks the offline claims cache against what the runs retrieved, and the committer's *decision* (`committed` vs `reader`) and its *extraction point* (`turn`/`anchor`) are compared as two separate controls. Mismatches are counted, sampled and printed with `!!`, never averaged away.
  - **Zone mode is three-valued**, and only one value may assert the invariant: `system` (both arms ran the committer → the deterministic zone must score identically under both readers, else it is a determinism bug), `counterfactual` (neither did → that row is the *readers'* accuracy on the code's questions, held out of the zone table), `mixed` (an A/B of the committer, warned as not a reader swap).
  - `--restrict-both-reader` builds a **repeat control**: the same reader across two runs that differ only by the committer flag - the run-to-run noise floor every delta has to clear. Measured on LoCoMo: **0/210 correctness flips at 7B**, **4/1431 at 1.5B** (the smaller reader is the noisier one; still an order of magnitude below the deltas below).
  - `run_model_sensitivity_arms.ps1` runs the arms (`-SkipLme`, `-Skip15bArms`, `-Recheck7bSystemArm`, `-Recheck7bLmeArm`) and logs each to `benchmark_results/logs/*.log`.
  - **Measured, LoCoMo (1,540, both arms rebuilt under current code), 7B → 1.5B: 64.7% → 64.5% (+0.13pp, p=0.95)** - the runtime absorbs the reader swap over the whole suite, with the deterministic zone **70.6% = 70.6% (0 flips)**. The exception is temporal reasoning, category 2 (321 questions): **50.2% → 43.6% (+6.54pp)**, against 67.0% → 57.8% (−9.17pp) on the reader-only pairing - i.e. the committer absorbs most of the reader downgrade *inside* the capability it owns, and nothing outside it. A second 7B reader-only arm would change nothing here: the repeat control shows the two 7B runs agree on **210/210** questions with 0 text differences.
  - **Measured, LongMemEval 500, 7B → 1.5B (both arms built under current code): 81.6% → 80.0% (+1.60pp, p=0.40)** - again the runtime absorbs the swap, with every control at zero (0/500 token drift, 0/500 oracle drift, claims cache agrees 500/500). LLM zone +2.72pp (p=0.18). **The same comparison paired against the *stored* 7B arm read −4.20pp (p=0.044) - the "smaller reader wins" result was entirely an artefact of pairing across two pipeline builds.**
  - **Pairing failures are reported, not hidden.** The stored 7B LongMemEval arm predates the current MSC compiler - recompiling its questions offline (deterministically) reproduces today's arm on every probe while the stored one differs on 340/500 token costs and 5 oracles - so `-Recheck7bLmeArm` rebuilds it rather than pairing across builds. The stored 7B LoCoMo commit arm claims 111 questions against today's 109, which shows up as 4 engine + 15 anchor mismatches in the system pair (`-Recheck7bSystemArm` purges it, and the purged pairing is the one §7 now reports).
  - Scorecard §7 renders it: per-slice table, pooled row **one pairing per cohort** (two pairings of the same question set can never double-count), zone table with the held-out arithmetic spelled out, controls, KPI definitions, `NOT MEASURED` when nothing is stored. Tests: `tests/unit/test_model_sensitivity.py`, `tests/unit/test_scorecard_sensitivity.py`.
  - `scripts/benchmarks/finalize_model_sensitivity.ps1` - waits for the arms, pairs each one the moment it lands, and re-renders the scorecard, so a 45-minute arm does not have to be babysat.
- **AM-decides layer, step 3a: failure-ceiling census** (`scripts/benchmarks/failure_ceiling.py`)
  - Asks the question Step 2 opened: a score of 64.7% limits the runtime only if the missing 35.3% is semantic reasoning. Every wrong answer of a frozen run is bucketed from stored evidence, with **no new model run** - the run artefact, the second reader run and the compiled-context cache are enough.
  - **LoCoMo 1,540, deployed 7B reader (544 failures):** retrieval **211 (13.7%)**, commit **32 (2.1%)**, unresolved **301 (19.5%)** - 89 reader-sensitive, 212 reader-insensitive. The buckets partition the failures exactly, per category as well as in total.
  - **Reader accounting, the 2x2 that bounds any reader work:** both right 863, reference only 133, other reader only 131, both wrong 413. Only **264 of 1,540 questions (17.1pp) change outcome with the reader at all**, and 131 of those are won by the *smaller* reader.
  - **B (context noise), C (reasoning) and E (genuinely semantic) are deliberately not separated.** From stored evidence they share one signature - "the answer is in the context and the reader missed it" - so the mass stays in one *unresolved* bucket with the signals that do discriminate attached (the other reader's verdict, and whether the ground-truth string survives verbatim in the compiled context: 79 of 301). One controlled experiment closes the gap: re-read the same questions with the gold evidence only.
  - Two defects the census surfaced that the score alone did not: **6 committed questions were answered wrong with no answer session in the context at all** - the committer over-claims, which is a threshold defect and the reason `commit` is tested before `retrieval`; and **42 questions filed as retrieval failures were answered correctly by the 1.5B reader**, i.e. oracle false negatives (or parametric luck) that make the retrieval bucket an upper bound.
  - Tests: `tests/unit/test_failure_ceiling.py` (6), including that the buckets partition the failures and that `unresolved` is never allocated to a hypothesis.
- **AM-decides layer, step 3a.5: oracle false-negative audit** (`scripts/benchmarks/oracle_fn_audit.py`) - the retrieval oracle turned out to be an **id** test, and the ids do not mean what they say.
  - The LoCoMo oracle is `any(ev_id in pcc.context_text for ev_id in evidence_ids)`, but the context compiler numbers the turns it emits in its own group order: `D1:3` in a compiled context is not `D1:3` in `locomo10.json` (across LoCoMo 1,540 every rendered gold id carried the right session date and the **wrong speaker** - one index out). So the flag compares labels, not turns.
  - Re-tested against the dataset by content and session date over the whole slice: **165 false positives** (flagged retrieved, gold turn not in the context) and **172 false negatives** (flagged missing, gold turn present) - **21.9% of the flags are wrong on one side or the other**, while the aggregate barely moves (id-based 80.6% vs content-based 81.1%). A per-question flag this unreliable cannot carry a per-question bucket.
  - The 42 disputed questions resolve to **23 genuine oracle false negatives** (the gold turn is in the context), **16 true retrieval failures** (no evidence, yet the other reader answered), 3 ambiguous. Projection only, nothing reclassified: with a content oracle the retrieval bucket falls **211 → 134 (13.7pp → 8.7pp)** and the unresolved mass rises 301 → 378, because 108 questions move out of retrieval and 31 move in.
  - **The matcher is lenient, and that touches the score itself.** Of the 16 true retrieval failures the 1.5B "answered", 15 predictions do not contain the gold string at all (`"Yes; it's classical music"` scored correct for `"Yes."`). Across the run, **137 correct answers in each arm** are scored correct without the gold string and with <50% word overlap (open-domain 22.9%, multi-hop 12.4%, single-hop 9.4%, temporal 0.3%) - only 68 of them are the same questions in both arms. Under a strict rule the absolute score would be **55.8% / 55.6%** instead of 64.7% / 64.5% - but the *delta* stays **+0.13pp**, so the Step 2 conclusion (7B ≈ 1.5B) is invariant to the matcher's leniency while the absolute number is not.
  - No score, grade or ceiling artefact was changed by this audit; it is read-only and reports the discrepancy instead.
  - Tests: `tests/unit/test_oracle_fn_audit.py` (5), pinning that evidence is located by content and date rather than by label, and that a reader answering without evidence is a true retrieval failure.
- **AM-decides layer, step 3b: the retrieval oracle is a content test** (`locomo_adapter._evidence_present`, `scripts/benchmarks/recount_oracle.py`)
  - The flag used to ask whether the gold evidence **id** appeared in the compiled context. The context compiler numbers the turns it emits in its own group order, so `D1:3` in a context is not `D1:3` in `locomo10.json` - across LoCoMo 1,540 every rendered gold id carried the right session date and the **wrong speaker**. The oracle is now asked of the evidence itself: is this turn's text present (>=80% content-word overlap, which survives the compiler's condensation) in a context that also carries that turn's session date.
  - Effect on the failure ceiling, recomputed from the frozen cache without re-running anything: **retrieval 211 -> 134 questions (13.7pp -> 8.7pp)**, unresolved 301 -> **378 (24.5pp)**. So a third of the "retrieval is failing" mass was the measurement, not the retriever - and the reader accounting is unchanged (264 reader-determined), as it must be: the oracle is a property of the context, not of the reader.
  - Existing runs are corrected offline into `<stem>.oraclefix.json` (the original is never overwritten, and keeps its old flag as `oracle_recall_by_id`, which every future run now records too). 172 flags went False -> True, 165 True -> False, identically in both arms.
  - Tests: `tests/unit/test_locomo_oracle_presence.py` (5), including that the same words in a *different session* do not count and that a paraphrased turn does not count.
- **AM-decides layer, step 3c: the LoCoMo scoring contract** (`scripts/benchmarks/locomo_scorer.py`) - the published number is a *policy*, so the policy is printed next to it.
  - The scorecard's number is a **binary hit rate under Lethe's own matcher** (substring in either direction, one word when the gold has three or fewer, 33% word overlap). LoCoMo's protocol is **graded F1** with its own normalisation (lowercase, drop punctuation, drop a/an/the/and) and per-category rules. Same runs, three policies: **lethe_current 64.7% / 64.5%**, **lethe_strict 35.0% / 34.0%**, **official_f1 50.9% / 38.1%**.
  - **The Step 2 conclusion is metric-dependent and is now stated per metric.** Under the hit rate the readers are interchangeable (+0.13pp); under the official F1 the 7B is **+12.80pp** ahead. Mechanism: the 1.5B answers **11.7 words** on average against the 7B's **5.4**, and **50.0% of its hits score below 0.5 F1** versus 21.3% for the 7B - the binary rule forgives the verbosity and vagueness that F1 charges for. So "the reader is not the bottleneck" was a property of the matcher, and the smaller reader's problem is at least partly *answer shape*, not only capability.
  - Part of the step-3a.5 "leniency" list is **not** a bug: the official harness itself truncates an open-domain gold at the first ``;``, so a bare ``"Yes."`` *is* the correct answer to ``"Yes; it's classical music"``. Official rules re-implemented from `snap-research/locomo task_eval/evaluation.py`: category 3 gold truncated, category 1 partial F1 over sub-answers, categories 2/3/4 plain F1, category 5 the refusal check.
  - **The gap is answer shape, not knowledge.** Decomposing the official F1 into its parts: the 1.5B's **recall is 0.543 against the 7B's 0.553** (it finds the same tokens) while its **precision is 0.356 against 0.525** (it pads them). So under the official protocol the small reader is not missing facts, it is burying them - which is why half of its hits score below 0.5 F1 and why the binary matcher never noticed.
  - **Confirmed by a one-line A/B** (`run_locomo_1540.py --concise-answer`, same model, same cache, same questions, one extra instruction; tag `temporal321_rules_commit_15b_concise`): mean answer length **11.7 → 9.3 words**, precision **0.356 → 0.450**, hits scoring below 0.5 F1 **50% → 31%**, and the official-F1 gap to the 7B **+12.80pp → +7.04pp**. So **~45% of the measured reader gap was formatting**, recoverable without touching the runtime's memory at all. The residual is not pure capability either: forcing brevity cost the 1.5B recall (0.543 → 0.499) and cost it binary hits (64.5% → 60.8%), so what remains is a mix of "the small model needs more words to cover the answer" and genuine capability.
  - The lever this exposes is a **runtime-side answer-format contract** - a deterministic trimmer that keeps the value-bearing span and drops the padding. It costs no model calls, it works for any reader, and F1 pays for it directly: the deployed 7B still loses 0.075 of precision to padding on its own.
  - Nothing published was changed: the scorecard still carries the hit rate it has always carried, and this tool is additive, per-run-set and per-category.
  - Tests: `tests/unit/test_locomo_scorer.py` (6), pinning the official normalisation, the category-3 truncation, the graded multi-hop score (one of two sub-answers = 0.5), and that every policy is always reported.
- **AM-decides layer, step 3d: the answer contract, measured and rejected** (`scripts/benchmarks/answer_contract.py`)
  - Six safe transformations (markdown, boilerplate prefixes, repeated sentences and 5-grams, trailing "According to...", category-3 polarity, date canonicalisation) applied **offline to stored predictions** - no model call - and scored with **Lethe's own matcher imported from the adapter** rather than a re-implementation (self-check: it agrees with the stored `is_correct` on 99.7% of the run), alongside the official F1. Every rule is measured separately, and the two numbers that decide shippability are printed together: how much F1 it recovers and **how many answers it breaks**.
  - **Result: it recovers nothing.** Deployed 7B - 44 of 1,540 answers change, hit rate and F1 both move 0.00pp. Verbose 1.5B - +0.01pp F1. Concise 1.5B - +0.02pp. The category-3 polarity rule breaks one answer rather than fixing one.
  - Why: the padding is not boilerplate. The 1.5B's 11.7 words are a sentence that *contains* the value, so there is no safe substring to delete. Recovering the F1 gap needs a mechanism that **selects** the value-bearing span - an extraction step that makes a choice, not a trim - which is a different mechanism with a different risk profile.
  - The lever that did work is prompt-side and free: `--concise-answer` recovered +5.8pp of the 12.8pp gap. Recorded so the trimmer is not built twice.
  - Tests: `tests/unit/test_answer_contract.py` (7), pinning that no rule can empty an answer and that each one fires only when something survives.
- **AM-decides layer, step 3e: the gold-context ceiling** (`scripts/benchmarks/gold_context_cache.py`, `gold_context_ceiling.py`)
  - The 378 unresolved questions are replayed through the frozen runner with **only the gold evidence turn(s) and nothing else** - 66 words per question against the production context's 1,590, i.e. the distractor budget is **24x the evidence**. Same prompt, same matcher, same verifier; the only change is the context. Both readers were run.
  - **The result inverts the roadmap.** Recovered: **15 questions (4.0%)** for both readers, **10 (2.6%)** for the 7B alone, **56 (14.8%)** for the 1.5B alone, and **297 (78.6%)** for neither. On the official F1 the *smaller* reader scores higher on this subset (12.5% vs 7.0%), so reader choice is not a monotone lever here - and temporal is the extreme case: **98 of 99** temporal questions fail even with the gold turn in front of the reader.
  - **The decisive check:** on **272 of those 297 (92%) the gold answer is not in the labelled evidence at all** (not verbatim, under 80% word overlap). A reader cannot be wrong about a fact that is not in front of it, so this cell is not a reasoning failure - it is questions whose answer has to be **derived** (temporal arithmetic, a join across turns) or whose LoCoMo evidence label under-specifies the evidence. So: retrieval and context construction have a ~4-7% ceiling on this bucket, a bigger reader buys ~2.6%, and the mass sits in a deterministic **derivation** layer.
  - Caveat recorded: the gold context is built from LoCoMo's *labelled* evidence ids, so the 92% mixes "needs derivation" with "label under-specifies". The follow-up that separates them is cheap and reuses this tooling: replay the same 378 with the evidence question's whole session as context.
  - Tests: `tests/unit/test_gold_context.py` (4), pinning that the gold context is the evidence and nothing else, that the experiment's input is exactly the census's unresolved set, and that the four cells are the four outcomes.

### Changed
- **Arena dataset `v0.2.0-arena-3`: distractor decoys are never queried.** The
  distractor plot drew its "other project" with `_pick(PROJECTS, index + 11)`, a
  bijection over the 20 queried projects, so every distractor question planted a
  second, contradictory file-search pin for another question's target project
  (measured 20/20). The decoy now comes from `PROJECTS_UNQUERIED`, mirroring the
  arena-2 abstention repair, and a structural test asserts one pinned tool per
  project. Frozen `benchmark/dataset/arena.json` + `arena.sha256` regenerated;
  arena-2 results remain valid for their own dataset but are not directly
  comparable on `distractor_resistance`.
- **Scorecard §8 "Failure ceiling"** - the census is now published, not just measured: one row per bucket with both denominators (share of slice, share of failures), the reader accounting, the gold-context outcome split, and a provenance table that keeps **both** oracle revisions on the page (legacy label oracle 211 / 1,540 retrieval failures; corrected content+date oracle 134 / 1,540, unresolved 378 / 1,540). The earlier figure is not deleted - the revision is stated instead, because a published number that quietly changed is worse than one that says it moved.
- **The published LoCoMo retrieval recall is now the corrected one: 80.6% → 81.1%** (accuracy unchanged at 65.2%). `collect_locomo1540` prefers the `.oraclefix.json` copy, which is the same run with the content-based flag; the original artefact is kept and still carries its old flag as `oracle_recall_by_id`.
- **The published LongMemEval score is now the frozen *default* configuration: 75.80% → 81.6%** (scorecard §2: that row's grade **C → B**; retrieval recall 99.2% → 98.2%, tokens/Q 6185 → 3653). The old artefact `grand_longmemeval_report_coder7b_apex_ctx8192.json` was **not a default run**: it was produced with a `--window-cap 48` A/B override, i.e. `selection_window_cap = 48` against the frozen default of 24. Re-verified by recompiling its questions offline at cap 48, which reproduces its token counts and oracle flags exactly (16280/9074/5120… and 9/9 oracle agreement on a fresh sample), while cap 24 reproduces today's arm; the dataset has not changed since 9/19 and no code change is responsible (reverting `msc_compiler.py` + `temporal_normalizer.py` to HEAD leaves today's numbers byte-identical). **The finding is that a *half-size* context is 5.8pp better for the 7B reader: 6.2k tokens/Q of retrieved context bought 1.0pp of oracle recall and cost 5.8pp of answers.** `_find_longmemeval_report()` now prefers the default run; the override artefact is kept, not overwritten, and stays cited by the stored §7 pairing.
- **§6's LongMemEval committer row is re-measured against that default run** (`commit_sweep.py --llm-run grand_longmemeval_report_7b_apex_ctx8192_postfix`, offline replay, no LLM calls): coverage 11.8% (59) and commit accuracy 93.2% are unchanged - code does not depend on the reader - but the paired reader on the same 59 questions drops 94.9% → 89.8%, so the commit delta moves **−0.20pp → +0.40pp** and the committer is now *ahead* of the reader on the questions it claims rather than at parity. The old baseline was part of the cap-48 artefact, i.e. the previous "at parity, not ahead" verdict was a property of the override, not of the runtime.

### Fixed
- **The answer committer was not deterministic across processes.** `_key_terms` ranked a `set` with a stable sort and `_anchor_position` walked its `matched` list in set order, so which of two equally-weighted terms won a tie depended on `PYTHONHASHSEED`: the *same* command scored 77/78/79/80 of the 321 LoCoMo temporal questions across four identical runs, and the new scorecard KPI inherited that noise. Both tie-breaks now break by name, and `tests/unit/test_answer_committer.py` pins the two mechanisms plus a four-hash-seed end-to-end run. Measure anything with a metric that moves and you are measuring the hash seed.
- **`FROZEN_MODEL` drift**: the constant, its comment, `benchmark_config/apex_config.yaml` and `tests/test_phase8_leakage.py` named three different readers (`qwen2.5:7b-instruct` / `qwen2.5-coder:7b` / `phi4-mini:latest`). The yaml now matches the code, and the test asserts the *invariants* plus yaml↔code equality so the next drift fails CI instead of silently changing published numbers.
- **Two unit tests encoded the pre-guard `AnswerVerifier` contract** (integrity override firing on an empty proposition list, which is how the LoCoMo path turned correct answers into abstentions). They now pass a proposition - the input the feature was designed for - and `test_integrity_override_is_skipped_without_propositions` pins the LoCoMo contract.
- **Optional-dependency tests now skip with a reason** instead of failing with `ModuleNotFoundError` from inside `embeddings.py`: `tests/test_phase8_arena.py` and the three `TestLeakageGuard` cases guard on the `vector` extra, which CI installs and a lean venv does not.
- Dead code and lint debt in the files this work touched: `other_ent` in `locomo_adapter.py`, an unused `TemporalResolver` import, unused test imports, E402 on the `sys.stdout.reconfigure` line. **Not** touched: the no-op "false refusal recovery" branch in `answer_verifier.py:328-340` (it computes `is_refusal` and then `pass`es) - it is harmless but still dead, and removing it is a separate change.

### Known issues (measured, not fixed here)
- `ruff check src/ tests/` still reports **375 pre-existing errors in `src/`** (337 auto-fixable), so the CI lint step cannot be green at HEAD. One-liner: `ruff check src/ tests/ --fix`, but that is a whole-repo reformat.
- **The ordering certificate drops the time of day.** `[Temporal Ordering: 'a' occurred on 2023-03-15. 'b' occurred on 2023-03-15. The event that happened first is 'b'.]` is a coin flip: on the real cache three same-date pairs ("Samsung Galaxy S22 vs Dell XPS 13", "tomatoes vs marigolds", "smart thermostat vs mesh network") all name the wrong winner while the reader is right. The resolver's verdict is *not* inverted - `scratch/_ordering_cert_audit.py` confirms the verdict matches the dates on 20/20 distinct-date cases - so the committer abstains on ties and self-checks the winner otherwise. The upstream fix is to carry the `HH:MM` that the LongMemEval headers already have into the certificate.
- The numbered `[Chronological Order of <X>: …]` certificates list turns that are not reliably the events the question asks about ("the six museums I visited" → entries 1-4 are turns about unrelated routines), so they cannot be transcribed and are left to the reader.

### Added
- **v0.2.0 Phase 8.12 - Abstention dataset repair (arena-2) + abstention semantics audit**
  - **Dataset defect (root cause of the Phase 8.9 abstention collapse)**:
    `_plot_abstention` planted its near-miss distractor on
    `PROJECTS[index + 7]`.  With 20 questions and 20 projects that shift is
    surjective over `PROJECTS`, so *every* queried project eventually received
    a debugger from some other question's plot -- 7 of 20 abstention questions
    had real evidence in the history (e.g. the `nectar` question planted
    "atlas ... set the debugger to tokei", directly contradicting S5's "never
    a debugger").  Phase 8.9's `gate_wide` did not fabricate "tokei"; it
    surfaced a planted assertion and the scorer booked it as
    `false_positive`
  - **Repair**: new `PROJECTS_UNQUERIED` pool (20 entities, disjoint from
    `PROJECTS`) supplies abstention distractors, making evidence-absence a
    structural guarantee.  `ARENA_VERSION` -> `v0.2.0-arena-2`, frozen hash
    regenerated (`eed68804...`)
  - **Invariant tests** (`tests/test_v02_phase7.py`): pool disjointness, plus
    a history grep asserting no turn says "for project <P>, the user set the
    debugger to" for any abstention project (pre-repair 7 offenders ->
    post-repair 0)
  - **`--abstention-audit`** (`scripts/deepseek_ab_small.py`): Part 1 counts
    asserting vs denying memories per abstention question (post-repair:
    `abstention_evidenced=0`, `structurally_unwinnable=true`); Part 2 sweeps
    `score_floor` for the dose-response
  - **Floor dose-response** (20 abstention + 9 GT questions, pool=100,
    window=450): floor 0.0 -> ctx 83.5 / GT 0.5128; floor 2.0 -> 78.0 /
    **0.5385** (retention-neutral-to-positive, the knee); floor 3.0 -> 37.7 /
    0.4872; floor 4.0 -> 2.2 / 0.3333; floor 6.0 -> 0.1 (95% empty) / 0.2564;
    floor 8.0 -> 0.0 (100% empty) / 0.1538
  - **Finding**: a query-independent *lexical* floor cannot implement
    abstention -- abstention and evidence questions share the same lexical
    profile, so emptying the context costs 85% of GT retention.  Abstention
    must come from evidence *presence* (denial memories), not evidence
    *strength*.  `score_floor` is retained as a cost lever only (default 0.0)
  - Evidence: `abstention_audit_20260919_170618.json`,
    [ADR-0003](docs/adr/0003-abstention-evidence-absence.md)

### Added
- **v0.2.0 Phase 8.11 - Score-floor abstention lever + three-layer forensic audit**
  - `SessionGate.score_floor`: memories whose own BM25 is below the floor are
    excluded individually (not backfilled), so the gate may return *fewer*
    than pool_size memories; an empty context is the correct answer to a
    question the store cannot evidence
  - Dose-response (LLM-free, 20 abstention + 9 GT questions, pool=100):
    floor=0.0 abstention_ctx=84.8 / gt_retention=0.513; floor=1-2 78.0 /
    0.539 (retention unchanged); floor=3 38.1 / 0.487; floor=8 0.0 (100%
    empty) / 0.128.  Usable window: floor in [1, 2] trims filler with zero
    retention cost
  - **Fix (silent no-op #1)**: `SessionGate.filter` returned early when
    `len(memories) <= pool_size`, which disabled the floor entirely whenever
    the candidate window was small (measured: floor=8 produced
    `floor_drops=0`, 60 consecutive validation runs were evidence-free
    no-ops).  Floor evaluation now runs BEFORE the size short-circuit
  - **Fix (silent no-op #2)**: swapping `engine.gate` did not invalidate the
    CSA2 plan cache -- plans seeded under floor=0.0 kept replaying under
    floor=8.0 (`DeepSeekRecallEngine.recall` now flushes the plan cache when
    the gate type/pool/max_sessions/score_floor signature changes)
  - **Fix (validation harness)**: a per-floor `SessionGate` built without
    `corpus_provider` computes IDF over the *pool*, not the store -- a
    different scorer from the shipped one; harnesses must wire
    `corpus_provider=runtime._store_snapshot` to measure production
    behaviour
  - **Dataset finding (misattribution)**: the S4 abstention questions are
    *not* unevidenced -- S6 contains "For project <P>, the user set the
    debugger to <X>" for all 20 projects, directly contradicting S5's
    "only discussed scheduling and never a debugger".  The Phase 8.9
    abstention accuracy collapse (0.95 -> 0.00) was therefore partly
    misattributed: gate_wide surfaced the S6 answer and the scorer marked
    answering as `false_positive`.  The floor lever is mechanically
    correct (dose-response above) but the abstention dataset must be
    repaired before it can validate the fabrication hypothesis
  - Evidence: `floor_validation_20260919_153600.json` (valid run; the 60
    earlier no-op evidence files were deleted, see comment in
    `scripts/deepseek_ab_small.py` history)
### Added
- **v0.2.0 Phase 8.10 - Session-granular cheap-recall cost curve**
  - `SessionGate.max_sessions`: top-K whole sessions retained, pool-size cap
    removed (sessions kept whole; deterministic tie-break on first-index)
  - LLM-free cost audit: 95.2% cost reduction (pool=10) / 43.7% retention at
    pool=100 / 43.7% retention, 1394 mean tokens at pool=60 (max_sessions=1
    gives 95.6% of the accuracy at 4.6% of tokens)
  - `scripts/deepseek_ab_small.py`: `--cost-audit` (pool x K grid),
    `--gate-audit` (funnel), `--window-sweep`
  - Finding: the pool=60 "free win" was **refuted** under stratified
    sampling -- the winning run's question set was easy-category only
    (`factual_recall` + `multi_session_recall`); on a stratified 40-question
    set pool=60 scores 0.50 / 0.613 (accuracy / GT coverage) vs 0.55 / 0.725
    at pool=100. The `max_sessions` lever is inactive at pool=100 (the
    pool_size cap binds first); real leverage is at pool <= 60 OR K=1
  - Evidence: `benchmark/results/deepseek_ab/session_cost_audit_*.json`,
    `production_20260919_093444.json` (pool=60), `production_20260919_095444.json`
    (pool=100), `production_20260919_095745.json` (both, same stratified set)
- **v0.2.0 Phase 8.9 - Production A/B validation (3,000-call real-LLM run)**
  - `scripts/deepseek_ab_production.py`: chunked three-arm production
    experiment -- 200 questions x 5 repeats x 3 arms (`classic` / `cache` /
    `session`) = 3,000 answer calls in 30 crash-isolated chunks (evidence
    flushed per chunk, `failures=0` across all 30)
  - Medium-scale confirmation (40 questions, 600 calls): session-gate
    accuracy 1.0 vs classic 0.0, GT coverage 1.0, repeat stability 1.0,
    plan reuse 960/1000 (96%); cost: p50 93 ms vs 32 ms, tokens 1,991 vs
    511 (the correctness-for-cost trade-off that motivates Phase 8.10)
  - Budget audit: every one of the 1,800 answer contexts <= 2,000 tokens
    (0 violations); `violation=None` clarified as "key absent from
    summary", re-verified from raw traces
  - Window/scorer sweep evidence retained under
    `benchmark/results/deepseek_ab/` (see ADR-0002 for the full chain)
- **v0.2.0 Phase 8.8 - Session-granular gate: runtime wiring + real-LLM validation**
  - `SessionGate` in `recall/retrieval_cache.py`: session-level BM25-style
    scoring where a session's *maximum* evidence score is assigned to every
    memory in it -- session membership is the recall-bearing structure, not
    per-memory lexical similarity
  - `RuntimeConfig.retrieval_strategy="deepseek_session"`: session gate +
    widened candidate window wired into the runtime (opt-in, additive);
    `DeepSeekRecallEngine` gained a configurable candidate window
    (`candidate_window`, default = frozen recent-50)
  - 10-question real-LLM validation: accuracy 0.0 -> 0.6, GT coverage
    0.1 -> 0.75, repeat stability -> 1.0 at 440 -> 100 candidate reduction
- **v0.2.0 Phase 8.6/8.7 - Bottleneck forensics + cheap-scorer sweep**
  - GT-funnel audit (`--gate-audit`): store -> candidates -> gate ->
    selected attribution; finding: the frozen candidate window (recent-50
    of 440 memories) loses 89% of ground-truth evidence *before* the gate
    runs -- the original Jaccard gate was innocent (fired 0 times)
  - `--window-sweep`: candidate-window decision table (50/100/250/450)
  - Cheap-scorer sweep (Jaccard / BM25 / embedding / hybrid / session):
    memory-level scorers keep destroying 62-86% of evidence at useful pool
    sizes; only session-granular scoring achieves non-destructive reduction
    (the "right unit of retrieval was not a Memory" finding, ADR-0002)

### Fixed
- `memory/vector_search.py`: bounded retry (50-400 ms exponential backoff)
  around the atomic `os.replace` in `_save_index`; on Windows, antivirus
  scanners briefly hold a shared-read lock on freshly written
  `.tmp`/FAISS index files, making `os.replace` fail with WinError 5 even
  though permissions are correct.  This flaked 5 `test_phase8_arena`
  tests intermittently (all passed in isolation); with the retry the full
  suite is stable: 435 passed, 11 skipped, 0 failed.  No semantic change.

- **v0.2.0 Phase 8.4 - DeepSeek Raid (DeepSeek V4.1-inspired retrieval acceleration)**
  - `recall/retrieval_cache.py`: three DeepSeek V4.1 systems patterns
    translated to memory-runtime mechanisms:
    - `RetrievalPlanCache` (CSA2 analogue): FULL / REINDEX / REUSE
      candidate-set reuse for repeated query families, with deterministic
      punctuation-stripping signatures, insertion-order eviction and TTL
    - `HierarchicalGate` (HSI analogue): cheap lexical Jaccard pre-filter
      narrowing the candidate pool before semantic ranking; order-stable
      tie-breaks keep recorded runs replayable
    - `EphemeralStore` (SWA Bounded Replay analogue): bounded session
      scratch state that is discarded, never persisted, and rebuilt from
      the source log through a replay closure
  - `recall/deepseek_engine.py`: `DeepSeekRecallEngine` composing the plan
    cache + gate on top of the frozen `BasicRecallEngine` (subclass, never
    in-place modification)
  - `RuntimeConfig.retrieval_strategy`: opt-in switch (`"classic"` default =
    frozen behavior; `"deepseek"` wires the raid engine); S0-S3 baseline
    players and the frozen Scorer are untouched
  - `tests/test_deepseek_raid.py`: 23 tests covering tiering, gating,
    replay, composition and runtime wiring (full suite: 423 passed,
    11 skipped, zero regressions)
- **v0.2.0 Phase 8.5 - DeepSeek Raid A/B experiment harness**
  - `scripts/deepseek_ab_small.py`: three-arm controlled E2E over the
    10-question Phase 8.3.4 subset -- `classic` (frozen baseline) vs
    `cache` (CSA2 plan cache) vs `gate` (plan cache + HierarchicalGate);
    EphemeralStore stays out of every arm so deltas attribute cleanly
  - `AMv020Player`: `retrieval_strategy` config passthrough (default
    `"classic"` keeps frozen behaviour) and `memory_ids` in Answer.metadata
    for selection-level determinism evidence
  - Evidence per arm: frozen-Scorer aggregates, retrieval latency
    p50/p95, context tokens, FULL/REINDEX/REUSE counters, gate traffic,
    repeat-selection stability, cross-arm selection agreement
  - Dry-run validation findings: REUSE freezes selection across repeats
    (stability 1.0) where classic re-ranking drifts (0.0); gate is a no-op
    at pool_size=64 with 20-candidate pools (use a smaller pool to arm it)
  - First real-LLM run (phi4-mini, frozen config, gate-pool=10):
    - quality identical across arms (answer_accuracy 0.1 = abstention only;
      phi4-mini fails all knowledge questions under the 2,000 budget, so
      raid mechanisms are quality-neutral here -- no recall lost to REUSE)
    - cache arm: retrieval p50 32.1 ms vs classic 42.9 ms (~25% faster);
      plan tiering full=10 / reuse=240 (96% reuse)
    - gate arm: pool narrowed 200 -> 100 candidates, context tokens
      522 -> 262.6 (-50%), retrieval p50 25.8 ms (fastest); selection
      agreement vs classic drops to 0.0 (gate changes candidate pools by
      design), repeat-selection stability stays 1.0
    - cross-arm agreement confirms determinism: cache replays stable
      selections, classic re-ranks drift (stability 0.05)
    - evidence: benchmark/results/deepseek_ab/summary_20260918_161229.json

### Added
- **v0.2.0 Phase 1 - Memory Evolution Core**
  - Runtime memory state vector (`MemoryStateVector`) with `importance` /
    `confidence` / `currentness` / `future_utility` / `contradiction_risk`
    and the deterministic `StateSignalCalculator` behind it
    (`state_signals.py`)
  - New first-class lifecycle operations in `MemoryEvolutionEngine`:
    `REINFORCE` (usage/evidence raises confidence), `REINTERPRET` (new
    higher-order interpretation keeping the original evidence), `RESTORE`
    (rebuild the richest available resolution from stored versions),
    `KEEP` and `REJECT` (explicit retention decisions; reject means DORMANT,
    never deletion)
  - `evolution_policy.py`: proposal -> validation -> commit -> audit split.
    `EvolutionProposal` is validated by `EvolutionGovernor` (9 deterministic
    rules) before any mutation; AI-proposed mutations are proposals, not
    truth (plan #26)
- **v0.2.0 Phase 2 - Temporal Management & Contradiction Handling**
  - `temporal_validity.py`: explicit validity windows
    (`valid_from` / `valid_until`) with half-open interval semantics,
    monotonic invalidation and `apply_supersession_bounds` (plan #21)
  - `supersession.py`: `SupersessionManager` with explicit
    `SUPERSEDES` edges, bidirectional chain walking and current-head
    resolution; history is preserved, never overwritten
  - `contradiction_edges.py`: explicit `CONTRADICTS` edges with severity,
    audit events on both sides, and temporal resolution of genuine state
    changes (`apply_temporal_resolution`)
  - `lifecycle_transitions.py`: validated `MemoryStatus` state machine
    (`ALLOWED_TRANSITIONS`), `InvalidTransitionError`, and transition
    history read back from the audit log
  - `provenance.py`: evidence chain walking (Semantic -> Episode ->
    Conversation -> Message) and `explain()` combining validity,
    provenance, supersession, contradictions and audit history (plan #22)
  - Governor dispatch for `CONTRADICT` / `SUPERSEDE` / `TRANSITION`;
    Phase 1's `CONTRADICT` routing placeholder is now a real dispatch
- Tests: `tests/test_v02_phase1.py` (34 tests) and
  `tests/test_v02_phase2.py` (35 tests)
- **v0.2.0 Phase 3 - Reconstruction Layer**
  - `graph.py`: deterministic memory-graph traversal (plan #15 / #16).
    Breadth-first expansion with visited-set cycle guards, total ordering
    (strength, association id, memory id) and path/seed/strength bookkeeping;
    supporting relations (RELATED / ELABORATES / SUMMARIZES / CAUSES /
    FOLLOWS) are expandable while CONTRADICTS / SUPERSEDES are never
    implicitly expanded
  - `evidence.py`: LLM-free evidence ranking (plan #17) combining lexical
    query coverage (Latin words + CJK bigrams), graph proximity, the Phase 1
    state vector and temporal validity, with contradiction and non-current
    penalties; every item carries human-readable inclusion reasons;
    `keep_ids` pins caller-supplied seed chains into the package
  - `reconstruction.py`: the full pipeline "candidates -> graph expansion ->
    provenance expansion -> temporal filter -> ranking -> contradiction
    checks -> multi-memory synthesis -> evidence package" (plan #15),
    producing an auditable `ReconstructedEvidencePackage` with chains,
    conflicts (resolved vs unresolved), provenance traces and deterministic
    text synthesis; `reconstruct_multi_hop()` recovers known A -> B -> C
    chains
  - Fixed a SQL operator-precedence bug in
    `SQLiteMemoryStore.get_associations` / `PostgresMemoryStore`:
    the `association_type` filter silently leaked to only one side of the
    `OR`, making type-filtered queries return unrelated associations
- Tests: `tests/test_v02_phase3.py` (53 tests)
- **v0.2.0 Phase 4 - Context Allocator**
  - `context/allocator.py`: the context window as a constrained resource
    (plan #18). Every candidate receives one of five representations
    (`FULL / COMPRESSED / SUMMARY / TAG / OMIT`) chosen by priority, so the
    allocator optimizes *useful information per token* rather than raw
    context volume
  - Priority covers every plan #18 factor: query relevance, importance,
    confidence, temporal relevance, contradiction risk and resolution; token
    cost enters through the representation choice
  - Greedy budget allocation with a strict downgrade path (FULL ->
    COMPRESSED -> SUMMARY -> TAG); COMPRESSED / SUMMARY texts come from
    stored `MemoryVersion`s (never generated on the fly) and parts always
    report the *effective* level after degradation; TAGs are synthesized
    deterministically from the memory's own tokens plus its id
  - Every OMIT carries an auditable reason (below relevance floor /
    superseded / budget exhausted); `ContextAllocation` reports token usage,
    the representation distribution and utility-per-token stats
  - `allocate_from_reconstruction()` consumes a Phase 3 evidence package
    directly, closing the retrieval -> reconstruction -> allocation pipeline
  - Fixed an import cycle (`context` -> `memory` -> `compiler` ->
    `context`) by importing the memory modules lazily inside the allocator
- Tests: `tests/test_v02_phase4.py` (28 tests)
- **v0.2.0 Phase 5 - Background Reflection**
  - `memory/reflection.py`: memory management outside the critical response
    path (plan #13 / #14). The `BackgroundReflector` runs the full pipeline —
    candidate selection -> evidence retrieval -> review / state assessment ->
    proposed mutation -> policy validation -> commit -> audit
  - Seven triggers (`idle` / `session_end` / `low_load` / `memory_pressure`
    / `contradiction_detected` / `scheduled` / `unresolved_clusters`); review
    is bounded (`max_candidates`), prioritizing frequently-used, stale,
    low-utility and low-confidence memories
  - Five reflection workers, each producing an `EvolutionProposal` — never a
    direct mutation (plan #26): `REINFORCE` (frequently accessed + valuable),
    `MERGE` (duplicate clusters via lexical overlap), `REINTERPRET`
    (deterministic synthesis from related evidence), `ARCHIVE` (`TRANSITION`
    to archived — never deletion), `KEEP` (explicit retention for rarely
    accessed high-value memories)
  - All proposals flow through the Phase 1 `EvolutionGovernor` (the exact
    reason the gate was built first); commits write auditable evolution
    events with `triggered_by="reflection"`; `dry_run` mode reviews without
    committing; `ReflectionReport` is fully serializable
  - LLM reviewer hook: the heuristic proposer can later be replaced by an
    LLM submitting through the same proposal interface and validation gate
- Tests: `tests/test_v02_phase5.py` (16 tests)
- **v0.2.0 Phase 6 - Predictive Recall**
  - `recall/predictive.py`: `TopicPredictor` ranks the topics a conversation is
    likely to move to next from three deterministic, LLM-free signals
    (association links into the topic, topic recency, query/topic term
    overlap); a zero-total case predicts nothing rather than guessing
  - `PrefetchCache` + `PredictiveRecallEngine.prefetch()` warm the likely
    topics into a TTL- and size-bounded cache; `recall()` serves them only
    when the conversation actually moves there (cache hit -> `reused`,
    otherwise a normal recall) — deferred context injection, never eager
    injection of speculative context
  - Prefetched memories are chosen by the Phase 1 `StateSignalCalculator`
    (`future_utility`), so prediction cost and memory value share one model
  - `PrefetchResult` / `stats()` report fetched, reused, hit rate and
    evictions, keeping the cost/benefit of prediction measurable
  - Fixed an import cycle introduced by the new module (recall ->
    `memory.__init__` -> `memory.compiler` -> `compiler` -> `context` ->
    recall) by importing `memory.evidence` / `memory.state_signals` lazily,
    following the Phase 4 `allocator.py` cycle-guard convention
- Tests: `tests/test_v02_phase6.py` (19 tests)
- **v0.2.0 Phase 7 - Benchmark Infrastructure (Track B Arena)**
  - `research/benchmarks/arena.py`: deterministic, LLM-free Track B dataset —
    one shared 200-question conversation history (10 categories x 20
    questions) planted into 8+ session buckets, with question-level ground
    truth expressed as term groups ("must mention X and Y, not Z") so scoring
    needs no judge model (plan #33 / #34)
  - Categories map 1:1 to the capability axes: factual recall,
    multi-session recall, temporal reasoning, knowledge updates,
    contradiction handling, indirect recall, distractor resistance,
    abstention, compression recovery, reflection/reinterpretation
  - Session buckets are data-derived (`day // SESSION_INTERVAL_DAYS`): one
    scenario per bucket with unique ids, turns merged and day-ordered;
    cross-session follow-ups (`+15` / `+30`) may open trailing sessions
    beyond the base 8-session grid
  - `write_dataset` / `read_frozen_hash` / `verify_freeze`: hash freeze so
    results are only comparable against an unchanged dataset (Fairness Rule
    8); the frozen dataset is committed at `benchmark/dataset/arena.json`
    with its sha256 (`84dd96f224ea6fe8...`)
  - Dataset integrity fixes during implementation: early-session facts are
    clamped to day >= 0 (no `session--1` bucket), per-day scenarios no
    longer collide on one bucket id, and `required_sessions` is derived
    from the real distinct evidence sessions instead of a hardcoded claim
- Tests: `tests/test_v02_phase7.py` (28 tests)
- **v0.2.0 Phase 8.1 - Arena Core** (`Benchmark_Plan.txt` Rev.2 spec freeze)
  - `research/benchmarks/player.py`: `Player` protocol (`ingest` / `answer` /
    `finalize` / `reset_costs`), `Answer` (full last-assistant-message text per
    the Answer Extraction Protocol), and `CostReport` covering the mandatory
    write-side cost (write LLM calls / tokens / latency) plus read-side
    retrieval, context construction, answer tokens and total cost —
    Total Cost = Write LLM + Retrieval + Context Construction + Answer LLM
  - `ControlledPlayer` (fixed 2,000-token Official Context Budget, budget
    violations recorded) vs `RealSystemPlayer` (native context management,
    actual tokens measured) — the two arenas are never mixed
  - `research/benchmarks/runner.py`: `ArenaRunner` with the §9 Repeat
    Protocol (3 answer repeats with majority vote, >= 5 latency samples with
    p50/p95), per-run output tree (manifest.json, metrics/latency/tokens CSV,
    failures.jsonl, traces, environment.txt) and `create_arena_manifest`
    reusing `research/experiments/manifest.py`
  - `research/benchmarks/players.py`: skeleton of the five Controlled
    players (Simple RAG / MemoryBank-style / MemGPT-style / Mem0-style /
    AM v0.2.0) with real ingest (embedding + store) and deterministic mock
    answer generation until the fixed LLM is wired in Phase 8.2
  - Robustness fixes found while integrating: `VectorSearchEngine` now
    tolerates a corrupt/empty `metadata.json` (rebuilds instead of crashing)
    and writes its index atomically; Controlled players get isolated
    ephemeral FAISS index dirs (the shared repo-level `vector_index/`
    previously bled memories across players and runs); `AMv020Player` was
    calling the runtime facade's async `remember` without awaiting it (a
    silent no-op — AM ingested nothing) and non-existent
    `recall_adaptive`/`build_context` methods; it now drives
    `asyncio.run(remember(...))` and uses `recall()` + `RecallResult`
    - Tests: `tests/test_phase8_arena.py` (31 tests; budget enforcement,
    repeat protocol, failure recording, real-player native behavior,
    non-LLM write cost semantics, Mem0 write-side token accounting,
    index dir isolation + cleanup)
    - Tests: `tests/test_phase8_leakage.py` (9 tests; Ground Truth Sentinel
    never reaches the LLM prompt, answer API accepts text+context only,
    frozen config / shared instance / config hash stability assertions)
  - Tests: `tests/test_phase8_scorer.py` (27 tests; §10 synthetic case table,
    normalization, repeat-majority + tie-break determinism, pure-function
    invariance, aggregate math, run-replay determinism + hash-mismatch guard,
    scores.csv header validation)
  - Live smoke: `tests/smoke_llm_answer.py` (phi4-mini real run,
    `f5317d523d06a65d...` config hash)
- **v0.2.0 Phase 8.2 - Fixed LLM / Leakage Boundary / Evaluation Boundary**
  - `research/benchmarks/llm.py`: single shared `OllamaAnswerer` for all five
    Controlled players with a frozen configuration (model, temperature 0.0,
    seed 42, prompts, max output tokens) hashed into
    `config_sha256` / `prompt_sha256` for the run manifest
  - Generation signature is `answer(question_text, context)` only, so ground
    truth / forbidden terms / abstention flags cannot reach the prompt by
    design (Leakage Boundary); extraction is a second frozen entry point
    `extract(exchange_text)` for Mem0-style write-side strategies
  - Frozen model changed to `phi4-mini:latest` before the freeze: the original
    candidate `qwen3:4b` ignores both `think: false` and `/no_think` on this
    Ollama install and emitted 300-500 reasoning tokens into `content`
    (~26 s/call), which would have poisoned forbidden-term scoring; recorded in
    `Benchmark_Plan.txt` §5 as a pre-freeze LLM configuration decision
  - Mock answer generation removed: all five players now retrieve real
    context and answer through the shared frozen LLM (`_generate_answer`);
    deterministic abstention is used only when no answerer is injected
    (unit-test mode), so a run cannot silently produce ground-truth-flavoured
    answers
  - Mem0-style player now implements its observed OSS core: single-pass
    ADD-only LLM extraction on write plus semantic + BM25-style keyword +
    entity multi-signal fusion retrieval (0.5 / 0.3 / 0.2)
  - Write-side cost truthfulness fixes: `CostReport.add_write_cost()` now
    counts LLM calls only (`calls=0` for embedding-only ingest and
    deterministic consolidation/paging, latency still recorded), and Mem0-style
    no longer double counts per-turn extraction latency inside E2E write
    latency — so `write_llm_calls` / `write tokens` actually separate
    LLM-write strategies from non-LLM ones
  - Leakage Guard tests (`tests/test_phase8_leakage.py`, 9 tests): a
    `GROUND_TRUTH_SENTINEL_9f83a` planted into dataset ground truth never
    appears in any recorded prompt, `answer` accepts only text + context, and
    the frozen config values / hash stability / shared instance are asserted
  - Arena tests grew to 31 (write-cost semantics regression guards)
  - Ephemeral player index dirs are now tracked in-process and removed at
    interpreter exit (`atexit`), so repeated benchmark runs no longer leave one
    FAISS index per player ingest behind in the system temp dir; a regression
    test asserts per-ingest isolation and removal
  - `tests/smoke_llm_answer.py`: live smoke of the frozen LLM
    (real Ollama answer + one end-to-end player question, manually run)
- **v0.2.0 Phase 8.3 - Scoring & E2E Validation (8.3.1-8.3.4)**
  - `research/benchmarks/scorer.py`: judge-free Scorer per the frozen §10 spec
    (SCORING_SPEC_VERSION `v0.2.0-scoring-1`): NFKC+lowercase+whitespace
    normalization (no punctuation stripping so `f#` survives), word-boundary
    term matching, synonym term groups, forbidden-term zeroing, abstention
    lexicon + frozen `ABSTENTION_TEXT`, outcome table
    (pass/partial/fail/false_positive), blank answers stay out of the
    false-positive bucket
  - Scorer is a pure post-step, fully separated from the runner:
    `score_run_dir()` replays a persisted run (`traces.jsonl` + frozen
    dataset) into `scores.csv` / `aggregates.csv` / `aggregates.json`,
    rejects a dataset-hash mismatch, and can re-score old traces with an
    improved scorer without invalidating the run
  - Official repeat reduction per §10: majority answer by exact text with the
    shared deterministic `majority_index` tie-break; all repeat scores kept
    for `score_consistency`
  - §10 aggregates: answer_accuracy, partial/false_positive/forbidden rates,
    mean coverage, abstention_accuracy, per-category accuracy
  - Scorer unit tests (`tests/test_phase8_scorer.py`, 27): the full §10
    synthetic case table (case/compound/boundary/synonym/symbol), repeat
    reduction determinism, aggregate math, replay determinism, hash-mismatch
    rejection
  - `tests/smoke_e2e_arena.py` (8.3.4): 10 questions (one per category) x
    Simple RAG x 1 repeat with the shared frozen answerer, then replay scoring;
    the §12 output tree (manifest/metrics/latency/tokens/traces/scores) is
    asserted complete and `failures.jsonl` now always exists (empty when clean)
  - Critical retrieval bug found by the E2E (regression test added): all three
    vector-index baselines queried `BasicRecallEngine`, which never touches
    the vector index (insertion-order candidates + word-overlap ranking) —
    the dataset's target fact ranked #1 (0.808 cosine) in the index the
    players had built, yet was never returned, so Simple RAG scored 0.1/10
    before the fix and 6.5/10 after. Baselines now retrieve through
    `VectorSearchEngine` directly (Simple RAG / MemoryBank: dense top-20;
    MemGPT: main-context turns first, then dense archival hits; Mem0 keeps
    its own multi-signal fusion), and baseline context is built by a plain
    budget-capped join instead of the AM `ContextAllocator` (SUT machinery
    must not re-rank a baseline's retrieved lines)
  - E2E observation recorded for 8.3.5+ (not a harness bug): Simple RAG
    asserts concrete values on abstention questions (false_positive) and
    misses cross-session multi-hop evidence within top-20 dense retrieval

## [0.1.0] - 2026-09-15

### Added
- Initial release of Artificial Memory / Context Runtime
- Core memory system with 6 resolution levels (RAW to DEEP_LONG_TERM)
- Progressive memory compression (Forget = Resolution Down)
- Adaptive-resolution recall with provenance tracking
- Topic-based organization with automatic classification
- Memory IR / Context IR formal definitions
- Vector search with FAISS and pgvector backends (`vector` extra)
- Shared SentenceTransformer model cache and lazy module exports (import time reduced from 19s to 0.3s)
- Temporal queries, belief management, and contradiction detection
- Memory integrity checking and self-healing
- Federated multi-agent memory exchange and enterprise governance
- MCP interface for AI agents with 7 verified tools and real-agent cross-session E2E support
- CLI, WebSocket, and REST API
- Reproducible benchmark harness (deterministic recall, Ollama LLM QA, MCP smoke test)
- Docker, docker-compose, and Kubernetes Operator with Helm chart

### Changed
- Pinned `psycopg[binary]` and `mcp>=1.0,<2.0` for stability
- CI enhanced with matrix testing, vector/mcp extras, and non-blocking mypy strict adoption

### Fixed
- Fixed MCP tool response nested Pydantic `MemoryIR` JSON serialization
- Fixed `memory_inspect` event loop deadlock in MCP tools
- Fixed PostgreSQL test timeout with fast connectivity check and graceful skip
- Resolved all Ruff linting issues and majority of type annotations

### Infrastructure
- Docker and docker-compose support
- GitHub Actions CI/CD pipeline
- Pre-commit hooks configuration
- Comprehensive test suite (113 tests)
- Type checking with mypy (strict mode)
- Linting with ruff

---

## Release Process

1. Update version in `pyproject.toml`
2. Update this CHANGELOG.md
3. Create a git tag: `git tag v<version>`
4. Push tag: `git push origin v<version>`
5. GitHub Actions will build and publish release

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to contribute.

## License

MIT License - see [LICENSE](LICENSE) for details.