# Project Status

Single source of truth for measured numbers and phase progress. Update this
file in the same change that moves a number; README, SPEC, and the V4 program
log should link here instead of restating figures.

Last updated: 2026-11-16 (M21 pattern-key G1 measured — failed; version `0.3.3`).

## Measured baseline

| Signal | Value | How to reproduce |
|---|---|---|
| Full test suite | **1485 passed, 20 skipped, 2 xfailed, 2 xpassed** | `pytest -q` |
| Unit suite (CI scope) | **1072 passed, 4 skipped, 2 xfailed, 2 xpassed** | `pytest tests/unit -q` |
| Coverage (CI condition) | **56.49%** | `pytest tests/unit -q --cov=artificial_memory --cov=artificial_memory_gen` |
| Coverage floor | **55%** (`pyproject.toml`) | 1.49pt margin |
| Ruff (CI scope) | **clean** | `ruff check src/ tests/` |
| mypy ratchet | **1064 errors ≤ 1079 allowed** | `python scripts/check_mypy_ratchet.py` |
| Tracked repository size | ~64 MB | dominated by `benchmark_results/` (562 files) and `scripts/` (416) |

The 620 ruff findings outside CI come from `scripts/`, which the workflow does
not check. Treat that as debt, not a passing signal.

## Phase progress

| Phase | State | Notes |
|---|---|---|
| 0 — Stabilize | **Done** | API server corruption restored; 4 commits; tree clean |
| 1 — Boundary | **Core done** | Research platform lazily composed; `Turn → UnifiedProposition` adapter + round-trip and verifier integration tests. Full memory/temporal/governance sub-facade split remains. |
| 2 — Parity | **Measured (0-LLM)** | M14 flag-on conflict fires 20/20 vs 0/20 off, other 9 categories 0/180; M15.1 NOTE + both evidence 20/20. Reflection product path **drops the oldest observation 10/20** — abstraction cannot be tested until evidence is complete. |
| 3 — Measurement infra | **Done** | `run_research_smoke.py` reproduces all 0-LLM claims and exits 1 on drift; nightly workflow uploads the 3 artifacts; leak guard now scans both packages (0 gen hits); canned-answer guard + shrinking allowlist added. |
| 4 — Research holdout | **Reader gate re-measured (arena-3)** | M16 relevance-first fixes the reflection evidence lottery (**10/20 → 20/20**) and lifts arena-3 **43.0% → 49.5%** (+6.5pp, 95% CI [-0.5, +13.5], p=0.0854, ns). The arena-2 **distractor_resistance 75% → 40%** was a **dataset confound** (20/20 questions had a second contradictory pin for the same project); arena-3 repair removes it (**70% → 65%**, ns). The real cost is **abstention 90% → 45%** (-45pp, p=0.0039, 9 regressions / 0 conversions). MMR diversity guard **rejected** (21.2% vs 41.2%, p=0.0052). M16.1 entity/attribute binding recovers abstention (**90% -> 95%**) and lifts the paired reader to **60.0% vs 43.0%** (+17.0pp, CI [+12.0, +22.5], p=1.1e-09, no category regression vs off). M17 one-hop bridge closes the binding arm's only cost: **indirect_recall 5% -> 95%** and overall **60.0% -> 78.0%** (CI [+10.0, +26.0], p=4.0e-05) with **zero discordant pairs** in the other four categories. All three knobs stay **opt-in**; default flip deferred to Phase 5. **553 questions still unspent**; M9 holdout validation pending. |
| 5 — Productization/OSS | Not started | Release blockers below |

## Research state (from `design_docs/v4_world_class/V4_PROGRAM.md`)

- Best official LoCoMo F1: **54.94%**.
- Product parity M14/M15: **40% → 42%** vs benchmark **54% → 60%**.
- M14 0-LLM product path: conflict NOTE fires **20/20** flag-on vs **0/20** flag-off; all other 9 categories **0/180** (no off-path collateral).
- M15.1 composition: NOTE + both planted values co-present **20/20**; mean context ~1282 tokens.
- Reflection: **0/20** for every player. On the product path the **oldest of the three observations is missing 10/20** (all 10 failures miss exactly the oldest), so the abstraction step cannot be tested until evidence is complete. When the trait word is a broad cue (`revert`, `dependency`) it is already present 20/20; the canonical trait label (`stability`/`minimal`/`measurement`) is present only 6/20 and only because it appears in the observation text — no deterministic observation→trait lexicon is added (it would hard-code the scorer's vocabulary).
- M16 (Phase 4, 0-LLM + paired reader E2E): **`relevance_first_current`** reorders the fixed current-state pool by query relevance before tier allocation. 0-LLM: reflection evidence **10/20 → 20/20**, oldest-missing **10/20 → 0/20**; contradiction co-presence **20/20**; off-category note firing **0/180**; membership unchanged (reorder only).
  - **Arena-3 re-run (current numbers).** The earlier 200-question run (41.5% → 51.5%, p=0.0037, distractor 75% → 40%) was measured on arena-2. Auditing that loss showed every one of the 20 distractor questions carried a *second, contradictory* pin for the same project (`other_project = _pick(PROJECTS, index + 11)` is a bijection over the queried projects), so the category was unanswerable by ranking. The decoy now comes from `PROJECTS_UNQUERIED`, `ARENA_VERSION` is `v0.2.0-arena-3`, and the frozen dataset/hash were regenerated (`723c1e35…207a`).
  - **Arena-3, 200 questions, same frozen reader:** **43.0% → 49.5%** (+6.5pp, 95% CI [-0.5, +13.5], McNemar p=0.0854, ns; 31 on-only vs 18 off-only). distractor_resistance **70% → 65%** (ns) — the -35pp was mostly construction. But **abstention 90% → 45%** (-45pp, p=0.0039, 9 off-only / 0 on-only): relevance-first surfaces the queried entity's *other-attribute* facts and the unqueried decoy's *same-attribute* facts, and the reader reports a concrete tool (`just`, `watchexec`, `hyperfine`, `sd`, …) instead of abstaining. knowledge_updates 55% → 80%, compression 45% → 75%, indirect 0% → 30%, multi-session 80% → 100%, factual 90% → 100%; contradiction / reflection / temporal stay 0%.
  - **MMR diversity guard rejected.** `relevance_first_diversity` (default **0.0**) applies maximal marginal relevance over the top 120 ranks. Paired 3-arm reader (80 questions, arena-2): off 41.2% / on 42.5% / diverse **21.2%** (p=0.0052); knowledge_updates 70/55/**15%**. 0-LLM shows why: the guard buries the distractor gold L2.9 → L72.2 instead of fixing attribution. Kept only as a documented negative-result knob.
  - Therefore `relevance_first_current` alone **stays default off** (`LETHE_RELEVANCE_FIRST_CURRENT=1` to opt in). Reflection stays **0/20** on every arm even with evidence 20/20 (the reader generalises to a concrete fact, not the trait), so the abstraction wall remains isolated and testable.
  - **M16.1 entity/attribute binding** (`LETHE_RELEVANCE_FIRST_BINDING`, default off; inert without `relevance_first_current`) promotes only memories that bind the question's named entity (the word after `project`, matched in the subject slot) and, when the corpus voices it, one of the question's attribute terms. Two tiers: entity+attribute leads, entity-only next, every other entity keeps recency order. 0-LLM: abstention support line **20/20 at L0** (was absent off / L156 on), near-miss pushed to L140, distractor gold L0 with the contradiction at L142. Paired 200-question arena-3 reader (run `20261111_222256`): **43.0% -> 60.0%** (+17.0pp, 95% CI [+12.0, +22.5], 35 bound-only / 1 off-only, McNemar p=1.1e-09); abstention **90% -> 95%** (plain relevance: 40%), distractor 70% -> 100% (p=0.0312), knowledge_updates 55% -> 100% (p=0.0039), compression 45% -> 100% (p=0.0010), factual 90% -> 100%, multi-session 80% -> 100%. Only cost vs the plain relevance arm is `indirect_recall` (30% -> 5%, 5 questions), where the gold fact does not name the project; vs the shipped default it is still 0% -> 5%. Independent path-state replication (80 questions, run `20261112_230841`): **53.8% -> 73.8%** (+20.0pp, CI [+11.2, +28.7], 16 bound-only / 0 off-only, p=3.1e-05), abstention **70% -> 100%**, distractor 75% -> 100%, knowledge_updates 70% -> 95%. Defaults stay off: enabling is a Phase 5 release decision, gated on the `indirect_recall` cost.
  - **Caveat:** absolute numbers are not comparable across dataset versions (off abstention 65% on arena-2 vs 90% on arena-3) because 40 changed facts alter the access-order path; only within-run paired deltas are evidence. A category-filtered 80-question replication (run `20261111_215024`) reproduces the abstention loss in direction and size (**70% → 35%**, p=0.0654) while distractor (75% → 65%) and knowledge_updates (70% → 55%) are both ns — knowledge_updates even flips sign vs the full run, so abstention is the one consistent cost.
  - **M17 one-hop bridge** (`LETHE_RELEVANCE_FIRST_BRIDGE`, default off; inert without binding) inserts up to two project-less companions directly behind the top binder. Admission requires a shared *distinctive literal* (not in the question, `2 <= df <= max(4, N//20)`, ranked by summed IDF); a literal tokenisation is used for that membership test so two-character tool names (`fd`, `sd`, `xh`) are visible. Order only; membership and context tokens unchanged. 0-LLM (`bridge_audit_arena3.json`): companion promoted **1/20 -> 20/20** (top-10 **1 -> 19/20**, mean **L4.4**), abstention support L0, distractor/knowledge gold L0, reflection evidence 20/20 — all bit-identical to bound. Paired 100-question arena-3 reader (run `20261113_000158`): indirect **5% -> 95%** (+19 / -1, p=4.0e-05), overall **60.0% -> 78.0%** (CI [+10.0, +26.0], p=4.0e-05 vs bound; 0 off-only / 30 bridge-only vs off), and the other four categories have **zero discordant pairs**. The single miss (`indirect_recall-03`) is a reader error on a name collision (tool `delta` = project `delta`), not retrieval: the correct companion was L0. Defaults still off; the default-flip gate is now packaging + the 553-question holdout, not indirect.
  - **M17.1 conflict surfacing under binding — NULL (measured complete, no runtime change).** The M14/M15 note fires **20/20** with **0/180** off-category firings at both placements, and the reader ignores it: **3/20** conversions in a single run at the incumbent end placement (run `20261113_003611`, L219.8), **0/20** with the note forced to line 0 (priority 1.0, run `20261114_225637`, 0-LLM shape otherwise bit-identical to `bound`), and **0/60 on all four arms over three repeats** (run `20261114_232703`). The "reserved but unreachable" diagnosis was wrong — the line was present 20/20 at L219.8 too. Run B also found the plain `on` arm moving abstention **65% → 20%** with byte-identical contexts (verified by per-question SHA-256 across processes), so single-repeat n=20 cells carry ~45pp noise; **category-level claims now require >= 3 repeats**, and the 3/20 is not separable from noise. Attribution: contradiction needs an **answer-side obligation** (report a stated, unverified conflict), not another ordering change. Placement reverted to 0.9; `conflict_surfacing` stays opt-in/off. Harness: `boundc` arm + `conflict_note` audit metric.
  - **M18 state-at-date note — MEASURED WIN (opt-in stays off).** `temporal_window` (`LETHE_TEMPORAL_WINDOW`, requires the `provenance_days` ingest) fires only when the question names an ISO date: the queried entity's dated assertions are ordered by `valid_from` (when each was reported) and the one in force at the asked date is surfaced as one NOTE line, with the next dated report named as the change point. No temporal lexicon — ordering is timestamp-only — and the note declines to fire when the stamps cannot order the candidates. 0-LLM (`temporal_audit_arena3.json`): temporal NOTE **20/20**, names the gold value **20/20**, **0/180** outside the category, mean position L238, tokens 1250 vs 1251; contexts for the other nine categories are **byte-identical** to `bound` (per-question SHA-256, 0/180), so collateral cannot occur. Paired 3-repeat reader (run `20261114_235055`): temporal **10% -> 95%** (bound 2/20 vs bound+window 19/20 majority; per-repeat 3/2/3 vs 19/19/19; **17 wins / 0 losses**, McNemar p=1.5e-05), while the provenance-only control reaches 15% — the conversion is the note, not the timestamps. Baseline before the mechanism (run `20261114_234255`): off 0/60, on 3/60, bound 6/60, failures are abstentions. Single residual `temporal_reasoning-01` (Aarhus) is a same-entity project-less distractor at L4; the note names the gold value. Both knobs default off; the flip gate is still packaging + the 553-question holdout.
  - **M19 answer-side composition obligation — NULL in the product context, positive attribution.** `answer_composition` appends ONE category-agnostic sentence to the frozen system prompt (two wordings measured: `joint` "the conclusion they jointly support", `common` "what they have in common"); with no instruction the prompt is byte-identical to the frozen one (hash-pinned), and neither wording contains a category name or any gold-marker term (unit-tested). Baseline first (3 repeats, run `20261115_001443`): off 0/20, on 0/20, bound 0/20, zero abstentions — every answer names one concrete tool (`fd`). 0-LLM verbatim ceiling: 13/20 (theme 1 7/7, theme 2 6/6, theme 0 0/7; the marker words for theme 0 never appear in the context). Product context, 3 repeats (run `20261115_162530`; an earlier run `20261115_002436` reproduced it exactly): bound 0/20, bound+compose 0/20, bound+common 0/20, 0 discordant vs bound, p=1.0. **Attribution (3 repeats, `reflection_isolated_evidence.json`):** on the three evidence lines alone the same `joint` instruction converts **11/20 -> 20/20** (per-repeat 19/20/20; 9 wins / 0 losses, p=0.0039), and it even reaches theme 0 via "conservative"/"revert"; `common` is worse than none (8/20). Hoisting the evidence to L0-L2 with the competitors still present stays 0/20, so placement is irrelevant: a fluent single-line answer anywhere in the context suppresses the synthesis (`preferred editor toolchain ripgrep`, `Noted two file search preferences: ...`). Contexts are byte-identical to bound (0/200 hashes), so no second category run was spent. Standing: knob default off, instruction NOT shipped; the lever is write-side (the ingest path stores everything as `MemoryType.SEMANTIC`, so no synthesis memory exists to be read).
  - **M20 write-side per-entity synthesis — NULL, structural.** `synthesis_memory` (`LETHE_SYNTHESIS_MEMORY`, default off) adds `MemoryType.SYNTHESIS` (now also in the IR enum) and an after-ingest writer: it groups a topic's active current memories with the conflict detector's own `project_subject` key and, for every group of **>= 3** observations, spends one fixed write call carrying the M19 `joint` obligation plus a wording-preservation clause (no question, category, or gold ever enters the writer; unit-tested). 0-LLM pricing (200q, `synthesis_pricing_arena.json`): 20 groups x 21 members (the ten categories share the arena's 20 project names), **20 write calls / 10,044 prompt / 401 completion tokens**, pool 520 -> 540, **every context changes (200/200, +76.1 tokens mean)**; the digest is reachable exactly where the trigger is (newest-first pool plus entity binding): L<=8 for **20/20 reflection** (mean 4.0) and **20/20 multi-session** (3.8), 16/20 factual, but **0/20** contradiction, abstention, and compression. **Content ceiling 6/20 before any reader call**: the digest for the queried project carries the gold marker theme1 6/7, theme0 **0/7**, theme2 **0/6**; 15/20 digests adopt the salient single-line fact ("... as their editor toolchain") instead of the shared behaviour, and the 6/20 measurement-vocabulary misses are a scorer word-boundary artifact (`benchmarks`/`measures` vs `benchmark`/`measure`), recorded not engineered around. Paired 3-repeat reader (run `20261115_165231`): off 0/20, on 0/20, bound 0/20, **bound+synth 0/20**, 0 discordant pairs, p=1.0 — consistent with the ceiling and no noise left to recover. No nine-category collateral run was spent because the mechanism is null where it was designed to help; the 200/200 exposure is recorded so the cost is known if it is revived. Root cause is structural: a **per-entity group is not a pattern group** — the store has no key saying which observations are the same kind of behaviour, so the writer follows surface salience. Next lever is a stance/aspect key written at ingest (memory-model change, total exposure, needs its own collateral design); knob not shipped.
- `forb_hit`: falsified; do not use as a success metric.
- Learned reranker: weak negative (n=18). Cross-encoder: unmeasured.
- The 553-question holdout must not be consumed until the evaluation protocol is frozen.
- **M21 pattern-key screen — G1 FAILED (measured, 0 reader calls).** An ingest-side key was pre-registered with three separate flags (key metadata / digest / surface) and a mandatory placebo arm, then its first gate was measured before any digest: the 460 entity-scoped arena facts (371 unique after stripping the project prefix) must group the three observations of each reflection question. A lexical key is **0/20**; the sentence-embedding key is **0/20** under single-link at 0.50 and **7/20** under mutual kNN k=2 (gate >= 15/20), with separation 14/20 and 20/20, over-merge 0. The 7/20 is exactly theme 1; themes 0 and 2 are 0/7 and 0/6 — M20's theme split reproduced at the representation level. The pair signal is real but not separable: AUC **0.955**, weakest true pair 0.235 vs cross-theme p99 0.344, and **38.6% of cross-theme pairs sit at or above the weakest true pair** (best balanced accuracy over any global threshold 0.942), so a threshold re-run is not the next step. The neighbourhood is crowded by same-frame facts about the same entity ("the user pinned the file search tool to fd", "the user measured ... as 12.5 ms"), not by the M20 salience line (0.178, below the cross-theme mean of 0.198). Standing: G2 (digest), G3 (target reader with placebo), G4 (collateral n=180, 8pp non-inferiority, -15pp stop-the-line), G5 (replication) are **unspent**; no digest was written, no context changed, no ingest dependency was added. Conclusion: similarity groups wording, not stance; the next lever must be stance/aspect-conditioned and needs a new pre-registration. Artifact `benchmark_results/am_current/pattern_key_screen.json`; harness `scripts/benchmarks/price_pattern_key.py`; protocol `design_docs/v4_world_class/M21_PATTERN_KEY_PROTOCOL.md`.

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
