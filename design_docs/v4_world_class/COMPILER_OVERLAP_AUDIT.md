# Compiler Stage / Research Compiler Overlap Audit

Scope: `src/artificial_memory/compiler/stages/` (the product write compiler)
against `src/artificial_memory_gen/` (the frozen research compiler).

Method: read every stage, compare it with the gen module that performs the
closest job, and trace which compiler is actually invoked on the product write
path. LOC are counted with Python (`sum(1 for _ in file)`), not `wc`.

## TL;DR

- The product stages are **10 stages (11 files) / 1,148 LOC**. The research
  package is **90 files / 18,907 LOC**. The closest 17 gen counterparts are
  **5,078 LOC**, so there is no cheap file-level merge.
- The two compilers emit **different IRs**: stages emit durable `MemoryIR`;
  gen emits `StructuredIR` propositions and a compiled context. They are not
  interchangeable, and a naive merge would change both semantics.
- The larger duplication was **inside the product**: the runtime used to build
  two write compilers, and the 10-stage pipeline was **not** the write path.
  That is resolved (candidate 2): the stage pipeline is now the single batch
  writer, and `EpisodeConstructionStage` emits the conversation-level
  LIGHT/EPISODE/SEMANTIC summaries the legacy compiler used to write.
- One narrow gap remains between the stages and gen: `OptimizationStage` still
  returns its input from `_merge_similar`, because merging merely-similar
  records needs a semantic signal the deterministic stage does not have. Its
  dedupe (content + `(entity, property, value)` triple) was a stub and is now
  ported (candidate 4); temporal supersession was likewise ported (candidate 3).
- Three copies of the decision/important cue tables existed in the product.
  That was the lowest-risk consolidation and is now done (candidate 1; see
  Status).
- The context layers still overlap: the product `context/` package and gen's
  `compiler/budgeted_compiler` / `msc_compiler` / coverage selector both compile
  context under a token budget. The product now carries a deterministic,
  opt-in port of the budgeted selector (candidate 5); it is not wired into the
  builder defaults and leaves the eval path untouched (see Status).

## Layer map

| Layer | Product | Research (`artificial_memory_gen`) |
|---|---|---|
| Durable memory write (`Turn → Memory`) | `compiler/stages/*` → `MemoryIR` | — (gen is not a write compiler) |
| Proposition extraction (`Turn → StructuredIR`) | `context/ir_compiler.RuleBasedIRCompiler` (keyword `IRUnit`) | `compiler/ir_extractor.UniversalIRExtractor`, `recall/fact_index.FactIndex` |
| Context compilation under a token budget | `context/builder.py`, `context/ir_compiler.IRCompressor`, `context/allocator.py` | `compiler/budgeted_compiler.py`, `context/msc_compiler.py`, `compiler/selectors/` |
| Question routing | `topic/classifier.py` (topic, not answer type) | `compiler/query_analyzer.py`, `compiler/router/label_free_classifier.py` |

The `compiler` name is shared by two different jobs. Treat "write compiler"
(`artificial_memory/compiler`) and "context compiler" (`artificial_memory_gen/
compiler`) as separate layers when discussing a merge.

## Stage-by-stage inventory

| Stage (LOC) | Job | Closest gen modules (LOC) | Verdict | Action |
|---|---|---|---|---|
| `lexical` (48) | Sentence split, language guess, counts | none | Product-only | Reuse `compression/markers.detect_language`; do not touch gen |
| `structural` (51) | Role/turn statistics | none | Product-only | None |
| `semantic` (48) | `RuleBasedIRCompiler` → keyword `IRUnit` | `ir_extractor` (321), `fact_index` (218), `ir_resolver` (213) | Partial: both are deterministic extraction, different schema and target | Keep; consider a separate proposition adapter, not a replacement |
| `fact_decision` (233) | Assistant turn → DECISION / SEMANTIC / EPISODE / TIMELINE | `router/label_free_classifier` (459), `query_analyzer` (167) | **Internal duplication**; gen classifier targets question type, not memory type | Consolidated cues (candidate 1, done) |
| `episode` (106) | Conversation-level LIGHT / EPISODE / SEMANTIC summaries | `protein/session_fuser` (402), `state_compiler` (182), `state_synthesizer` (214) | Conceptual only; gen aggregates states, not episode summaries | Low; now keeps the legacy summaries alive under the stage write path |
| `temporal` (218) | `valid_from` / `valid_until`, supersession chains | `protein/temporal_supersession_protein` (106), `temporal/interval_algebra` (508), `context/temporal_normalizer` (385) | Ported conservatively: explicit change cue + shared subject token | Done (candidate 3) |
| `provenance` (68) | Attach conversation/message IDs | `protein/provenance_tracker` (68) | Overlap in intent; product uses word-overlap heuristic | Optional hardening |
| `classification` (95) | Type/resolution/importance/confidence defaults | `router/label_free_classifier` (459) | Low: different classification target | Keep defaults |
| `compression` (119) | Resolution versions per memory | `protein/context_ir_compressor` (182), `context/content_condenser` (269) | Output differs (memory versions vs context string) | Absorb tiering into context, not memory |
| `optimization` (137) | Dedupe; similar-memory merge | `protein/evidence_fuser` (120) | Dedupe ported (per-type content + triple); `_merge_similar` stays a documented no-op | Merge deferred: needs a semantic signal |

Adjacent, outside the stages but relevant: `context/ir_compiler.IRCompressor`
(priority selection under budget) overlaps `compiler/budgeted_compiler` (410),
`compiler/selectors/coverage_selector` (233), and `context/msc_compiler` (803).
That is the largest strategic overlap, and it belongs to the context layer, not
to `compiler/stages`. Candidate 5 ports the deterministic budgeted selection
into `context/budgeted_selection.py` as an opt-in piece; the gen modules remain
frozen for the eval path.

## Findings

### F1 — Two write compilers, and the stage pipeline was not the write path

`runtime/composition.py` used to build both:

- `runtime.memory_compiler = IncrementalMemoryCompiler(...)` — the object used
  by `api/server.py:751` and `cli/main.py:289,326` when a conversation ends.
- `runtime.pipeline_wrapper = CompilerPipelineWrapper(...)` — the 10-stage
  pipeline. Its `compile*` methods are called from `memory/healing.py:231`
  (recompile) and `memory/debugger.py:400` (trace). The CLI constructed it but
  never called it.

Consequence: improving a stage changed healer/debugger output, not normal
memory writes. This is now fixed (candidate 2): `runtime.memory_compiler is
runtime.pipeline_wrapper`, so the stage pipeline is the single batch writer and
the healer/debugger share its `.pipeline`. The measured divergences that made
this risky are captured by `tests/test_phase2.py::test_write_compilers_share_storage_invariants`
(topic/provenance/content/version invariants and the summary backfill).

### F2 — One narrow stage gap remains

- `compiler/stages/temporal.py`: `_link_supersession` used to be `pass`; it now
  ports the intent of `protein/temporal_supersession_protein.py:46-106`
  (order by time, retire earlier records, emit a SUPERSEDES edge). Because
  `MemoryIR` has no `(entity, property)`, the product gate is narrower: a later
  decision must carry an explicit change cue *and* share a salient subject
  token. Superseded decisions and their same-message SEMANTIC/EPISODE siblings
  are archived with `valid_until` at the successor's `valid_from`.
- `compiler/stages/optimization.py`: dedupe now mirrors
  `protein/evidence_fuser.py:48-106` for content and canonical triple keys,
  reusing the product's deterministic `recall.conflict_surface` extractor.
  `_merge_similar` still returns the input unchanged: merging merely-similar
  records would need a semantic-similarity signal, so it is deferred rather
  than guessed.

Both dedupe paths are deterministic and zero-LLM.

### F3 — Decision/important cues existed in three places (resolved)

- `compiler/stages/fact_decision.py:37-48` declared its own decision and
  important regexes.
- `compression/markers.py:17-55` owns the language-neutral cue tables and the
  `has_decision` / `has_important` helpers.
- `context/ir_compiler.py:26-82` declared a third decision pattern set for
  keyword IR.

`memory/compiler.py` already routed through `markers.py`, so the stage and the
legacy compiler could disagree on what a "decision" is. Candidate 1 removed the
drift: all three paths now read the single cue source in `markers.py`.

### F4 — The measured surface is a small, identifiable subset

The public 54.94% path and the phase-0 runner directly import:

`budgeted_compiler`, `certificates/coprocessor_engine`,
`execution_planner`, `graph/graph_builder`, `graph/dependency_graph`,
`ir_extractor`, `router/label_free_classifier`, `selectors` (coverage),
`context/msc_compiler`, `recall/fact_index`, `recall/state_timeline`,
`recall/evidence_scorer`, `compiler/samplers/per_session_sampler`,
`compiler/coverage/coverage_engine`, `compiler/r6_features`, `compiler/rerank`.

These modules are the reproducibility boundary. Their transitive imports make
the actual frozen set larger. Do not move, rewrite, or delete them as part of a
stage consolidation.

### F5 — What is research-only

`closure/`, `operators/`, `certificates/`, `steroid/`, `reflection/`,
`protein/` variants, and most of `recall/` are exercised by benchmark scripts and
pinned unit tests, not by the product runtime. They are evidence for published
measurements, so they stay in the frozen package rather than being absorbed.

## Ranked candidates

| Rank | Candidate | Scope | Risk | Why |
|---|---|---|---|---|
| 1 | Unify decision/important cues into `compression/markers.py` | Product-only | S | Done — removes 3-way drift; no API change |
| 2 | Make one write compiler authoritative | Product | L | Done — stage pipeline is the single batch writer; legacy summaries backfilled into `EpisodeConstructionStage` |
| 3 | Port temporal supersession into `TemporalLinkingStage` | Product | M | Done — deterministic change-cue + shared-subject gate, SUPERSEDES edges, validity bounds |
| 4 | Port triple/content dedupe into `OptimizationStage` | Product | M | Done — per-type content + `(type, entity, property, value)` triple keys; `_merge_similar` stays a documented no-op |
| 5 | Port budgeted/coverage context selection into `context/` | Product | L | Done — deterministic greedy knapsack on an explicit `SelectionCandidate`; coverage term default off (measured negative); not wired into builder defaults; eval path frozen |

## Recommendation

Candidates 1–5 are done (see Status). Each is product-side and independently
guarded, and the parity harness
(`tests/test_phase2.py::test_write_compilers_share_storage_invariants`) keeps
the write baseline fixed. `artificial_memory_gen` stays frozen; the boundary
test enforces that the product runtime does not import it, and the new selector
is opt-in (not on the builder or eval path). Enabling the coverage term is the
only remaining measurement, and it should be pre-registered like the other
default flips.

## Status (2026-12-09)

Candidate 1 is implemented on the product side, with no public API change:

- `compression/markers.py` is the only declaration of decision/important/reason
  cues. It exposes `DECISION_PATTERN` for span-aware consumers and includes the
  `finalize` family that the keyword IR compiler previously matched.
- `compiler/stages/fact_decision.py` delegates to `has_decision` /
  `has_important` / `has_reason`; its local `decision_patterns` and
  `important_patterns` tables are gone.
- `context/ir_compiler.py` sets `patterns["decision"] = DECISION_PATTERN`, so it
  shares the stage's English cue vocabulary; the stage additionally runs the
  Japanese substring check through `has_decision`.
- Product-only: `artificial_memory_gen` and the 54.94% eval path are untouched.
- Verification: `tests/unit/test_cue_unification.py` (13 tests) passes.

Candidate 2 is implemented as a boundary fix plus a summary backfill:

- The parity probe found `CompilerPipelineWrapper` never stored anything: it
  used the IR→legacy adapter in the wrong direction
  (`AttributeError: MemoryToIRAdapter has no attribute to_legacy`). It now uses
  `create_ir_memory_adapter`, the same direction as the healer.
- `MemoryIR` has no topic field, so `to_legacy_dict()` falls back to the
  conversation id. Both the wrapper and `MemoryHealer._recompile_memory` now
  bind `conversation.topic_id` explicitly; the parity test seeds
  `topic.id != conv.id` so the regression cannot hide again.
- Versions were never written because `CompressionStage` records metrics, not
  bodies. `_store_compressed_versions()` is now shared by both compilers and the
  wrapper regenerates the four versions from the stored content.
- `EpisodeConstructionStage` backfills the conversation-level LIGHT / EPISODE /
  SEMANTIC summaries, so the stage path is a superset of the legacy output.
- Composition exposes one writer: `runtime.memory_compiler is
  runtime.pipeline_wrapper`, and healer/debugger share `.pipeline`.
- Guards: `test_write_compilers_share_storage_invariants` and
  `test_runtime_uses_one_stage_write_compiler` in `tests/test_phase2.py`.
- Verification: unit **1,502** / full **1,917** pass, coverage **57.68%** /
  **66.91%**, mypy **1,069 ≤ 1,079**, ruff clean.

Candidate 3 is implemented in `TemporalLinkingStage`:

- `memory_ir_list` decisions are ordered by their message time. A later
  decision retires an earlier one only when it contains an explicit change cue
  (`switch/change/move/migrate to`, `instead of`, `no longer`, `now use`,
  `updated to`, `supersedes`, Japanese `変更`/`切り替え`/`移行`/… ) **and** shares
  a salient subject token. This substitutes for the gen protein's
  `(entity, property)` grouping, which `MemoryIR` does not carry, and avoids
  retiring unrelated decisions in the same conversation.
- The earlier decision gets `valid_until = successor.valid_from` and
  `lifecycle_state = ARCHIVED`; its same-message SEMANTIC/EPISODE siblings are
  retired too, so the old statement cannot resurface through recall.
- The successor gets a `SUPERSEDES` association. Stages run before storage, so
  the target is a negative, batch-local id carried on the IR
  (`compiler/pipeline.provisional_memory_id`); the wrapper resolves it to the
  stored id after the whole batch is written. This keeps the edge correct even
  if `OptimizationStage` deduplicates and shifts list positions.
- `OptimizationStage` was silently failing on every run (`MemoryIR` has no
  `metadata` field), and a superseded `ARCHIVED` decision was resurrected to
  `HOT`; both are fixed (candidate 4 then replaced the dedupe key).
- Verification: `tests/unit/test_temporal_supersession.py` (11 tests) passes;
  unit **1,513** / full **1,928** pass, coverage **58.89%** / **67.01%**, mypy
  **1,068 ≤ 1,079**, ruff clean.

Candidate 4 is implemented in `OptimizationStage`:

- Content dedupe is exact (case/whitespace-normalized) and scoped by memory
  type, so a DECISION and a SEMANTIC summary of the same turn both survive.
- Fact dedupe mirrors gen's `evidence_fuser` canonical triple but reuses the
  product's own deterministic extractor
  (`recall.conflict_surface.project_subject` / `iter_assertions`), keeping the
  write path and the conflict detector in agreement. The key is
  `(type, entity, property, value)`.
- Three rules stay deliberately conservative: the type is part of the key; a
  record is dropped only when *all* of its extracted triples were already seen
  (a multi-fact record is never discarded for one repeat); and
  conversation-level summaries (`message_id is None`) are exempt because they
  intentionally restate per-message facts.
- Records with no project anchor fall back to content-only dedupe, since the
  extractor is project-scoped and English-only. `_merge_similar` remains a
  documented no-op.
- Verification: `tests/unit/test_optimization_dedupe.py` (10 tests) passes;
  unit **1,523** / full **1,938** pass, coverage **58.92%** / **67.03%**, mypy
  **1,068 ≤ 1,079**, ruff clean.

Candidate 5 is implemented in `context/budgeted_selection.py` as an opt-in,
unwired component:

- It ports the deterministic greedy knapsack of gen's
  `BudgetedCognitiveCompiler` (`density = gain / max(token_floor, tokens) **
  0.15`, query-term novelty, session continuation, optional anchor pre-fill,
  chronological output).
- The gen compiler selects `EvidenceBundle` / `EvidenceNode` records carrying
  session ids, entities and anchor scores; a product `Memory` carries none of
  those. The port therefore runs on an explicit `SelectionCandidate`, and
  `memory_candidates` / `select_memories` adapt `Memory` (session defaults to
  `source_conversation_id`, entities to none, since there is no NER).
- The coverage term defaults to `coverage_signal=0.0` (pure relevance/novelty).
  Gen's `CoverageAwareSelector` is a measured negative (Dev-250 budget 1300:
  multi recall **37.4%** vs the baseline **81.0%**), so turning coverage on is a
  separate, measured decision rather than a default.
- It is **not** wired into `EnhancedContextBuilder` or `RuntimeConfig`, and it
  does not import `artificial_memory_gen`. The official 54.94% eval path calls
  the frozen gen compiler directly (`compiler/eval/phase0_runner`) and never
  touches `context/`, so the eval path is unaffected by construction.
- Verification: `tests/unit/test_budgeted_selection.py` (14 tests) passes; unit
  **1,537** / full **1,952** pass, coverage **59.12%** / **67.18%**, mypy
  **1,068 ≤ 1,079**, ruff clean.

All five candidates are now done. No further stage/context consolidation is
recommended without a measured target; the remaining work is the pre-registered
coverage/default-flip measurement, not more porting.

