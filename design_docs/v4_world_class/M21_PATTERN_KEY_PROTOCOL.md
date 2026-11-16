# M21 pattern-key protocol — collateral design for an ingest-side aspect/stance key

**Status:** G1 measured and **failed** under both pre-registered rules; G1b (the
stance pair diagnostic) then **failed too**, which closes the milestone and
records an ingest-only pattern key as dead. No code ships, no knob, no reader
spend. This document fixed the gates *before* the mechanism existed, so that its
first result cannot be a post-hoc story.
**Builds on:** §4.40 (M20 write-side synthesis, measured null).
**Out of scope:** the 553-question holdout. Its protocol freeze is a separate
milestone and nothing here consumes it.

---

## 1. What M20 established, and the design mistake it also exposed

M20 answered its question and failed for a reason that is now recorded as
structural: a **per-entity group is not a pattern group**. Grouping by
`project_subject` put 21 unrelated observations in one bucket; the writer
followed surface salience (15/20 digests adopted the "preferred editor
toolchain" line), and the content ceiling before any reader call was **6/20**
(theme1 6/7, theme0 0/7, theme2 0/6). The paired three-repeat reader was 0/20
in all four arms.

But M20 also had a measurement defect worth fixing before the next attempt: it
turned **the key, the digest, and the context surface on at once**. One flag
(`synthesis_memory`) both wrote the record and changed 200/200 contexts, so a
0/20 result could not distinguish

1. the grouping is wrong (the key),
2. the digest is wrong (the writer),
3. the surface is harmful (the context cost).

The next milestone must be able to fail at each of those layers separately, and
cheaply. That is the whole point of the design below.

## 2. Three layers, three flags, three gates

| layer | artifact | context exposure | cost | gate |
|---|---|---|---|---|
| **L1 key** | `aspect` / `stance` / `pattern_id` metadata on the memory row | **none** (no consumer) | 0 calls (structural/embedding) or 1 call/observation (label) | G1 purity |
| **L2 digest** | one `MemoryType.SYNTHESIS` row per key group, M20 writer | **none** until surfaced; contexts must hash-identical | 1 call/group | G2 content |
| **L3 surface** | one builder flag promoting the digest for the queried subject | **total** (200/200) | 0 | G3 target, G4 collateral |

Invariants:

- each layer has its own opt-in flag, default off;
- with L3 off, L1+L2 must be provably inert: **200/200 context hashes
  identical**, not "similar";
- L2 never reads `pattern_id` unless L1 is on, and L1 never changes ranking;
- turning the layers on in sequence is the measurement, not an implementation
  detail.

M20 had no such split. This is the single largest change in the design.

## 3. Mechanism contract (what a valid key must be)

1. **Derived from the observation text alone.** Never the question, the
   category, the gold, the session adjacency, or the benchmark identity.
2. **No scorer vocabulary.** A unit test asserts that no key prompt or digest
   prompt contains a category name or any `THEME_MARKERS` term (the M19/M20
   precedent, `tests/unit/test_synthesis_memory.py`).
3. **Declines rather than guesses.** No key when the extractor is not
   confident; unkeyed observations never join a group. This is the M18 pattern
   (the temporal note refuses when the stamps cannot order the candidates).
4. **A kind of behaviour, not an entity.** The project name is stripped before
   keying, so two projects showing the same behaviour share a key, and one
   project showing two behaviours does not.
5. **Stable under re-ingest.** The same observation written twice yields the
   same key (idempotence), and a predicate-preserving paraphrase is measured
   for key stability rather than assumed.

**H1 (falsifiable).** The three observations a reflection question summarises
share one key, and the salient "preferred editor toolchain" fact does not share
it. If H1 fails, no writer and no surface can rescue the mechanism, because the
group the writer sees is still the wrong group.

## 4. Candidate key tracks, cheapest first

| track | key | calls | can group | expected failure mode |
|---|---|---|---|---|
| **A surface** | shared content token(s) / predicate head | 0 | literal repetition only | measured below: cannot represent the pattern at all |
| **B embedding** | nearest-neighbour cluster in the existing vector space | 0 LLM calls (needs a local encoder at ingest) | semantic similarity | the toolchain line is *also* preference-shaped and may cluster with the behaviours |
| **C label** | one fixed prompt per observation -> aspect/stance label | 1/observation (~520) | abstraction | label drift, and 26x M20's write cost |

**Track A is already measured** (constants only, 0 LLM calls, no dataset):

| theme | shared content tokens across all 3 | connected components (>= 1 shared token) |
|---|---:|---:|
| theme 0 (stability) | 0 | 3 |
| theme 1 (dependency) | 0 | 2 (only "helper" links observations 1-2) |
| theme 2 (measurement) | 0 | 3 |

So a lexical key has **purity 0/20**: it cannot even represent a pattern whose
members are synonyms rather than repetitions. This is the floor, and it is also
the anti-tuning rule: a lexicon that mapped "revert / copy / backup" to
"conservative" would be the scorer's answer key, not a memory model. Track A is
recorded and not pursued.

## 5. Gate sequence — each gate can end the milestone

### G0 — contract (no measurement spend)

Unit tests for: off-by-default, three independent flags, 200/200 hash identity
with L3 off, no category/marker vocabulary in any prompt, decline-on-low-
confidence, idempotence. Gate: all green, or stop.

### G1 — key purity (0 reader calls)

Population: the 60 reflection questions (180 observations) plus the 20
distractor "editor toolchain" lines and the rest of the pool as the over-merge
background.

Metrics, per track:

| metric | definition | gate |
|---|---|---|
| coverage | observations that receive a key | >= 80% |
| **target purity** | all 3 observations in one key group, and no group member from another theme | **>= 15/20** |
| **separation** | the distractor line's group contains none of the 3 observations | **20/20** |
| over-merge | groups spanning more than one planted theme | <= 1 |
| stability | same key under re-ingest; paraphrase agreement | >= 18/20 |
| cost | calls, prompt/completion tokens | Track B: 0; Track C: <= 1 call/observation |

Why 15/20: M20's 6/20 content ceiling produced 0/20 at the reader. The gate is
not statistical noise (the measurement is deterministic); it is the minimum
headroom at which a reader run is informative at all. A track that reaches 8/20
is stopped here and recorded, not pushed to G3.

**Grouping rules, fixed before the first run.** Track B is not a threshold
sweep. Two rules are declared, both are reported whatever they show, and the
gate is "either rule passes":

| rule | definition | why this rule |
|---|---|---|
| **R1 single-link** | edge at cosine >= **0.50**, groups = connected components | 0.50 is the conventional "related" cut for MiniLM-family sentence embeddings; connected components are the simplest transitive closure, and its chaining failure is itself a measured over-merge signal |
| **R2 mutual kNN** | both observations list the other in their top **2** neighbours (no absolute threshold) | scale-free; does not assume the embedding's cosine is calibrated as a probability of "same behaviour" |

R1's chaining is reported as `over_merge_groups`, not hidden. R2 is included
because a single absolute threshold on an uncalibrated space can fail for
reasons unrelated to the key. A threshold-free AUC of within-question pairs vs
cross-theme pairs is reported as a diagnostic, not as a gate: it says whether
the space separates the pattern at all, independently of either rule.

### G1 result — measured, and the gate fails

Run: `benchmark_results/am_current/pattern_key_screen.json`
(`all-MiniLM-L6-v2`, 2026-11-16, 0 LLM calls, 460 entity-scoped facts -> 371
unique entity-stripped texts, 20 reflection questions).

| rule | purity | separation | over-merge | groups | singletons | gate |
|---|---:|---:|---:|---:|---:|---|
| R1 single-link, cos >= 0.50 | **0/20** | 14/20 | 0 | 8 | 4 | **FAIL** |
| R2 mutual kNN, k=2 | **7/20** | 20/20 | 0 | 213 | 116 | **FAIL** |

R2's 7/20 is exactly theme 1 (7/7); themes 0 and 2 are **0/7 and 0/6**. That is
the same theme split M20 measured on the write side, now reproduced at the
representation level.

**Why it fails is not "the embedding is bad".** The pair-level signal is real:

| diagnostic | value |
|---|---:|
| AUC, within-question pairs vs cross-theme pairs | **0.955** |
| within-question cosine, theme 0 / 1 / 2 | 0.235 / 0.406 / 0.367 (min pair each) |
| cross-theme cosine p50 / p90 / p95 / p99 | 0.212 / 0.308 / 0.310 / 0.344 |
| cross-theme pairs at or above the weakest within-pair (0.235) | **38.6%** |
| best balanced accuracy over *any* global threshold | 0.942 |
| distractor vs observation mean | **0.178** (below the cross-theme mean) |

The representation ranks the pattern above unrelated facts on average, but the
distributions overlap: nearly two in five cross-theme pairs sit at or above the
weakest true pair, so no global threshold can cluster the pattern without
admitting unrelated facts. And the local neighbourhood is crowded by
*same-frame* facts, not by the M20 salience line:

| theme | observations with 2 siblings in top-3 | sibling at rank 1 | what occupies the other slots |
|---|---:|---:|---|
| 0 | **0/3** | 2/3 | "the user pinned the file search tool to fd/xh/dust" (0.45) |
| 1 | **3/3** | 3/3 | - |
| 2 | **0/3** | 1/3 | measurement facts ("the user measured ... as 12.5 ms") |

So the failure is structural in a different place than M20's. In M20 the
writer followed the fluent single-line distractor. Here the encoder follows
**shared vocabulary and sentence frame**: "the user copies files by hand" is
more similar to "the user pinned the file search tool to fd" than to "the user
keeps an untouched backup". The M20 distractor is actually *far* (0.178) -- it
is not the adversary at all. The adversary is "another fact about the same
entity, phrased the same way", which the entity scope guarantees is present.

**Standing.** G1 fails; G2-G5 are unspent. No digest, no surface, no reader
call, no new ingest dependency. This is the designed outcome: the key must be
shown to group before it is allowed to write.

**What this does not say.** It does not say no semantic key can work; it says a
key defined as *similarity connectivity in a sentence-embedding space* puts
same-wording facts together and same-stance facts apart. Tuning the threshold
would not fix it (the overlap is 38.6% and the best global threshold is still
wrong on ~6% of pairs). The honest next lever is a representation conditioned on
**stance/aspect**, not on similarity -- and that is a new pre-registered gate,
not a re-run of this one.

### G1b — stance pair diagnostic: the text does not carry the key either

G1 left two readings. Either (a) the grouping rule is wrong and the text still
contains the stance, or (b) the text does not contain it and only the question
does. G1b separates them with the most favourable possible instrument: a judge
that sees **both** observation texts at once, with no retrieval, no budget, no
distractor, answering one category-agnostic yes/no question.

Declared before the run:

* pairs: all 36 unordered pairs of the 9 unique entity-stripped observation
  texts, each asked in **both orderings** (72 frozen-reader calls);
* edge: "yes" in both orderings (order is a free consistency check);
* unparsed answers (both words, or neither) are **not** edges;
* primary gate: purity >= **15/20** -- the same number as G1, so a Track C
  labeller competes against the same bar;
* attribution only: per-theme connectivity, within-theme edges, cross-theme
  edges. Separation is out of scope (this pair set has no distractor), so a pass
  here licenses the Track C gate, never a write;
* decision rule: pass -> the text carries the stance and the failure is the
  grouping function, so spend Track C's ~520 calls. Fail -> an ingest-only
  (text-only) key is dead and the program pivots.

Question (primary, fixed): *"Do these two recorded observations reveal the same
kind of working preference or habit? Answer with one word: yes or no."*

| variant | purity | within-theme edges | cross-theme edges | order disagreements | unparsed |
|---|---:|---:|---:|---:|---:|
| **primary** (pre-registered) | **0/20** | **0/9** | 2/27 | 2/36 (5.6%) | 0 |
| control (declared after) | 6/20 | 2/9 | 3/27 | 6/36 (16.7%) | 0 |

The primary run says "no" to **every** within-theme pair: 0/9, with all three
themes split into three singletons. Its only two edges are cross-theme
false positives ("compares profiles from two consecutive releases" ~ "keeps an
untouched backup"; "copies files by hand" ~ "refuses to add a new dependency").
Purity 0/20, groups 7, and no theme closes.

The control was declared **after** that result and is reported alongside it,
never instead of it. It changes exactly one thing -- "same kind of working
preference" becomes "same underlying working habit", and it states that both
observations are about the same user (true of the arena, and what ingest knows).
It moves purity to 6/20 while **tripling order disagreements to 16.7%** and
producing 3 cross-theme edges against 2 within-theme edges. That is not a
better key; it is the same near-zero signal with more variance. Two edges out of
nine within-theme pairs, against three false positives out of twenty-seven, is
indistinguishable from a coin flip at this n.

Determinism: the primary run was repeated once (72 further calls, identical
prompts, temperature 0, seed 42) and all **72 answers were byte-identical**, so
the 0/9 is not sampling noise from the reader.

**Conclusion (recorded as a negative result).** Even a judge holding both
sentences cannot recover the stance that the arena's own oracle says is there.
That closes reading (a): the failure is **not** the grouping rule, and no
labeller built on observation text alone can succeed at 15/20. Combined with
G1 it also closes reading (b)'s optimistic half: similarity fails on wording,
and a pairwise judge fails on wording too -- the two failures are not
independent, they are the same fact observed twice. **An ingest-only pattern key
is dead in this store**: the stance is only recoverable when the *question* is
the lens, which is exactly the signal that ingest does not have.

**What this does not say.** (i) It does not say the 9 sentences are
uninformative in general -- it says that, as stored facts, they do not carry a
shared stance that a 7B reader can name. (ii) It does not say Track C is
impossible *on a richer store*: with longer, self-described observations the
answer could differ. That is a different store and a different pre-registration,
not a re-run here. (iii) It does not license a smaller gate: 6/20 in the
control is not "close", because 3 of its 5 edges are cross-theme.

Artifacts: `benchmark_results/am_current/stance_pair_screen.json` (primary) and
`benchmark_results/am_current/stance_pair_screen_control.json` (control).
Harness `scripts/benchmarks/price_stance_pairs.py`; 25 unit tests in
`tests/unit/test_stance_pair_screen.py` (parsing, edge assembly, components,
purity, closure; no model).

**Standing.** G1b fails, so Track C is not funded, G2-G5 remain unspent, and the
program pivots off ingest-side pattern keys. 553-question holdout still
untouched.

### G2 — digest content (0 reader calls)

One digest per group with the M20 writer (same fixed prompt, same
`MemoryType.SYNTHESIS`). Metrics: the digest for the queried project carries
the question's gold marker (the M20 ceiling metric), the distractor-adoption
rate, and a **contamination check** (no other project's distinctive literal
appears in the digest).

| metric | M20 actual | gate |
|---|---:|---:|
| content ceiling | 6/20 | **>= 15/20** |
| distractor adoption | 15/20 | **<= 5/20** |
| contamination | not measured | 0/20 |

Gate: ceiling >= 15/20 and adoption <= 5/20 and contamination 0/20, or stop.

### G3 — target reader, with a placebo arm (the decisive test)

20 reflection questions x 3 arms x 3 repeats = **180 answers** (~2 min at the
measured 0.67 s/answer).

| arm | context | isolates |
|---|---|---|
| `bound` | incumbent builder | control |
| `boundkey` | + pattern digest for the queried subject | the mechanism |
| `boundplacebo` | + digest of the same group size and token budget, with key->membership **permuted** | exposure and fluency without the grouping |

The placebo is mandatory. Without it, a gain from "one more fluent line about
the project" is indistinguishable from a gain from the grouping — precisely the
attribution M20 could not make.

Primary: `boundkey` vs `bound`, per-question majority of 3 repeats, McNemar
exact + bootstrap CI. Mechanism: `boundkey` vs `boundplacebo`.

Gate: `boundkey` **>= 12/20**, `boundkey - boundplacebo >= +10pp`, McNemar
p < 0.05 vs `bound`, and the direction holds in >= 2/3 repeats. Anything else is
a null and the milestone stops here — **no nine-category run is spent**, the
M20 rule.

### G4 — collateral (only after G3)

180 non-target questions x 4 arms (`off`, `bound`, `boundkey`,
`boundplacebo`) x 3 repeats = **2,160 answers** (~24 min). `off` is the absolute
anchor; `bound` is the paired control; `boundplacebo` carries the exposure.

Analysis unit is the **question** (majority over 3 repeats), **n = 180**.
Repeats are not independent samples and are never pooled as if they were.

Pre-registered:

- **Primary safety claim:** non-inferiority at **delta = 8pp** (TOST, one-sided
  0.05). At n=180 and ~10% discordance the paired CI resolves about +-4.6pp, so
  a 5pp margin is not reliably testable and will not be claimed.
- **Stop-the-line:** any category with a point-estimate drop >= 15pp is a
  regression regardless of the pooled p-value, and is reported as such.
- **Named fragile categories** (each has regressed before): `abstention`
  (M16: 90 -> 45), `distractor_resistance` (arena-2: 75 -> 40, construction-
  driven), `contradiction_handling` (note is reader-ignored), `temporal_
  reasoning` (M18 note must still fire 20/20), `compression_recovery` (pool
  pressure), `indirect_recall` (bridge companion must stay in the top 10).
- **Exposure covariates:** per-question token delta and evicted-line count
  regressed against verdict change; the top-10 damaged questions are reported
  with their line diff, not just their score.

Gate: non-inferiority holds, no stop-the-line category, and the
`boundkey - boundplacebo` gap survives at n=180. Otherwise do not ship.

### G5 — replication

One independent replication (fresh arena instance or the repo's prior-art
80-question category-filtered path-state replication). Gate: the G4
non-inferiority holds again. Opposite signs across instances means no ship,
full stop — the arena-2 distractor lesson.

### G6 — holdout

Unchanged. Still requires a frozen protocol. Not consumed here.

## 6. Exposure audit spec (fixing M20's blind spot)

M20 reported token deltas but not **line-level membership**. A digest of
120-210 chars does not only cost tokens; it can push a line out of the 2,000-
token budget, and that eviction is the real collateral. Per-question record:

```
question_id, category, arm_a, arm_b,
sha_a, sha_b, tokens_a, tokens_b,
lines_added, lines_removed, lines_changed, lines_moved, evictions,
gold_present_a, gold_present_b,
support_present_a, support_present_b,            # abstention
contradiction_pair_present_a, contradiction_pair_present_b,
temporal_note_present_a, temporal_note_present_b,
bridge_companion_rank_a, bridge_companion_rank_b,
digest_position
```

Hard, zero-tolerance presence gates (deterministic, no reader): gold line
present, abstention support present, contradiction pair co-present, temporal
note fired. Any loss is a construction failure found **before** the paid run.

Per-category aggregate: contexts changed, mean/p95 token delta, evictions,
presence losses. These are the headline numbers of the artifact, not an
appendix.

## 7. Cost model

Measured inputs: 0.67 s per answer (M20 run: 80 answers in 0.9 min), 20 write
calls / 10,044 prompt / 401 completion tokens for 20 groups, +76.1 tokens mean
context delta per surfaced digest.

| gate | answers | write calls | wall clock |
|---|---:|---:|---:|
| G1 (track B) | 0 | 0 | seconds |
| G1 (track C) | 0 | ~520 | minutes |
| G2 | 0 | 20 | ~1 min |
| G3 | 180 | 20 | ~3 min |
| G4 | 2,160 | 20 | ~25 min |
| G5 | 640-2,160 | 20 | ~8-25 min |

Track C's 520 per-observation calls are 26x M20's write pass. That cost is the
reason track B is preferred, and the reason G1 is run before any digest is
written. Track B is 0 LLM calls but not 0 cost: the default runtime stores
lexical memories and does not populate an embedding pipeline (`[vector]` is an
optional extra), so shipping a semantic key adds a local encoder to ingest. G1
measures whether that cost would buy anything *before* the dependency is
proposed.

## 8. What would falsify this design

- **G1 fails for B and C.** The pattern key is not extractable at ingest
  without the question. This is the most likely outcome and is still a
  deliverable: it turns "the writer is bad" into "the memory model cannot
  represent the pattern", which is a stronger and more useful negative.
  **Both tracks have now failed this way**: G1 showed similarity connectivity
  groups wording, not stance, and G1b showed that even a judge holding both
  sentences answers "no" to every within-theme pair (0/9). The key is not in
  the text.
- **G3 shows `boundkey` ~ `boundplacebo`.** Any gain is exposure, not
  grouping. The key must not ship.
- **G4 damage concentrates in one category.** The surface is not
  category-agnostic; do not ship, and record which category and which line
  diff caused it.
- **G5 disagrees in sign with G4.** Single-instance artifact; no ship.

Absolute numbers remain incomparable across dataset versions (arena-2 vs
arena-3 changed the off-path baseline by 25pp). Only within-run paired deltas
are evidence.

## 9. Anti-tuning checklist (pre-committed)

- No `THEME_MARKERS` term or category name in any key, digest, or surface
  prompt; unit-tested.
- The key never sees the question; the surface never sees the gold.
- The planted grouping may be used as a **measurement oracle only**, never as
  an input to grouping or writing.
- Thresholds are the ones in this document. A threshold changed after an
  outcome is reported alongside the original run, never instead of it.
- No per-category prompts, no per-category thresholds, no category-conditional
  behaviour.
- The digest prompt is the M20 prompt (already measured to be category-blind),
  so G2 measures grouping, not a new instruction.

## 10. Artifacts and reproduction

| gate | artifact |
|---|---|
| G1 | `benchmark_results/am_current/pattern_key_screen.json` |
| G2 | `benchmark_results/am_current/pattern_digest_pricing.json` |
| G3/G4/G5 | `benchmark_results/am_current/relevance_first_reader/<stamp>/` |

New arms follow the existing harness: `ARM_NAMES` / `EXTRA_ARMS` in
`scripts/benchmarks/paired_relevance_first.py`, a `PLAYER_FACTORIES` entry in
`scripts/benchmarks/p2_external_arena.py`, and a runtime flag on
`RuntimeConfig` (`LETHE_PATTERN_KEY`, `LETHE_PATTERN_DIGEST`,
`LETHE_PATTERN_SURFACE`). Runner invocations must include `off`; `--arms` must
allowlist every new arm; category claims require `--repeats 3`.

Screen harness: `scripts/benchmarks/price_pattern_key.py` (0 LLM calls,
`all-MiniLM-L6-v2`, 18 unit tests in `tests/unit/test_pattern_key_screen.py`).
Stance pair harness: `scripts/benchmarks/price_stance_pairs.py` (72 frozen-reader
calls per variant, `--variant primary|control`, 25 unit tests in
`tests/unit/test_stance_pair_screen.py`); artifacts
`benchmark_results/am_current/stance_pair_screen.json` and
`...stance_pair_screen_control.json`.

## 11. Open questions (to resolve before code)

0. Is the stance in the text at all? **Answered (G1b, no).** A pairwise judge
   holding both observation texts answers "no" to every within-theme pair
   (0/9, purity 0/20) and "yes" to two cross-theme pairs; a declared control
   wording reaches only 6/20 while tripling order disagreements and producing
   more cross-theme than within-theme edges. An ingest-only key is dead, so
   questions 1, 4 and 5 below are moot for this store: there is nothing to
   key or to digest. They stay on record for a richer store.
1. Where does the key live: a column on `Memory` (migration + IR round-trip, as
   M20 needed for `MemoryType.SYNTHESIS`) or a side table with a foreign key?
2. Does the existing embedding space already separate "preferred editor
   toolchain" from "reverts the build configuration"? **Answered (G1).** The
   distractor is far (0.178 mean, below the cross-theme 0.198); the crowding
   comes from same-frame facts about the same entity ("the user pinned ...",
   "the user measured ..."), and 38.6% of cross-theme pairs sit at or above the
   weakest true pair, so no global threshold separates the pattern.
3. Cluster threshold: **resolved before the run** -- R1 single-link at cosine
   0.50 and R2 mutual kNN with k=2, both reported, gate = either passes (see
   G1). No sweep is run; a sweep's best cell would not be a result.
4. Does a key group that spans two projects produce a digest that leaks project
   identity ("for several projects, the user ...")? That is what the G2
   contamination check exists for.
5. The placebo must be written by the same writer over permuted membership, not
   templated, or fluency and length become confounds.
