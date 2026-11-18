# M23 clean-slice audit — BEAM is 2.4% exposed, and its harness is not reusable

**Status:** measured, and **spent in M24**. The audit finds one genuinely
unexposed slice in this repository and seals it: **380 BEAM questions**
(`beam_100k_conv2_20`) read `clean` in `benchmark_config/eval_seal.json`. M24
then spent it exactly once — `spent` at 380/380, `+2.57pp`, below its
pre-registered floor (§5, status paragraph). The audit also finds that the
existing BEAM numbers cannot be reused: the harness injects gold evidence,
carries per-category answer shapes, and rewrites predictions into passes.

**Builds on:** M22 (the protocol freeze and seal), §4.43 (no unspent
LoCoMo/LME holdout remains), and §6 of `M22_EVAL_PROTOCOL_FREEZE.md`
("a future confirmatory run needs a dataset with no local scored record").
**Out of scope:** any reader call, any prompt rewrite, any mechanism. M23 spends
zero model calls and zero questions; it changes what is *allowed* to be measured
next.

---

## 1. Why BEAM and not PersonaMem-v2

Two candidates were inspected:

| candidate | local data | local scored artifacts | verdict |
|---|---|---|---|
| PersonaMem-v2 | 8043 files / 1.8 GB; `benchmark/text/benchmark.csv` (40 MB) | one: `official/personamem_lab/personamem_32k_first50.csv`, explicitly "baseline, not AM", upstream raw-context protocol | unexposed for the pipeline, but **multiple-choice** (`correct_answer` / `incorrect_answers`) with no adapter: a new mechanism, not a new slice |
| BEAM | 200 conversations / 2000 questions / 768 MB | five, all in conversation 1 | **2.4% exposed**; flows through `ProteinContextCompiler`, so the repair is a harness, not a new protocol |

BEAM wins because the retrieval path already exists. The work M23 identifies is
to rebuild the adapter, which is cheaper and more honest than inventing a
multiple-choice protocol just to obtain a clean number.

## 2. The exposure audit

`verify_eval_seal.py` was extended with a BEAM id scheme, a directory tree hash,
and an ambiguity counter, then run over the whole repository.

| scale | questions | scored | scored / total | location |
|---|---:|---:|---:|---|
| 100K | 400 | 20 | 5.0% | conversation 1 |
| 500K | 700 | 20 | 2.9% | conversation 1 |
| 1M | 700 | 5 | 0.7% | conversation 1 |
| 10M | 200 | 3 | 1.5% | conversation 1 |
| **all** | **2000** | **48** | **2.4%** | conversation 1 |

The five artifacts, all undated (no `run_stamp`, no dated filename):

| artifact | scored | reported accuracy |
|---|---:|---:|
| `beam_coder7b_apex_100K.json` | 20 | 90.0% |
| `beam_100k_first_strike_100K.json` | 5 | 40.0% |
| `beam_coder7b_apex_500K.json` | 20 | 100.0% |
| `beam_coder7b_apex_1M.json` | 5 | 100.0% |
| `beam_coder7b_apex_10M.json` | 3 | 100.0% |

All 48 scored ids are in **conversation 1** of their scale. No artifact
references conversations 2-20. That boundary is the slice.

**The id hazard.** `load_probing_questions` (`beam_adapter.py:142`) keys a
question as `f"{chat_id}-{cat_name}-{idx}"` with no scale, so `1-abstention-0`
names four different questions. Counting scored ids as strings gives **20**;
counting `(scale, id)` pairs gives **48**. An audit that counts strings
under-reports exposure by 28 questions, and a seal that stores strings cannot
say which question it sealed.

M23's seal uses the qualified form
`beam_<scale>_c<conv>_<category>_<index>` and resolves the legacy form only when
the artifact itself declares its scale. Without that declaration the id is
recorded as **ambiguous**: exposure evidence, never a score. In this repository
the ambiguity counter is 0 because all five artifacts carry `"scale"`.

## 3. The harness is not reusable (four violations)

### 3.1 Gold evidence is injected before retrieval

`evaluate_question` (`beam_adapter.py:430-447`) calls `extract_source_chat_ids`
(`:156-174`), selects the IR records whose `msg_id` is in, or adjacent to, that
annotation, and prepends up to six of them to the compiled context. **18 of the
20** conversation-1 questions carry `source_chat_ids`. A memory system that is
supposed to retrieve is handed its evidence before retrieval runs. Every
existing BEAM number is therefore a ceiling, not an accuracy.

### 3.2 The prompt is per-category and contains conversation-1's answers

`build_prompt` (`:224-338`) branches on the category name and hard-codes dataset
facts:

- `:289` "if a response time was initially 180ms but later optimized to 120ms,
  report 120ms" (conversation 1's knowledge update);
- `:320` the summarization clause names Socket.io handshakes, Redis pub/sub,
  MongoDB persistence, Jest testing and latency measurement;
- `:332` "the two-week duration ending March 29"; `:335` "March 1, 2024";
- `:262-263` the exact 3-item and 5-item event sequences.

These literals were verified present in conversation 1's `chat.json`. The
hygiene guard (`tests/unit/hygiene`) forbids benchmark vocabulary in `src/`, but
the adapter lives under
`src/artificial_memory/research/benchmarks/external/`, outside its scope. A
generic reader instruction cannot name a category or an answer.

### 3.3 The scorer rewrites the prediction, then scores the rewrite

`evaluate_question` (`:454-471`): for the abstention category, if the reader's
text lacks an abstention marker, the harness **replaces** it with the canonical
`"Based on the provided chat, there is no information related to ..."` string,
then calls `score_answer`, whose abstention branch (`:347-356`) passes on any
abstention marker. The rewrite guarantees the pass. This is precisely the
"format fix inside the scorer" that §3.2 of the program log forbids.

### 3.4 The ids are unqualified

Covered in §2. A run cannot be resumed, audited or compared across scales
when the same string names four questions.

**Consequence.** The five existing BEAM numbers (40.0%, 90.0%, 100.0%, 100.0%,
100.0%) are not evidence about memory. They are recorded here as harness
artifacts, not as baselines. The 100% figures rest on 20, 5 and 3 questions (500K, 1M, 10M).

## 4. The sealed slice

`beam_100k_conv2_20`:

- 100K conversations **2-20** (19 conversations), all 10 categories;
- 20 questions per conversation, so **380** total and **38 per category**;
- ids `beam_100K_c<2..20>_<category>_<0..1>`;
- `ids_sha256` `a335e1058d6d6ecd385c...`;
- `dataset_sha256` `4c946592d5f2467d66b5...` (tree hash over
  `datasets/official/beam/100K`, so a `chat.json` or `probing_questions.json`
  edit is detected);
- audit verdict **clean**: 0 referenced, 0 ambiguous, 0 scored, 0 unresolved.

The BEAM **dataset** remains `spent` at 48/2000; the **slice** is `clean` at
0/380. Both facts are in the seal, and they are not in tension.

`--check` reads the dataset bytes, and `datasets/` is gitignored, so the
byte-level check is a developer-checkout operation. The unit test rechecks every
sealed dataset that is present and fails if none is; CI therefore verifies the
id hashes, and a developer checkout verifies the tree hashes too.

**`--check` semantics had to change with this slice.** M22's `check()` compared
the verdict for equality, which is right when every sealed split is already
`spent` and wrong the moment a slice is sealed `clean`: the first confirmatory run
would flip it to `spent` and `--check` would call its own success drift. The seal
now treats `n`, `ids_sha256` and `dataset_sha256` as identity and compares the
verdict by rank (`clean < referenced < spent`). `clean -> referenced -> spent`
passes; `spent -> clean` fails, because that direction can only mean the exposure
record was lost. Three unit tests pin this: spending a clean slice, referencing a
clean slice, and a hand-edited seal claiming `spent` where the audit reads
`clean`.

Why conversation 1 is excluded: it is the only conversation any artifact has
ever scored (48/48). Excluding it is not a preference; it is the boundary
between exposed and unexposed.

Power (paired McNemar, alpha 0.05, power 0.8):

| slice | n | smallest detectable at 20% discordance | at 10% |
|---|---:|---:|---:|
| all 380 | 380 | 6.4pp | 4.5pp |
| one category | 38 | 20.3pp | 14.4pp |

So the slice can carry an overall +6.4pp claim, and cannot carry a per-category
claim smaller than ~20pp. This is the same arithmetic wall as M22, at a smaller
n: `mcnemar_n_required(0.15, 0.05) = 157` for +10pp at 20% discordance, and
`628` for +5pp at 20%.

## 5. What a confirmatory BEAM run requires

1. **A rebuilt adapter.** The reader sees `answer(question_text, context)`; the
   prompt is one generic instruction plus optional attributes (`max_tokens`,
   `stop`, `instruction`), never a category. No `source_chat_ids`. No rewrite
   in the scorer. Qualified ids.
2. **A separated gold view.** `probing_questions.json` carries `ideal_response`,
   `rubric`, `source_chat_ids`, `compliance_indicators` and more in the same
   object the context builder sees. The rebuild must hand the context builder
   only `{id, category, question}` and the scorer only the gold fields it needs.
   Otherwise the next leak is one attribute access away.
3. **The seal first.** `--check` = "seal intact" before the first call; `n`,
   `ids_sha256` and `dataset_sha256` committed.
4. **Two arms, one knob.** `control` = every runtime flag off; `treatment` =
   exactly one. If the knob changes the context, the slice already spans all ten
   BEAM categories, so the collateral is in-run; per-category deltas are
   reported as underpowered, never promoted.
5. **One shot.** After the run the slice is `spent`; a rerun is a new experiment
   on an exposed slice and must say so.

**Status: done in M24** (`4.45` in `V4_PROGRAM.md`,
`M24_BEAM_CONFIRMATORY_PROTOCOL.md`). 1 and 2 shipped as
`scripts/benchmarks/beam_confirmatory.py` with a structural gold split
(`QuestionView` five frozen fields; `Gold` read only inside `score_answer`,
enforced by a trap mapping and a source audit); 3-5 were satisfied as written —
pre-registration `d68b9ad` before the first call, one knob (`top_k_evidence` 8 vs
16), and the slice now reads **`spent`** at 380/380. Result: **+2.57pp** coverage
(CI [+0.84, +4.26]), **below the pre-registered 3pp floor**, `DETECTABLE_BUT_IMMATERIAL`;
McNemar 10 vs 16 (p=0.33), so no pass/fail movement, at **2.12x** context. The
abstention scorer bias named in §6's open question 1 is now measured: 130/380
questions score 0.0 in both arms, 28 of them abstention.

## 6. What M23 measured, and what it did not

**Measured:** the BEAM inventory (2000: 400/700/700/200), the scored fraction
(48, 2.4%), the conversation concentration (48/48 in conversation 1), the id
collision (20 strings vs 48 questions), the four harness violations with line
references, and a 380-question slice that reads `clean` and is sealed
(`--check` = "seal intact").

**Not measured:** any reader call. Zero. The slice is sealed *before* it is
spent, which is the only order that makes `clean` mean anything.

**Open questions.**

0. Is `source_chat_ids` gold or merely provenance? The adapter treats it as
   evidence; the question object calls it an annotation. Until that is settled,
   no BEAM number is admissible.
1. Does the abstention rewrite inflate only abstention, or does the marker
   matcher also pass generic refusals elsewhere? `score_answer` is a hand-written
   keyword/rubric matcher, not a named scorer; the rebuild should score the
   emitted text with one scorer and name it.
2. Should the seal also cover conversations 2-N of the other three scales? The
   auditor already models them. M23 seals only the slice it can power; a future
   milestone can seal more without re-reading anything.

## 7. Files

| file | role |
|---|---|
| `scripts/benchmarks/verify_eval_seal.py` | now models BEAM ids, directory tree hashes and ambiguous legacy ids; `--audit`, `--check`, `--power`, `--detect`. M24 taught `_is_scored` the paired shape (`answers`/`scores`), which it had been under-counting as unscored |
| `benchmark_config/eval_seal.json` | adds `beam_100k_conv2_20` beside the three spent splits; **`spent` at 380/380 since M24** |
| `benchmark_results/am_current/holdout_audit.json` | the full audit, including the `beam` dataset at 48/2000 in M23 and **428/2000** after M24 |
| `tests/unit/test_eval_seal.py` | M23 added 96 tests: BEAM id normalisation, both question-file layouts, scale filtering, tree-hash determinism, ambiguity counting, an end-to-end clean-slice audit, and the `check()` verdict monotonicity (`clean -> spent` is not drift; moving toward clean is). M24 adds four paired-artifact cases (100 total) |
| `scripts/benchmarks/beam_confirmatory.py` | the rebuilt harness M24 used: five-field `QuestionView`, separate `Gold`, one category-free prompt, one scorer, the seal gate |
| `design_docs/v4_world_class/M24_BEAM_CONFIRMATORY_PROTOCOL.md` | the pre-registration written before the first call, and the measurement appended after it |
| `src/artificial_memory/research/benchmarks/external/beam_adapter.py` | the harness M23 rules out; unchanged, and cited by line |
