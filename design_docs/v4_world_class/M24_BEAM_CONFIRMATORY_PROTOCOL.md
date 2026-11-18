# M24 pre-registration — the first confirmatory run on a clean slice

**Status:** **pre-registered, then measured.** §1–§9 were written and committed
(`d68b9ad`) **before** the first reader call on the sealed slice; §5 (the
decision rule) and §6 (the power statement) were not edited afterwards. The
measurement is §10, below the line. Result: **+2.57pp** (95% CI [+0.84, +4.26]),
**`DETECTABLE_BUT_IMMATERIAL`** against the pre-registered 3pp floor, slice now
`spent`.

**Why this run exists.** M22 proved there was no unspent holdout left in
LoCoMo or LongMemEval. M23 found the only unexposed slice in the repository
(BEAM 100K conversations 2-20, 380 questions), sealed it `clean`, and found that
the existing BEAM numbers cannot be reused: the harness injects the
`source_chat_ids` gold annotation, carries conversation-1 answers in
per-category prompts, rewrites abstention predictions before scoring, and keys
ids without the scale. M24 does the two things M23 said were prerequisites, and
then spends the slice exactly once.

---

## 1. What is being spent

| field | value |
|---|---|
| split | `beam_100k_conv2_20` |
| n | **380** (19 conversations x 20 questions, 38 per category) |
| ids_sha256 | `a335e1058d6d6ecd385c...` |
| dataset_sha256 | `4c946592d5f2467d66b5...` (tree hash over `datasets/official/beam/100K`) |
| verdict at start | **clean** (0 referenced, 0 ambiguous, 0 scored) |
| conversation 1 | **excluded**: it is the only conversation any artifact has ever scored (48/48) |

The run is sealed-first. `beam_confirmatory.py` refuses to start unless
`verify_eval_seal.py --check` reports no drift, the split reads `clean`, and the
re-derived id list hashes to the sealed value. After the run the slice reads
`spent`, `--check` must still print `seal intact` (identity is `n`,
`ids_sha256`, `dataset_sha256`), and the run is over.

## 2. The harness rebuild (M23's four violations, four fixes)

| violation (M23 §3) | fix | where |
|---|---|---|
| gold `source_chat_ids` injected before retrieval (18/20 conv-1 questions) | the context is `compile(question_text, records)` over the conversation's own turns; `source_chat_ids` is never read | `run()`, `load_views()` |
| per-category prompts carrying conv-1 answers (`120ms`, `March 29`, Socket.io/Redis/MongoDB/Jest) | one frozen prompt: `OllamaAnswerer.answer(question_text, context)`, no instruction overlay, no category | `build_answerer()`, §7 |
| the scorer rewrote abstention predictions into the canonical refusal | the prediction is scored exactly as emitted, one rule for every category | `score_answer()` |
| ids without the scale (`1-abstention-0` names four questions) | fully qualified `beam_<scale>_c<conv>_<category>_<index>`, plus a `scale` field in the artifact | `load_views()`, `run()` |

**Gold separation is structural, not a convention.** `QuestionView` is a frozen
dataclass with exactly `qid / scale / conversation / category / question_text`;
`Gold` is a separate type built by `load_gold()` and read at exactly one place,
the `score_answer(gold[view.qid], ...)` call. The unit suite enforces it three
ways: a field-set check, a trap mapping that raises if the view builder reads a
gold key, and a source check that the run loop contains exactly one `gold[`
lookup and that the reader is called with `(question_text, context)` only.

## 3. Arms: one knob

Both arms share the reader, the ingest, the compiler class, the prompt and the
scorer. They differ in **one constructor argument**:

| arm | `top_k_evidence` | everything else |
|---|---|---|
| `control` | **8** | frozen prompt, `policy=precision`, `enable_chain_retention=False`, `enable_state_synthesis=True` |
| `treatment` | **16** | identical |

`top_k_evidence` is the ranker's evidence budget. BEAM's 100K conversations
produce **488 IR records** (~100K tokens of chat); the control context is
1.3k-4.0k tokens and the treatment context is 2.3k-5.3k, so this is a real
allocation ablation, not a no-op. Because the knob changes the context, the
collateral is observed **in-run**: the slice spans all ten BEAM categories, so
any category that breaks is visible in the same pass. Arm order alternates per
question so neither arm systematically pays for a cold model.

Why this knob: M16/M17 found the allocation path is where the measured gains
live (+17pp, +18pp on the arena), and M19/M20 found reader-side instruction
overlays do nothing (0/20 discordant, p=1.0). BEAM asks the complementary
question the arena cannot: with 488 candidate records and a 100K-token
conversation, is the system losing evidence to a narrow top-k?

## 4. Endpoint

**Primary (pre-registered):** mean per-question **rubric coverage**, paired by
qualified question id.

For each question, for each rubric item, the harness computes the fraction of
the item's **content tokens** that appear in the prediction:

* the payload is the text after a scoring cue (`should state|contain|mention|
  include|be ...:`), or the whole item when there is none (this is how the
  `event_ordering` item names and the verbatim abstention refusals are handled);
* tokens are lowercase alphanumeric runs, with `1,200` folded to `1200`, and a
  fixed 61-word stopword list removed;
* a payload token matches if the prediction has it exactly, or shares a
  **4-character prefix stem** with it (`deploy` / `deployment`);
* the question score is the mean over its rubric items, in `[0, 1]`.

One rule, every category, no branch, no rewrite. 998 rubric items across the
380 questions (mean 2.63).

**Secondary (reported, never decisive):** McNemar's exact test on "the question
passed", with a pre-registered pass threshold of **coverage >= 0.5**.

**Not the endpoint:** "BEAM accuracy". The abstention rubric items are the full
canonical refusal sentence, so a correct one-word refusal (`I don't know.`)
scores **0.0**. That bias is identical in both arms, and it is encoded as a
unit test so it cannot drift silently. It costs roughly 10% of the slice's
sensitivity (38 of 380 questions are near-inert), which §6 accounts for.

## 5. Decision rule (pre-registered)

| condition | decision |
|---|---|
| seal drift, gate failure, or `n != 380` | **INVALID** (no result) |
| control mean < **0.10** | **NO_CLAIM_FLOOR** |
| control mean > **0.90** | **NO_CLAIM_CEILING** |
| delta >= **+0.03** and bootstrap 95% CI low > 0 | **SHIP** (the knob helps) |
| delta <= **-0.03** and CI high < 0 | **REGRESSION** (the knob costs) |
| CI excludes 0 but \|delta\| < 0.03 | **DETECTABLE_BUT_IMMATERIAL** |
| otherwise | **NULL** |

The CI is a 4000-resample percentile bootstrap of the mean paired delta (seed
42). The materiality floor exists because a paired t-test on a bounded,
tie-heavy endpoint can call a 0.3pp move significant: `p` answers "is there
*any* signal", the CI and the 3pp floor answer "is the signal worth the knob".

## 6. Power

Paired McNemar arithmetic from `verify_eval_seal.py`, alpha 0.05, power 0.8:

| slice | n | detectable at 20% discordance | at 10% |
|---|---:|---:|---:|
| this slice | 380 | **6.4pp** | 4.5pp |
| one category | 38 | 20.3pp | 14.4pp |

Per-category results are therefore **descriptive only** and are reported as
such. A per-category claim needs 3 repeats by the programme's own rule.

Two consequences stated in advance: (a) a per-question mean-coverage endpoint is
*more* sensitive than a binary McNemar when partial credit moves, which is why
the primary test is the paired t on coverage and not McNemar; (b) the 3pp
materiality floor is below the 6.4pp detectability, so a SHIP verdict is a
change the slice can actually resolve.

## 7. Leak controls (pre-registered, all unit-tested)

1. `QuestionView` carries exactly five fields; it cannot hold gold.
2. `load_views` reads a trap mapping that raises on any gold key.
3. The run loop has exactly one `gold[` lookup, inside `score_answer`.
4. The reader is called as `answerer.answer(question_text, context)`; the two
   argument signature is the leak boundary and is unchanged.
5. The new harness source contains none of `120ms`, `March 29`, `Socket.io`,
   `MongoDB`, `Jest`, `ESLint` (M23's `beam_adapter.py:289/320/332/335`
   literals), asserted by a source test.
6. The scorer body names no BEAM category, asserted by a source test.
7. `source_chat_ids` is never read: the string does not appear in the new
   harness at all.

## 8. What this run cannot say

* It cannot say "AM is better than system X": there is no other system here.
* It cannot say "BEAM accuracy is Y": the endpoint is rubric coverage under one
  deterministic scorer, not the benchmark's own judge.
* It cannot say anything per category (n=38, §6).
* It cannot be re-run: after this, the slice is `spent`, and a second run on it
  is a new experiment on an exposed slice and would have to say so.
* A NULL does not mean the retrieval budget is irrelevant; it means *this*
  budget change did not move *this* endpoint by 3pp.

## 9. Design input disclosed in advance (not evidence)

A wiring smoke was run on **conversation 1** (already scored by the old
harness; excluded from the slice) with `--limit 2`, 20 questions, 40 calls:
control **0.1596**, treatment **0.1682**, delta +0.9pp, paired t p=0.67,
0 discordant pairs at the 0.5 threshold. It established three things and no
more: the pipe runs end to end with the real reader, the control arm sits above
the 0.10 floor, and the knob changes **100%** of contexts (+0.7k to +3.4k
tokens). Artifact: `benchmark_results/beam/m24_wiring_smoke_100K_conv1.json`.
It is **not** evidence about the sealed slice and is not cited as such.

---

## 10. Measurement

*(appended after the run; §1–§9 above were committed first as `d68b9ad`)*

### 10.1 The run

| field | value |
|---|---|
| artifact | `benchmark_results/beam/m24_confirmatory_20261118_232049.json` |
| run_stamp | `20261118_232050` |
| n | **380** (380/380 answered, `partial: false`) |
| model / temp / seed | `qwen2.5:7b-instruct` / 0 / 42, `num_ctx=8192`, frozen `config_sha256` |
| elapsed | 1551.5 s (**4.1 s/question** for both arms) |
| arms | `top_k_evidence` 8 vs 16, everything else identical |
| seal at start | `clean` (ids hash `a335e1058d6d…`) |

### 10.2 Primary endpoint

| | control (top-8) | treatment (top-16) | delta |
|---|---:|---:|---:|
| mean rubric coverage | **0.225735** | **0.251481** | **+2.5746pp** |

* paired t = **2.9229**, two-sided **p = 0.003676**, n = 380
* bootstrap 95% CI of the mean paired delta (4000 resamples, seed 42): **[+0.8386pp, +4.2551pp]**
* per question: **102 better, 50 worse, 228 identical** (median delta 0.000)

The interval excludes zero, so the effect is not noise. It is also **below the
pre-registered 3pp materiality floor**, so §5 returns:

> **decision = `DETECTABLE_BUT_IMMATERIAL`** (endpoint status `TESTED`: control
> 0.226 sits inside the 0.10–0.90 band).

The floor is not moved. A post-hoc threshold would be a different experiment and
would have to be reported *beside* this one, never instead of it. The original
verdict stands: **+2.57pp, CI [+0.84, +4.26]**.

### 10.3 Secondary endpoint

| pass ≥ 0.5 | count |
|---|---:|
| both arms pass | 56 |
| treatment only | **16** |
| control only | **10** |
| neither | 298 |

Exact McNemar: **p = 0.3269**. Binary pass/fail did **not** move. Read with
§10.2: the knob buys *partial* coverage on already-partially-correct answers; it
does not convert failures into passes. 82 of 380 questions pass in at least one
arm.

### 10.4 What it cost

| | control | treatment | ratio |
|---|---:|---:|---:|
| mean context words | **968** | **2052** | **2.12×** |
| contexts changed | — | **100%** of questions | — |
| empty answers | — | 0 | — |

Honest one-line summary of the knob: **+2.6pp coverage for 2.1× prompt tokens and
no movement in pass/fail.** A 3pp floor is what separated that from a win.

### 10.5 Per category (descriptive only, n = 38)

| category | control | treatment | delta | better / worse | inert (both 0) |
|---|---:|---:|---:|---:|---:|
| summarization | 0.1651 | 0.2399 | **+7.48pp** | **28 / 5** | 10 / 38 |
| preference_following | 0.1827 | 0.2311 | +4.84pp | 9 / 7 | 13 / 38 |
| instruction_following | 0.0720 | 0.1191 | +4.71pp | 8 / 3 | 28 / 38 |
| event_ordering | 0.2082 | 0.2376 | +2.94pp | 19 / 11 | 6 / 38 |
| temporal_reasoning | 0.2020 | 0.2282 | +2.62pp | 7 / 3 | 17 / 38 |
| abstention | 0.0523 | 0.0678 | +1.55pp | 6 / 2 | **28 / 38** |
| multi_session_reasoning | 0.2697 | 0.2824 | +1.27pp | 9 / 5 | 20 / 38 |
| knowledge_update | 0.4732 | 0.4820 | +0.88pp | 4 / 3 | 11 / 38 |
| information_extraction | 0.5910 | 0.5874 | **−0.36pp** | 9 / 8 | 5 / 38 |
| contradiction_resolution | 0.0561 | 0.0542 | −0.19pp | 3 / 3 | 31 / 38 |

At n = 38 the detectable effect is ~20pp (§6), so **no row supports a category
claim**; they are reported because a reader will ask. Two observations that
survive without a claim:

* the gains sit in the composite-answer categories that need several passages at
  once (summarization +7.5pp, **28 better / 5 worse**; preference +4.8;
  instruction_following +4.7) — the mechanism the knob was chosen for;
* the categories that need a *single specific fact* are flat to slightly down
  (`information_extraction` −0.4pp at an already-high 0.591;
  `contradiction_resolution` −0.2pp). Doubling the budget does not help when the
  binding constraint is the reader, not the candidate set.

### 10.6 Inertness of the endpoint

**130 of 380 questions score 0.0 in both arms** (34%). Twenty-eight are the
abstention questions whose rubric payload is the full canonical refusal — the
bias disclosed in §4, now measured: 58 of 76 abstention answers begin
`I don't know`, and a correct refusal earns 0.0 by the stated rule. Another 31
contradiction-resolution questions are zero in both arms. The effective
sensitivity of this slice is therefore roughly **250 questions**, not 380, which
is consistent with the pre-registered power statement and explains a CI as wide
as 3.4pp on 380 pairs.

### 10.7 Seal record

`clean` → **`spent`**, 380/380 scored, coverage 1.0, earliest scored run
`20261118_232050`. `verify_eval_seal.py --check` still prints **`seal intact`**
(identity is `n` + `ids_sha256` + `dataset_sha256`), and the verdict-rank guard
reads `clean → spent` as exposure, not drift. **The slice is used up**; a second
run on it would be an experiment on an exposed slice and would have to say so.

### 10.8 A defect the run exposed in the auditor

The first re-audit reported the finished run as `referenced` with `scored=0` —
it **under-reported 380 questions of exposure**. Cause: `_is_scored` recognised
only `is_correct` / `predicted_answer` / `prediction`; the M24 artifact carries
per-arm predictions under `answers` with a `scores` block and matched none of
them. Fixed by teaching the auditor the paired shape (empty `answers` / empty
`scores` still do not count), guarded by four new tests in
`tests/unit/test_eval_seal.py`. Same failure mode as M22: an auditor that cannot
see a shape fails toward *under*-reporting exposure, which is the direction that
loses holdouts.

### 10.9 What this licenses

* **Licensed:** on this clean slice, with this reader and this compiler,
  `top_k_evidence` 8 → 16 raises mean rubric coverage by **2.57pp** (95% CI
  [+0.84, +4.26]) while doubling the context and leaving the 0.5 pass rate
  flat. The allocation path is live on BEAM, not inert.
* **Not licensed:** shipping the knob on this evidence (below the 3pp floor),
  any per-category claim (n=38), any "BEAM accuracy" number, any cross-system
  comparison, and any reuse of this slice.
* **Implication for the programme:** the next BEAM question is not "more
  candidates" but "what makes a partial answer complete" — the reader-side
  composition question, where the abstention and contradiction inertness sits.
  That needs a *different* clean slice or a new corpus, not another run here.
