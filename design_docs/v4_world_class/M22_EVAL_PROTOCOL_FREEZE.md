# M22 evaluation protocol freeze — what a number is allowed to mean

**Status:** protocol **frozen**; the audit that was supposed to open the freeze
found something else first: **no unspent holdout remains in this repository.**
All three declared splits are `spent` at 100% coverage, and both underlying
datasets are `spent` at 100% of their questions. This document therefore records
a relabelling and a contract, not a benchmark number.
**Builds on:** M10 (the 553-question split), §3.3 (the denominator has two
definitions), §7 guard 1 (the 553 rule), M21 (measure before changing).
**Out of scope:** any mechanism, any prompt, any knob, any new dataset. M22
changes what a future number is allowed to claim, nothing else.

---

## 1. The claim that had to be checked first

Every design document written since M10 says some version of:

```
unused holdout questions : 553
fixed in M10 before any measurement
```

If that were true, 553 questions would be sitting there, untouched, ready to
settle one question cleanly. Before freezing a protocol that spends them, the
claim has to be checkable rather than remembered. It is not true.

The repository contains three things called "holdout", and they are not the same
thing:

| # | definition | n | file | scope |
|---|---|---:|---|---|
| 1 | M10 conversation split, convs 26/30/41/42/44/48 | 553 | `benchmark_results/evidence_audit/v4_holdout_split.json` | **all** categories |
| 2 | tiered split, conv-42 + conv-48 | 390 | `benchmark_config/holdout.yaml` | categories 1-4 only |
| 3 | stratified half of LongMemEval-S | 250 | `benchmark_results/splits/lme_holdout_qids.json` | all types |

Definitions 1 and 2 **conflict**: `holdout.yaml` lists conv-26/30/41/44 as
*development*, while definition 1 calls those same conversations holdout. Both
were written down in good faith at different times. Only one of them can be the
program's holdout, and the number in a report depends on which one is meant: the
two splits share 390 questions, so the same run yields one "holdout accuracy"
over 553 ids and a different one over 390 ids, with nothing in the report saying
which.

## 2. The audit (machine-checkable, not remembered)

`scripts/benchmarks/verify_eval_seal.py --audit` walks every `*.json` under
`benchmark_results/`, collects records that carry a split id under either id
scheme, and separates two things that had been conflated:

* **referenced** — an artifact mentions the question (audits, manifests, atlases);
* **scored** — an artifact carries `prediction` / `predicted_answer` / `is_correct`.

Vocabulary, declared before the first run: `clean` (no artifact mentions an id),
`referenced` (mentioned, never scored), `spent` (at least one id has a prediction
or a correctness flag). `spent` makes no claim about *intent*: a full-set run
that predates the split still leaves per-question correctness in the repository,
and that is exposure.

| split | n | verdict | qids scored | coverage | earliest scored run |
|---|---:|---|---:|---:|---|
| `locomo_m10_553` | 553 | **spent** | 553 | 100% | `locomo_full_20261010_115839.json` (207 of 304 scoring files undated) |
| `locomo_config_390` | 390 | **spent** | 390 | 100% | `locomo_full_20261010_115839.json` |
| `lme_250` | 250 | **spent** | 250 | 100% | **none — all 27 scoring files are undated** (e.g. `pipeline_v4/lme_dev250_v4_R7_holdout.json`) |

And the reason the splits could not be saved by re-cutting them:

| dataset | questions | scored | coverage |
|---|---:|---:|---:|
| `datasets/external/locomo10.json` | 1986 | 1986 | **100%** |
| `datasets/external/longmemeval_s_cleaned.json` | 500 | 500 | **100%** |

203 result files reference at least one of the 553. Eleven `locomo_full_*` runs
score all 1986 questions each. The earliest dated one is stamped
**2026-10-10 11:58:39**; the 553 split was committed **2026-10-15**. Exposure
predates the declaration by five days, which is exactly the failure mode a
"declared before measurement" rule is meant to prevent, and it is not visible
from the split file alone.

**The dates are incomplete and that is recorded, not smoothed.** 207 of the 304
files that score a 553 id carry no `run_stamp` and no dated filename, and all 27
LME scoring files are undated. The earliest *dated* run is therefore a lower
bound on how long the slice has been exposed, not an upper bound. This is why
clause 4.5 makes `run_stamp` mandatory for future runs.

**The 553 qids do resolve cleanly** (0 unresolved): category mix 46 / 39 / 3 /
307 / 158 for categories 1-5. The split is well-formed. It is simply no longer
untouched.

**Positional ids are a second hazard.** `lc_conv-26_100` means "conv-26, `qa[100]`".
Editing one conversation's question list re-points every id after it, silently.
The seal therefore stores `dataset_sha256` alongside `ids_sha256`; `--check`
fails if either drifts.

```
$ python scripts/benchmarks/verify_eval_seal.py --check
seal intact
```

## 3. What follows

1. **No confirmatory claim can be made on LoCoMo or LongMemEval.** Not "the
   holdout is small" — there is no holdout. Any future LoCoMo/LME number is a
   *development* number, however it is sliced.
2. **Existing numbers are relabelled.** The program's reference points
   (LoCoMo full 48.7%, dev-250 88.0%, holdout-250 75.2%) are all
   exposed-set measurements. They remain useful as baselines; they are not
   evidence that a mechanism generalises.
3. **Per-category claims were never powered anyway.** At n=20 per category,
   single-run category noise is ~45pp (measured in M17.1, §4.37). In the 553 slice
   the position is better but still not sufficient:

   | slice | n | smallest detectable net gain (20% discordance) |
   |---|---:|---:|
   | all 553 | 553 | 5.3pp |
   | cats 1-4 | 390 | 6.3pp |
   | cat 4 | 307 | 7.2pp |
   | cat 5 | 158 | 10.0pp |
   | cat 1 | 46 | 18.5pp |
   | cat 2 | 39 | 20.1pp |
   | cat 3 | 3 | 72.3pp |

   So "cat 3 improved" is not a matter of discipline; it is arithmetically
   unsupportable on this slice at any effect size the reader can produce.
4. **§7 guard 1 changes meaning.** It said "do not spend the 553". It now says
   "the 553 are spent; do not cite them as holdout".

## 4. The frozen contract

A run may call itself **confirmatory** only if all twelve hold. They are written
as preconditions, not as advice, because each one has been violated at least
once in this program's history.

**4.1 Seal first.** The slice has a `clean` verdict in
`benchmark_config/eval_seal.json`, `n >= mcnemar_n_required(...)`, and its
`ids_sha256` + `dataset_sha256` are committed before the first call.

**4.2 Two arms, one knob.** `control` = every runtime flag off
(`relevance_first_current`, `_binding`, `_bridge`, `conflict_surfacing`,
`temporal_window`, `answer_composition`, `synthesis_memory`) — that is the
product. `treatment` = exactly one of them on. Two knobs at once is two
experiments, not one.

**4.3 Context identity is checked, not assumed.** If the knob does not change
the context, per-question context hashes must be identical across arms. If it
does change the context, the run owes the full nine-category collateral pass
(§4.40: a mechanism that touches every context cannot be judged on one
category) before any claim.

**4.4 The reader is frozen.** `qwen2.5:7b-instruct`, temperature 0, seed 42, and
the signature `answer(self, question_text, context)`. Benchmark knobs are
attributes (`max_tokens`, `stop`, `instruction`), never parameters: a parameter
would widen the leak boundary every caller can reach. Instructions must be
generic; no clause may name a category, a question shape, or a dataset.

**4.5 The artifact is self-describing.** `run_stamp`, `code_revision`, `run_salt`,
`scorer`, `split`, `n`, and the seal hash it was run against. A run that cannot
be dated is treated as undated, and an undated artifact can never be an
"earliest" anything (the auditor counts them separately for this reason).

**4.6 One scorer, named.** `eval_locomo_full.score` + `is_list_gold`
(`audit_strict_grade`), or `matcher-v2`; the string goes in the artifact. A
refusal is wrong unless the metric *is* refusal recall, in which case it is
right. Never both.

**4.7 One denominator, named.** "553, all categories" and "390, cats 1-4" are
different experiments. The seal names which; the report repeats it verbatim.

**4.8 The statistic is paired and within-run.** McNemar on per-question
correctness: report `b` (control right, treatment wrong), `c` (treatment right,
control wrong), the exact p, and the delta. A cross-run, unpaired comparison is
not evidence, however large the gap.

**4.9 Repeats.** Category-level claims need **>= 3 repeats** and the spread
reported. Overall claims may use one run *only* if a repeat is byte-identical;
otherwise 3 repeats, and the run is reported as a range.

**4.10 Gates are pre-registered and committed.** Numeric, in the repo, before the
run. A threshold chosen after seeing the outcome may be reported *alongside*;
it can never replace the pre-registered one.

**4.11 Stop the line at -15pp** overall against control, mid-run if the harness
supports it. A mechanism that costs 15 points to help one category is not a
trade to finish measuring.

**4.12 One shot per slice.** After the confirmatory run the slice is spent,
whatever the result, and it is recorded as spent in the audit artifact. A rerun
after a fix is a new experiment on an exposed slice and must say so.

**Crash policy.** A crashed run is not a result. Resuming from a checkpoint is
allowed only if the checkpoint is stamped; a resumed run reports how many
questions came from the checkpoint and is labelled *partial*.

**Leak policy.** The auditor runs before the run (`clean` required) and after it.
After a confirmatory run the verdict is expected to be `spent` — that is what a
run does. What must *not* change is `n`, `ids_sha256` or `dataset_sha256`; if any
of them changes, the split being reported is not the split that was sealed.

`--check` enforces exactly that: the three identity fields must match byte for
byte, and the verdict is compared only by *rank* (`clean < referenced < spent`).
So `clean -> referenced -> spent` passes (a manifest, then a run), while
`spent -> clean` fails — moving toward clean means the exposure record was lost
(deleted artifacts, rewritten ids), and the slice would look reusable when it is
not. M23 is the first change to need this: it is the first commit that seals a
slice while it is still `clean`.

## 5. Reporting template

Any confirmatory report is one block, in this order, and nothing else:

```
claim:        <one sentence, one knob, one direction>
slice:        <name> n=<n> cats=<1-5|1-4> seal=<ids_sha256[:12]>/<dataset_sha256[:12]>
arms:         control=<flags> treatment=<flag> context_hashes=<identical|differ>
reader:       qwen2.5:7b-instruct | T=0 seed=42 | scorer=<matcher string>
paired:       b=<n> c=<n> delta=<+x.x>pp p=<value> (McNemar, exact)
repeats:      <k> runs | spread=<x.x>pp | byte_identical=<yes|no|n/a>
gates:        pre-registered=<value> met=<yes|no> | post-hoc=<value or none>
collateral:   <per-category deltas or "not claimed (underpowered)">
```

## 6. What a future confirmatory run needs

Not a bigger slice of the same data — that data is exhausted at the question
level. It needs a dataset with **no local scored record**, plus a seal entry for
it. The auditor already models the check; only `build_datasets`/`build_specs`
need the new file.

Candidates in the repository, and their honest status:

| candidate | status |
|---|---|
| LoCoMo (1986) | **spent**, 100% |
| LongMemEval-S (500) | **spent**, 100% |
| PersonaMem-v2 | only `personamem_32k_first50.csv` is scored, under the *upstream raw-context protocol*, and the scorecard states it is not an Apex measurement. Unexposed for the pipeline, but it is a multiple-choice persona protocol with no adapter — a new mechanism, not a new slice. |
| BEAM | **audited in M23, spent in M24**: 48/2000 (2.4%) scored before the audit, all in conversation 1; the five artifacts are invalid as evidence (gold `source_chat_ids` injection, per-category prompts carrying conv-1 answers, abstention predictions rewritten before scoring, unqualified ids). `beam_100k_conv2_20` (380 questions, conv 2-20) was sealed `clean`, then spent exactly once by the rebuilt harness: **+2.57pp** rubric coverage (CI [+0.84, +4.26]), below the pre-registered 3pp floor, no pass/fail movement (McNemar 10 vs 16), at 2.12x context. The slice is now `spent`; there is no clean slice in the repository. |
| any new dataset | requires `dataset_sha256` + `ids_sha256` in the seal before first use |

The size the slice must reach, for a target net gain at a given discordance
(`n = (z_.975 + z_.8)^2 * omega / delta^2`, run `--power p10 p01`):

| target net gain | discordance `p10 + p01` | p10 / p01 | n required |
|---|---:|---|---:|
| +3pp | 5% | .04 / .01 | 437 |
| +5pp | 10% | .075 / .025 | 314 |
| +8pp | 20% | .14 / .06 | 246 |
| +5pp | 20% | .125 / .075 | 628 |
| +10pp | 20% | .15 / .05 | 157 |

A 250-question slice can carry a +8pp claim at 20% discordance (246 required).
It cannot carry a +5pp claim at that discordance (628), and no slice in this
repository can carry a per-category claim smaller than the table in §3.

## 7. What M22 measured, and what it did not

**Measured:** the three splits' `n`, id hashes, dataset hashes and verdicts, and
the exposure fraction of both datasets (100% / 100%). Reproducible:

```
python scripts/benchmarks/verify_eval_seal.py --audit   # writes the audit artifact
python scripts/benchmarks/verify_eval_seal.py --check   # "seal intact"
python scripts/benchmarks/verify_eval_seal.py --power 0.15 0.05   # 157
python scripts/benchmarks/verify_eval_seal.py --detect 46 0.20    # 18.5pp
```

**Not measured:** any reader call. M22 spends zero model calls and zero
questions. That is deliberate: a protocol freeze that needs a measurement to
justify itself is not a freeze.

**Open questions.**

0. Is there a dataset in this repository whose *pipeline* artefacts are empty?
   The auditor answers this for LoCoMo and LME; it must be extended before any
   other dataset is called clean.
1. Which of the two LoCoMo split definitions is the historical one? Both are now
   spent, so it is archaeology, but a future document should not be able to cite
   either as "the" holdout without the seal.
2. Should `benchmark_config/holdout.yaml` be deleted or annotated? Deleting it
   loses the record of the tiered split; annotating it is one line and keeps the
   conflict visible. (It has since been annotated with a spent banner; the
   question of deleting it is left open.)

## 8. Files

| file | role |
|---|---|
| `scripts/benchmarks/verify_eval_seal.py` | auditor (`--audit`), seal writer (`--write-seal`), drift check (`--check`), power (`--power`, `--detect`) |
| `benchmark_config/eval_seal.json` | the seal: `n`, `ids_sha256`, `dataset_sha256`, `verdict` per split |
| `benchmark_results/am_current/holdout_audit.json` | the full audit: per-split and per-dataset exposure, earliest scored run |
| `tests/unit/test_eval_seal.py` | 66 unit tests at M22 (96 after M23 added the BEAM cases), no model, no real data (some of them recheck the checked-in seal against the checked-in split/dataset hashes, so a dataset edit fails the suite) |

Artifacts are checked in with the code: a dataset or split edit fails
`TestRepositorySeal` in the unit suite (seconds) and shows up as `DRIFT` from
`--check` (minutes, additionally re-scans `benchmark_results/**`).
