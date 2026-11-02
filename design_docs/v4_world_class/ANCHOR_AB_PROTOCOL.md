# Temporal anchor A/B — protocol

**Status:** complete — **H1 refuted; both treatments rejected; default stays `off`.**
**Owner:** V4 measurement log, pillar 1 (accuracy per token) + pillar 2 (cat-2 reader cliff).
**Harness:** `scripts/benchmarks/anchor_ab.py`, `--anchor-mode` on
`scripts/benchmarks/eval_locomo_full.py`; resolver in
`src/artificial_memory/temporal/anchor_injection.py`.

---

## 1. The measured gap this targets

From the v0.3.0 three-layer decomposition (README, `RESULTS_REGISTRY.md`):

| slice | oracle recall | reader on hits | end-to-end |
|---|---:|---:|---:|
| LoCoMo cat 2 (temporal), n=321 | 81.62% | **56.87%** | 50.16% |

The evidence is retrieved. The reader then loses 25 points on it. That is the
largest single cliff in the published decomposition, and it is the cheapest to
attack because the intervention needs no model.

## 2. Hypothesis

**H1.** A 7B reader fails cat-2 questions because it must perform calendar
arithmetic on relative expressions ("yesterday", "two weeks ago") against a
session timestamp that appears elsewhere in the context. Resolving that
arithmetic deterministically and writing the absolute date next to the phrase
raises accuracy on questions whose gold answer is a date.

**H0.** The reader's failure is not arithmetic. Then removing the arithmetic
changes nothing, and the cat-2 loss must be sought in evidence selection,
ordering, or attribution instead.

The repo already contains a direct observation supporting H1:
`eval_locomo_full.resolve_relative_dates` documents that the 7B reader echoed
"yesterday" / "last week" on 11 of 93 failures in a 150-question sample.

## 3. Treatments (three arms, same questions, same reader)

| arm | change | what it isolates |
|---|---|---|
| `off` | none — the prompt that produced every stored number | baseline |
| `header` | a `=== TEMPORAL ANCHOR ===` block listing session dates, plus an instruction to resolve relative expressions | *instruction* to the reader |
| `inline` | the resolved absolute date appended after each relative phrase in the evidence (`... I went yesterday (7 May 2023).`) | *removing the computation* |

`header` exists so that an effect in `inline` cannot be credited to "the reader
was told more". If both move equally, the mechanism is instruction; if only
`inline` moves, the mechanism is the arithmetic.

## 4. Pre-registered analysis

- **Population:** LoCoMo category 2, round-robin across conversations,
  **conv-48 excluded by construction** (strict clean holdout).
- **Primary metric:** the harness's `is_correct` (unchanged scorer), paired by
  question id.
- **Statistics:** McNemar exact test + bootstrap 95% CI of the paired
  difference (`compiler/eval/stat_test.py`, seed 42, 10,000 resamples).
- **Primary subgroup:** questions whose gold is a date expression. The
  treatment cannot act anywhere else.
- **Regression guard:** questions whose gold is *not* a date. The archived
  explicit-date rejection (`experiments/REJECTED_explicit_date_branch.md`,
  net −30) failed precisely by firing on those.

### Decision rule (declared before the n=24 run)

A treatment is **promoted** only if, on the date-gold subgroup, the paired-diff
95% CI excludes 0 **and** McNemar is significant at α=0.05, **and** the
regression guard shows no significant loss. Anything else is recorded as a lead
in §7 and stays off by default.

The default stays `--anchor-mode off` regardless of the outcome until a
promotion passes that rule.

## 5. Confounds found in the pilot (n=6, disclosed)

1. **Annotation format leaked into answers.** The first implementation wrote ISO
   dates (`2023-05-07`). The reader then answered `2019-01-21` where the gold was
   `2019`, and `2023-05-07` where the gold was `7 May 2023` — both still scored
   correct, but the format change is a confound unrelated to H1. The resolver now
   renders dates in the corpus's own style (`7 May 2023`). This is a format
   alignment, **not** a capability gain, and it was made after seeing 6 cases.
2. **`header` was completely inert** in the pilot: all 6 predictions were
   byte-identical across `off` and `header`. Consistent with H1 (telling a 7B
   reader to do arithmetic does not make it do arithmetic), but n=6 proves
   nothing.
3. **The pilot's own numbers are not results.** 3/6 on every arm.

## 6. Reproduction

```bash
# zero-LLM plumbing check: does the treatment change the prompt at all?
python scripts/benchmarks/anchor_ab.py --n 12 --dry-run

# the experiment (needs a local Ollama with qwen2.5:7b-instruct)
python scripts/benchmarks/anchor_ab.py --n 24

# re-render the report from finished artifacts, no model calls
python scripts/benchmarks/anchor_ab.py --reuse benchmark_results/anchor_ab/<stamp>
```

CI covers the deterministic half: `tests/unit/test_anchor_injection.py`
(arithmetic, abstention, byte-identical default prompt) and
`tests/unit/test_anchor_ab_report.py` (paired alignment, subgroups, the
"not significant is not a win" rule).

## 7. Result

**Run:** `benchmark_results/anchor_ab/20261101_223935` (24 category-2 questions,
conv-48 excluded, `qwen2.5:7b-instruct`, 172 s).

### 7.1 Headline

| arm | correct | accuracy | diff vs `off` (95% CI) | McNemar |
|---|---:|---:|---|---|
| `off` | 17/24 | 70.8% | — | — |
| `header` | 16/24 | 66.7% | −4.2pt [−12.5, +0.0] | b=1 c=0, p=1.000 |
| `inline` | 12/24 | 50.0% | **−20.8pt [−37.5, −4.2]** | b=5 c=0, p=0.0625 |

**H1 is refuted. Both treatments are rejected; the default stays `off`.**

### 7.2 The mechanism, and it is not arithmetic

Decomposing the 24 questions by the *shape* of the gold answer (the same
classifier the harness reports, `anchor_ab._gold_shape`):

| gold shape | n | `off` | `header` | `inline` |
|---|---:|---:|---:|---:|
| interval construction ("the week before 21 January 2022") | 8 | 6/8 | 5/8 | **1/8** |
| absolute date ("7 May 2023", "2019") | 12 | 9/12 | 9/12 | 9/12 |
| not a date at all ("her mother", "painting") | 4 | 2/4 | 2/4 | 2/4 |

**Every one of the five breaks is an interval-gold question. Not a single
absolute-date question changed verdict, and no non-date question moved either.**
Removing the arithmetic helped nowhere and destroyed the answers that were
already right:

```
lc_conv-42_3  gold 'the week before 21 Janury, 2022'
   off    -> 'the week before 21 January 2022'   correct
   inline -> '14 January 2022'                   wrong (only "2022" overlaps)

lc_conv-41_4  gold 'The week before 1 January 2023'
   off    -> 'the week before 1 January 2023'    correct
   inline -> '25 December 2022'                  wrong
```

The reader was never failing at arithmetic on these questions. It was
reproducing the construction the gold answer is written in, and the resolution
step replaced that construction — the exact tokens the F1 scorer matches on —
with a bare date.

Two details worth keeping:

- `header` is **not** perfectly inert either. At n=24 it broke `lc_conv-41_4`
  (answered `3 January 2023`), the only interval case where instruction alone
  displaced the construction. The n=6 pilot's "header changes nothing" did not
  hold, which is why the pilot was not a result.
- The four `off`-interval misses were not arithmetic failures either:
  `lc_conv-50_0` answered `not mentioned` to a gold of `between 26 March and
  20 April 2023`, and `lc_conv-44_4` answered `not mentioned` to `The week of
  April 3rd to 9th`. The remaining interval gap is *evidence selection*, not
  calendar arithmetic — the opposite of H1.

### 7.3 This reproduces an archived rejection at a different intervention point

`design_docs/re_engineering_sprint/experiments/REJECTED_explicit_date_branch.md`
records the same failure from inside the deterministic engine: **FIXED 3 /
BROKE 33, net −30 on 987 questions**, with "the 33 BROKE are overwhelmingly
relative-anchor questions (`'The week before 9 June 2023'`, `'The Friday before
14 August 2023'`)". That branch was reverted as a localisation bug.

It is not a localisation bug. The same break happens when the intervention is a
*prompt annotation* rather than engine logic, and it happens for the same
reason: the benchmark's gold answers are interval constructions, so resolving
them is a loss regardless of where the resolver sits.

### 7.4 What this changes about the roadmap

The cat-2 "reader cliff" (81.62% recall → 56.87% reader) is **not** primarily a
calendar-arithmetic deficit in the 7B reader. On this slice the reader answered
17/24 overall, including 6/8 interval questions and 9/12 absolute-date
questions. The published cliff is therefore at least partly an
**answer-contract** effect: the scorer and the gold expect a construction that
the pipeline does not ask the reader to preserve.

That redirects the next experiment away from "make the reader smarter about
dates" and toward "make the answer contract explicit" — e.g. an instruction to
preserve the stated relative construction (`the week before X`) rather than
collapse it to a date, which is the *inverse* of what was tested here.

### 7.5 Statistical honesty

`inline` does not reach α=0.05 on McNemar (p=0.0625). With five discordant
pairs all in one direction, 0.0625 is the smallest two-sided p attainable; six
would be needed. The rejection therefore rests on the direction (5 broken /
0 fixed), a paired CI that excludes zero, a mechanism that predicts the exact
cases that broke, and an independent prior rejection with the same signature —
not on a formal significance claim.

### 7.6 Cost of finding out

72 reader calls, 172 seconds, zero model changes, zero new dependencies. The
resolver is ~250 lines and fully unit-tested. The negative result is cheaper to
carry than the hypothesis was.

