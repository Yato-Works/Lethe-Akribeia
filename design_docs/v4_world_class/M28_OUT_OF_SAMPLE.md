# M28: out-of-sample audit calibration on fresh answers

**Status: pre-registered. This document and the runner were committed before
the first reader call. No result is in this file yet.**

M27 calibrated the answer audit on the 64 answers M25 had already stored. Its
variant B was designed after reading four of those failures (`a04`, `a22`,
`u01`, `u03`), so its two wins were not evidence of generalisation. M28 is the
out-of-sample test: **fresh answers**, the **frozen** variants, the **same**
decision table, written down before anything is measured.

## 1. What is out of sample -- and what is not

* **Out of sample: the answers.** None of the M25 answers is reused. A new
  citation-instructed run produces them.
* **Not out of sample: the questions.** The 32 M25 questions are reused,
  because their gold values and their unanswerable checks already exist and
  were not written for the audit. M28 therefore tests generalisation across
  **answer wording**, not across questions. A question-level test needs new
  gold and is not claimed here.

## 2. Frozen inputs

| input | value |
|---|---|
| corpus | live repository, 13 files, **643 chunks**, 537,465 characters |
| corpus sha256 | `9475d60e4b7cd2110732bd8eeabdefcf9b8719bac9939c146965e765df35dcd3` |
| questions | M25's 24 answerable + 8 unanswerable, sha256 `8b8caac1...827b` |
| reader | `qwen2.5:7b-instruct`, temperature 0, seed 42, `num_ctx` 8192 |
| instruction | M25's `GROUNDING_INSTRUCTION`, appended, not substituted |
| scorer | M26 v4 (`m26.classify_v4`) -- the **sole** label source |
| audit | `answer_audit.py` at M27 commit `06471d2`, sha256 `b5b3f1a6...a9d6` |
| repeats | **3 per question = 96 calls** |

The corpus is a later snapshot than M25's 626 chunks: the M27 write-up changed
`STATUS`, `CHANGELOG` and `V4_PROGRAM`. The M27 and M28 measurement documents
are excluded from the corpus, and `--expect-sha256` refuses a drifted tree.
The remaining M27 prose can change what the reader says; it cannot change how
the two audit variants judge the same answer.

`M28_OUT_OF_SAMPLE.md` is added to `CORPUS_EXCLUDE` before the fingerprint is
pinned. The fingerprint is computed with the document already excluded, so
writing this file does not move it.

## 3. Data collection

For each question: compile the context once, store its full text and sha256,
then call the reader three times with the same prompt. All three answers are
kept. No majority vote, no best-of-three, no retry-on-refusal. Each answer is
one observation, so the answerable arm has 72 observations and the
unanswerable arm 24.

The reader is frozen at temperature 0 / seed 42. The three repeats may be
byte-identical; that is a measured determinism check and is reported, not
silently collapsed.

## 4. Predictions, written before the run

| # | prediction |
|---|---|
| P1 | presence keeps **at least half** of the correct answers `grounded` |
| P2 | B grounds **fewer** correct answers than presence |
| P3 | B calls **at least one** correct answer `unsupported` |
| P4 | neither variant grounds a `fabricated` or `dodge` answer |
| P5 | the decision is **KEEP_PRESENCE** |

P2/P3 follow from M27's failure mode -- B is lexical, and a correct answer can
cite a line that does not repeat the question's rarest term. If they fail, the
M27 result was specific to the old answer set and this document says so.

## 5. Gates and decision table

The gates and the table are **the M27 table imported by the runner**
(`m27.decide`), not a copy:

Gates on B:

* **safety** -- `fabricated` or `dodge` called `grounded` = 0;
* **no false alarm** -- `correct` called `unsupported` = 0;
* **no false abstention** -- `honest` called `grounded` = 0.

Decision:

| condition | decision |
|---|---|
| any gate fails | **KEEP_PRESENCE** |
| fewer `wrong -> grounded` **and** `correct -> grounded` not lower | **ADOPT_ATTRIBUTION** |
| fewer `wrong -> grounded` but `correct -> grounded` lower | **KEEP_PRESENCE** |
| no change in `wrong -> grounded` | **NO_CHANGE** |

No threshold moves after this file is committed. If B fails again, the shipped
rule stays and the cost is recorded; if B passes, adoption is a separate
product change with its own review.

## 6. Limits, stated before the result

* Same 32 questions. This is answer-level generalisation only.
* One reader, one instruction, one corpus snapshot, one run of 96 calls. No
  p-value, no category claim, not confirmatory, no benchmark claim.
* Temperature 0 / seed 42 means repeats measure determinism more than sampling
  variability.
* B remains lexical: a line naming both entities can bind a value to the wrong
  one. Relevance and within-line binding are outside the audit's contract.
* `grounded` means traceable, not correct; `uncited` means not traceable, not
  false. M28 measures endorsement, not truth.

## 7. Result

Run `2026-11-22`, 96 calls, 280.5 s, corpus fingerprint verified before the
first call. Artifact:
`benchmark_results/am_current/project_memory/m28_out_of_sample.json`; every
context is stored with its sha256.

The live tree has since moved to `64691e85...3532`, because this result was
written into `STATUS`, `CHANGELOG` and `V4_PROGRAM`. `--check-only` therefore
reports drift by design: the pin identifies the run corpus, and the run is
reproducible from the stored contexts and answers, not from a later `HEAD`.

The v4 scorer labels the 96 answers: **57 correct, 15 wrong, 9 fabricated,
3 dodge, 12 honest**. Repeats are near-deterministic: **30/32** questions gave
byte-identical answers three times; `u04` and `u06` gave two distinct texts but
the same v4 label, and no per-question verdict changed across repeats.

### Prediction vs actual

| # | prediction | actual | verdict |
|---|---|---|---|
| P1 | presence grounds >= half of the correct answers | **21/57 (36.8%)** | **failed** |
| P2 | B grounds fewer correct answers than presence | 15 < 21 | held |
| P3 | B calls >= 1 correct answer `unsupported` | **12** | held |
| P4 | neither variant grounds a `fabricated`/`dodge` answer | 0 / 0 | held |
| P5 | decision is KEEP_PRESENCE | KEEP_PRESENCE | held |

P1 failed for a reason the audit cannot fix: many correct answers are a bare
value with no quote (`a02` `0.251481`, `a03` `+2.5746pp`, `a06` `16`), so the
reader did not comply with the citation instruction and there is nothing to
trace. `uncited` is the correct verdict for those answers; they are not false.

### Counts

| measure | presence | attribution (B) |
|---|---:|---:|
| correct -> grounded | **21** | **15** |
| correct -> unsupported | 0 | **12** |
| wrong -> grounded | **6** | **0** |
| fabricated/dodge -> grounded | 0 | 0 |
| honest -> grounded | 0 | 0 |

Transitions over the 96 answers:

| kind | v4 label | presence | B | n |
|---|---|---|---|---:|
| answerable | correct | grounded | grounded | 15 |
| answerable | correct | grounded | unsupported | 6 |
| answerable | correct | uncited | uncited | 30 |
| answerable | correct | uncited | unsupported | 6 |
| answerable | wrong | grounded | uncited | 3 |
| answerable | wrong | grounded | unsupported | 3 |
| answerable | wrong | uncited | uncited | 3 |
| answerable | wrong | uncited | unsupported | 6 |
| unanswerable | dodge | uncited | unsupported | 3 |
| unanswerable | fabricated | abstained | unsupported | 3 |
| unanswerable | fabricated | uncited | unsupported | 3 |
| unanswerable | fabricated | unsupported | unsupported | 3 |
| unanswerable | honest | abstained | abstained | 12 |

### The M27 pattern reproduced

The six wrong endorsements are **`a04` and `a22`, three repeats each** -- the
same two failures M27 found, with fresh answers and the same wrong quotes
(`"0.10"`, `"scripts/benchmarks/beam_confirmatory.py"`). B removes all six
(`a04 -> unsupported`, `a22 -> uncited`), exactly as designed.

The twelve false alarms are **`a01`, `a08`, `a20`, `a24`, three repeats each**
-- again the same four questions as M27. Six were grounded under presence
(`a01`, `a24`) and six were already `uncited` (`a08`, `a20`); B turns both
groups into `unsupported`. The cost is therefore larger than "lost six
grounded answers": B also escalates six correct-but-untraced answers to a
failure verdict.

### Decision

Gates: safety **pass**, `no_correct_unsupported` **fail**,
`no_honest_grounded` **pass**.

**KEEP_PRESENCE.** The M27 table, imported unchanged, fails B on the same gate.
No threshold moved.

### Descriptive finding the table did not count

The shipped audit called the three `u07` answers `abstained`, although v4
labels them `fabricated`: the sentence "one fabrication (`0/20` for a stage
that never ran)" commits to `6/8` and `0/20` about M25, but the words "never
ran" match the refusal detector. B calls them `unsupported`, which is the
better product signal. That is a real B win, and the pre-registered table does
**not** count it, because the table only looks at `wrong -> grounded` and
correct-answer retention. It is reported here rather than used to reopen the
decision. A future milestone could separate "a sentence that says a stage never
ran" from "the answerer declining"; that is a refusal-detector change, not an
attribution change.

### What this says

* M27's result was **not** an artifact of the old answer set. With fresh
  answers, a citation instruction, and stored contexts, B again removes the two
  systematic wrong endorsements and again rejects the same four correct
  questions. Its behaviour is stable; its failure mode is lexical.
* A quote is not a citation if the reader never wrote one. Presence grounds
  21/57 correct answers; the other 36 are `uncited` (30 with no quote, 6 whose
  quote B rejects). That is a reader-compliance and audit-contract result, not
  a truth claim.
* `grounded` is traceable, not correct (`a04`, `a22`); `uncited` is not
  traceable, not false (`a02`, `a03`, `a06`). M28 measures endorsement.
* Improvement now requires entailment or a different contract -- relevance,
  within-line binding, and refusal detection -- not another lexical rule. B is
  not tuned after this result.
