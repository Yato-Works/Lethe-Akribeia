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

*(written after the run)*
