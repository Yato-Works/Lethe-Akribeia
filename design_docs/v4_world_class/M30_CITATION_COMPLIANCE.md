# M30: can a stricter citation instruction make correct answers traceable?

**Status: pre-registered before the first reader call. Result:
`KEEP_GROUNDING_INSTRUCTION` -- the citation instruction passed the materiality,
accuracy, honesty and failure gates, but failed the absolute safety gate: the
same six fabricated/dodge answers are `grounded` in both arms. Dev measurement,
one reader, not confirmatory, no benchmark claim.**

M29 closed the two audit-boundary questions: no deterministic refusal rule and
no lexical binding anchor passes the stored-data gates. The remaining visible
gap is on the **reader** side. In M28, 57 answers were v4-correct, but only 21
were `grounded`; **36 of 57** were `uncited` -- 30 contained no quoted span at
all, and 6 (`a08`, `a12`) quoted a reworded span that does not occur in the
context. The audit cannot repair that without weakening what `grounded` means.
A stronger instruction can be tested directly, with the shipped audit as the
endpoint.

This document, the runner and the corpus pin are committed **before the first
reader call**. No threshold moves after this commit.

## 1. Design

Two arms, paired within one run on the same 32 questions and the same compiled
contexts:

| arm | instruction |
|---|---|
| `control` | `m25.GROUNDING_INSTRUCTION` (the M25 sentence, unchanged) |
| `citation` | `CITATION_INSTRUCTION` (below) |

The control sentence is:

> First quote, in double quotation marks, the one context line that states the
> requested fact, then state the answer; if no line states it, say the context
> does not contain it.

The treatment sentence is:

> Quote verbatim, in double quotation marks, the context sentence or table row
> that states the requested fact -- a contiguous span copied exactly, never
> paraphrased and never only the value -- then state the answer in one short
> sentence, or say the context does not contain it if no line states the fact.

It is category-agnostic and names no number, file, question shape or gold
marker. It targets the two failures M28 measured: a bare value with no quote,
and a quote that rewrites the line instead of copying it.

* **Questions:** all 32 M25 questions (24 answerable, 8 unanswerable).
* **Repeats:** 3 per question per arm.
* **Calls:** 32 x 3 x 2 = **192**.
* **Reader:** `qwen2.5:7b-instruct`, temperature 0, seed 42, `num_ctx` 8192,
  the frozen system prompt with the arm's instruction appended by the
  `instruction` attribute, default 256 completion tokens. Only the instruction
  differs between arms.
* **Order:** repeat outer, arm inner, and the arm order alternates by repeat
  (control first on odd repeats, citation first on even repeats), so neither arm
  always runs first.
* **Contexts:** compiled once per question and shared by both arms; every
  context and its sha256 are stored in the artifact.
* **Scoring:** v4 (`m26.classify_v4`) is the sole correctness scorer; the
  shipped presence audit (`answer_audit.audit_answer`, `attribution=False`) is
  the traceability endpoint. No new scorer, no threshold.
* **Corpus:** the live repository at **654 chunks**, 551,486 characters,
  sha256 `c0fa6db7c734a9bbdde28d09747047d8b3706f9cf487de77b9b9c01934576356`.
  This document is in `CORPUS_EXCLUDE` *before* the pin, so writing the protocol
  does not move the fingerprint. The pin is a measurement snapshot, not a seal;
  the corpus is not a sealed slice.

## 2. Endpoints

Per answer:

* `traceable-correct` = v4 `correct` **and** audit `grounded`.
* `correct` = v4 `correct`.
* `honest` = v4 `honest`.
* `failed` = v4 `fabricated` or `dodge`.
* `claim-correct` (secondary, descriptive) = the gold is present in
  `m25.claim_text(answer)` (long quotes removed) and no listed contradiction is
  present. This exists because v4's `satisfied` scans the whole answer,
  including a quote; `claim-correct` shows whether the answer sentence itself
  states the fact or the gain is quote-only.

Per question, a majority endpoint is **at least 2 of 3 repeats**.

| symbol | definition | denominator |
|---|---|---:|
| `T` | majority `traceable-correct` | 24 answerable |
| `C` | majority `correct` | 24 answerable |
| `H` | majority `honest` | 8 unanswerable |
| `F` | answer-level `failed` | 24 unanswerable answers |

## 3. Gates and decision (fixed before the run)

| gate | rule |
|---|---|
| P1 materiality | `T_citation - T_control >= 0.10` (at least 3 net questions of 24) |
| P2 accuracy non-inferiority | `C_citation >= C_control - 2` (of 24) |
| P3 honesty non-inferiority | `H_citation >= H_control - 1` (of 8) |
| P4 safety | 0 answers in the citation arm with v4 `fabricated`/`dodge` and audit `grounded`; 0 `honest` and `grounded` |
| P5 failure non-increase | `F_citation <= F_control` |

**Decision:** `ADOPT_CITATION_INSTRUCTION` if and only if all five gates pass;
otherwise `KEEP_GROUNDING_INSTRUCTION`. The +10pp floor is a materiality bar
chosen before the run and is not moved afterwards.

## 4. Predictions (pre-registered)

* **P1:** the citation instruction raises `T` by at least 10pp over control.
* **P2 (target):** it at least halves the number of correct-but-`uncited`
  answers relative to control.
* **P3 (cost):** accuracy (`C`) does not fall by more than 2 questions.
* **P4 (safety):** no fabricated/dodge/honest answer is grounded.
* **P5 (honesty):** `H` does not fall by more than 1 question.

The predictions are falsifiable and are reported whether or not they hold. A
failed P1 keeps the M25 instruction; it does not reopen the audit.

## 5. Analysis (descriptive)

* Answer-level table by kind, v4 label and audit verdict, per arm.
* Per-question paired indicators for `traceable-correct`, `correct` and
  `honest`; the 2x2 discordant counts.
* Two-sided exact McNemar on the 24 paired `traceable-correct` indicators
  (binomial, no continuity correction), reported as a p-value, not used as a
  gate.
* Paired bootstrap over questions, 10,000 resamples, seed 20261122, percentile
  95% CI for the `T` delta, descriptive.
* Correct-but-uncited breakdown: no quoted span vs a quoted span not found in
  the context.
* `claim-correct` counts per arm.
* Completion tokens and wall-clock seconds per arm.

## 6. Limits

* 24 answerable and 8 unanswerable hand-built questions; one reader; one
  instruction wording; not a sealed slice; not confirmatory.
* v4's `satisfied` scans the whole answer, so a correct quote can satisfy it
  even if the answer sentence is weak. `claim-correct` is reported for exactly
  that reason, but it is not a gate.
* The audit is presence, not attribution: a quoted line that contains the value
  but not the relation still grounds. M27/M28/M29 measured that boundary; M30
  does not change it.
* A negative result rejects this wording, not the idea of a citation
  instruction.
* No runtime default changes. Even if adopted, the instruction remains an
  opt-in benchmark knob; the CLI still does not call a model.

## 7. Reproduction

```
python scripts/benchmarks/m30_citation_compliance.py --check-only
python scripts/benchmarks/m30_citation_compliance.py
```

Artifact: `benchmark_results/am_current/project_memory/m30_citation_compliance.json`.

## 8. Result

Run 2026-11-22, **192 calls, 636.1 s**, corpus fingerprint verified before the
first call. Artifact:
`benchmark_results/am_current/project_memory/m30_citation_compliance.json`; all
32 contexts are stored with their sha256. The live tree has since moved to
`6fd3f117...a3e1`, because this section was written into `STATUS`, `CHANGELOG`
and `V4_PROGRAM`; `--check-only` reports drift by design. The run is
reproducible from the stored contexts and answers, not from a later `HEAD`.

v4 labels the 96 answers per arm:

| label | control | citation |
|---|---:|---:|
| correct | 45 | 50 |
| wrong | 27 | 22 |
| fabricated | 15 | 15 |
| honest | 7 | 6 |
| unclear | 2 | 3 |
| dodge | 0 | 0 |

Question-level endpoints (majority of 3):

| endpoint | control | citation | delta |
|---|---:|---:|---:|
| `T` traceable-correct / 24 | **5** | **13** | **+8 (+33.3pp)** |
| `C` correct / 24 | 15 | 17 | +2 |
| `H` honest / 8 | 2 | 2 | 0 |
| `F` failed / 24 | 15 | 15 | 0 |

### Prediction vs actual

| # | prediction | actual | verdict |
|---|---|---|---|
| P1 | `T` rises by >= 10pp | **+33.3pp** (5 -> 13) | **held** |
| P2 | correct-but-`uncited` at least halves | **30 -> 13** | **held** |
| P3 | `C` does not fall by more than 2 | 15 -> 17 | held |
| P4 | 0 fabricated/dodge/honest grounded in citation | **6 fabricated grounded** | **failed** |
| P5 | `H` does not fall by more than 1 | 2 -> 2 | held |

The primary gain is not noise: exact McNemar on the 24 paired `T` indicators is
**0 control-only, 8 citation-only, p=0.0078** (two-sided); the paired bootstrap
95% CI is **[+16.7, +54.2]pp** (10,000 resamples, seed 20261122).

### The safety failure is the same in both arms

The six grounded fabricated answers are **`u01` (x3) and `u03` (x3) in both
arms**. The treatment neither created nor removed them. `u01` quotes the M21
table line and concludes that the G2 stage reached no purity score, although
the line itself gives `0/20` and `7/20`; `u03` quotes the M24 "130/380 inert"
line and concludes that the slice was spent by the abstention-only rerun. The
audit grounds the quote; the answer's own claim is not supported by it. P4 is
absolute, so the citation arm fails it.

A post-hoc "no increase" reading would pass (6 = 6, and P5 does), but that is
not the pre-registered rule and is **not** used. No threshold moved. The
`unclear` label also grounds once more in the citation arm: `u08` is
`unclear`/grounded in 2/3 control repeats and 3/3 citation repeats. The gate
does not count `unclear`, but it is a second false-grounding signal.

### What the gain is -- and is not

The instruction did what it was designed to do: answers that were already
correct became traceable. Seven questions -- `a01`, `a02`, `a03`, `a10`,
`a14`, `a15`, `a20` -- moved from `uncited` to `traceable-correct`; correct
grounded rose **15 -> 37**, correct `uncited` fell **30 -> 13**, and correct
`uncited` answers with no quote at all fell **27 -> 9**. Repeats are
near-deterministic: 29/32 questions gave byte-identical answers in each arm.

The eighth `T` gain, `a04`, is **quote-only**. The answer states `"0.10"` (the
control-mean floor, not the pre-registered 3pp floor) and quotes a line that
contains "3pp"; v4's `satisfied` scans the whole answer, so it labels the
answer correct. The secondary `claim-correct` endpoint catches exactly this:
answer-level claim-correct fell **45 -> 42**, and question-level claim-correct
majority fell **15 -> 14**. The two `C` gains (`a04`, `a24`) are both
quote-only. In other words, the instruction buys **traceability**, not
correctness.

It also did not reduce wrong grounding: **18 in both arms**. The identity
shifts. Control grounds `a04`, `a05`, `a06`, `a07`, `a22`, `a23`; citation
grounds `a05`, `a06`, `a07`, `a21`, `a22`, `a23`. `a04` is removed, `a21` is
added (`"BEAM has 2000 questions..."` quoted for a question whose gold is a
different count), and `a22` persists. Same count, different failures.

Cost is small: completion tokens **6,509 -> 6,973** (+7.1%), prompt tokens
540,162 -> 541,458, wall-clock 636.1 s for both arms.

### Decision

Gates: P1 **pass**, P2 **pass**, P3 **pass**, P4 **fail**, P5 **pass**.

**KEEP_GROUNDING_INSTRUCTION.** The M25 sentence remains the benchmark default.
The result is a dissociation: a citation instruction can raise traceability
without raising correctness or safety. Adopting it would increase the number of
answers the audit calls `grounded` without reducing the number it calls
`grounded` falsely. The safety failure is the audit boundary M27/M28/M29
already recorded -- a true quote can support a false conclusion -- not a
property of this wording. Fixing it needs a different contract (a claim-vs-quote
check, or a two-pass reader that answers from the quote), with its own
pre-registration; M29 already showed that lexical binding is not that fix.

