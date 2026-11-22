# M30: can a stricter citation instruction make correct answers traceable?

**Status: pre-registered before the first reader call. Dev measurement, one
reader, not confirmatory, no benchmark claim.**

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
