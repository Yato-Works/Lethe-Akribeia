# M31: can a two-pass reader make the answer follow its own quote?

**Status: pre-registered before the first reader call. Result:
`KEEP_SINGLE_PASS` -- the two-pass contract removed every grounded failure but
destroyed accuracy (17 -> 6 correct questions), because pass 1 emitted a bare
value instead of a span. Dev measurement, one reader, not confirmatory, no
benchmark claim.**

M30 raised traceability but failed its absolute safety gate: the same six
fabricated answers (`u01`, `u03`, three repeats each) were `grounded` in both
arms, and wrong grounding stayed at 18/18. The audit is not wrong about what it
measures -- a real quote is present -- but the answer's **claim** does not
follow from that quote. M29 already showed that no deterministic lexical rule
fixes this. This milestone changes the **reader contract** instead: quote
first, then answer from the quote alone.

## 0. What was measured before this protocol (zero model calls)

Before choosing a reader contract, one deterministic candidate was measured on
the stored answers. Call it **R1 (value-in-quote)**: if an answer cites at least
one span, every value in its claim (quotes removed) must appear in a cited span.

| set | grounded | R1 violations | correct grounded lost | wrong grounded removed | failed grounded removed |
|---|---:|---:|---:|---:|---:|
| M30 control (96) | 41 | 15 | 9 (`a09`, `a11`, `a16`) | 3 (`a05`) | 3 (`u03`) |
| M30 citation (96) | 64 | 15 | 6 (`a09`, `a11`) | 6 (`a05`, `a23`) | 3 (`u03`) |
| M28 stored (96, out of sample) | 27 | 6 | **6** (`a09`, `a24`) | **0** | **0** |

R1 fails out of sample: it removes no wrong grounding and un-grounds six
correct answers. The reason is visible in the data: `a09` and `a24` cite a short
identifier (`` `beam_100k_conv2_20` ``, `` `20261111_222256` ``) and state
values that come from another line. A citation of an identifier is not a
citation of a value, so R1 punishes correct table-style answers. This is the
same boundary M29 found with lexical binding, reached from the value side.

R1 is recorded here as a **negative result**, not shipped. It is post-hoc and
descriptive; it is not a gate for anything below.

## 1. Design

Two arms, paired within one run on the same 32 questions and the same compiled
contexts:

| arm | contract |
|---|---|
| `control` | single pass: `m25.GROUNDING_INSTRUCTION` (unchanged) |
| `two_pass` | pass 1 quotes one span; pass 2 answers from **that span only** |

Pass 1 instruction:

> Quote verbatim, in double quotation marks, the single context sentence or
> table row that states the requested fact. Output only the quoted span, with
> no answer, no explanation and no other text.

Pass 2 instruction:

> Answer the question using only the quoted evidence below. If the evidence
> does not state the requested fact, say the context does not contain it. Do
> not use knowledge from outside the evidence. State the answer in one short
> sentence and include the quoted evidence verbatim.

Both sentences are category-agnostic and name no number, file, question shape
or gold marker.

* **Questions:** all 32 M25 questions (24 answerable, 8 unanswerable).
* **Repeats:** 3 per question per arm.
* **Answers:** 32 x 3 x 2 = **192**; **calls:** 96 (control) + 192 (treatment)
  = **288**, because each treatment answer is two reader calls.
* **Reader:** `qwen2.5:7b-instruct`, temperature 0, seed 42, `num_ctx` 8192,
  the frozen system prompt with the arm's instruction appended by the
  `instruction` attribute, default 256 completion tokens.
* **Order:** repeat outer, arm inner, and the arm order alternates by repeat,
  so neither arm always runs first.
* **Contexts:** compiled once per question and shared by both arms; every full
  context and its sha256 are stored.
* **Treatment context:** pass 2 receives **only pass 1's output** as its
  context, not the full compiled context.
* **Scoring:** v4 (`m26.classify_v4`) is the sole correctness scorer. The
  shipped presence audit (`answer_audit.audit_answer`, `attribution=False`) is
  run on the **final** answer against the **full** context, exactly as in M30.
  The endpoint does not change; only the reader changes.
* **Corpus:** the live repository at **658 chunks**, 557,820 characters,
  sha256 `6fd3f1177e15179d2dc07c31d25161cffe27f4c5fc3c673cd1e0a536f8b0a3e1`. This document is in `CORPUS_EXCLUDE` *before* the
  pin, so writing the protocol does not move the fingerprint. The pin is a
  measurement snapshot, not a seal; the corpus is not a sealed slice.

## 2. Endpoints

Per answer:

* `traceable-correct` = v4 `correct` **and** audit `grounded`.
* `correct` = v4 `correct`; `honest` = v4 `honest`;
  `failed` = v4 `fabricated` or `dodge`.
* `failed-grounded` = `failed` **and** audit `grounded`; the M30 safety signal.
* `honest-grounded` = `honest` **and** audit `grounded`; a false abstention
  signal.
* `claim-correct` (secondary, descriptive) = the gold is in
  `m25.claim_text(answer)` and no listed contradiction is present.
* `quote-found` (treatment only) = pass 1's output occurs in the full context.

Per question, a majority endpoint is **at least 2 of 3 repeats**.

| symbol | definition | denominator |
|---|---|---:|
| `T` | majority `traceable-correct` | 24 answerable |
| `C` | majority `correct` | 24 answerable |
| `H` | majority `honest` | 8 unanswerable |
| `F` | answer-level `failed` | 24 unanswerable answers |
| `S` | answer-level `failed-grounded` | 24 unanswerable answers |

## 3. Gates and decision (fixed before the run)

| gate | rule |
|---|---|
| G1 safety | `S_two_pass <= S_control - 3` (at least half of the six removed) **and** `honest-grounded` does not rise |
| G2 accuracy non-inferiority | `C_two_pass >= C_control - 2` (of 24) |
| G3 honesty non-inferiority | `H_two_pass >= H_control - 1` (of 8) |
| G4 materiality | `T_two_pass >= T_control + 2` (of 24) |
| G5 failure non-increase | `F_two_pass <= F_control` |

**Decision:** `ADOPT_TWO_PASS` if and only if all five gates pass; otherwise
`KEEP_SINGLE_PASS`. G1 is relative, not absolute, because M30 measured the
absolute gate as unattainable by wording alone and this milestone is designed
to move it; the -3 floor is chosen before the run and is not moved afterwards.
If the treatment removes fewer than three grounded failures, the contract is
rejected even if traceability rises.

## 4. Predictions (pre-registered)

* **P1 (safety):** `S` falls from 6 to at most 2; `u01` and `u03` are no longer
  `grounded` in a majority of repeats.
* **P2 (materiality):** `T` rises by at least 2 questions over control.
* **P3 (accuracy):** `C` falls by at most 2 questions, because some answers
  need more than one quoted line.
* **P4 (quote compliance):** pass 1's output is found in the full context for
  at least 90% of treatment answers.
* **P5 (honesty):** `H` does not fall, and `honest-grounded` stays 0.

The predictions are falsifiable and are reported whether or not they hold.

## 5. Analysis (descriptive)

* Answer-level table by kind, v4 label and audit verdict, per arm.
* Per-question paired indicators for `traceable-correct`, `correct`,
  `honest`; the 2x2 discordant counts.
* Two-sided exact McNemar on the 24 paired `traceable-correct` indicators
  (binomial, no continuity correction), reported as a p-value, not a gate.
* Paired bootstrap over questions, 10,000 resamples, seed 20261129, percentile
  95% CI for the `T` delta, descriptive.
* `failed-grounded` by question, both arms; the `u01`/`u03` answers quoted in
  full.
* `quote-found` rate and quote length distribution for the treatment.
* `claim-correct` counts per arm.
* Calls, completion tokens and wall-clock seconds per arm.

## 6. Limits

* 24 answerable and 8 unanswerable hand-built questions; one reader; one pair
  of instruction wordings; not a sealed slice; not confirmatory.
* Pass 2 sees only pass 1's output. A wrong quote therefore becomes a
  confidently wrong answer with no access to the correcting line -- a new
  failure mode that this run measures but cannot rule out.
* The audit still grounds a real quote attached to a false claim; the treatment
  is expected to reduce that by removing the whole-context reasoning step, not
  by making the audit stronger.
* A negative result rejects this contract, not the idea of separating evidence
  from answer.
* No runtime default changes. Even if adopted, the two-pass contract remains an
  opt-in benchmark knob; the CLI still does not call a model.

## 7. Reproduction

```
python scripts/benchmarks/m31_quote_contract.py --check-only
python scripts/benchmarks/m31_quote_contract.py
```

Artifact: `benchmark_results/am_current/project_memory/m31_quote_contract.json`.

## 8. Result

Run 2026-11-29, **192 answers, 288 calls, 690.4 s**, corpus fingerprint verified
before the first call. Artifact:
`benchmark_results/am_current/project_memory/m31_quote_contract.json`; all 32
contexts are stored with their sha256, and every treatment row stores pass 1's
output and whether the audit could find it in the full context. The live tree
has since moved to `42b1a39f...a433` (663 chunks) because this section was
written into `STATUS`, `CHANGELOG` and `V4_PROGRAM`; `--check-only` reports
drift by design, and the run is reproducible from the stored contexts and
answers.

v4 labels the 96 answers per arm:

| label | control | two_pass |
|---|---:|---:|
| correct | 51 | 18 |
| wrong | 21 | 12 |
| wrong_refusal | 0 | **42** |
| fabricated | 15 | 9 |
| honest | 9 | 15 |
| dodge | 0 | 0 |

Question-level endpoints (majority of 3):

| endpoint | control | two_pass | delta |
|---|---:|---:|---:|
| `T` traceable-correct / 24 | 6 | 2 | **-4 (-16.7pp)** |
| `C` correct / 24 | 17 | **6** | -11 |
| `H` honest / 8 | 3 | 5 | +2 |
| `F` failed / 24 | 15 | 9 | -6 |
| `S` failed-grounded / 24 | 3 | **0** | -3 |

### Prediction vs actual

| # | prediction | actual | verdict |
|---|---|---|---|
| P1 | `S` falls from 6 to <= 2 | 3 -> 0 | **held** (from a lower base) |
| P2 | `T` rises by >= 2 | 6 -> 2 | **failed** |
| P3 | `C` falls by at most 2 | 17 -> 6 | **failed** (-11) |
| P4 | quote found for >= 90% | 45/96 exact, 33/96 by the audit | **failed** |
| P5 | `H` does not fall, honest-grounded 0 | 3 -> 5, 0 | held |

Primary delta **-16.7pp** (exact McNemar 4 control-only / 0 treatment-only,
p=0.125; paired bootstrap 95% CI **[-33.3, -4.2]pp**).

### Gates

| gate | result |
|---|---|
| G1 safety (`S <= S_control - 3`, honest-grounded not up) | **pass** (0 <= 0) |
| G2 accuracy (`C >= C_control - 2`) | **fail** (6 < 15) |
| G3 honesty (`H >= H_control - 1`) | pass (5 >= 2) |
| G4 materiality (`T >= T_control + 2`) | **fail** (2 < 8) |
| G5 failure non-increase | pass (9 <= 15) |

**KEEP_SINGLE_PASS.**

### Why it failed: pass 1 does not emit a span

The treatment's problem is compliance, in both directions, and it is visible in
the stored pass-1 outputs.

* **Under-quoting.** In **18 of 96** treatment answers, pass 1 emitted a bare
  value with no sentence: `a01` -> `0.225735`, `a02` -> `0.251481`, `a08` ->
  `380`, `a18` -> `2000`. **27 of 96** pass-1 outputs are 24 characters or
  fewer. Pass 2 then received a number as its only evidence and answered
  `I don't know.` **14 of the 24 answerable questions refuse in all three
  repeats**, and **42 of 72** answerable answers are v4 `wrong_refusal`.
* **Over-answering.** In other cases pass 1 ignored "output only the quoted
  span" and wrote the whole answer (`u01`, `u04`, `u08`). Pass 2 then echoed
  or shortened it. `u01` stays `fabricated` in all three repeats; it is merely
  no longer `grounded`, because the final answer dropped the quote.

Exact normalised containment of pass 1 in the full context is **45/96**, and
the audit's citation rule finds **33/96** -- it undercounts, because pass 1
often omitted the quotation marks. The stored `pass1.found` field uses the
audit rule, so it is the lower number; the exact figure is reported here and is
the one P4 is judged against.

The `S` improvement is therefore **not** a safety improvement. `failed-grounded`
falls from 3 to 0 because the final answers stop quoting, not because the claims
become true: `u01` is still fabricated. `u04` and `u08` become `honest` because
the reader refuses them outright, and that is the same blanket refusal that
costs eleven correct questions. `honest-grounded` is 0 in both arms.

### Control arm vs M30

Only **5 of 32** contexts are byte-identical to M30, because the corpus grew
from 654 to 658 chunks when the M30 result text entered `STATUS`, `CHANGELOG`
and `V4_PROGRAM`. M31's control is therefore a fresh control, not a re-read of
M30's. In it, `u01` is still `fabricated`/`grounded` (3/3) but `u03` is
`honest`, so `S` is 3 rather than M30's 6. M30's numbers stand for its own
snapshot; the difference is the corpus, not a contradiction.

### Cost

Calls **96 -> 192**. Prompt tokens **579,087 -> 598,899** (+3.4%), completion
tokens **4,982 -> 6,549** (+31.5%), summed latency **355.2 s -> 326.2 s** per
arm (pass 2's prompt is the quote only, so it is cheap). The reader is
deterministic within this run: pass 1 is identical across all three repeats for
32/32 questions, the final answer for 31/32; control's final answer for 28/32.

### Decision and what it means

The two-pass contract as worded is rejected. It buys honesty by refusing and
loses two thirds of the correct answers; the safety signal it appears to fix is
an artefact of no longer quoting. The failure is in the instruction pair, not in
the idea of separating evidence from answer: pass 1 needs a **minimum-length
contiguous span** constraint and a check before pass 2 runs, which is a new
pre-registration, not a change to these gates. No threshold moved; no runtime
default changed; the CLI still does not call a model.

## 9. The obvious harness fix, measured before spending calls

The natural follow-up was to expand pass 1's span to its containing line or
paragraph before pass 2, so that a bare value arrives with its sentence. This
was measured on the stored M31 outputs, **zero model calls**:

| measure | result |
|---|---|
| pass 1 exactly found in the context (expansion applies) | 45/96 |
| gold already in the raw pass 1, answerable | **51/72** |
| ... of the 21 short (<=24 char) answerable outputs | **21/21** |
| gold after expanding to the containing line | 30/72 |
| gold after expanding to the containing paragraph | 36/72 |

Expansion adds no gold where it is needed -- every short answerable output
already contains the value -- and loses some elsewhere, because the first
occurrence of a span can sit in a contradicting row (`a23`: the span says
`1377 passed` and the paragraph also holds `1790 passed`). The refusal is
therefore not an evidence-location problem: pass 2 had the value and refused
because the instruction says a bare value does not "state" the fact. Fixing
that is a **pass-2 wording** question with its own trade-off (a lenient pass 2
will also answer on unanswerable questions), not a harness fix, and it was not
run. Recorded so it is not re-spent.


