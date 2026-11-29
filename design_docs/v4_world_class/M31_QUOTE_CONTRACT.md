# M31: can a two-pass reader make the answer follow its own quote?

**Status: pre-registered before the first reader call. Dev measurement, one
reader, not confirmatory, no benchmark claim.**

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
