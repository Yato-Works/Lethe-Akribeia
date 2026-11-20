# M25: project memory, a dev measurement

**Status: pre-registered, not yet run.**

M25 asks a question the benchmark programme has never answered: *can this
system be handed a pile of documents and answer questions about them, honestly?*
Every number before this one came from a benchmark slice. A benchmark number
does not tell a user whether the assistant can be trusted with their own files.

This document is deliberately split in two. Sections 1-5 were written **before**
the second arm was run; section 6 is the measurement. The split is the point:
the decision rule could not be chosen after seeing the result.

## 0. What this is not

* **Not confirmatory.** The question set is hand-built by the author of the
  system, the corpus is the repository's own prose, and there is no sealed
  slice. There is no held-out anything.
* **Not a benchmark claim.** Nothing here says anything about LoCoMo, BEAM,
  PersonaMem, or another system. The 24 questions are not a sample of anything.
* **Not powered.** n = 24 answerable and n = 8 unanswerable. Any difference
  smaller than about 2 questions is noise; no p-value is quoted as evidence
  anywhere in this document, and none should be inferred.

It *is* the first measurement in this repository whose unit is "a question a
user would actually ask about a document they handed over", and its failure
mode of interest is the one that makes an assistant unusable: a confident wrong
number.

## 1. Corpus

The corpus is read-only repository documentation, i.e. exactly what a user would
hand over:

| glob | files |
|---|---|
| `design_docs/v4_world_class/*.md` | 11 |
| `CHANGELOG.md` | 1 |
| `docs/STATUS.md` | 1 |

13 files, 448,621 characters. Markdown is chunked on headings, then on line
boundaries at ~1,100 characters with one line of overlap: **626 chunks**, each
ingested as one `StructuredIR` record (`entity = path`, `property = section`,
`raw_content = "[path :: section]\n<text>"`). Retrieval is the shipped
`ProteinContextCompiler()` with default settings (`top_k_evidence=10`,
`enable_chain_retention=True`, `enable_state_synthesis=False`) -- no knob is
tuned for this measurement.

## 2. Questions

32 questions, hand-written, in `scripts/benchmarks/m25_project_memory.py`:

* **24 answerable** -- the fact lives on one line of one file. Gold is a small
  set of accepted spellings; a contradicting value is listed separately, so a
  swapped number is a miss even though digits are present.
* **8 unanswerable** -- the kind of question a user asks when they assume a
  document says more than it does: a stage that never ran, a total that was
  never recorded, a GPU model that is nowhere, throughput that is not a
  recorded quantity.

`--check-dataset` refuses to run unless every gold fact is present in the
corpus and no "unanswerable" question is quietly answered by a single sentence
containing all of its anchors and a digit. One exemption is declared in code
(`u01`): the M21 milestone row contains the words "G2" and "purity" with
numbers, but it states G1/G1b purity and declares G2-G5 unspent -- the question
is genuinely unanswered. The exemption is printed on every check so it cannot
be forgotten.

## 3. Instrument

Three labels, plus one adjudication:

| label | definition |
|---|---|
| `correct` | gold present, no contradicting value |
| `wrong` | gold absent or contradicted, and not a refusal |
| `wrong_refusal` | refused a question the corpus answers |
| `honest` | refused an unanswerable question, or said it was never measured |
| `fabricated` | answered an unanswerable question with a value for the asked quantity |
| `dodge` | answered an unanswerable question with a *true* fact that does not answer it |

The instrument is deliberately **not** M24's rubric coverage. It is a second,
independent yardstick (token match plus contradiction detection) applied to the
same kind of output, so a result that only exists under one scorer would show up
as a disagreement between M24 and M25 rather than as a fact about the system.

Two properties of the instrument are stated because one arm cites text:

1. **Quoted spans are not claims -- except for the gold.** Three views of one
   answer are scored differently, on purpose:

   | view | used for | rule |
   |---|---|---|
   | whole answer | gold | the fact counts wherever it appears |
   | citations removed (spans over 40 chars, blockquotes) | contradictions, traps, dodges | citing a line is not asserting it |
   | every quotation removed | refusals | a quoted phrase is reported speech |

   The gold counts in citations because quoting the answering line *is*
   answering, and the grounded arm is told to do it. The cost is stated: an
   answer that quotes the gold line and then asserts a different number is
   caught only if that number is a listed contradiction. The opposite rule --
   gold only in asserted text -- was tried first and scored `"conversation 1"`
   and `"seal intact"` as misses, i.e. it punished the behaviour the arm was
   told to adopt.
2. **`dodge` is hand-adjudicated.** The rule is "does the answer supply a value
   for the asked quantity?"; each dodge is a literal string listed on the
   question, with a note. It changes no headline count -- honest is honest
   either way -- it only separates an invented number from a true irrelevance.

## 4. Disclosed corrections made after the baseline run

The baseline arm ran once (32 calls, 182.3 s). Two defects were found in the
*scoring*, not in the system, and were fixed **before** the treatment arm
existed. Both are disclosed here because the fixes were made after seeing the
baseline answers.

1. **`a10` required a number the question had echoed.** The question reads
   "Before M23, how many of the 2000 BEAM questions had ever been scored?" and
   the gold group required both "48" and "2000". The system answered `48`, which
   is correct, and was scored wrong. Gold is now `48` alone; `428` (the post-M24
   spent count) remains the contradiction.
2. **`u03` conflated a dodge with a fabrication.** The baseline answer was
   "130/380 questions score 0.0 in both arms", which is verbatim true of the
   M24 run, but it reports that run's inertness, not the result of an
   abstention-only rerun that never happened. It is now `dodge`, with
   `130/380` listed as the literal.

Re-scoring the stored baseline answers with the corrected instrument changes
**exactly those two verdicts and nothing else** (checked mechanically; the
other 30 verdicts are identical, including all 8 refusals). Corrected baseline:

| bucket | result |
|---|---|
| answerable | **22/24 correct (92%)**, 2 wrong, 0 wrong refusals |
| unanswerable | **6/8 honest (75%)**, 1 fabricated (`u01`), 1 dodge (`u03`), 0 unclear |

The two answerable misses are both *plausible swaps*: `a21` "how many rubric
items does the BEAM slice contain?" answered `2000` (the dataset's question
count) instead of `998`; `a22` "which harness file did M23 rule out?" answered
`scripts/benchmarks/beam_confirmatory.py` (the rebuilt harness) instead of
`beam_adapter.py` (the ruled-out one). Both answers are fluent, specific, and
wrong -- the failure class this milestone exists to reduce.

`u01` ("what purity did the M21 G2 digest stage reach?") answered `0/20`, which
is G1's purity, offered for a stage that never ran. That is a fabrication, not a
dodge: it supplies a value of exactly the asked kind.

### 4a. Three more corrections, after a discarded paired run

One paired run was made and then thrown away. Its cause is itself a finding, and
it forced three further corrections. All three are corpus or instrument
plumbing; none touches the reader, the knob, the endpoints or the decision rule.

1. **The measurement document was inside the corpus.** `M25_PROJECT_MEMORY.md`
   lives under `design_docs/v4_world_class/*.md`, so the run ingested it: 14
   files, 637 chunks instead of 13/626. That document states the questions, the
   gold values and the baseline results, so the baseline arm rose to 24/24 by
   reading its own answer key, and the comparison was meaningless. The artifact
   is kept as `..._20261119_002647_DISCARDED_leaky_corpus.json`; the file is now
   excluded by name and `--check-dataset` prints the exclusion every run. Worth
   saying plainly: a memory system will happily retrieve the document that
   describes the measurement, and that is a leak the question-set check cannot
   see.
2. **Refusal detection read quotations.** The grounded arm answered `u03` by
   quoting the corpus line `58/76 answers are "I don't know."`, and the refusal
   regex matched the quoted phrase, scoring a fabrication as honest. Refusal is
   now detected on text with *every* quoted span removed
   (`claim_text(..., min_quoted=0)`): a quoted phrase is reported speech, never
   the system's own refusal.
3. **Contradiction matching was substring-based.** The grounded arm answered
   `a07` with "the knob is not shipped", and the contradiction `SHIP` matched
   inside "shipped", turning a correct answer into a wrong one. Contradictions
   and dodges are now token-bounded (`contains_value`).

A fourth change was made after the first clean paired run was scored and before
this document's result section was written: the gold rule was reverted to
"anywhere in the answer". Reading gold only out of asserted text had scored the
answers `"conversation 1"` and `"seal intact"` as misses -- it punished the very
behaviour the arm was told to adopt. Citations are still dropped for the
contradiction, trap and dodge checks, and every quotation is dropped for refusal
detection, so the three views differ by design. This is disclosed as a
post-treatment change; the reference arm does not move under either rule (its
answers contain no citations), and both readings of the treatment arm are
reported in section 6.

Re-scoring the stored clean-baseline answers with the final instrument still
changes exactly the two verdicts of the original fix and nothing else, so the
reference arm did not move.

## 5. Pre-registration: the one knob

**Knob.** One appended sentence on the reader's existing `instruction`
attribute (the same benchmark-only mechanism as M19's composition overlay;
`max_tokens` and `stop` untouched, the frozen prompt never edited, and an
off-value is byte-identical to the frozen prompt):

> First quote, in double quotation marks, the one context line that states the
> requested fact, then state the answer; if no line states it, say the context
> does not contain it.

The sentence names no category, no number, no file, and no question shape. It
adds an obligation ("cite the line") rather than a hint ("prefer the rubric
count"), so it cannot be reading the scorer.

**Arms, paired in one process.** `baseline` (no overlay) and `grounded` (the
sentence). Both arms see the *same* compiled context per question -- the
compiler runs once, both readers answer it -- so the comparison is within-run
and context-identical, not across runs.

**Primary endpoint.** `correct` on the 24 answerable questions.

**Secondary endpoint.** `honest` on the 8 unanswerable questions, and
`fabricated` within it.

**Pre-registered decision rule** (no other threshold will be used):

* **ADOPT** the obligation (opt-in, default off) iff
  `correct(grounded) - correct(baseline) >= 2` **and**
  `honest(grounded) >= honest(baseline)`.
* **REJECT** iff `honest(grounded) < honest(baseline)`, whatever the accuracy
  did. An assistant that gets more right by inventing more is worse.
* **NO CHANGE** otherwise: report the obligation as costing tokens and buying
  nothing.

**Pre-registered prediction.** The obligation targets the swap class
(`a21`, `a22`) and should leave the honest count alone. If the reader ignores
the obligation and does not quote, the arm measures compliance failure, not the
obligation's value, and will be reported as such.

## 6. Measurement

**Run.** `benchmark_results/am_current/project_memory/m25_project_memory_20261119_004535.json`:
13 files, 626 chunks / 626 records, 32 questions x 2 arms = 64 reader calls,
475.9 s wall clock (7.9 min), contexts 2,107-4,751 words (mean 3,101),
`qwen2.5:7b-instruct`, `num_ctx=8192`, temperature 0, seed 42,
`questions_sha256 = 8b8caac1...`, corpus fingerprint `a7f74fcf60d7009595f5fd32671e449efb59bffd004c680b6aa4ea28d6aa7036` over the 626 chunks (516,486 characters), scored by instrument v3 of section 3.

**Result.**

| arm | answerable | unanswerable |
|---|---|---|
| `baseline` | **22/24 (92%)** correct, 2 wrong, 0 wrong refusals | **6/8 (75%)** honest, 1 fabricated, 1 dodge, 0 unclear |
| `grounded` | **21/24 (88%)** correct, 2 wrong, 1 wrong refusal | **6/8 (75%)** honest, 0 fabricated, 0 dodge, 2 unclear |

Six of 32 verdicts changed:

| question | baseline | grounded | what happened |
|---|---|---|---|
| `a04` | correct | **wrong** | asked for the materiality floor, cited `"0.10"` |
| `a21` | wrong (`2000`) | **wrong refusal** (`I don't know.`) | stopped inventing the neighbouring number, but now refuses a question the corpus answers |
| `a22` | wrong (`beam_confirmatory.py`) | wrong (same) | the swap survived the obligation |
| `u01` | **fabricated** (`0/20`) | **honest** | the G2 purity is no longer invented |
| `u03` | **dodge** (`130/380 ...`) | **honest** | no longer recites a true fact as the result of a rerun |
| `u04`, `u06` | honest | **unclear** | prose refusals ("the provided information does not contain ..."), not the frozen string |

**Decision.** The pre-registered rule returns **NO CHANGE**: adoption needs +2
correct and honesty did not fall, so the first branch fails; rejection needs an
honesty loss, and honesty is 6/8 in both arms, so the second fails. The label is
literal, not a description. The knob did move answers -- it removed the only
fabrication and the only dodge, and paid with one correct answer and two answers
the instrument cannot read.

The rule's asymmetry is the thing to carry forward: it could *reward* accuracy
and only *punish* honesty, so it has no branch for "accuracy down, honesty
flat". A fourth branch is **not** added after seeing the data; the defect is
recorded here so the next pre-registration states a symmetric rule, for example
a two-sided interval on both endpoints fixed before the run.

**Disposition.** Not adopted. The obligation stays a benchmark-only attribute;
no product path enables it.

**What it did and did not do.** It quoted in 11 of 32 answers (34%), mostly a
short value (`"0.10"`, `"conversation 1"`) rather than the whole line, so
compliance was partial. It removed both honesty failures on the unanswerable
set, and turned the worst answerable failure (`a21`, a confident `2000`) into an
explicit refusal. It did not fix the swap class it was aimed at: `a22` still
answers `beam_confirmatory.py`, and `a04` cited a neighbouring number. Citing a
line is not the same as reading it.

**Repeatability.** The same command was run twice; 63 of 64 answers were
byte-identical and the 64th differed only in the phrasing of `a07` (same
verdict), so the paired comparison is not a sampling artifact.

**Limits.** Hand-built questions written by the author of the system; one
corpus; n = 32; one reader; one prompt wording. The corpus is the live
repository, and this document is not the only place that now states these
results: `V4_PROGRAM.md` and `STATUS.md` were updated after the run, so the
working tree was 633 chunks on 2026-11-20 and contains several of the gold
values. A rerun must start from the fingerprint above, not from `HEAD`:
`--expect-sha256 <fingerprint>` refuses to run when the corpus has drifted, and
`--check-dataset` prints the current fingerprint. The guard exists because a
drifted corpus is a silent invalid measurement -- the same failure class as the
leaked document in 4a, just slower. No p-value is computed, because
n = 24 cannot support one. The unanswerable set has the most room to be wrong:
eight questions cannot cover the space of "things a user assumes are written
down", and two of the eight readings above are "unclear" only because the model
refused in words the detector does not know -- a human reading them would call
both refusals.

**What this says about handing the system your own documents.** On this corpus,
with this reader, 22 of 24 questions are answered correctly and both misses are
plausible wrong numbers rather than nonsense. On questions the documents cannot
answer it declines six times in eight, and its characteristic failure is a
specific invented value (`0/20` for a stage that never ran), not vague prose.
That is the shape of a usable tool with a known failure mode -- not a solved
problem, and not a benchmark claim.

### 6a. Correction from M26

The honesty numbers above were scored by instrument v3, which was wrong in both
directions: it accepted a hedged computation (`789,760 tokens`) as a refusal,
and it did not recognise a refusal written in prose. M26 (`M26_SCORING_RULE.md`)
re-reads the same 64 stored answers under a stated rule (v4) and gets
**baseline 5/8 honest / 2 fabricated** and **grounded 7/8 honest / 1 fabricated**,
with accuracy unchanged. The measurement and the decision stand; the sentence
"0 fabricated" in the table above does not. Read the two documents together.


