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

1. **Quoted spans are not claims.** Text inside double quotes of 20+ characters,
   or a markdown blockquote line, is removed before contradiction and trap
   matching (`claim_text`). An arm told to quote must not be punished for
   quoting a line that mentions both arms' numbers. The gold match still runs on
   the full answer, so quoting the right line and then naming a wrong number is
   still a miss.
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

*(written after the paired run -- see below)*
