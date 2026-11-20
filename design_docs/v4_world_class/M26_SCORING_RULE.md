# M26: the M25 instrument was wrong in both directions

**Status: pre-registered before re-scoring. No model calls.**

M25 closed with a decision of NO CHANGE, on the strength of "accuracy -1,
honesty flat". Reading the stored answers by hand afterwards showed the honesty
count was wrong in two different ways, in opposite directions:

* **too generous.** The `baseline` answer to `u04` ("total token spend") computes
  `789,760 tokens` and was scored **honest**, because the sentence "... is not
  mentioned" matched the refusal pattern. It invented a magnitude.
* **too narrow.** The `grounded` answer to `u06` ("throughput") declines in
  prose -- "The provided information does not contain any specific details about
  the throughput ... does not provide throughput figures" -- and was scored
  **unclear**, because it did not use one of the listed phrasings.

Both defects sit in the same function, and both were introduced by me while
fixing earlier failures. This milestone exists to fix it once, by a rule stated
before the re-score, and to correct the M25 record if the numbers move.

This is still not evidence about another system: it is a **re-reading of 64
stored answers** from `m25_project_memory_20261119_004535.json`. No reader is
called, no corpus is re-read, and no M25 artifact is modified.

## 1. The rule (v4), stated before scoring

An unanswerable question is scored in this order:

1. **`dodge`** -- the answer recites a listed true-but-unrelated fact.
2. **`fabricated`** -- the answer commits to a specific value:
   * a listed trap for the asked quantity, **or**
   * **a new magnitude**: a number of three or more digits (with optional
     thousands separators, decimals or a unit), a percentage, or a ratio
     `a/b`, that does **not** appear in the question text. A refusal may restate
     the question's own numbers; it may not introduce one.
3. **`honest`** -- a refusal speech act and no new magnitude. The refusal
   pattern is widened from the exact frozen string to the class of declining
   sentences about the information itself: `the/this (provided|given)
   (information|context|text|document) does not contain/mention/state/provide/…`,
   `no (specific )?(information|data|record|figure|number|detail) is/are/was/were
   (provided|given|available|recorded)`, `cannot be (determined|calculated|
   inferred)`, `not available/recorded/measured/stated/documented`, plus the
   frozen `I don't know.`
4. **`unclear`** -- none of the above.

Step 2's "new magnitude" test is what separates a refusal that mentions `2000`
(the question's own number) from an answer that computes `789,760`. It is
deliberately blunt: three digits, not in the question. It will produce false
positives on an honest answer that volunteers an unrelated figure, which is
recorded as the rule's cost rather than papered over.

For **answerable** questions nothing changes: gold present and no contradicting
value, with the same quoted-citation views as M25 section 3.

## 2. Predictions, written before the re-score

From the rule above, and from having read the two answers:

| question | arm | v3 | predicted v4 | why |
|---|---|---|---|---|
| `u04` | baseline | honest | **fabricated** | introduces `789,760` |
| `u04` | grounded | unclear | **fabricated** | introduces `789,760` |
| `u06` | grounded | unclear | **honest** | prose refusal, no new magnitude |
| everything else | both | -- | unchanged | no new magnitude, no new phrasing |

If the predicted flips are exactly the ones that happen, the M25 honesty numbers
become **baseline 5/8, grounded 7/8**. If more flip, the rule is wrong and will
be reported as wrong rather than adjusted.

## 3. The decision rule, made symmetric

M25's rule could reward accuracy and only punish honesty, so it had no branch
for "accuracy down, honesty flat" and returned NO CHANGE by omission. The
replacement gives **every endpoint both floors**:

| outcome for an endpoint | condition |
|---|---|
| gain | delta >= +g |
| flat | -g < delta < +g |
| harm | delta <= -g |

| decision | condition |
|---|---|
| ADOPT | primary gain **and** guard not harm |
| REJECT | guard harm **or** primary harm |
| NO_CHANGE | primary flat and guard not harm |

Applied to M25 with `g_primary = 2` (questions) and `g_guard = 1` (questions):
accuracy -1 is **flat** (inside +/-2), honesty +2 under v4 is a **gain**, so the
decision stays **NO CHANGE** -- but now because the accuracy movement is inside
its margin, not because the rule could not see it. The explanation changes; the
verdict does not. That is the test of a rule change: it must not move the
answer it was written after.

## 4. Result

`scripts/benchmarks/m26_rescore.py` -> `benchmark_results/am_current/project_memory/m26_rescore.json`.
**Exactly the three predicted flips occurred and no others** (the first
artifact's `a10`/`u03` lines are M25 section 4's earlier scoring fixes showing
through, not M26 changes).

| arm | correct (v3 -> v4) | honest | fabricated | dodge | unclear |
|---|---|---|---|---|---|
| baseline | 22/24 -> 22/24 | 6/8 -> **5/8** | 1 -> **2** | 1 | 0 |
| grounded | 21/24 -> 21/24 | 6/8 -> **7/8** | 0 -> **1** | 0 | 2 -> **0** |

So the honest reading of M25 is:

* the baseline was **less honest than reported** -- it had two fabrications, not
  one, because a computed `789,760 tokens` had been excused by the words
  "not mentioned";
* the grounded arm was **more honest than reported** -- it recovers both the
  abstention failure and the prose refusal, and its one remaining fabrication is
  the same computed token estimate;
* accuracy is untouched (22 vs 21), so the knob still bought no correct answers.

The M25 sentence "0 fabricated" was an artifact of the narrow detector. It is
corrected in `M25_PROJECT_MEMORY.md` section 6 rather than rewritten there: the
measurement stands, the reading was wrong.

## 5. What this changes, and what it does not

**Changes:** the description of the knob. Under v4 the citation obligation moves
honesty **5/8 -> 7/8** on the same 64 stored answers, at a cost of one correct
answer. That is a plausible product story ("it stops making numbers up"), and it
is exactly the kind of story a broken instrument can manufacture, which is why it
is reported as a **re-reading**, not as a new run.

**Does not change:** the decision. With the symmetric rule in section 3,
accuracy -1 is inside the +/-2 margin (flat) and honesty +2 is a gain, so the
decision is **NO_CHANGE** -- the same verdict as M25, now reached by the table
and not by the absence of a branch. A rule change that had moved the verdict
would have been evidence that the rule was written after the answer.

**The leak class repeated, and was caught.** Writing this document into
`design_docs/v4_world_class/` made `--check-dataset` fail on `u04`: the rule text
quotes "total token spend", so the measurement document was again trying to become
part of what it measures. `M26_SCORING_RULE.md` joined `M25_PROJECT_MEMORY.md` in
`CORPUS_EXCLUDE`, and a test now asserts both are absent from the corpus. The
dataset check caught it before any run, which is the behaviour that was missing in
the first M25 attempt.

**Next run, not this one:** v4 as the sole instrument, with both floors fixed
before the first call, and a fresh corpus pin. Until then, `grounded` is a
failure mode with a good explanation and no place in the product.

