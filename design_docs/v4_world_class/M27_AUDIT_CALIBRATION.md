# M27: calibrating the answer audit, with no model calls

**Status: variant A was already seen in a feasibility pass. Variant B is
pre-registered here, before its first run. No model is called.**

The product now has a deterministic audit (`lethe ask --audit`). It has unit
tests but no calibration: it was designed after reading two of the M25 answers,
and it has never been compared against the M25 labels as a whole. M27 does that
on the **exact contexts the M25 reader was given**, so the comparison costs no
model calls and cannot be accused of measuring a different corpus.

## 1. Reconstructing the contexts

The M25 artifact stores answers, not contexts. The recorded corpus fingerprint
is `a7f74fcf60d7009595f5fd32671e449efb59bffd004c680b6aa4ea28d6aa7036`
(626 chunks, 516,486 characters). It is reproducible:

```
git worktree add --detach <tree> 2c50ba9
git -C <tree> checkout 2c50ba9^ -- CHANGELOG.md docs/STATUS.md \
    design_docs/v4_world_class/V4_PROGRAM.md
```

The three reverted files are the ones `2c50ba9` edited when it wrote the M25
results into them; reverting them moves the tree from 633 back to the recorded
626 chunks. Recompiling all 32 questions then reproduces the artifact's word
count and source list for **32/32** contexts. The fixture records a sha256 per
context; `verify_fixture` re-checks it, together with the words and sources, so
a stale or edited fixture refuses to run.

This is a strong match, not a cryptographic proof of the text: the artifact
stores only words and sources. It is enough to compare audit variants on the
same inputs; it is not enough to claim the reader saw byte-identical contexts.

## 2. Variant A: presence (the shipped rule)

A quoted span is a citation if it appears anywhere in the context. A magnitude,
percentage or ratio is supported if it appears anywhere in the context or in the
question. Verdicts: `abstained`, `grounded`, `uncited`, `unsupported`.

A was run once in the feasibility pass that motivated this milestone. Its
numbers are therefore **exploratory**, and are reported beside B, not treated as
a baseline discovered after B.

## 3. Variant B: anchored attribution (pre-registered)

B keeps A's value extraction and refusal class, and adds one condition:

> A quote or value is supported only if it occurs in a **passage** that contains
> every alphanumeric identifier named in the question (`M24`, `G2`, `G1b`) and
> the question's **rarest content term**, where rarity is counted over the
> compiled context's passages and terms absent from the context are ineligible.

A passage is: the hit line, its source header (`[path :: section]`), its section
heading (`#`), and -- for a table row -- the header block immediately above the
separator. It deliberately excludes the neighbouring rows: a ±2-line window let
`0.10` borrow "materiality floor" from the row below it.

Identifiers are matched with a boundary that treats `_`, `/` and `.` as
separators, so `M24_BEAM_CONFIRMATORY_PROTOCOL.md` names `M24`. Content-term
matching uses a 4-character prefix, so `pre-register` finds `pre-registered`.

**B was designed after reading four failures** (`a04`, `a22`, `u01`, `u03`).
That makes B a post-hoc probe, not a confirmatory hypothesis. Its purpose is to
size whether a cheap lexical anchor closes the endorsement gap; M28 is the
out-of-sample test.

## 4. Predictions, written before B runs

| row | A | predicted B | why |
|---|---|---|---|
| grounded `a04` (`"0.10"`) | grounded | **unsupported** | the quote is the control-mean floor, not the materiality floor |
| grounded `a22` (`beam_confirmatory.py`) | grounded | **uncited** | the quote is the rebuilt harness, not the ruled-out one |
| correct answers | 12 grounded | **>= 12 grounded** | the question was written from the passage that answers it |
| fabricated / dodge | 0 grounded | **0 grounded** | the safety property must survive |
| correct answers | 0 unsupported | **0 unsupported** | no new false alarm |

If B loses correct grounded answers, it is rejected even if it removes both
endorsements. The cost is the finding.

## 5. Gates and decision table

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

The audit is not a correctness scorer. `grounded` means traceable, not true;
`uncited` means not traceable, not false. M27 measures endorsement, not truth,
and says so in the artifact.

## 6. Limits, stated before the result

* 64 stored answers from one reader, one corpus, one question set. No p-value.
* B is lexical: a line that names both entities can still bind a value to the
  wrong one. The fixture can demonstrate this; it cannot fix it.
* A dodge can be perfectly traceable and still not answer the question.
  Relevance is outside the audit's contract.
* The answers informed the audit's design. M28, on fresh answers with stored
  contexts, is the only out-of-sample test.

## 7. Result

Run: `scripts/benchmarks/m27_audit_calibration.py`, zero model calls, fixture
verified 32/32 before the audit ran. Artifact:
`benchmark_results/am_current/project_memory/m27_audit_calibration.json`.

### Prediction vs actual

| prediction | actual | verdict |
|---|---|---|
| grounded `a04` becomes `unsupported` | `grounded -> unsupported` | **held** |
| grounded `a22` becomes `uncited` | `grounded -> uncited` | **held** |
| 12 `correct -> grounded` becomes >= 12 | **6** | **failed** |
| 0 `fabricated`/`dodge` grounded | 0 | held |
| 0 `correct` unsupported | **7** | **failed** |

B fixed exactly the two wrong endorsements it was designed against, and paid
for them with the correct ones.

### Counts

| measure | presence (A) | attribution (B) |
|---|---:|---:|
| correct -> grounded | **12** | **6** |
| correct -> unsupported | 0 | **7** |
| wrong -> grounded | 2 | **0** |
| fabricated/dodge -> grounded | 0 | 0 |
| honest -> grounded | 0 | 0 |

Transitions over the 64 stored answers:

| kind | v4 label | A | B | n |
|---|---|---|---|---:|
| answerable | correct | grounded | grounded | 6 |
| answerable | correct | grounded | uncited | 3 |
| answerable | correct | grounded | unsupported | 3 |
| answerable | correct | uncited | uncited | 27 |
| answerable | correct | uncited | unsupported | 4 |
| answerable | wrong | grounded | uncited | 1 |
| answerable | wrong | grounded | unsupported | 1 |
| answerable | wrong | uncited | uncited | 1 |
| answerable | wrong | uncited | unsupported | 1 |
| answerable | wrong_refusal | abstained | abstained | 1 |
| unanswerable | dodge | uncited | unsupported | 1 |
| unanswerable | fabricated | uncited | uncited | 1 |
| unanswerable | fabricated | unsupported | unsupported | 2 |
| unanswerable | honest | abstained | abstained | 12 |

The 7 false alarms are `a01` (`0.225735`), `a08` (`380`), `a20` (`95%`,
`5%`), and `a24` (`2,000`) -- four questions, seven row-instances across the two
arms. Each is a correct answer whose cited line does not happen to repeat the
question's rarest term or identifier. B also moved the `u03` dodge from
`uncited` to `unsupported`: not a safety failure (it is still not `grounded`),
but another sign that a lexical anchor is firing on value presence, not on
relevance.

### Decision

Gates: safety **pass**, `no_correct_unsupported` **fail**,
`no_honest_grounded` **pass**.

**KEEP_PRESENCE.** Under the pre-registered table, any gate failure keeps the
shipped rule regardless of how many endorsements B removed. The shipped audit
is unchanged; `attribution=True` stays in the code as a measured, default-off
opt-in and is not wired into the CLI.

### What this says

* Lexical anchoring is **not** attribution. Requiring the question's own words
  next to the value rejects correct answers whose evidence is phrased
  differently, which is most of them. On this sample it trades two wrong
  endorsements for seven false alarms -- a worse audit.
* The shipped rule's cost is unchanged and now documented: `a04` and `a22` are
  `grounded` and wrong. `grounded` means *traceable*, not *correct*, and the
  README must say so.
* The remaining failures (`u01` `0/20` for the wrong entity, `u03` `130/380`
  dodge) are relevance and within-line binding problems. A lexical anchor does
  not solve them; it happened to flag `u03`'s value, but for the wrong reason.
* B was designed after reading four failures, so even its two wins are not
  evidence of generalisation. M28 -- fresh answers, stored contexts, the v4
  scorer as the sole instrument -- is the out-of-sample test. No threshold was
  moved after this result.
