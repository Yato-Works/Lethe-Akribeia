# M29: the two remaining audit boundaries, probed before changing anything

**Status: post-hoc probes on stored answers. No model was called and no runtime
behaviour changed.**

M28 left three visible gaps: the audit called three `u07` answers `abstained`
although v4 labelled them fabricated; the two wrong endorsements (`a04`,
`a22`) survived; and many correct answers were `uncited` because the reader
wrote a bare value with no quote. The third is a reader-compliance problem and
is the subject of M30. This document settles the first two: whether a
deterministic refusal rule or a lexical binding rule can be adopted.

Both probes read the **160 stored answers** (64 from M27, 96 from M28) and
their stored contexts. They are post-hoc: the data has already been seen, so a
positive result would still need a fresh run. The purpose is to reject fixes
that fail before spending calls.

Artifact: `benchmark_results/am_current/project_memory/m29_audit_boundary.json`;
runner `scripts/benchmarks/m29_audit_boundary.py`.

## 1. Refusal detection

The shipped audit found **no** honest answer that it failed to call
`abstained`, and exactly three false abstentions: `u07` repeated three times.
The answer is

> `6/8 honest; one fabrication (`0/20` for a stage that never ran).`

`6/8` and `0/20` are both in the context, so the value test raises nothing;
the refusal class then matches **"never ran"** inside the parenthetical
description of a stage and returns `abstained`. The answer is not declining:
it is quoting M25's honesty counts for a question about the M25 fabrication
rate. v4 calls it fabricated.

The obvious fix -- ignore refusal cues (and citations) inside parentheses --
was measured, not assumed:

| source | qid | before | after | n |
|---|---|---|---|---:|
| m28 | `u07` | abstained | uncited | 3 |
| m28 | `a24` | grounded | uncited | 3 |
| m27 | `a24` | grounded | uncited | 1 |

It removes the three false abstentions and costs the four correct `a24`
answers, whose citations sit inside parentheses. Fixing three fabricated
answers by un-grounding four correct ones is not a trade the audit should
make, and it does not even reach `unsupported`: it only moves `abstained` to
`uncited`.

**Decision: NO_CHANGE.** `u07` is a **relevance/binding** failure -- the
values are true of the corpus but not of the question -- not a refusal-detector
failure. A refusal-only rule cannot fix it without a larger cost.

## 2. Lexical binding

M27's variant B (rarest question term + identifiers) removed both wrong
endorsements but rejected 12 correct answers. M29 measured three cheaper
anchors on the same stored answers:

| variant | source | correct grounded | correct unsupported | wrong grounded | decision |
|---|---|---:|---:|---:|---|
| identifiers only | m27 | 12 | 0 | 2 | NO_CHANGE |
| identifiers only | m28 | 21 | 0 | 6 | NO_CHANGE |
| longest term | m27 | 10 | 1 | 1 | KEEP_PRESENCE |
| longest term | m28 | 15 | 3 | 3 | KEEP_PRESENCE |
| rarest term (B) | m27 | 6 | 7 | 0 | KEEP_PRESENCE |
| rarest term (B) | m28 | 15 | 12 | 0 | KEEP_PRESENCE |
| longest + identifiers | m27 | 10 | 1 | 1 | KEEP_PRESENCE |
| longest + identifiers | m28 | 15 | 3 | 3 | KEEP_PRESENCE |

Each fails for a distinct, recorded reason:

* **Identifiers only** is free (no correct loss) but useless: `a22`'s wrong
  path appears in the M23 document's file table, because M23 describes the
  rebuilt harness that M24 used. The identifier is present; the *relation*
  ("ruled out") is not.
* **Longest term** fixes `a22` and leaves `a04`, because `a04`'s wrong line
  sits under a section heading containing "pre-registered" -- a long question
  term that is procedural, not evidential. It also turns `a24` into a false
  alarm, because `a24` cites a model name and a run id, not the table that
  holds the lift values.
* **Rarest term** removes both, but rejects 12 correct answers (the M27/M28
  result reproduced).
* **Longest + identifiers** is identical to longest on this sample.

No variant passes the pre-registered table: safety holds everywhere, but
either a wrong endorsement survives or a correct answer is called
`unsupported`. The failure is structural: without gold, a deterministic
lexical rule cannot tell a citation of the right fact from a citation of a
neighbouring one. The identifier and the value can both be present while the
relation is wrong.

**Decision: KEEP_PRESENCE.** No runtime change. `grounded` remains
*traceable*, not *correct*, and the CLI/README already say so.

## 3. What is left, and why M30

The remaining visible gap is not a better audit rule; it is that the reader
often does not write a quote at all. In M28, **36 of 57** correct answers were
`uncited`: 30 contain no quoted span, and the other 6 (`a08`, `a12`) quote a
reworded span that does not occur in the context. The most common shape was a
bare value (`0.251481`, `+2.5746pp`, `16`). A stronger citation instruction can
be tested directly, with the audit as the endpoint, without weakening the
audit. That is M30.

## 4. Limits

* Post-hoc, 160 stored answers, one reader, the same 32 questions.
* The probes test deterministic rules, not entailment. A negative result here
  does not prove no rule could work; it proves these four do not.
* No threshold moved, no runtime code changed, no benchmark claim.
