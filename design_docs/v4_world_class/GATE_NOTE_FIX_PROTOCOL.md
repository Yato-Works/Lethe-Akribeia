# Proposition-integrity note fix — protocol

**Status:** complete — **B selected; the note is removed from the MSC compiler.**
**Owner:** release-blocker #7 follow-up (adapter/MSC path only).
**Harness:** `scripts/benchmarks/gate_note_fix_ab.py`.
**Motivating measurement:**
`benchmark_results/audit_gate_note/20261202_note_ablation_summary.json`.

---

## 1. The measured defect

The gate's object branch was removed as score-neutral. The remaining generic
note was then censused over all 1,986 adapter questions: it fires on **111**
(attribution 109, kinship 2). A paired ablation (current note vs the same
context with only the note line removed, 3 repeats/arm, frozen reader) changed
**26 raw answers** and flipped **10 majority outcomes**: 7 no-note-favoured,
3 note-favoured; per-repeat **8 note-only vs 21 no-note-only** (exact McNemar
p=0.02412). After inspection, **5 are genuine no-note wins** and **2 are genuine
note wins**; 3 are scorer artefacts or debatable.

Two properties of the current note are suspect:

1. It ends with the scorer's refusal string
   (`The correct answer is: None / Not mentioned.`), so an answerable question
   can be turned into a refusal.
2. The attribution check fires whenever the planner's target entity is not the
   proposition subject that binds the queried object — including non-person
   query subjects (`movie`, `tokyo`) and subjects absent from the evidence
   (`tim`, `samantha`). In several firings the note is self-contradictory: its
   "attributed to" list includes the query subject itself
   (`conv-41-qa-093`: "attributes this to john, maria, but the query asks about
   john").

## 2. Hypothesis

**H2.** The measured harm comes from those two properties, not from the idea of
warning at all. A note that (a) fires only when the query subject is an actual
evidence subject, (b) names only the subjects that bind the queried object and
never the query subject, and (c) does not hand the reader a refusal string,
removes the harm while keeping a truthful warning.

**H0.** A neutral, subject-gated note is still not better than no note. Then the
note is removed (arm B), and the adapter path keeps the same behaviour as the
official path, which never calls the gate.

## 3. Arms (same questions, same reader, 3 repeats each)

| arm | context |
|---|---|
| **A** | current gate output (note present, unchanged) |
| **B** | identical context with only the warning line removed |
| **C** | the gate rewritten per §3.1; the note may be absent or replaced |

### 3.1 Arm C rule (declared before the run)

The attribution branch runs only when

```python
any(query_subject.strip().lower() == p.subject.strip().lower()
    for p in propositions if p.subject.strip())
```

i.e. the queried subject is literally one of the evidence subjects. When it
fires, `others` is the set of subjects of the propositions whose `object`
contains a queried object term, excluding the query subject; if that set is
empty, no note is emitted. The note text is

```
[Proposition Integrity Warning: The evidence attributes this to {others}, but the query asks about {query_subject}.]
```

with no `The correct answer is: ...` clause. The kinship note is neutralised the
same way:

```
[Proposition Integrity Warning: The conversation mentions {k2}, but does NOT mention {k1}.]
```

Everything else (target-entity early return, kinship triggers, object-term
extraction) is unchanged.

## 4. Population, reader, scoring

- **Population:** the 111 adapter questions where the current note fires
  (`20261202_note_census.json`). This is the same population that generated the
  hypothesis; the run is a development measurement, not confirmatory.
- **Reader:** frozen `qwen2.5:7b-instruct`, temperature 0, seed 42,
  `num_ctx=8192`; `build_reader_prompt(..., enum_contract='off',
  prompt_style='concise', anchor_mode='off')`.
- **Design:** 3 arms × 3 repeats × 111 questions = **999 calls**, arms
  interleaved within each repeat.
- **Scoring:** `eval_locomo_full.score_question` after
  `is_refusal -> canonical_refusal`, identical to the census ablation.
- **Context validation (zero calls, before any reader call):** A has exactly
  one warning line; B is A minus that line; C's note (when present) contains no
  `correct answer` string and never lists the query subject.

## 5. Pre-registered decision rule

Declared before the first arm-C reader call.

- **Primary:** the number of questions whose 3-repeat majority is correct, out
  of 111, for each arm.
- **Ship the arm with the highest majority count.**
- **Ties are broken toward the simpler surface: B over C, and B over A.**
  A note that does not beat no-note is not kept.
- The note is not kept merely because it is "safer": no safety benefit is
  measured here, and an unmeasured safety claim is not evidence.
- **Secondary, reported but not used to move the rule:** per-repeat paired
  exact McNemar for each pair, raw-answer change counts, category breakdown,
  and the same manual classification of flips (scorer artefact if the credited
  overlap is a stopword or a shared first number; debatable if quantities
  differ).
- **No threshold is moved after the run.**

## 6. What this does and does not affect

- The official LoCoMo **54.94%** is produced by `eval_locomo_full.py` with
  `BudgetedCognitiveCompiler`, which never calls
  `PropositionIntegrityGate`. No outcome here can move it.
- This is one reader on one dataset's 111 firing questions. A win is a
  development result, not a benchmark claim.
- If C wins, the gate is rewritten and covered by unit tests; if B wins, the
  note and the attribution/kinship branches are removed and the tests pin their
  absence. Either way the runtime default is the measured winner.

## 7. Result

**Run:** `benchmark_results/audit_gate_note/20261203_000817_gate_note_fix_ab.json`
(111 questions, 999 calls, 1,336.5 s, 0 skipped). Summary:
`20261203_gate_note_fix_summary.json`.

| arm | 3-repeat majority correct /111 |
|---|---:|
| A (current note) | **40** |
| B (no note) | **44** |
| C (neutral, subject-gated) | **44** |

Per-repeat paired exact McNemar:

| pair | first only | second only | p (two-sided) |
|---|---:|---:|---:|
| A vs B | 8 (A) | 21 (B) | **0.02412** |
| A vs C | 4 (A) | 15 (C) | **0.01921** |
| B vs C | 7 (B) | 5 (C) | 0.77441 |

**Decision: B.** The pre-registered rule selects the highest majority count and
breaks ties toward the simpler surface. B and C tie at 44, so the note is
removed from the MSC compiler. C is not worse than B (5 vs 7 per repeat,
p=0.774) but does not beat it; a warning that does not measurably help is not
kept.

The A-vs-B counts reproduce the earlier 111-question ablation **exactly**
(8 / 21 / 112 / 192, p=0.02412) in a separate process, even though the compiler
is not deterministic across repeated compiles. Contexts in this run are derived
from one compile per question, so the three arms differ only in the note line.

Descriptive detail (not used to move the rule): of the four B-vs-C majority
flips, two are genuine C wins (`conv-26-qa-033`, `conv-41-qa-093`), one is a
genuine B win (`conv-44-qa-107`), and one is the known stopword scorer artefact
(`conv-48-qa-117`). Of the six A-vs-C flips, five favour C (four genuine, one
debatable quantity match) and one favours A (`conv-48-qa-230`, the cat-5 refusal
contract). The note is not inert, but its net effect is not positive.

**Scope.** The gate class remains for `protein_compiler` and
`steroid_compiler`, which are not on the LoCoMo path and whose M25–M31
artifacts depend on the current contexts. The measured change removes the gate
call and note injection from `MinimumSufficientContextCompiler` only; the other
paths are recorded as unmeasured debt.

