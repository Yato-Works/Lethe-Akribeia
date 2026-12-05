# In-house binary scorer — two defect fixes, protocol

**Status:** pre-registered before the confirmatory re-score (2026-12-04).
**Owner:** measurement-instrument integrity (follow-up to the gate-note audit).
**Harness:** `scripts/benchmarks/rescore_scorer_defects.py`.
**Artifact:** `benchmark_results/scorer_audit/20261204_scorer_defect_rescore.json`.
**Motivating record:** `docs/AUDIT_contamination_and_gaming.md` §"Full-census
follow-up" and `design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md` §5.

---

## 1. The measured defects

The gate-note ablation classified three of its ten flips as "scorer artefacts or
debatable". Two of them are reproducible with the shipped `score()` today:

| question | prediction | gold | shipped | documented cause |
|---|---|---|---|---|
| `lc_conv-48_117` | `the last photo with Karlie` | `a yellow coffee cup with a handwritten message` | **correct** | shared stopword |
| `lc_conv-26_33` | `3 July 2023` | `The week before 3 July 2023` | **correct** | shared first number |

### 1.1 Defect 1 — the fuzzy rule matches non-content words

The fuzzy token rule was added for proper-noun spelling variants
(`Xeonoblade` / `Xenoblade`). It iterates gold tokens with `len(w) > 2` and
prediction tokens with `len(w) > 3`, and accepts a `difflib` ratio of 0.85.
Nothing excludes `_NON_CONTENT`, so a shared `with`, `that`, `this`, `from`,
`were`, `their`, `have`, `been`, `will`, `would`, `could`, `should` or `does`
matches itself at ratio **1.0** and credits the pair. `lc_conv-48_117` is exactly
that: the only shared token is `with`.

### 1.2 Defect 2 — the offset-anchor echo

The documented cause ("shared first number") is incomplete. The pair is credited
by **three independent rules**, and disabling any one leaves it credited:

1. reverse containment — `p in g` is true (`3 july 2023` is a substring of
   `the week before 3 july 2023`);
2. first-number equality — `gn[0] == pn[0]` (`3 == 3`);
3. either-direction 50% overlap — the prediction is the shorter side, and every
   one of its tokens is in the gold.

So this is not a one-rule bug. The answer is wrong because the gold asserts the
answer is *the week before* the anchor date, and the prediction repeats the
anchor while dropping the relation. A guard must sit **before all credit rules**,
like the existing date / numeral / month guards.

The same shape occurs wherever a gold names a relation + a date anchor and the
prediction is exactly the anchor. It is not specific to `conv-26`.

## 2. Declared rules (written before the run)

### 2.1 F1 — fuzzy rule ignores non-content words

Inside the fuzzy branch of `score()`:

```python
pt = set(w for w in p.split() if len(w) > 3 and w not in _NON_CONTENT)
for gw in gt:
    if len(gw) < 4 or gw in _NON_CONTENT:
        continue
    ...
```

No other change to the fuzzy rule: the `len` filters, the 0.85 ratio, and the
`not _is_list` gate are unchanged.

### 2.2 F2 — offset-anchor-echo guard

A module-level guard, called on the normalised `p, g` **before**
`_date_contradiction`:

```python
_OFFSET_SPLIT = re.compile(
    r"\b(?:before|after|prior\s+to|following|earlier\s+than|later\s+than|preceding)\b"
)

def _offset_anchor_echo(p: str, g: str) -> bool:
    """True when g is '<relation> <date>' and p is exactly '<date>'."""
    m = _OFFSET_SPLIT.search(g)
    if not m:
        return False
    anchor = g[m.end():].strip(" .,;:!?")
    if not re.search(r"\d", anchor):
        return False
    return p.strip(" .,;:!?") == anchor
```

It fires only when (a) the gold contains a relation word, (b) the text after it
contains a digit, and (c) the prediction is **exactly** that anchor. A prediction
that keeps the relation (`The week before 3 July 2023`) or gives a *different*
date (a resolved date) is not rejected by this guard.

## 3. Population, harness, scoring

- **Population:** every stored `benchmark_results/locomo_full_*.json` run. Each
  run contributes its stored `(predicted_answer, ground_truth)` pairs. The
  confirmatory table reports both the per-run rows and the de-duplicated unique
  pairs.
- **Old scorer:** `git show <old-ref>:scripts/benchmarks/eval_locomo_full.py`.
  For the confirmatory run `<old-ref>` is the commit this protocol is registered
  in.
- **New scorer:** the working-tree `scripts/benchmarks/eval_locomo_full.py`.
- **Harness:** `scripts/benchmarks/rescore_scorer_defects.py` loads both sources,
  scores every pair under both, and writes the artifact. It changes no stored
  run and no runtime default.
- **Attribution:** each flip is tagged with the guard that caused it
  (`fuzzy_stopword` or `offset_anchor_echo`), plus the question id, category,
  prediction, gold, and content-word overlap.

## 4. Pre-registered gates

Declared before the first confirmatory score.

- **G1 (F1).**
  1. Every flip is `correct -> wrong`; zero `wrong -> correct`.
  2. For every flip, the prediction and gold share **no** content word
     (`_NON_CONTENT` excluded). This makes each removed credit provably a
     stopword-only credit.
  3. The spelling-variant path still credits its existing positive test.
- **G2 (F2).**
  1. Every flip is `correct -> wrong`; zero `wrong -> correct`.
  2. For every flip, `_offset_anchor_echo(pred, gold)` is true, i.e. the
     prediction is exactly the anchor date.
  3. No flip is a pair where the prediction gives a date other than the anchor
     (a resolved date must not be rejected).
- **G3 (headline).** The pinned official LoCoMo **54.94%** F1 is computed by the
  upstream official harness (`scripts/benchmarks/score_locomo_official.py` /
  `locomo_scorer.py`), which does not call `score()`. The run must confirm that
  the fixed functions are not imported by that path. Any published **binary**
  `is_correct` number that moves is reported per run; the newest full run's
  delta is stated explicitly.

## 5. Decision rule

- Ship **F1** only if G1 passes. Ship **F2** only if G2 passes.
- If a gate fails, that fix is **rejected**: it is not shipped, and the failing
  pairs are recorded. A rejected fix is a deliverable, not a retry with a moved
  threshold.
- The two fixes are independent; either may ship without the other.
- **No threshold in this document moves after the run.**
- The headline number is not changed by this work; it is re-confirmed as a
  different scoring path, not re-derived.

## 6. Result

**Run:** `scripts/benchmarks/rescore_scorer_defects.py --old-ref 7753162`
(65 stored runs / 26,010 pairs / 4,854 unique pairs).
**Artifact:** `benchmark_results/scorer_audit/20261204_scorer_defect_rescore.json`.

| gate | verdict | evidence |
|---|---|---|
| **G1** fuzzy | **PASS** | 12 flips, all correct→wrong; all 12 share **zero** content words; 0 wrong→correct |
| **G2** offset | **PASS** | 39 flips, all correct→wrong; all 39 are `pred == anchor`; 0 wrong→correct |
| **G3** headline | **PASS** | neither `score_locomo_official.py` nor `locomo_scorer.py` imports `eval_locomo_full`; both read stored answers, so the upstream F1 path cannot move |

- De-duplicated unique pairs: **2,123 correct → 2,072 correct** (51 removed
  false credits, 0 added).
- Per-run deltas are in the artifact. The largest are −27, −22, −22 on the three
  oldest full runs; the smallest are 0.
- **Newest full run** (`locomo_full_20261023_010055.json`, n=1,986):
  **967 → 962 binary correct (−5)**, all five clearly wrong answers:

  | question | guard | prediction | gold |
  |---|---|---|---|
  | `lc_conv-26_74` | offset | `20 October 2023` | `The weekend before 20 October 2023` |
  | `lc_conv-44_108` | fuzzy | `They were so confused!` | `They definitely prefer nice, sunny days in the grass.` |
  | `lc_conv-47_107` | fuzzy | `John wanted something that made a difference.` | `to focus on things that align with his values and passions` |
  | `lc_conv-49_53` | offset | `11 September, 2023` | `Saturday after 11 September, 2023.` |
  | `lc_conv-50_9` | offset | `16 May 2023` | `On a week before 16 May, 2023` |

Both fixes pass their gates and are **shipped**. No stored run, stored
`is_correct` flag, or registry artifact was rewritten: the artifact is the
re-score. The pinned **54.94% F1 is unchanged** because it is the upstream token
F1 path, not `score()`; the binary `is_correct` numbers that this matcher
produces are the ones that move, and they are reported per run above.

The two gate-note pairs that motivated this work do **not** both flip.
`lc_conv-48_117` (the stopword credit) is now scored wrong. The
"first-number" case does **not** flip: its stored answers include the anchor date
plus other dates (`3 July 2023, 14 August 2023`), so the prediction is not
*exactly* the anchor and the narrow guard leaves it to the ordinary
first-number rule. That is a known limitation of the pre-registered guard
(exact-anchor echoes only), not a new regression; broadening it would need a new
pre-registration and re-score, and is not done here. **Follow-up (2026-12-05):**
the broadened F3 guard now rejects the anchor-plus-extra-dates form; see
`SCORER_OFFSET_BROAD_PROTOCOL.md` (all gates passed, `conv-26-qa-033` arm A now
wrong, gate-note majorities A 39 / B 41 / C 42 with C still selected). The
gate-note re-score is
the one that moves: `conv-41-qa-013`, `conv-48-qa-060` and `conv-48-qa-117`.

**Gate-note consequence.** Re-scoring the stored A/B/C answers with the fixed
scorer changes the 3-repeat majorities from **A 40 / B 44 / C 44** to
**A 40 / B 41 / C 42**. Under the decision rule pre-registered in
`GATE_NOTE_FIX_PROTOCOL.md`, there is no longer a tie, so **C (neutral,
subject-gated) is selected over B**; the B/C tie that shipped B was produced by
the `conv-48-qa-117` stopword credit. The B-vs-C difference is genuine (C wins
`conv-26-qa-033` and `conv-41-qa-093`, loses `conv-44-qa-107`), but the margin
is one question (paired 1 vs 2, p=1.0) and is reported as a rule-following
selection, not a superiority claim. Artifact:
`benchmark_results/audit_gate_note/20261205_gate_note_rescore_fixed_scorer.json`.

