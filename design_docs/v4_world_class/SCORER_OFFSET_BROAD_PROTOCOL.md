# Binary scorer — broadened offset guard (F3), protocol

**Status:** pre-registered before the confirmatory re-score (2026-12-05).
**Owner:** measurement-instrument integrity (follow-up to `SCORER_DEFECT_PROTOCOL.md` §6).
**Harness:** `scripts/benchmarks/rescore_offset_broad.py`.
**Artifact:** `benchmark_results/scorer_audit/20261205_offset_broad_rescore.json`.
**Motivating record:** `design_docs/v4_world_class/SCORER_DEFECT_PROTOCOL.md` §6,
`benchmark_results/audit_gate_note/20261203_000817_gate_note_fix_ab.json`
(`conv-26-qa-033`, arm A).

---

## 1. The measured gap

`SCORER_DEFECT_PROTOCOL.md` §2.2 shipped an **exact-anchor** guard: it rejects a
prediction only when the prediction is *exactly* the date anchor of a gold of the
form `<relation> <date>`. §6 records the limitation: the gate-note answer

| question | arm | prediction | gold | shipped |
|---|---|---|---|---|
| `conv-26-qa-033` | A | `3 July 2023, 14 August 2023` | `The week before 3 July 2023` | **correct** |

is *not* caught, because the prediction is the anchor **plus other dates**. It is
credited by the first-number rule (`3 == 3`) and the either-direction 50% rule.
The answer drops the relation ("the week *before*") and repeats the anchor, so it
is the same defect as the exact echo, only longer.

The same shape occurs in stored runs:

| prediction | gold | shipped |
|---|---|---|
| `Last week on 9 June, 2023` | `The week before 9 June 2023` | **correct** |
| `25 January 2023` | `a few years before 2023` | **correct** |
| `22 November, 2023` | `few days before November 2023` | **correct** |

All three name a date inside the anchor period while the gold asks for a period
*before* the anchor.

## 2. Declared rule (written before the run)

F3 broadens F2 from "prediction is exactly the anchor" to "prediction contains the
anchor and drops the relation". It is a module-level guard called on the
normalised `p, g` **before** every credit rule, in the same position as the
shipped F2 guard.

```python
def _offset_anchor(g: str) -> str | None:
    """Return the date anchor after an offset relation, or None."""
    m = _OFFSET_SPLIT.search(g)
    if not m:
        return None
    anchor = g[m.end():].strip(" .,;:!?")
    return anchor if re.search(r"\d", anchor) else None


def _offset_relation_missing(p: str, g: str) -> bool:
    """True when gold is '<relation> <date>' and pred echoes the anchor
    without keeping the relation (anchor alone, or anchor plus other dates)."""
    anchor = _offset_anchor(g)
    if anchor is None:
        return False
    # The anchor must appear as a whole token sequence: '3 july 2023' must not
    # match inside '13 july 2023'.
    if not re.search(rf"(?<!\d){re.escape(anchor)}(?!\d)", p):
        return False
    # If the prediction states any offset relation, it is answering the
    # relation, not echoing the anchor; leave it to the ordinary rules.
    return _OFFSET_SPLIT.search(p) is None
```

`_OFFSET_SPLIT` is unchanged:

```python
_OFFSET_SPLIT = re.compile(
    r"\b(?:before|after|prior\s+to|following|earlier\s+than|later\s+than|preceding)\b"
)
```

The shipped exact predicate `_offset_anchor_echo` is retained unchanged as the
historical F2 predicate (used by `rescore_scorer_defects.py` and its tests). F3
strictly subsumes it: an exact anchor is an anchor with no relation word.

**Deliberately not done in F3:**

- No change to `_OFFSET_SPLIT`, to the date/numeral/month guards, or to any
  credit rule.
- No attempt to reject a *wrong-direction* relation (`after` against a gold that
  says `before`); that is a different defect and is not measured here.
- No attempt to resolve or compare the anchor period; the guard only asks
  whether the relation was dropped.

## 3. Population, harness, scoring

- **Population A (stored runs):** every stored
  `benchmark_results/locomo_full_*.json` run, using each stored
  `(predicted_answer, ground_truth)` pair. De-duplicated by `(pred, gold)` for
  the gate table; per-run rows are also reported.
- **Population B (gate-note):** every `(pred, gold)` pair in
  `benchmark_results/audit_gate_note/20261203_000817_gate_note_fix_ab.json`
  (111 questions × 3 arms × 3 repeats), de-duplicated by `(pred, gold)`.
  Population B exists because the motivating `conv-26-qa-033` answer lives there
  and not in a stored run.
- **Old scorer:** `git show <old-ref>:scripts/benchmarks/eval_locomo_full.py`.
  For the confirmatory run `<old-ref>` is the commit this protocol is registered
  in.
- **New scorer:** the working-tree `scripts/benchmarks/eval_locomo_full.py`.
- **Harness:** `scripts/benchmarks/rescore_offset_broad.py` loads both sources,
  scores every pair under both, and writes the artifact. It mutates no stored
  run, no stored `is_correct` flag, and no runtime default.
- **Attribution:** each flip records the source, question id (where available),
  prediction, gold, the parsed relation and anchor, whether the prediction
  contains the anchor, and whether it keeps a relation word.

## 4. Pre-registered gates

Declared before the first confirmatory score. No threshold moves after the run.

- **G1 (no new credits).** Across the de-duplicated population, the number of
  `wrong -> correct` pairs is **0**. (F3 only adds an early rejection, so this is
  structural; it is still measured.)
- **G2 (all flips are anchor echoes).** Every `correct -> wrong` flip satisfies
  `_offset_relation_missing(pred, gold)`, the prediction contains the anchor, and
  the prediction contains **no** `_OFFSET_SPLIT` relation word. Any flip that
  fails this is a false negative and fails the gate.
- **G3 (relation-keeping answers survive).** Among pairs whose gold has an
  offset anchor, whose prediction contains the anchor, and whose prediction
  keeps a relation word, **0** pairs change verdict. This is the population the
  guard must not touch; it is counted explicitly.
- **G4 (headline).** The pinned official LoCoMo **54.94%** F1 is the upstream
  token-F1 path (`scripts/benchmarks/score_locomo_official.py` /
  `locomo_scorer.py`), which does not import `eval_locomo_full`. The run confirms
  that this path cannot move. The binary `is_correct` per-run deltas are reported
  in full, including the newest full run.
- **G5 (gate-note consequence, reported not used).** Re-score the A/B/C
  population under F3 and report the new majority counts and the changed
  questions. This is a **consequence** of shipping the guard, not evidence for
  it, and must not be used to justify the guard.

## 5. Decision rule

- Ship **F3** only if **G1–G4 pass**.
- If a gate fails, F3 is **rejected**: it is not shipped, and the failing pairs
  are recorded. A rejected fix is a deliverable, not a retry with a moved
  threshold.
- **No threshold in this document moves after the run.**
- The official **54.94%** is re-confirmed as a different scoring path, not
  re-derived. Only binary `is_correct` numbers that this matcher produces move,
  and they are reported per run.

## 6. Result

**Run:** `python scripts/benchmarks/rescore_offset_broad.py --old-ref 5775147`
(65 stored runs / 26,010 pairs / 4,854 unique; gate-note 111 rows / 999 pairs).
**Artifact:** `benchmark_results/scorer_audit/20261205_offset_broad_rescore.json`.

| gate | verdict | evidence |
|---|---|---|
| **G1** no new credits | **PASS** | 0 wrong→correct across the de-duplicated population |
| **G2** all flips are anchor echoes | **PASS** | 6 flips (3 unique stored + 3 gate-note repeats), all satisfy `_offset_relation_missing`, all contain the anchor, none keeps a relation word |
| **G3** relation-keeping answers survive | **PASS** | 72 pairs contain the anchor and keep a relation word; **0** change verdict |
| **G4** headline | **PASS** | neither `score_locomo_official.py` nor `locomo_scorer.py` imports `eval_locomo_full`; the upstream F1 path cannot move |

- **Stored unique pairs:** **2,072 → 2,069** binary correct (3 removed false
  credits, 0 added). The three removed credits are all anchor echoes with extra
  dates or a period mismatch:

  | prediction | gold | anchor |
  |---|---|---|
  | `22 November, 2023` | `few days before November 2023` | `november 2023` |
  | `Last week on 9 June, 2023` | `The week before 9 June 2023` | `9 june 2023` |
  | `25 January 2023` | `a few years before 2023` | `2023` |

- **Per-run binary deltas:** 12 stored runs move, by −1 or −2 each; the remaining
  53 are unchanged. The newest full run
  (`locomo_full_20261023_010055.json`, n=1,986) moves **962 → 961 (−1)**.
- **Motivating case:** the gate-note arm-A answer
  `3 July 2023, 14 August 2023` against `The week before 3 July 2023` is now
  **wrong** in all 3 repeats. This is the anchor plus unrelated dates with the
  relation dropped; the exact-anchor F2 guard missed it.
- **Gate-note consequence (G5, reported not used):** the A/B/C majorities move
  from **A 40 / B 41 / C 42** to **A 39 / B 41 / C 42**. Only
  `conv-26-qa-033` changes (A true→false); B and C are untouched because their
  answers keep the relation. Under the pre-registered gate-note rule, **C
  remains selected**; the paired B-vs-C counts are unchanged (1 vs 2, p=1.0).
  This is a consequence of the guard, not evidence for it.

F3 passes all four shipping gates and is **shipped**. No stored run, stored
`is_correct` flag, or registry artifact was rewritten: the artifact is the
re-score. The pinned **54.94% F1 is unchanged** because it is the upstream token
F1 path, not `score()`; only the binary `is_correct` numbers that this matcher
produces move, and they are reported per run above.
