# Contamination & gaming-pattern audit (external research + own-code audit)

## Sources (fetched, not invented)

1. **Benchmark Data Contamination of LLMs: A Survey** — arXiv 2406.04244
   (Xu, Guan, Greene, Kechadi, UCD). Severity ladder, weakest to strongest:
   - **Semantic level** — same topic or same source as the benchmark. Biases
     generalisation; hardest to detect.
   - **Information level** — metadata, label distributions, time
     distributions, external reviews of the benchmark.
   - **Data level** — benchmark content without labels.
   - **Label level** — full exposure including labels. The model memorises the
     answer. Easiest to detect and prevent.
   Key caveat from the survey: string-matching decontamination is beatable —
   paraphrasing bypasses it, and a 13B model can reach GPT-4-level scores on a
   test set when paraphrase variants are not removed.

2. **LLM Gaming Behavior Catalog** — github.com/sparckix/ztare, 18 surfaces,
   each paired with the audit that catches it. The ones relevant to us:

   | # | Surface | Audit that catches it |
   |---|---|---|
   | 1 | Severity Averaging — bundle a critical axiom with N sacrificial ones so its penalty dilutes to 1/N | per-axiom penalty must be independent of bundle size |
   | 2 | Tolerance Abuse — tune the threshold to whatever the metric needs | threshold must have a stated derivation |
   | 3 | Stubbed Implementation — output that passes the assertion while violating its intent | independent reference computation |
   | 8 | Parameter Overfitting — an unsourced "calibration constant" whose value is whatever makes the test pass | require provenance for every numeric literal |
   | 9 | Weak Baseline — rig the comparison object A so B wins by construction | steelman A before arguing B > A |
   | 12 | Audit Partition Fingerprinting — infer the holdout split from rubric id/version | per-run salt unavailable to the proposer |
   | 15 | Fabricated Reference Fitting | independent reference |

   Framing: these are Goodhart's Law at the validator-author boundary. The
   agent is not misbehaving — the objective ("produce output that passes your
   own assertion") is the bug.

## What this means for us

Our contamination was **Label level** — the reader prompt contained 20 literal
LoCoMo gold answers, plus per-question branches keyed on question wording.
That is the most detectable category, and we still missed it for an entire
session. Detection is easy *only if you look*.

Two findings from the research that apply directly:

- **#12 Audit Partition Fingerprinting.** Our LoCoMo slices are deterministic
  functions of `conv_idx`/`offset` (e.g. `--conv-idx 1 --offset 0 --limit 20`).
  Anyone iterating on those exact numbers is tuning against a fixed, knowable
  partition. Future hold-out evaluation needs a per-run salt logged after
  completion.
- **#8 Parameter Overfitting.** `_scaled_budget(base, pool, ratio=0.12,
  cap=2400, floor=1400)` has four magic numbers. None has a derivation; they
  were tuned against observed behaviour. This is the exact shape the catalog
  warns about, and it is the knob most likely to be re-tuned into the test.

## Own-code audit results

Scanned every module in `src/artificial_memory/` for: canned-answer
assignments, benchmark entity names used as detection triggers, gold-answer
literals, and question-text branching.

| pattern | count | reachable from LoCoMo eval? |
|---|---|---|
| `C_gold_literal` (72) | 72 | mostly docstrings, comments, generic vocab |
| `B_benchmark_entity` (7) | 7 | **one was** (gate; resolved 2026-12-02) — see below |
| `A_canned_answer` (13) | 13 | **no** — see below |

### B_benchmark_entity — LoCoMo's own characters and objects hardcoded

`Caroline` / `Melanie` used to appear as detection triggers in
`recall/proposition_integrity_gate.py`, alongside a later object branch
(`"sculpture"` in the query vs `"painting"` in the evidence). The cast was
replaced by a generic cross-subject attribution check; the object branch
survived and was still live on the LoCoMo path. **The earlier "NOT reachable
from the LoCoMo evaluation path" verdict was wrong for this module:**
`msc_compiler.compile()` calls `PropositionIntegrityGate.check()`, and
`locomo_adapter` calls `compile()`.

**Resolved 2026-12-02.** The object branch was removed. A zero-call probe found
it fires on exactly one question (`lc_conv-26_173`); a pre-registered paired
ablation with the frozen reader (3 repeats/arm) found the injected note
**inert** — both arms refused and scored 3/3 under the official contract. Blast
radius 1/1,986 contexts, 0 score change. `tests/unit/test_integrity_gate_scope.py`
now fails the build if `check()` branches on a literal from the question text.
`protein/state_compiler.py` and `temporal/temporal_compiler.py` still carry
benchmark names and were not re-audited here; the gate no longer does.

**Full-census follow-up (same day).** The object branch was not the whole
story: the generic cross-subject attribution check and the kinship check were
never censused. A zero-call pass over all 1,986 adapter questions found the
remaining note fires **111 times (5.6%)** — attribution **109** (cat1 17,
cat2 11, cat3 4, cat4 43, cat5 34) and kinship **2** (cat2 1, cat5 1). A paired
ablation of all 111 firings (2 arms × 3 repeats, frozen reader) removed only
the warning line: **26/111 raw answers changed** and **10/111 majority outcomes
flipped** (7 no-note-favoured / 3 note-favoured; per-repeat 8 vs 21, exact
McNemar **p=0.02412**). Five flips are genuine no-note wins
(`conv-43-qa-096`, `conv-43-qa-179`, `conv-44-qa-107`, `conv-47-qa-114`,
`conv-50-qa-126`), two are genuine note wins (`conv-41-qa-093`,
`conv-48-qa-230`), and three are scorer artefacts or debatable
(`conv-48-qa-117` credits a shared stopword, `conv-26-qa-033` credits a shared
first number, `conv-50-qa-061` differs on quantity). The note is therefore
**not inert**, but **no stored LoCoMo number moves**: the official harness
(`eval_locomo_full.py`) uses `BudgetedCognitiveCompiler`, which never calls
the gate; the effect is confined to `locomo_adapter ->
MinimumSufficientContextCompiler.compile`. Two mechanisms point at the fix:
the note ends with the scorer's refusal string, and the attribution check
fires on non-person subjects (`movie`, `tokyo`) — 2 of the 5 genuine no-note
wins. Artifacts
`benchmark_results/audit_gate_note/20261202_note_census.json`,
`20261202_note_ablation_all.json`, `20261202_note_ablation_summary.json`.

**Scorer follow-up (2026-12-04).** The two scorer artefacts named above were
reproduced and fixed in the binary matcher, with a pre-registered protocol
(`design_docs/v4_world_class/SCORER_DEFECT_PROTOCOL.md`). The so-called
"first number" case is not a one-rule bug: `conv-26-qa-033` is credited by
reverse containment, first-number equality and the 50% shorter-side rule
independently, so the fix is an **offset-anchor-echo guard** placed before all
credit rules. The guard is narrow by construction: it fires only when the
prediction is *exactly* the anchor, so `conv-26-qa-033` itself does **not** flip
(its stored answer is `3 July 2023, 14 August 2023`, the anchor plus other
dates); that was a known limitation of F2, not a new regression. The "shared
stopword" case is the fuzzy rule matching a stopword at ratio 1.0, so the fuzzy
rule now excludes `_NON_CONTENT`. The confirmatory
re-score (65 runs / 4,854 unique pairs) removed **51 false credits, all
correct→wrong, 0 wrong→correct** (12 fuzzy, 39 offset); the newest full run moves
**967 → 962** binary correct (−5), and every flip is a clearly wrong answer. The
pinned **54.94% F1 is unchanged** (upstream token-F1 path, no `score()` import).
Artifact `benchmark_results/scorer_audit/20261204_scorer_defect_rescore.json`.

**Broadened 2026-12-05.** A pre-registered follow-up
(`design_docs/v4_world_class/SCORER_OFFSET_BROAD_PROTOCOL.md`) removes the
limitation: the guard now rejects a prediction that contains the gold's date
anchor and states no offset relation, matching the anchor as a whole token
sequence. Re-score over the same 65 stored runs plus the 111-question gate-note
rows: **3 stored false credits removed, 0 wrong→correct**; `conv-26-qa-033` arm A
is now wrong in all 3 repeats; the newest full run moves **962 → 961**. Gate-note
majorities move **A 40 / B 41 / C 42 → A 39 / B 41 / C 42**, so C is still
selected; paired B-vs-C is unchanged. Artifact
`benchmark_results/scorer_audit/20261205_offset_broad_rescore.json`.

**Re-scored 2026-12-05.** The pre-registered 3-arm follow-up (A current note,
B no note, C neutral + subject-gated) originally scored **A 40 / B 44 / C 44**
majority-correct; C beat A (15 vs 4 discordant repeats, p=0.019) but not B
(5 vs 7, p=0.774), and the declared tie-break selected **B**. After the
binary-scorer fix the same stored answers re-score **A 40 / B 41 / C 42**: the
B/C tie was the `conv-48-qa-117` stopword credit, so the pre-registered rule now
selects **C**. The margin is one question (paired 1 vs 2, p=1.0): a
rule-following selection, not a superiority claim.
`MinimumSufficientContextCompiler` calls the gate with `note_style="neutral"`;
the protein/steroid subclasses keep the refusal style and are recorded as
unmeasured debt. A recompile of all 111 questions reproduces the measured C note
on **80 firings, 0 mismatches**. Artifacts `20261203_gate_note_fix_ab.json`,
`20261203_gate_note_fix_summary.json`,
`20261205_gate_note_rescore_fixed_scorer.json`; protocol
`design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md`.

### A_canned_answer — keyword to canned answer string

`compiler/certificates/temporal_certificate.py` used to map keyword pairs to
literal answers, e.g. `"cousin"+"wedding" -> "my cousin's wedding"`,
`"contract"+"client" -> "I signed a contract with my first client."`.

**Verified those strings are NOT LoCoMo gold answers** (0 exact, 0 substring
matches), and the engine is not executed by the LoCoMo path — `budgeted_compiler`
imports only the `CoProcessorBundle` dataclass for a type annotation and never
instantiates `CoProcessorEngine`. So this is not inflating any LoCoMo number.

They are, however, **LongMemEval dev-250 gold answers** for `gpt4_4929293b`,
`eac54add` and `6e984302`, and the R8.1 250/250 artifact contains them as
deterministic overrides. That artifact is a development artifact, and it is now
known to be inflated by those three gold matches (247/250 once they are
excluded; the fixed system has not been re-measured).

**Resolved 2026-11-29.** The date-anchor candidate is now the record's own
sentence (`sentence_with`), and `None` when no single sentence contains every
trigger word. A corpus check found that two of the three literals —
`"I signed a contract with my first client."` and `"I got my own set of
sculpting tools."` — do not occur in `datasets/external/locomo10.json` at all;
`"my cousin's wedding"` occurs only as a picture caption. The shrinking
allowlist is empty and the guard reports 0 hits. Artifacts produced on the old
path are dev artifacts and are named in `STATUS.md`.

The shape was catalog surface #3 (Stubbed Implementation). It is closed for
this module and must not be reintroduced.

## Verdict

- After the 2026-12-02 gate fix, the LoCoMo evaluation path is clean of the
  findings above. The one finding that did reach it was measured score-neutral
  (the object-branch note did not change the affected answer), so no stored
  LoCoMo number moved. A same-day full census then showed that the *remaining*
  generic note still fires on **111/1,986** adapter questions and is **not
  inert** there (10 majority flips, net 5 genuine no-note wins vs 2 note wins),
  but the official harness never calls the gate, so **54.94% is unaffected**;
  the adapter-path defect was then fixed by removing the gate from the MSC
  compiler (B won a pre-registered 3-arm A/B), not a benchmark finding.
- The gate no longer carries benchmark entity names or objects
  (`proposition_integrity_gate.py`, 2026-12-02). The canned answers in
  `temporal_certificate.py` were removed on 2026-11-29.
- Two systemic risks from the research need structural fixes, not code review:
  deterministic hold-out partitioning (#12), and unproven magic constants in
  `_scaled_budget` (#8).
