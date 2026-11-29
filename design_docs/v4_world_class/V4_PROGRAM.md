# V4 Program — from a deflated measurement to engine coverage

Status: **program document + measurement correction.** This replaces the score
interpretation in `README.md` for research purposes. It contains no capability
claim that was not measured on the pinned official harness in this session.

Every number below was produced by `scripts/benchmarks/score_locomo_official.py`
(the pinned upstream `third_party/benchmarks/locomo/task_eval/evaluation.py`,
`metric=f1`) over stored predictions. Nothing was regenerated, edited or dropped.

---

## 1. The premise to correct first

The starting belief was "we are far behind Mem0 (92.5 on LoCoMo)". That comparison
is not available yet, and quoting it as a target is unsafe:

| system | published | judge / protocol | comparable to our F1? |
|---|---|---|---|
| Mem0 | LoCoMo 92.5 | LLM-as-a-Judge, gpt-4o-mini, 10 runs | no |
| Zep / Graphiti | DMR 94.8 | different benchmark, LLM-backed | no |
| Letta | LoCoMo 74.0 | third-party mirror, gpt-4o-mini answerer **and** judge | no |
| Cognee | BEAM 0.79 / 0.67 | BEAM, LLM judge, n=20 | no |
| Lethe | official token F1 | deterministic matcher, local 7B reader | — |

`design_docs/re_engineering_sprint/consolidated_decision.md` already records this.
The only fair comparison route in this repository is the **P2 arena**
(`scripts/benchmarks/p2_external_arena.py`): every player shares one frozen answer
LLM, one frozen extraction LLM, one frozen embedding model, a 2,000-token budget
and one scorer. Until that runs with a real LLM, "we are behind" is a feeling.

---

## 2. Measurement: the current run, on the official protocol

Run `benchmark_results/locomo_full_20261023_010055.json` (rev `4ed8d4e`,
1,986 questions, `--cond R7`), re-shaped to the official `question_id` scheme
(`lc_conv-26_52` -> `conv-26-qa-052`) and scored by upstream code:

| category | n | official F1 |
|---|---:|---:|
| multi-hop | 282 | 32.03% |
| temporal | 321 | 59.90% |
| open-domain | 96 | 22.12% |
| single-hop | 841 | 52.20% |
| adversarial | 446 | **0.00%** |
| **ALL** | **1,986** | **37.41%** |
| ALL (no cat5) | 1,540 | **48.24%** |

The v0.3.0 artifact (`locomo1540/temporal321_rules_commit_7b_postfix.json`,
cats 1-4 only) scored on the same protocol:

| category | v0.3.0 | current | delta |
|---|---:|---:|---:|
| multi-hop | 33.97% | 32.03% | -1.94 |
| temporal | 56.33% | 59.90% | **+3.57** |
| open-domain | 24.76% | 22.12% | -2.64 |
| single-hop | 59.31% | 52.20% | **-7.11** |
| ALL (no cat5) | **51.89%** | **48.24%** | **-3.65** |

So the R7 rebuild improved temporal reasoning and lost more on single-hop. That
regression is a concrete, measured target — not a mystery.

**The 48.7% "LoCoMo" headline is not a LoCoMo score.** It comes from the in-house
binary matcher, which for cat5 uses `adversarial_answer` as gold (see §3). The
official-comparable numbers are the table above.

---

## 3. The measurement defect (found this session, verified)

### 3.1 cat5 gold is the adversarial distractor

`scripts/benchmarks/eval_locomo_full.py:97`:

```python
gold = qa.get("answer", qa.get("adversarial_answer", ""))
```

LoCoMo category 5 stores **no** `answer`; it stores only `adversarial_answer`. The
pinned official harness (`evaluation.py:217-221`) scores cat5 as:

```python
if 'no information available' in output.lower() or 'not mentioned' in output.lower():
    score = 1
else:
    score = 0
```

Consequence: the in-house matcher **rewards emitting the wrong option**. In the
current run, 126 cat5 questions are "correct" only because the prediction matched
the distractor; upstream scores all of them 0. The category is therefore reported
at 28.3% in-house while its official value is **0.00%**.

This also retroactively explains `docs/BASELINE_locomo_clean.md`'s observation
that the contaminated prompt "produced fluent hallucinations and scored them as
correct" on cat5. Part of that was leakage; part of it was this inversion.

### 3.2 Refusal lexical form does not match the contract

Of 436 refusals, 248 are on cat5 — the category where refusal is *always* the
correct behavior. The system says `I don't know.`, which upstream does not accept.

Measured projection, produced by rewriting **only** the refusal string on the
stored predictions (no other change) and re-scoring with upstream code:

| variant | cat5 | ALL (1,986) | cats 1-4 |
|---|---:|---:|---:|
| current | 0.00% | 37.41% | 48.24% |
| refusal form -> `not mentioned` | 55.61% | **49.91%** | 48.27% |

**+12.50 pt, for free, with no change to any category 1-4 answer.**

This is a *format* fix, not a capability gain, and must be reported as one. It
also must not be implemented by rewriting predictions inside the scorer — that
would be metric manipulation. The system itself emits the canonical refusal.

### 3.3 The holdout denominator needs one definition

`benchmark_config/holdout.yaml` counts cats 1-4 only (conv-42: 199, conv-48: 191,
total 390). The official wrapper counts all categories (499). Both are correct
for their stated scope; every report must say which one it uses.

**Both are now spent (M22).** The 553 M10 split, the 390 config split and LME's
250-question split all score 100% of their questions in existing artifacts, and
the underlying datasets are 100% scored (1986/1986 and 500/500). The seal and its
audit are the authority: `benchmark_config/eval_seal.json`,
`benchmark_results/am_current/holdout_audit.json`,
`design_docs/v4_world_class/M22_EVAL_PROTOCOL_FREEZE.md`.

Artifacts: `benchmark_results/official_locomo_score_v4r7_aligned.json`,
`..._v4r7_refusal_form.json`, `..._v030_rules_commit.json`.

### 3.4 M0 status — implemented

`scorer_protocol: locomo_official_v1` is now the harness default:

- `load_questions` no longer falls back to `adversarial_answer`; the distractor
  is carried in its own field and never compared as gold.
- `score_question` applies the upstream category-5 refusal contract, and is
  deliberately **stricter** than the normaliser so the in-house number can never
  be more lenient than the official one.
- The harness emits a canonical refusal (`not mentioned`) whenever the reader
  declines, and records `predicted_answer_raw` + `refusal_normalized` so the
  format change stays auditable.
- Tests: `tests/unit/test_locomo_cat5_protocol.py` (21 cases), existing
  `test_locomo_eval_scorer.py` unchanged and green.

Re-scoring the frozen 2026-10-23 run with the new protocol reproduces the
projection exactly: binary **1,089/1,986 = 54.83%** (cat5 248/446 = 55.6%),
official F1 **49.91%**.

### 3.5 Artifacts outside this log: the R8.1 dev-250 run

`benchmark_results/pipeline_v4/lme_dev250_v4_R8.1.json` reports 250/250 (100%) on
LongMemEval **dev-250** and is the artifact behind the tag
`v4-r8.1-perfect-score`. It is not part of the measured program above and must
not be cited as a benchmark result:

- it is scored on **dev**, the split used for development, not on holdout;
- **56 of 250 answers (22.4%)** are deterministic overrides, so the run measures
  the override table as much as the reader;
- the program's own dev-250 reference is `lme_dev250_v4_R7.json` (88.0%), which is
  the number the cross-benchmark guard in §7 uses;
- 100% on all six question types of a 250-question dev slice is a saturation
  signal, not a capability signal. A score at the ceiling on tuned data carries
  no information about transfer.

Standing rule: dev saturation is a reason to stop tuning on that split, not a
result to publish. The tag stays for provenance; the claim does not.

---

## 4. Where the loss is

Current official F1, with the engine-recoverable share from
`benchmark_results/failure_atlas/engine_roadmap.md`:

| cluster | n | status | owner |
|---|---:|---|---|
| plural / list union across turns | 311 | gold in context for 262 | CountingEngine (extension) |
| evidence present, no engine owns the shape | 288-433 | all gold in context | none (new shape) |
| `when_date` binds wrong turn | 104 | 101 gold in context | TemporalAlgebra + binding check |
| attribute resolver wrong | 111 | 87 gold in context | EntityAttributeResolver (precision) |
| gold absent from context | 157 | 0 recoverable | retrieval — **not now** |
| cat5 refusal (n=446) | 446 | refusal always correct | sufficiency gate (unwired) |

In-house decomposition of the same run: committer claims 312 (59.3% precise),
reader answers 1,674 (46.7%), 436 refusals (0.2%). List-gold questions: 521 at
36.9% binary.

### 4.5 M1 result — deterministic refusal gates are a measured NO-GO

Three gates were built and priced on the frozen contexts, paired against the
stored run, dev scope (1,487 questions), official F1. Delta = (category-5 newly
refused) - (category-1-4 credit lost).

| gate | rule | best delta | cat5 F1 | single-hop F1 |
|---|---|---:|---:|---:|
| `subject_absent` | best-matching line never names the subject | **-1.11 pt** | 54.0 -> 63.2 | 52.5 -> 46.8 |
| `predicate_object` | no subject-turn binds the asked predicate + objects | **-5.34 pt** | 54.0 -> 71.8 | 52.5 -> 39.5 |
| `predicate_absent` | subject missing from the line's opening clause | worse (superset) | — | — |

Every variant buys category-5 recall with single-hop precision. The cause is
structural, not a tuning failure: this corpus distributes one fact across several
turns ("charity race" in one, "realize" in another), so a single-turn binding test
refuses questions the Reader answers correctly by joining turns. **Surface-string
attribution gating cannot be the refusal mechanism.** The remaining options are a
Reader-side sufficiency verifier (one extra call) or a proposition-level IR path;
both are new measurements, not a retry of this one.

Artifacts: `benchmark_results/refusal_gate/*.json`,
`scripts/benchmarks/measure_refusal_gate.py`.

### 4.6 B1 measurement — the list cluster is compiler-bound before it is engine-bound

Measured on the current pipeline (frozen contexts, 0 LLM), list-gold cats 1-4
(n=445):

| group | n | correct |
|---|---:|---:|
| committer claims | 97 | 59 (60.8% precision) |
| reader answers the rest | 348 | 114 (32.8%) |
| multi-hop lists (cat1) | 160 | 21 (13.1%) |

Gold-item availability, matched exactly against the text:

| category | items in compiled context | items in full conversation |
|---|---:|---:|
| cat1 (multi-hop lists) | 40.1% | **64.6%** |
| cat4 (single-hop lists) | 64.7% | 79.5% |
| cat2 (temporal lists) | 55.7% | 2.6% (derived dates; the compiler adds them) |

For cat1: 76 of 160 questions lose at least one item that exists in the
conversation; **129 available items are dropped by retrieval/compilation**; the
"all items present" ceiling is 25 questions in the compiled context versus **62**
in the conversation. `--second-pass` moves this by **+1 item / +1 question** at an
unchanged token budget, so the existing enumeration pass is not the lever — the
budget/selection is.

Consequence: B1's order is inverted. Build the **enumeration recall** step first
(B0), keeping the union engine for after the items are actually in the context.
B0 is measurable at 0 LLM calls (item recall), which makes it the cheapest
high-volume lever in the program.

Three variants were then frozen on the same 160 questions (`--budget-scale` is a
measurement knob; 1.0 is unchanged):

| variant | items in context | fully answerable | mean tokens |
|---|---:|---:|---:|
| baseline | 205/511 (40.1%) | 25/160 | 1,442 |
| budget x2 | **253/511 (49.5%)** | **32/160** | 2,887 |
| `--second-pass` | 206/511 (40.3%) | 26/160 | 1,442 |
| `--second-pass` + budget x2 | 251/511 (49.1%) | 30/160 | 2,888 |

So the token budget is a real but partial lever (+48 items, +7 answerable
questions, for 2x tokens), and the existing second pass is not a lever at any
budget. §4.7 records the candidate pool to attribute what is left.

### 4.7 The loss is attributed, and two compiler defects are now fixed

With the pool recorded (`--freeze-pool`), cat1's 707 gold items classify as:

| bucket | items | share | stage that could fix it |
|---|---:|---:|---|
| IN_CONTEXT | 234 | 33.1% | already available |
| **POOL_ONLY** | **127** | **18.0%** | compilation selection |
| CONVERSATION_ONLY | 32 | 4.5% | retrieval |
| ABSENT | 314 | 44.4% | paraphrase / genuinely absent (exact-match upper bound) |

So selection, not retrieval, is the addressable stage. The budget–recall curve on
the 160 list questions:

| budget | items in context | fully answerable | mean tokens |
|---|---:|---:|---:|
| x1 | 205/511 (40.1%) | 25 | 1,442 |
| x2 | 253/511 (49.5%) | 32 | 2,887 |
| x3 | 263/511 (51.5%) | 36 | 4,331 |
| x5 | 290/511 (56.8%) | 42 | 7,203 |

The ceiling from the conversation is 64.6%, so the budget explains nearly all of
the remaining gap, at a cost that climbs steeply after x2.

Two real defects were found on the way, both in the selection path, and both are
now fixed behind an opt-in switch so that the default path stays byte-identical:

1. **`_bundle_names_subject` ignored the speaker label.** A first-person turn
   ("I hiked to the forest") contains no name, so the enumeration escape hatch
   was blind to exactly the turns it was written for. The speaker now counts.
2. **Admission was re-dropped by the second gate.** The escape hatch let a
   bundle past the first gate, and the next gate ("no new query words, no anchor
   score -> skip") removed it. Enabling admission therefore moved recall by
   exactly zero. Both gates now honour it.

With those fixed, admitting the queried person's turns still changes nothing at
x1 or x2 — because the budget, not admissibility, is binding: of the dropped
items, 65 sit only in the subject's turns, 31 in both, 9 only in the other's, and
they do not fit. Tests: `tests/unit/test_subject_admission.py` (7 cases).

### 4.8 B0 reader-level outcome: the costed gain is real but small, and the cheap fix is rejected

Item recall is a proxy. The only number that counts is the reader's score, so the
2x-budget variant was run end to end on cat1 (282 questions, 7B reader, 20 min),
then compared per question with the stored baseline under official F1:

| scope | questions | official F1 | delta | improved / worsened |
|---|---:|---:|---:|---:|
| all cat1 | 282 | 32.03% -> 34.39% | **+2.36pt** | 62 / 42 |
| **dev only** | **224** | **34.99% -> 36.66%** | **+1.68pt** | 47 / 35 |

The full-set figure is flattered by the held-out conversations; the dev figure is
what may be claimed, and it is +1.68pt on 14% of the benchmark for **2x the
tokens and 2x the latency**. Binary accuracy did not move at all (86/282 in both
runs) — the gain exists only in partial credit. Not promoted.

The cheap version was also tested and rejected: admitting the subject's turns
*with* a gain bonus (8 and 16) moved item recall by +1 item, lost one
fully-answerable question, and in the traced case ("Where has Melanie camped?")
it dropped `mountains` from a context that previously contained it. A boost that
displaces real evidence is not a fix.

**B0 conclusion.** Enumeration recall is budget-bound, the budget is expensive,
and the reader converts only about a fifth of the incremental item recall into
score (+9.4pt item recall -> +1.68pt dev F1; a proportional conversion would have
been ~+8pt). This is the same conversion wall M6 measured. The next attempt
should construct the list answer from the evidence rather than show the reader
more of it.

### 4.9 The answer-provenance gate: first net-positive intervention (+4.33pt dev)

**The idea that failed three times was keyed on the QUESTION.** Ask "does the
subject have a turn containing the question's predicate?" and the answer is often
no for a correctly answered question, because this corpus spreads one fact across
turns. Key the test on the ANSWER instead and the signal is sharp: in the
adversarial category the reader returns the *other person's* fact, so the
answer's own wording appears only in the other speaker's turn.

Rule: name the single speaker the question asks about; take the answer's content
stems; find the best-matching dialogue line; if that line belongs to someone else,
the answer did not transfer and becomes a refusal. It never rewrites an answer.

Measured on dev (1,487 questions, official F1, paired against the stored run):

| threshold | F1 before | F1 after | delta | adversarial | single-hop |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 50.56% | 54.66% | +4.10 | 54.0 -> 79.8 | 52.5 -> 49.4 |
| **0.7** | **50.56%** | **54.89%** | **+4.33** | **54.0 -> 79.5** | 52.5 -> 49.9 |
| 0.9 | 50.56% | 54.72% | +4.16 | 54.0 -> 78.6 | 52.5 -> 50.0 |

Full set (1,986, reported not tuned), through the shipped module: 49.91% ->
**53.77% (+3.87pt)**. The cost is concentrated in single-hop (-2.9) and temporal
(-1.4); the gain is +24.9 on the adversarial category.

Guards that make it safe, each of which was a measured failure when absent:
date-shaped answers are out of scope (enforcing provenance on dates cost 7.8pt on
temporal); questions naming no single speaker, or naming both, are out of scope;
an answer whose wording is not traceable in the context is out of scope.

Shipped as `src/artificial_memory/skills/refusal_gate.py` (12 synthetic tests),
opt-in via `--refusal-gate`, and verified to reproduce the measurement **exactly**
(+4.331pt) through the shipped module rather than a copy of its logic.

**Further variants were tried and all were worse** — the gate is at a dev-local
optimum, and the search stops here rather than becoming threshold fitting:

| variant | rule added | dev delta |
|---|---|---:|
| **plain (shipped)** | — | **+4.33** |
| margin | the subject's own overlap must be < 0.7 x threshold | +3.68 |
| solo | the question must name exactly one person | +3.46 |
| actor | the subject must be the grammatical actor | +2.97 |
| any | provenance OR "answer not in the evidence at all" | +2.39 |
| untraceable | answer's wording appears nowhere in the evidence | -0.44 |

The trade-off is genuine rather than a tuning miss: every guard that protects
single-hop (-2.6pt of cost) removes more adversarial recall (+25.5pt of gain)
than it saves. `untraceable` is not even a hallucination detector in practice —
it mostly fires on answers that were already refusals.

A final parameter was swept on the merged full run (committer off): requiring the
answer to carry more content terms before the gate may fire. Minimum terms 1 / 2 /
3 give 54.94% / 54.54% / 53.02%, because the single-hop false refusals are
disproportionately one-term answers but so are the adversarial catches. The
shipped default stays at 1.

### 4.10 Cross-benchmark guard: LongMemEval, measured in both modes

The program requires that anything helping LoCoMo does not regress LongMemEval.
The LME dev contexts were compiled for the purpose (250 questions, 0.81 s each,
100% oracle recall, mean 6,932 tokens), then joined with the stored R7 dev run.

The first version of this guard was **vacuous**: the gate's parser required a
capitalised name, and LME renders `[session date] user: ...`, so it read 0 of 128
contexts. A guard that cannot run is not a pass. The parser now accepts role
labels, and first-person questions can be attributed to the user under an
explicit switch (`allow_roles`), which makes the gate applicable to agent memory:

| mode | contexts parsed | fires | LME accuracy | delta |
|---|---:|---:|---:|---:|
| **name-only (shipped default)** | 128/128 | 0 | 82.03% -> 82.03% | +0.00 |
| roles | 128/128 | 2 | 82.03% -> 80.47% | **-1.56** |

**Verdict: the shipped configuration passes; role mode is rejected as a default.**
The assistant legitimately restates the user's facts, so "the answer's wording
comes from the other role" is not evidence of misattribution in agent memory —
and the two questions it refused were correct. The guard is now a real measured
negative rather than a vacuous pass, and the shipped gate stays name-only, where
its provenance premise actually holds: two people with distinct identities.

Two defects were found while building this guard, both fixed and tested:

- `DateArithmeticEngine.calculate_recency` subtracted a `datetime` from a `date`
  and raised TypeError, aborting the entire 250-question cache build on one
  question. Normalised at the arithmetic boundary; 3 regression tests.
- `str.splitlines()` splits on U+2028 / U+0085, which occur inside LongMemEval
  messages, cutting JSONL rows in half. The LME reader splits on `"\n"` only.

Guard artifact: `scripts/benchmarks/measure_refusal_gate_lme.py`
(`benchmark_results/refusal_gate/lme_guard.json`).


---

### 4.11 The Reader-side support verifier: a pilot's +4.8 is +0.45 at scale

The one refusal mechanism left untested was a second model call that audits the
answer against the same evidence. The pilot (n=40) projected +4.8pt. The full dev
run is decisive: 1,173 answered questions, one extra 7B call each (~2 s), and the
pinned official evaluator on the same frozen predictions.

| policy | refused | official F1 | delta | won (cat5) / lost (cat1-4) |
|---|---:|---:|---:|---:|
| **gate (0 LLM calls)** | 133 | **54.89%** | **+4.33** | 87 / 31 |
| verifier | 290 | 51.00% | +0.45 | 77 / 113 |
| gate OR verifier | 377 | 53.42% | +2.86 | 132 / 138 |
| gate AND verifier | 46 | 52.47% | +1.91 | 32 / 6 |
| verifier beyond the gate | 244 | 49.09% | -1.47 | 45 / 107 |

**REJECTED.** The verifier buys 77 adversarial refusals and pays 113 correct
answers across categories 1-4 — it refuses inference and derived-date questions
that the benchmark rewards. Combining it never beats the gate alone: the union is
worse (+2.86), and the intersection is not additive (+1.91).

The pilot's +4.8 was small-sample noise on 8 questions per category. This is the
clearest demonstration in the program of why a pilot is not a promotion, and it is
recorded for that reason. The deterministic gate remains the only refusal
mechanism: equal or better, at zero LLM cost.

Artifacts: `benchmark_results/refusal_gate/policies_dev.json`,
`scripts/benchmarks/price_refusal_policies.py`.

### 4.12 P2 arena: the shipped runtime is last, and Simple RAG wins

The controlled arena compares five players on 200 planted-fact questions over a
520-turn history, with one frozen answer LLM, one frozen extraction LLM, one
2,000-token budget and one scorer. This is the fair comparison objective (3)
asked for, and it is the first time it has been run with a real LLM.

| player | accuracy | write tokens | read tokens | abstention rate |
|---|---:|---:|---:|---:|
| **Simple RAG** | **51.0%** | 0 | 485k | 27.0% |
| Mem0-style | 42.5% | 61.6k | 387k | 26.5% |
| Zep-style | 35.0% | 61.6k | 591k | 42.5% |
| HippoRAG-style | 26.0% | 61.6k | 628k | 61.5% |
| **AM v0.2.0** | **11.5%** | 0 | 431k | **86.5%** |

Per category, AM v0.2.0 scores 0% on factual recall, multi-session recall,
knowledge updates, temporal reasoning, distractor resistance, contradiction
handling and compression recovery; 15% on reflection; and 100% on abstention —
the one category that rewards refusing. **Its 11.5% is almost entirely the
abstention category.**

Two findings matter more than the ranking:

1. **The shipped runtime answers only 13.5% of questions.** This is not a subtle
   retrieval gap; the runtime almost always declines. Whatever the R7 research
   pipeline does (53.77% official F1 on LoCoMo), it is not what ships.
2. **The LLM-extraction baselines spend 61.6k write tokens and lose to a player
   that spends zero.** Write-side cleverness did not pay for itself here.

Caveats, stated because they bound the claim: the arena is synthetic and plants
sentences like "For project atlas the user said their preferred editor toolchain
is ripgrep", which lexical retrieval can match; `AM v0.2.0` is the runtime facade,
not the R7 pipeline; and one run is one run.

**Why the runtime abstains — diagnosed at 0 LLM calls.** Replaying the full
440-turn user history through the runtime facade and recalling the first three
factual questions:

| question | retrieved | what the context actually contains |
|---|---|---|
| project atlas, editor toolchain | 20 memories | the right project, the **wrong attribute** ("keeps an untouched backup") |
| project beacon, editor toolchain | 20 memories | beacon does not appear at all |
| project cinder, editor toolchain | 20 memories | the right project, the **wrong attribute** |

The planted facts are template-identical ("For project X, the user ..."), so
dense similarity barely separates them: the query ranks same-project siblings
above the asked relation. Simple RAG uses the same k=20 and scores 51%, so the
loss is not the retrieval budget — it is how the runtime stores and ranks
memories. That is a product defect, and it is the concrete next target.

**A lexical channel would recover most of it (0 LLM calls).** IDF-weighted lexical
recall@20 over the same 440 user turns, asking only whether the gold value
appears in the top 20:

| category | lexical recall@20 | AM accuracy today |
|---|---:|---:|
| knowledge updates | 100% | 0% |
| compression recovery | 100% | 0% |
| temporal reasoning | 100% | 0% |
| abstention (must refuse) | 100% | 100% |
| factual recall | 85% | 0% |
| distractor resistance | 85% | 0% |
| multi-session recall | 80% | 0% |
| contradiction handling | 0% | 0% |
| indirect recall | 0% | 0% |
| reflection / reinterpretation | 0% | 15% |

The three categories at 0% need reasoning rather than retrieval, so they are a
separate problem. For the rest, the evidence is reachable by a lexical ranker that
the runtime does not have. Blending lexical and dense scores in the runtime's
recall is the next engine change, and it can be measured at 0 LLM calls before any
arena rerun.

### 4.13 The fix: an IDF-weighted lexical channel in the runtime (+44pt, paired)

Root cause, read from the code after the diagnosis: `BasicRecallEngine` built its
candidate pool from resolution buckets (40 episodes + 20 semantic, `limit=40`),
**independently of the query**, and ranked what it got with unweighted word-set
overlap. On a topic with 440 facts the asked fact was usually not a candidate at
all, and common words ("the user") outvoted the rare one ("atlas").

The change, behind `RuntimeConfig.lexical_recall` (default `False`, so the frozen
baseline is byte-identical):

- the candidate pool also includes the topic's active memories (capped);
- ranking adds an IDF-weighted overlap over stemmed terms, normalised to 0..1 and
  scaled by 2.0, so a shared rare term outweighs many shared common ones.

Measured, paired on the identical 50-question arena subset (`--limit 5`, same
questions, same LLM, same budget):

| configuration | accuracy | retrieval ms | read tokens |
|---|---:|---:|---:|
| lexical off (shipped default) | **10.0%** | 16.3 | 106k |
| lexical on | **54.0%** | 70.2 | 366k |

And at 0 LLM calls, gold-in-context over all 200 questions rose from **11% to
75%** (§4.12 table).

The cost is honest: 4x retrieval latency and 3.4x read tokens, because the context
now contains relevant evidence instead of 20 short irrelevant memories. That is
the mechanism working, not a regression.

**Full 200-question confirmation** (same arena, same LLM, one run each):

| player | accuracy | read tokens | retrieval ms |
|---|---:|---:|---:|
| **AM v0.2.0 with the lexical channel** | **53.0%** | 1,463k | 73.2 |
| Simple RAG | 51.0% | 485k | 9.7 |
| Mem0-style | 42.5% | 387k | 20.9 |
| Zep-style | 35.0% | 591k | 2.7 |
| HippoRAG-style | 26.0% | 628k | 25.4 |
| AM v0.2.0 as shipped | 11.5% | 431k | 17.7 |

Per category, the same change turns 0% into: factual recall 100%, multi-session
recall 100%, knowledge updates 85%, indirect recall 85%, distractor resistance
80%, compression recovery 70%. **Abstention falls from 100% to 10%** — the system
now answers instead of declining, which is the whole point and also the new
problem: it now answers questions that should be refused. That is the same
sufficiency question this program met on LoCoMo's adversarial category, and it is
the next target.

**Do not overclaim this.** The failure was diagnosed *on this arena* and the fix
was validated *on this arena*; one run each. §4.14 measures the same mechanism
out-of-sample on real dialogue, where the direction holds and the magnitude does
not. The honest statement is "the diagnosed mechanism is real and worth 41.5pt
here", not "the product is now world-class".

Tests: `tests/unit/test_lexical_recall.py` (5 cases, including one that asserts the
off path is unchanged). Flag: `--am-lexical` in the arena runner.

### 4.14 Out-of-sample: the lexical channel helps on real dialogue too (+16.7pt)

The arena result was in-sample for the mechanism. To test it on a corpus it was
not designed against, the SHIPPED runtime was run over a LoCoMo conversation
(conv-26: 419 turns, 60 questions), asking one question at 0 LLM calls: does the
recalled context contain the gold answer?

| channel | gold reached | mean tokens | retrieval ms |
|---|---:|---:|---:|
| dense-only | 0/60 (0.0%) | 1,072 | 14 |
| **lexical** | **10/60 (16.7%)** | 1,964 | 80 |

Direction generalises: dense-only reaches nothing on real dialogue, the lexical
channel reaches some. Magnitude does not: 16.7% here versus 75% on the synthetic
arena, because real dialogue paraphrases and spreads a fact across turns. The
runtime also remains far below the R7 pipeline's retrieval — that is the honest
gap between "the product" and "the research harness".

Artifact: `scripts/benchmarks/probe_runtime_recall_locomo.py`.

### 4.15 Date binding as a deterministic engine: rejected by its own ceiling

B2 was "bind the date anchor to the turn whose content matches the event". Its
ceiling was measured first, on the 318 temporal questions:

| measure | count |
|---|---:|
| gold anywhere in the compiled context | 199 / 318 (62.6%) |
| **gold in the single best event-matching turn** | **74 / 318 (23.3%)** |
| answered correctly by the current pipeline | 194 / 318 (61.0%) |

A deterministic single-turn binding would be **worse than doing nothing** (23%
ceiling against a 61% pipeline). The temporal failures are not "the anchor was
attached to the wrong turn"; they are multi-turn synthesis that the pipeline
already does better than any lexical rule. B2 is closed before any code was
written.

### 4.16 The runtime's "answers too much" is not a lexical-threshold problem

After the lexical fix the runtime answers instead of refusing, and the arena's
abstention category fell 100% -> 10%. A cheap gate was tested: use the best
lexical match between question and recalled memory as a sufficiency score. It
does **not** separate the populations — abstention questions sit at 0.67 (mean,
median, p10 and p90 all 0.67), answerable at 0.63 mean / 0.70 median. The
unanswerable questions are lexically just as close as the answerable ones; what
differs is whether the specific fact is stated, which is the same sufficiency
question LoCoMo raised and the same one a score threshold cannot answer.

### 4.17 The committer was costing points: it is now opt-in (+1.16pt)

The deterministic committer answers a question only when an engine claims it, and
the reader answers the rest. Its own claims were never A/B'd against the reader on
the current pipeline. They are now: the same 312 questions, the same frozen
contexts, the reader answering instead (312 model calls, one run), paired official
F1.

| | committer answers | reader answers | delta |
|---|---:|---:|---:|
| all 312 claimed | 51.30% | **61.61%** | **+10.31pt** |
| multi-hop (36) | | | -5.20 |
| temporal (155) | | | -2.91 |
| open-domain (3) | | | -33.33 (n=3, noise) |
| single-hop (90) | | | **+23.95** |
| adversarial (28) | | | **+64.29** |

The committer is better on multi-hop and temporal and much worse on single-hop,
which dominates. On the full 1,986 the swap is **+1.62pt before the gate** (49.91
-> 51.53) and **+1.16pt with it** (53.77 -> **54.94%**).

The previous default rested on a 321-question cat2 probe where the committer agreed
with the reader on 75, uniquely solved 7 and lost 7 — a tie *on temporal only*.
Over all 312 claims, including single-hop, the reader wins by more than it loses.

Changed: `--committer` is opt-in (default off), `--no-committer` is a no-op kept
for compatibility, and every run manifest records `committer`. The committer's
provenance value is unchanged — it can still be enabled where a deterministic
answer trail is worth more than the points.

A middle policy was also priced: reader first, and the committer only where the
reader refused (36 questions were rescued that way). It measures **54.62%**, i.e.
worse than switching the committer off entirely (54.94%). The rescued answers cost
more than they earn, so the committer is off, not "off except when the reader
gives up".


**Consequence for the program:** the distance to "world-class" is not a
benchmark-recipe problem, it is a *product wiring* problem. The next engine
measurement must be "R7 retrieval + compile behind the arena player", so the
comparison prices the engine that actually wins on LoCoMo.

Artifacts: `benchmark/results/p2_external/controlled/controlled_20261024_234709/`.

**Holdout leak — recorded, not hidden.** While computing the full-set number, the
`--scope` filter was inverted, so one run measured ONLY the 499 held-out
questions (it showed +1.81pt). The filter is fixed. Consequence: for *this gate*
the holdout is no longer clean, so it can neither be tuned on nor cited as
validation. The design number is the dev figure (+4.33pt). The 553-question
M5-M13 holdout was believed unspent and different at the time of writing; M22
audited it and found it 100% scored (§4.43), so it cannot serve as validation
either.

### 4.18 A selective committer by engine source: observed, not promoted

If the committer only wins on some engines, maybe it should be enabled per source.
The 312 claims split by the engine that produced them, priced with official F1
against the reader on the same questions:

| source | n | committer | reader | reader - committer |
|---|---:|---:|---:|---:|
| temporal algebra | 94 | 69.6% | 69.4% | -0.2 |
| date span | 81 | 67.0% | 72.2% | +5.2 |
| event action resolver | 75 | 23.8% | 51.3% | +27.5 |
| set aggregator | 21 | 34.2% | 45.2% | +11.0 |
| entity attribute resolver | 16 | 15.1% | 59.6% | +44.5 |
| boolean verifier | 9 | **66.7%** | 48.9% | **-17.8** |
| single-hop fact | 7 | 14.3% | 57.1% | +42.9 |
| counting engine | 4 | **58.3%** | 0.0% | **-58.3** |
| relational traverser | 3 | 54.2% | 55.6% | +1.4 |
| disjunctive resolver | 2 | **100.0%** | 50.0% | **-50.0** |

The committer wins on three engines totalling **15 questions** (n = 9 / 4 / 2). A
selective policy would be worth about **+0.25pt** overall — inside the noise of a
15-question sample. Recorded, **not implemented**: promoting it would be fitting to
five correct answers.

### 4.19 List completion: the ceiling is +2.16pt and the cheap rule loses

The union engine was priced before being built, on dev only (316 list-gold
questions):

| variant | dev cohort F1 | delta | overall equivalent |
|---|---:|---:|---:|
| current | 49.19% | — | — |
| **oracle completion** (append every gold item present in the context) | **59.37%** | **+10.17** | **+2.16** |
| sibling completion (append other members of the same comma list, subject-only) | 44.59% | **-4.60** | -0.98 |

So a *perfect* item extractor is worth +2.16pt overall, and the cheap heuristic
loses 4.6pt because it adds wrong items faster than it adds right ones — the same
over-union failure the failure atlas warned about. The existing aggregation engine
scores 34.2% F1 on its own claims (§4.18).

**M4 stays closed**: the prize is +2.16pt, the naive rule is negative, and closing
the gap needs a materially better item extractor, not a union wrapper around the
current one.

### 4.20 Single-value extraction: a +9.15pt prize that no deterministic rule reaches

M7 was the last engine in the plan: extract a single value for open-domain and
single-hop questions. Its ceiling was measured first, on dev cats 3-4 (687
questions): if every question whose gold tokens are present in the compiled
context were answered exactly, how much would official F1 gain?

| measure | value |
|---|---:|
| dev cat3+4 questions | 687 |
| questions where the gold is present in context but the pipeline is wrong | 446 |
| current official F1 | 52.10% |
| oracle single-value extraction | **71.91%** |
| **ceiling** | **+19.81pt on the cohort = +9.15pt on dev overall** |

So the prize is real and large — the evidence is already in the context and the
reader fails to convert it. But the ceiling says nothing about whether a rule can
reach it, and the evidence that it cannot is already in this repository:

| extractor | F1 on its own claims | reader on the same questions |
|---|---:|---:|
| entity attribute resolver (16 claims) | 15.1% | 59.6% |
| single-hop fact resolver (7 claims) | 14.3% | 57.1% |
| set aggregator (21 claims) | 34.2% | 45.2% |
| event action resolver (75 claims) | 23.8% | 51.3% |

Every deterministic extractor is one third to one quarter of the reader on the
same questions. **M7 is closed**: the bottleneck is extraction capability, not a
missing rule, and a new deterministic extractor would have to beat a 52-60%
baseline that the existing ones miss by 40 points.

This is the program's central negative result, stated plainly: on this corpus,
deterministic memory engines can **veto** an answer (the provenance gate, +3.87pt)
or answer a **narrow declared shape**, but they cannot **extract** answers better
than a 7B reader that is already reading the same evidence.

### 4.21 The R7 chain priced in the arena: complementary with the lexical channel, and the union is quantified

§4.17 named the next measurement: "R7 retrieval + compile behind the arena
player".  `scripts/benchmarks/am_current_player.py` is that player: at ingest
it keeps the shared history as raw pipeline turns (0 write-LLM); at answer it
runs the R7 chain (planner -> convergent coverage -> candidate pool ->
fact-index recall -> graph bundles -> budgeted compiler) and answers from the
compiled context with the frozen shared answerer.

**One wiring defect was found and fixed on the way.**  The compiler's token
unit is `word_tokens_floored` (words x 4/3); the arena's shared contract is
the estimator `len(text) // 4`.  Measured on this dataset a 1400-unit budget
compiles to ~2,367 arena tokens -- every context violated the 2,000-token
contract without any check complaining.  `compile_r7_context` now
re-compiles with a measured correction (up to twice) and drops whole lines
as the last resort: **200/200 contexts at or under 2,000 arena tokens**
(mean 1,965), at a reachability cost of only -0.5pt.

**0-LLM gold-reachability, all 200 compiled contexts**
(`scripts/benchmarks/probe_am_current_ctx.py`, artifact
`benchmark_results/am_current/probe_ctx.json`):

| channel | answerable reach | indirect | reflection | temporal |
|---|---:|---:|---:|---:|
| R7 chain full budget | 124/180 (69%) | 20% | 30% | 70% |
| lexical top-k (re-implementation) | 120/180 (67%) | 0% | 0% | 100% |
| hybrid (R7@1200 + lexical top-30 fill) | 128/180 (71%) | 10% | 30% | 100% |

The two channels hold **opposite category profiles**.  The hybrid restores
temporal completely, but indirect stays near zero and the union gains only
+2pt at this level.

**End-to-end, one run each, shared frozen LLM**
(`benchmark/results/p2_external/controlled/controlled_20261025_135405` and
`..._140731`; the comparison table in 4.12/4.13 was re-used as stored):

| player (full 200) | accuracy |
|---|---:|
| Simple RAG | 51.0% |
| **AM hybrid** (R7@1200 + lexical top-30 fill) | **54.0%** |
| AM v0.2.0 with the lexical channel | 53.0% |
| **AM current** (R7 chain) | 46.5% |
| Mem0-style | 42.5% |
| Zep-style | 35.0% |
| HippoRAG-style | 26.0% |

Paired per question (200 common official questions,
`scripts/benchmarks/price_am_current.py`):

- hybrid vs lexical: 54.0 vs 53.0 (+1.0pt) -- both pass 77, lexical-only 29,
  hybrid-only 31, both fail 63;
- hybrid vs R7 chain: 54.0 vs 46.5 (+7.5pt).

**Where the wins live.**  The R7 chain solves the arena's abstention
collision: 18/20 (subset) and **19/20 with the hybrid** correct refusals,
against **2/20 for the lexical runtime** -- the category the runtime broke
when the lexical channel taught it to answer (4.13: abstention 100 -> 10%).
Compact deterministic-but-auditable context is itself an abstention engine.
The lexical side still owns indirect recall (16-17 of 20, R7 chain 0)
and distractor resistance.

**Why the union does not realise its ceiling.**  Oracle union of the two
stored runs is 131/200 = **65.5%**; the hybrid realizes 54.0%.  The mismatch
is concentrated where the lexical-only wins lived: indirect (16 lost) and
distractor (11 lost).  Diagnosis from the answers: the hybrid's context
contains decoy lines (e.g. `ctags`, `difftastic`, `Aarhus`) that the raw
top-30 fill admitted, and the reader picks them.  The runtime's own lexical
wins come from *its* recall stack (store + episodes + topic actives), not
from a raw top-k over raw turns -- so the honest next lever is to fill the
remainder with the runtime's actual recall rather than this
re-implementation.

**Two structural walls, shared by every player**: contradiction handling
0/20 and reflection 0/20 across all seven players, and temporal 0-2/20 in
every E2E despite ~70-100% reachability.  These are conversion failures
(the evidence is present, the reader does not synthesise), not retrieval
failures -- the arena's analogue of the M6 conversion wall on LoCoMo.

Artifacts: `benchmark_results/am_current/probe_ctx.json`,
`benchmark_results/am_current/probe_hybrid*.json`,
`scripts/benchmarks/am_current_player.py` (9 unit tests,
`tests/unit/test_am_current_player.py`),
`scripts/benchmarks/probe_hybrid_ctx.py`,
`scripts/benchmarks/price_am_current.py`.

**Standing after this session**: LoCoMo official F1 54.94% unchanged; the
arena now has two new measured rows -- the R7 chain (46.5%) and the hybrid
(54.0%, tied with the lexical runtime at +1.0pt paired) -- and the union
ceiling (65.5%) plus the two conversion walls are recorded as the next
targets.  "World-class" is still not claimed.

### 4.22 Hybrid v2 (the runtime's own recall stack as fill): A/B'd and rejected

Hypothesis from 4.21's diagnosis: the lexical runtime's unique wins (indirect,
distractor) come from *its* recall stack, not from a raw top-k, so a hybrid
whose fill forgoes the re-implementation and drives the same facade the
AM v0.2.0 player answers from should realise more of the 65.5% union ceiling.

`AMHybridPlayer` gained `hybrid_fill: "runtime"` (registered as "AM hybrid
v2"): at ingest the same deterministic facade (`RuntimeConfig.lexical_recall`)
remembers the user turns; at answer, after the R7 compile at budget A, the
runtime's level-2 recall output fills the remainder
(`fill_context_from_lines`).

**0-LLM reachability (200 contexts, `probe_hybrid_ctx.py`):**

| variant | answerable reach | reflection |
|---|---:|---:|
| R7 chain | 124/180 (69%) | 6/20 |
| lexical top-k re-implementation | 120-127/180 (67-71%) | 0-6/20 |
| hybrid, raw fill | 128/180 (71%) | 6/20 |
| **hybrid, runtime fill** | **142/180 (79%)** | **20/20** |

The highest reachability measured in this program -- and the wall shared by
all seven players (reflection) looked solved in reach terms.

**End-to-end, one run each (50-question paired subset):**

| player | accuracy |
|---|---:|
| hybrid, raw fill | **54.0%** |
| AM v0.2.0 lexical | 54.0% |
| **hybrid, runtime fill** | **44.0%** |

Paired: raw-fill wins 5 questions, runtime-fill wins **0**, same questions.
The conversion regression is diagnosed from the answers: the fill carries in
planted **near-miss distractor lines**, which the reader then answers with
(`abstention-00/01/02`: fluent wrong answers where the raw fill refuses; a
decoy tool where `delta` was asked).  The 0-LLM reachability metric could
not see this: it only checks gold-term presence, never *negative* evidence
(what the extra lines invite the reader to answer wrongly).

**A routing policy was priced before being built (0 LLM).**  "Refuse when
the R7 compile found no evidence, else take the hybrid's answer": of the 6
questions where R7 abstained and the hybrid answered, the hybrid was CORRECT
on 3 and the veto would fix 1.  Net negative -- **not implemented**.  The
hybrid already inherits the compile's refusal through its own context
(abstention 19/20 vs lexical 2/20), so the veto is redundant where it helps
and destructive where it fires.

**Recorded negatives:**
- `hybrid_fill: "runtime"` -- rejected as a default (44.0 vs 54.0 paired on
  the same questions).  Reachability is not conversion; a fill that raises
  reachability by carrying more lines can lower accuracy by moving decoys in.
- R7-abstention veto of a non-abstaining player -- priced at 0 LLM, net
  negative (3/6 correct answers broken, 1/20 abstentions fixed).

**Standing change: none.  AM hybrid with the raw top-30 fill remains the
arena leader at 54.0% (paired +1.0pt over the lexical runtime; oracle union
65.5%).**  The honest openings this measurement leaves:

1. The reachability metric must grow a *negative-evidence* dimension: does
   added context invite a wrong answer where the correct move is refusal.
   Reachability alone has now been shown to rank two fills in the opposite
   order of their E2E accuracy.
2. The two conversion walls (contradiction, reflection) are the only
   categories no player ever solves -- on the arena as on LoCoMo, the reader
   has the evidence and does not synthesise.

Artifacts: `benchmark_results/am_current/probe_hybrid_rt.json`,
run dirs `controlled_20261025_161439` (hybrid v2, 50q),
`controlled_20261025_140439`/`140731` (raw fill 50q/200q), priced with
`scripts/benchmarks/price_am_current.py`.

### 4.23 The negative-evidence metric: implemented, and its first result is a limit, not a win

Opening 4.22 left: the reachability metric could rank two fills in the
opposite order of their E2E accuracy.  The fix attempted here is the
cheapest possible two-sided metric: every arena question already carries a
`forbidden` list (the decoy vocabulary the official scorer itself uses), so
the negative-evidence dimension is "does a forbidden term appear in the
context" (`forb_hit` state in `probe_hybrid_ctx.py`) -- no new vocabulary,
no leakage, measurement only.

Validated expectation: `forb_hit` on the planted abstention temptation
should be high exactly where the E2E refusals break, separating the fills
the probe previously ranked by gold-reach alone.

**Measured (200 compiled contexts, artifacts
`benchmark_results/am_current/probe_hybrid_metric.json` and `probe_ctx.json`):**

| variant | abstention temptation (forb-hit) | E2E abstention correct |
|---|---:|---:|
| R7 chain (compile) | 20/20 | 20/20 |
| hybrid, raw fill | 20/20 | 19/20 |
| hybrid, runtime fill | 15/20 | ~1/5 (subset) |
| lexical runtime | 20/20 | 2/20 |

**The hypothesis is falsified: forbidden-term presence does NOT separate
the fills' refusal behaviour.**  R7 and the raw-fill hybrid carry the
temptation in every abstention context and still refuse almost always,
while the runtime fill carries it *less* and breaks.  The measured
differentiator is the **line shape**, not the term presence: raw turns keep
the near-miss assertion embedded inside a conversational utterance ("for
project aurora, ... in session-x"), whereas the runtime's semantic-content
lines are already fact-shaped sentences that read *directly* as an answer
to the question's form -- a decoy that arrives pre-formatted for the reader
to adopt.

Recorded honestly, this is the metric's limit: `gold-reach x forb-hit`
explains necessary conditions (evidence present / decoy present) but not
conversion.  Conversion of BOTH directions (answering and refusing) runs
through phrasing fidelity, consistent with every conversion-wall result in
this program (M6, 4.11, 4.20, 4.21).  For future measurement the report
must carry both sides, but the E2E stays the arbiter of any player change.

**Standing change: none.**  AM hybrid with the raw top-30 fill stays the
arena leader (54.0%).  No player change is justified by this measurement --
which is itself the disciplined outcome the program requires: a metric was
extended, its prediction failed, the extension is kept as a reported
dimension, and nothing was tuned against the failed prediction.

Artifacts: `benchmark_results/am_current/probe_hybrid_metric.json`,
`probe_hybrid_ctx.py` (forb dimension added).

### 4.24 Conflict surfacing: a priced, two-iteration measurement, and a new arena leader

**Diagnosis correction.**  The §4.22 statement that contradiction_handling
is a *conversion* wall is wrong: the probe metric shows the category is a
**reach wall of a new kind** — gold group 0 (the two planted values) is in
every compiled context, but gold group 1 (a conflict marker word) NEVER
reaches any context of any player, because nothing in anyone's pipeline
surfaces that the two reports conflict.  The reader never states a conflict
it was never shown; with a single-value or refusal answer it scores
partial/fail (§10 covers group 1 in the answer text, and it never appears).

**Priced before being built (0 LLM,
`scripts/benchmarks/price_conflict_detector.py`,
`benchmark_results/am_current/conflict_pricing.json`).**  Hypothesis: a
generic deterministic detector — two turns asserting different values for
the same (entity, property) pair, extracted with a fixed relational
lexicon — can surface the conflict from the turns alone.  Measured: the
detector captures the planted pair under one key **20/20**; the resulting
annotation would fire on **0/180** questions of the other nine categories,
so the added context text can reach only questions whose correct answer is
"both, and they conflict".  The scorer's `CONFLICT_MARKERS` vocabulary is
read nowhere in player code (Leakage Boundary); the annotation is built
only from the detected turns.

**Iteration 1 (measured, one 50-question run): wording failed.**  The
annotation `...: SQLite vs Redis; which is correct is unverified.` reached
the reader, but its phrasing steered the frozen reader into a refusal:
contradiction stayed **0/5** (answers: "I don't know"), overall 54.0%
(paired delta 0 vs the leader).  Recorded as a negative: an annotation
whose content says "unresolved" converts to abstention, not to the
dual report the category semantics call for.

**Iteration 2 (measured): the phrasing states the semantics.**
`NOTE: conflicting reports for project P (prop): V1 (day d) vs V2 (day
d). Both are on record and neither is confirmed; report both values
rather than choosing one.`

End-to-end, one run each:

| run | AM hybrid (raw fill) | AM conflict | paired |
|---|---:|---:|---|
| 50 questions | 54.0% | **62.0%** | contradiction 0/5 → 4/5, zero exclusive losses |
| 200 questions | 54.0% | **60.0%** | **12 wins / 0 losses**, contradiction 0/20 → 12/20 |

No other category moved (abstention stays 19/20 — the annotation never
fires there).  Residual 8/20 diagnosed from answers: the reader still
turns the note into a refusal on 6 and emits "could be either X or Y"
without a conflict marker on 2 (group 1 miss → partial).  Reflection
remains the only untouched wall (0/20 for every player).

**Standing change: AM conflict is the new arena leader at 60.0%**
(full-200, +6pt paired over the hybrid raw leader; honest caveats: one
run each on the frozen qwen2.5:7b reader; the mechanism lives in the
benchmark player, not the shipped runtime — porting the conflict
surfacing (and the compile-style refusal) into
`artificial_memory` runtime is the next product-side opening; the
remaining 8 contradiction conversions and reflection are the next
measured targets).

Artifacts: `benchmark_results/am_current/conflict_pricing.json`;
run dirs `controlled_20261025_164953` (full-200),
`controlled_20261025_164727`/`164412` (50q iter-2/iter-1), priced with
`price_am_current.py` against `controlled_20261025_140731`/`140439`.

### 4.25 M14 — Runtime Port & Parity: the shipped runtime can now surface conflicts

Opening 4.24 left: the M13 mechanism lived in the benchmark player only.
Before touching anything, a full read-path survey of
`src/artificial_memory` established three facts: the actual reader context
is assembled by `EnhancedContextBuilder` (`context/builder.py:116-247`)
from current-state + per-level recall memories; the shipped runtime has
**zero conflict logic anywhere in the read path** (`ConflictStateManager`
exists at `core/ir/conflict_state.py` but is only exercised by research
benchmarks, and its latest-wins `active_candidate` pick would have to be
replaced, not reused, to keep both values); insertions inside the recall
engine or `LLMManager` carry the highest blast radius (frozen-semantics
suites pin the engine; the deterministic gate consumes the context
blob).

**Design: parity by construction, single source of truth.**  The canonical
implementation now lives in the product,
`src/artificial_memory/recall/conflict_surface.py`
(`index_assertions` / `detect_conflicts` / `note_line` /
`query_gated_keys` — generic relational extractor over
`(content, provenance)` documents), and the benchmark player
(`am_current_player.py`) is a *thin adapter* over it.  Any future edit to
the mechanism lands in both worlds with one commit.

**Product wiring (opt-in, default off).**  `RuntimeConfig` gained
`conflict_surfacing: bool = False`; `EnhancedContextBuilder` (constructor
flag) collects candidate memories during `_build_context_parts`, detects
conflicting `(entity, property)` keys, and appends one provenance-bearing
NOTE `ContextPart` (HIGH tier, priority 0.9 — the measured behaviour
influenced this choice: the annotation must survive budget selection to
convert anything) **only when the query names both key tokens** — the
same 0/180 false-fire gate the arena pricing measured.  No value is ever
merged or deduplicated on the write path; supersession and temporal
validity stay untouched (the gate operates on the already-validity-filtered
candidate pool).

**Provenance parity note (bootstrap honesty).**  one measurement trap was
caught during the port: the refactor initially drifted the note surface
from `SQLite (day 45)` to `SQLite (45)` — the M13-measured string.  The
provenance label is now caller-owned (`"day 45"` in the benchmark, an
ISO date in the runtime) and the M13-measured surface is pinned by test,
so unit-green never silently means text-drifted again.

**Tests (24 new/updated, 109 regression passed).**
`tests/unit/test_conflict_surface.py`: both values keyed with provenance;
plan-21 note semantics; query gate inert without entity+property; runtime
builder fires only when flagged and stays frozen otherwise; annotation
inert on unrelated queries; write path keeps both memories; config default
off.  `tests/unit/test_am_current_player.py`: AST enforcement that the
player can never import the scorer's marker vocabulary (the Leakage
Boundary is now mechanical, not just a comment) + the M13 surface pin.
Regression: `test_core`, `test_phase2`, `test_deepseek_raid`,
`test_llm_deterministic_gate`, `test_refusal_gate` — all green.

**Standing change: none to any measured number.  New standing: the shipped
runtime can express conflict surfacing behind an explicit config flag with
zero behavioural change by default.**  What is deliberately NOT claimed:
a product-side E2E arena run of the flag-on runtime as a *player* (the
torchlit question of whether the product's own read path converts like
the player's compile does — the facade path differs from the R7 compile,
and that parity gap is the next measured opening), and the residual-8
diagnosis of 4.24.  Both stay honestly open.

Next measured steps (unchanged from the session plan): (a) residual-8
triage (6 reader-refusals vs 2 either-or-phrasings) — price any wording
change at 0 LLM before a reader run; (b) flag-on product player E2E
(parity measurement, not a standing change until paired); (c) reflection
0/20 remains untouched as its own investigation.

### 4.26 Phase-4 triage (0 LLM): the reflection wall is an abstraction step, not evidence loss

Per the M14 plan, reflection was investigated independently of the
contradiction fix — never assumed to be the same problem.  Answer autopsy
of all 20 reflection_reinterpretation questions in the full-200 runs
(both `controlled_20261025_140731` and `controlled_20261025_164953`):

- **Every one of the 20 answers asserts a concrete value** ("The user
  consistently shows a preference for the ClickHouse database for project
  atlas"), with coverage 0/1 in all 20.  Zero refusals — this wall is NOT
  the abstention-style refusal wall seen elsewhere.
- The plot asks to reinterpret three concrete observations ("reverts the
  build configuration", "copies files by hand", "keeps a backup") into
  the *abstract trait* they jointly evidence — the frozen gold marker is
  exactly such a trait word (`stability` / `minimal` / `measurement`,
  arena.py `THEME_MARKERS`).  The reader reports the most salient
  concrete fact instead of the conclusion the observations support.
- Verdict: **evidence is reached, the evaluation condition is standard
  coverage, and the missing capability is interpretive generalisation**
  (concrete observations -> named trait).  It is therefore NOT the same
  problem as the contradiction surfacing fix (which supplied *absent
  information*; here the *conclusion* must be derived, not carried in).
- Overfitting guard: a deterministic observation->trait lexicon would be
  hard-coding the scorer's own vocabulary (the literal trait words live
  in the gold markers) — rejected without measurement, per program
  guards.  The honest priced lever is reader-side: a system-prompt
  instruction to name the recurring pattern at the abstraction level
  ("one change one measurement" on the frozen prompt surface), and/or
  exposing the three observations adjacent to each other in the compile,
  which 0-LLM probe budget checks can price first.

### 4.27 Flag-on product E2E: the transfer was priced through three real gaps, then measured

Opening 4.25 left: is the port's flag-on product read path, without the
R7 compile, actually converting?  Answering that honestly cost three
*measured* 0-LLM pricing iterations
(`scripts/benchmarks/price_runtime_conflict.py`, 200 contexts each run),
every one of which exposed a real research-vs-product boundary the unit
tests could not see:

1. **Budget race (measured: 0/320 notes).**  With a 400+-memory
   candidate pool the annotation was appended LAST and lost the HIGH-tier
   allocation race.  Fix measured into `EnhancedContextBuilder`: the note
   is detected over current-state memories and its tokens are reserved
   *before* any part allocation.  Regression-tested against a crowded
   pool and a 1200-token budget.
2. **One-sided ingest (measured: 0 notes again).**  The AM v0.2.0 ingest
   protocol remembers user turns only; in every planted conflict the
   second report is an *assistant* turn ("a teammate reported..."), so
   the product store never contained a contradicting key.  The flag
   player now ingests both speakers — as the product's own conversation
   compiler does.
3. **The product fetch window (measured: 0 notes again).**
   `LLMManager.chat` shapes its context from
   `store.get_memories(limit=100)` — the most-recently-updated 100 rows.
   With ~880 memories the older planted pairs sat outside the window.
   The flag player pages the active corpus for detection; the paired
   baseline pipes identically, so the delta isolates the flag.

**Pricing end-state (0 LLM, 200 contexts):** note fires **20/20** on
contradiction contexts and **0/180** on the other nine categories —
identical to the benchmark-side pricing.  No collateral fire exists on
the product path either.

**Product read path, E2E (one run, 50 shared questions, same conditions):**

| player | accuracy | contradiction |
|---|---:|---:|
| AM runtime (flag off) | 40.0% | 0/5 |
| AM runtime conflict (flag on) | **42.0%** | **1/5** |

Paired: flag-on wins 1 (contradiction-00: "you should assume the system
runs on both Redis and SQLite" — 2/2 coverage), flag-off wins 0; every
non-contradiction category unchanged.  Honest diagnosis of the residual:
the reader still folds the note into a refusal on 4/5 — the difference
from the benchmark player's 4/5 conversion is a *context composition*
gap: the R7 compile surrounds the note with the raw planted turn lines
(evidence in the reader's own register), while the product builder's
current-state/recall mix fills its allocation with compressed,
unrelated-by-query state lines (measured mean ctx ≈1260 tokens).  The
flag reached the reader in both worlds; the reader's company differs.

**Standing change: none.  `RuntimeConfig.conflict_surfacing` stays
opt-in (default off).**  What is now MEASURED on the product path: the
flag converts at least one contradiction question with zero exclusive
losses, collateral is bounded by construction (pricing 0/180), and the
parity frontier has moved from "does the runtime have the mechanism" to
"name the context-composition differences that bind the reader's
report-obligation".  Full-200 E2E was skipped deliberately: pricing
already bounds the collateral at 200-scale, so more reader runs would
only re-measure the known path gap, not test the flag.

Artifacts: `benchmark_results/am_current/runtime_conflict_pricing.json`;
runs `controlled_20261025_175540` (paired 50q), plus two honestly-recorded
junk runs (`..._174830`, `..._175229`) whose values were overwritten by a
player-name collision (`AMv020Player` hard-codes its name; the flag arms
now name themselves from the flag) — do not cite their csv rows.

### 4.28 M15.1 composition audit: pair-reach was measured, fixed, and proven NOT the binding constraint

Phase 1+2 (read-only, 0 LLM, `scripts/benchmarks/
audit_context_composition.py`).  Baseline artifact
`context_composition_audit.json` saved *before* any change (copy:
`..._baseline_noteonly.json`).  Stages per contradiction question:
store → per-recall-level → allocation → final selection.

- The planted pair is in the store 20/20, and the recall engine finds
  evidence at every level 20/20 — but the *allocated parts contain zero
  recall:* parts.  Cause, measured: the builder dedupes recall results
  that are already current-pool members, and every planted line is a
  current member, so recall can never resurface them.
- Allocation is a recency window: ~57 of ~520 current lines win an
  `ORDER BY updated_at DESC` race.  Which planted lines make it is a
  question-ordering artifact, not relevance: for the E2E slice
  (contradiction-00..04 = earliest-scenario pairs) 0–1 lines survived;
  for 05..19 (recently ingested scenarios) both did — that is where the
  baseline's 15/20 "co-presence" came from.  The window has no unique
  tie-break, so pair appearance is a run-to-run lottery at the boundary.
- The NOTE itself fired 20/20 and carried both values inside its chain
  in every context.  Mean final ctx ≈1308 tokens.

Phase 3 — the ONE change chosen on this evidence: **the conflict part
carries its source assertion lines** (one immutable reserved HIGH part
per key: NOTE + raw planted lines with provenance labels).  Support:
`conflict_entries()` added to the canonical module (first document per
distinct value, with indices); `EnhancedContextBuilder._append_conflict_parts`
composes note + lines.  A query-relevance re-sort of the current pool
was considered and REJECTED: it reaches non-flag behavior and re-risks
the frozen semantics.

Measured at 0 LLM, same metric basis (both values on non-note lines +
NOTE present):

| | baseline (note-only) | note carries lines |
|---|---:|---:|
| co-presence | 15/20 | **20/20** |
| both values at allocation | 19/20 | **20/20** |
| note firing (contradiction / other) | 20/20, 0/180 | unchanged |
| mean final ctx tokens | 1307.7 | 1283.1 |

Phase 4 — minimal paired product E2E (one run, 50q, same conditions):
AM runtime 40.0% → AM runtime conflict 42.0%, identical to 4.27 — the
same single conversion (contradiction-00), zero exclusive losses
(`controlled_20261025_180855`).  0-LLM verification at the player's real
budget shows the reader SAW the note plus both raw assertion lines with
labels on 01..04 — and still answered "I don't know".

**Conclusion, stated without hedging:** the composition gap named in
4.27 ("the pair lines are missing from the product context") was real,
was fixed, and was NOT the binding constraint on the product reader.
M15.1 achieved its structural goal and honestly delivers no reader gain
beyond the known +2pt.  The remaining explain-candidates, each a future
1-change-1-measurement: (a) provenance distinctness — the product labels
both values "2026-10-25" (single-day ingest), while the benchmark's
"day 45" vs "day 48" reads as two separate reports; (b) ≈1100 tokens of
unrelated recency noise surrounding the annotation; (c) reader register.
Bench 4/5 and product 1/5 stay different-path results, never equated.
`RuntimeConfig.conflict_surfacing` remains default-off.

Tests: 2 new (`conflict_entries` mapping; composed part test), 27 unit
green.  Full-suite run 1093 passed / 11 skipped; 2 failures triaged —
`test_create_all_players` pinned an exact factory count and was updated
to the real contract (baseline five present + unique names), and
`test_temporal_algebra_duration_years_now` fails on committed code
untouched by this work (wall-clock-dependent; recorded OPEN).

Artifacts: `context_composition_audit.json` (post-change) and
`..._baseline_noteonly.json` (frozen baseline);
`runtime_conflict_pricing.json` (re-run, unchanged firing profile).

### 4.29 M15.2 provenance distinguishability: measured, and the result is NULL

Phase 1 (0-LLM investigation).  The benchmark's "day 45" style labels
come from the dataset's OWN data (`ArenaTurn.day` → a fixed epoch, fully
deterministic — nothing fabricated).  The product write path threw that
away: `facade.remember` hard-stamped `valid_from=now()`, so every label
the builder prints — NOTE chain and source lines — collapsed to the
single ingest date "2026-10-25", identical for both reports.  Storage is
a pass-through (`create_memory` saves `valid_from` as provided), and the
builder label derives from `valid_from`, so a write-side change makes
the provenance distinct with NO builder change.  Recall's time decay
reads `updated_at`, which stays the ingest time — measured, not assumed.

Phase 2 (the ONE change).  `facade.remember(..., occurred_at=None)`
(caller-given occurrence time; default None keeps every existing call
byte-identical), plus a `provenance_days` ingest knob on the flag player
passing the scenario's own timestamps; the arm is named
"AM runtime conflict dt" (flag-off guard verified: dt alone never leaks
into the baseline arm).  0-LLM pricing compared conflict vs dt over 200
real product contexts (`price_provenance_dt.py`):
NOTE firing 20/20 & 0/180 — unchanged; co-presence 20/20 — unchanged;
mean ctx 1299/max 1303 tokens — byte-equal; labels distinct **20/20**
(control 0/20, e.g. "Redis (2026-02-22) vs SQLite (2026-02-19)" — two
data-backed time points).  A probe-side metric bug (entity regex
expecting one word) initially reported 0/20 twice; fixed and re-run —
the first two probe outputs are diagnostic trash, the artifact is the
priced end-state.

Phase 3 (minimal paired reader run, one run, 50q, three arms):
`controlled_20261025_182640` —

| arm | acc% | contradiction |
|---|---:|---:|
| AM runtime (off) | 40.0 | 0/5 |
| AM runtime conflict | 42.0 | 1/5 |
| AM runtime conflict dt | 42.0 | 1/5 (the SAME question) |

Paired conflict vs dt: +0.0pt, 21 both-pass, 0 exclusive either way.
Provenance distinguishability is measured complete and the honest
result is **NULL**: real, distinct, deterministic dates did not move the
product reader.  Adopted without further changes (standing rule).

Cumulative M15.1+M15.2 conclusion: the reader converts exactly ONE
contradiction question (contradiction-00, straight off the NOTE) and
nothing about pair reach, co-presence, or provenance distinctness
changes that.  The remaining explain-candidate is now the only one left
from the audit's list: **the ≈1100 tokens of query-unrelated recency
fill surrounding the annotation** (the benchmark compile presents the
note inside a compact raw-turn register).  Next 1-change-1-measurement
(M15.3 candidate): shrink/condition the unrelated fill when a conflict
part is reserved, flag-gated, priced at 0 LLM first.  Bench 4/5 and
product 1/5 stay different-path results.  `conflict_surfacing` and
`provenance_days` stay default-off.

Tests: 2 new unit tests (occurred_at passthrough; provenance knob +
naming guard), 29 unit green.  Artifacts:
`provenance_dt_pricing.json`; run `controlled_20261025_182640`
(citable), plus the two diagnostic probe prints (non-citable, metric
bug before fix).

### 4.30 M15.3 fill-mass ablation: measured, and the result is INVERTED

Phase 1 (0-LLM, `probe_fill_mass.py`, baseline artifact
`fill_mass_baseline.json`).  The unrelated recency fill is **92%** of a
~1270-token contradiction context (~1168 tokens, ~57 lines, newest
first); the reserved conflict part is ~48 tokens and lands at ~93%
position, at the tail of the wall — not "near the start", which is what
one would design for attention.

Phase 2 (the ONE change).  `conflict_fill_ablation` (default off,
frozen-guarded): when the annotation fires, the current-state fill is
skipped entirely — the context is the conflict part only.  0-LLM
comparability `price_fill_ablation.py`
(`fill_ablation_pricing.json`): the reserved part (NOTE + both source
lines + provenance) is **byte-identical** to the control arm 20/20;
co-presence 20/20; and all **180 non-fired contexts are byte-identical**
— the ablation cannot touch anything beyond contradiction questions,
by construction and by measurement.  Fired contexts drop
~1270 → 92–95 tokens.

Phase 3 (minimal paired reader run, 50q, three arms,
`controlled_20261025_190445`):

| arm | acc% | contradiction |
|---|---:|---:|
| AM runtime (off) | 40.0 | 0/5 |
| AM runtime conflict (fill present) | 42.0 | 1/5 |
| AM runtime conflict bare (fill removed) | **40.0** | **0/5** |

Paired conflict vs bare: the fill removal **LOST the one conversion**
(contradiction-00 answered "I don't know" with the note+evidence alone)
and regressed nothing else honestly measured.  Stated plainly: the fill
was not burying the annotation — it was a **necessary condition** for
the single conversion the product reader makes.

**Cumulative M15.1–M15.3 measurement story:** three independent,
0-LLM-priced, builder-chained changes (pair evidence co-present 20/20;
provenance distinct 20/20; noise fill removed entirely) leave the
product reader converting exactly the same single question — and the
removal experiment shows the conversion depends on the surrounding
fill's PRESENCE, not on the annotation's information content.  The
hypothesis axis "the reader is information-starved or buried" is now
measured against; what remains is a reader-behavior axis: with the same
literal note text, the reader converts when ~1150 tokens of unrelated
memory lines accompany it, and refuses when the annotation stands
almost alone.  The next experiments are therefore OUTSIDE the builder
composition: (a) reader-facing instruction/register (one prompt-word
change at a time), or (b) pivot to the bench side (residual-8 triage,
reflection abstraction experiment), where the reader demonstrably
converts 4/5 under a different composition.  The `bare` knob is
measured NEGATIVE and stays default-off (recorded in §5: do not
enable).

Tests: 1 new unit test (ablation: fired-context structure, non-fired
byte-identity, frozen off-arm), 30 unit green.  Artifacts:
`fill_mass_baseline.json`, `fill_ablation_pricing.json`; run
`controlled_20261025_190445` (citable).

### 4.31 Phase 2-3 (0 LLM): the reflection wall has a composition gap, and the audits were non-deterministic

Two findings, both from re-running the 0-LLM audits instead of trusting the
reader-run diagnosis.

**(a) Reflection is not yet an abstraction problem on the product path.**
`audit_reflection_evidence.py` walks the three planted observations of every
`reflection_reinterpretation` question through `EnhancedContextBuilder`:

- all three observations reached: **10/20**;
- **oldest observation missing: 10/20** — and it is exactly the oldest one
  in all 10 failures (2/3 reached, never 0/3 or 1/3);
- canonical trait (`stability` / `minimal` / `measurement`) in context:
  **6/20**, and in the observations themselves: **6/20** — i.e. the word is
  only there because the observation text already says it.

The §4.26 reader diagnosis ("evidence reached, conclusion absent") holds for
the benchmark compile path; on the product read path the evidence is
*incomplete* first.  A deterministic observation→trait lexicon was rejected:
the broad gold markers (`revert`, `dependency`, `benchmark`) already occur in
the observations 20/20, so matching them would score the scorer's vocabulary,
not generalisation.  Abstraction cannot be tested until the oldest
observation survives composition.

**(b) The audits drifted across processes.**  `context_composition_audit.json`
changed by 1-3 tokens in one row between runs even though every headline count
was stable.  Root cause: recall `touch()` stamps a whole batch with
`datetime.now()`, and coarse clocks (Windows ~1 ms) collapse the batch into one
timestamp; measured after 20 questions on the 520-memory arena, **8 tie groups,
largest 39 rows**.  `get_memories` ordered by `updated_at DESC` with no
tiebreaker, so the tie group's order was unspecified.  Fix, in two layers:
`ORDER BY updated_at DESC, id DESC` for equal stamps, plus **`monotonic_now()`**
(a process-wide strictly-increasing stamp used by `Memory.touch()` and
`update_memory`).  The tiebreak alone was insufficient: a tied batch orders by
id, a distinct batch orders by touch time, and the two can disagree (2 distinct
outputs in 5 runs).  Strict monotonicity makes the relative order equal the
touch order every time.  Verified stable across 5 composition and 3 reflection
runs with all smoke numbers unchanged; regression test
`tests/unit/test_store_ordering_determinism.py`.

**(c) Reproduction is now a CI property.**  `run_research_smoke.py` runs the
three audits and exits 1 on drift from the pinned values (conflict 20/20 on,
0/20 off, 0/180 other; composition co-presence 20/20; reflection evidence
10/20, oldest-missing 10/20, trait 6/20).  `.github/workflows/nightly-research.yml`
runs it daily and uploads the three artifacts.  The leak guard now scans both
`artificial_memory` and `artificial_memory_gen` (0 gen hits), and
`test_research_canned_answers.py` enforces a shrinking allowlist for the
remaining hard-coded answers.

### 4.32 M16 (Phase 4 pre-work, 0 LLM): relevance-first current allocation retains the oldest observation

§4.31 found that the product path drops the oldest of the three reflection
observations 10/20, and that the drop happens at **allocation**, not final
selection: the memory is in the store (20/20), but the current-state pool is
iterated newest-first and the HIGH tier fills before the oldest member is
reached.  The 10/20 split is a lexical-position lottery (the project name
changes the sort position inside the session-7 bucket), not a budget-size
problem — every failing row has identical tier usage.

Change (opt-in, default off): `relevance_first_current`.  Before tier
allocation the builder reorders the *same* current-state pool with the recall
engine's own scorer (`rank_for_query`, side-effect-free).  Membership is
unchanged; only the order that decides the budget race changes.

0-LLM pricing (both arms, identical data and 2000-token budget):

| signal | off (recency-first) | on (relevance-first) |
|---|---|---|
| reflection evidence all reached | 10/20 | **20/20** |
| oldest observation missing | 10/20 | **0/20** |
| canonical trait in context | 6/20 | 6/20 |
| contradiction NOTE + both evidence | 20/20 | **20/20** |
| off-category NOTE firing | 0/180 | **0/180** |
| mean reflection ctx tokens | ~1295 | ~1318 |

The trait column is unchanged because the canonical word is only present when
the observation text already states it; relevance-first fixes *evidence
completeness*, not abstraction.  Default stays **off** until a paired reader
run confirms no answer regressions (`LETHE_RELEVANCE_FIRST_CURRENT=1` to opt
in).  Smoke pins both arms.  Tests: 3 new unit tests
(`tests/unit/test_relevance_first_current.py`).  Artifact:
`reflection_evidence_audit.json` now carries `off` and `on`.

### 4.33 M16 paired reader E2E: a net win with a real distractor cost (do not enable by default)

The 0-LLM audit can only show that the reordered context *contains* the
evidence; it cannot show whether the frozen reader answers it better.  The
paired E2E runs the product read path twice on the same 200 arena questions,
with the same frozen reader (`qwen2.5:7b-instruct`, temperature 0, seed 42),
the same 2,000-token budget and independent runtimes:

| arm | current-pool allocation | name |
|---|---|---|
| off | newest-first (frozen behaviour) | `AM runtime` |
| on | query relevance (`relevance_first_current`) | `AM runtime relevance` |

Scoring is the frozen, LLM-free replay scorer; the comparison is paired by
`question_id` (`scripts/benchmarks/paired_relevance_first.py`, artifact
`benchmark_results/am_current/relevance_first_reader.json`).

**Overall: 41.5% -> 51.5%** (+10.0pp, 95% bootstrap CI [+3.5, +16.0],
McNemar exact p=0.0037; 32 on-only conversions vs 12 off-only regressions).
That is a real, statistically significant net gain, driven by older but
query-relevant facts reaching the reader instead of losing the newest-first
budget race.

**But one category inverts:**

| category | off | on | off-only | on-only | p |
|---|---:|---:|---:|---:|---:|
| compression_recovery | 45% | 80% | 0 | 7 | 0.0156 |
| indirect_recall | 0% | 30% | 0 | 6 | 0.0312 |
| knowledge_updates | 55% | 80% | 3 | 8 | 0.2266 |
| abstention | 65% | 85% | 1 | 5 | 0.2188 |
| factual_recall | 90% | 100% | 0 | 2 | 0.4795 |
| multi_session_recall | 85% | 100% | 0 | 3 | 0.2482 |
| **distractor_resistance** | **75%** | **40%** | **8** | **1** | **0.0391** |
| contradiction_handling | 0% | 0% | 0 | 0 | 1.0 |
| reflection_reinterpretation | 0% | 0% | 0 | 0 | 1.0 |
| temporal_reasoning | 0% | 0% | 0 | 0 | 1.0 |

`distractor_resistance` is the category designed to punish exactly this move:
the target and the distractor are topically near-identical and differ only in
project attribution, so "a system that ranks by similarity alone will retrieve
the wrong record" (arena docstring).  The measured flip is literal: the on arm
answers the other project's tool (`hg`, `svn`, `fzf`, `lsd`) instead of the
pinned one (`hyperfine`, `dust`, `procs`, `tokei`).  A 0-LLM probe of one case
shows why: relevance ranking floods the top of the context with every
`"For project X, the user pinned the file search tool to Y"` template line, so
the target project's *other* facts compete with the answer.

**Decision.**  The knob stays **default off**.  A +10pp overall move does not
justify a significant -35pp loss on the capability the category exists to
protect, and the loss is not a measurement artifact -- it is the known failure
mode of similarity-only ranking.  The next experiment is a guarded variant
that keeps project/entity attribution (or caps near-duplicate template lines)
before promoting relevance-first; the 0-LLM and reader harnesses are in place
to price it the same way.

**Follow-up (§4.34).** The paragraph above was written before the dataset was
audited.  The `distractor_resistance` loss turned out to be largely a
construction artifact -- every one of the 20 questions had a *second,
contradictory* pin for the same project, planted by another question -- and the
category was repaired in arena-3.  The confound-free delta is -5pp (ns).  The
diversity guard was built and rejected, and the real remaining cost is
**abstention** (-45pp, p=0.0039): relevance-first surfaces the queried entity's
other-attribute facts and the reader answers them.

**Reflection handoff.**  On both arms reflection stays **0/20**, even though
the on arm reaches all three observations **20/20**.  The on arm now answers
with a fluent generalisation -- `"The user consistently shows a preference for
ripgrep / bat / just"` -- but the gold is the trait (`stability`).  The wall is
therefore *interpretive*: the reader generalises, but to a salient concrete
fact rather than the trait the evidence jointly supports.  That is the
deferred abstraction experiment, now isolated from the composition problem.

### 4.34 M16 follow-up: the diversity guard is rejected, the distractor cost was a confound, and abstention is the real cost

The §4.33 distractor loss was first attributed to a template flood: relevance
ranking puts every `"For project X, the user pinned the file search tool to Y"`
line near the top.  Two experiments tested that attribution.

**Guard (rejected).**  `relevance_first_diversity` (new opt-in float, default
0.0) applies maximal marginal relevance over the first 120 ranks: each pick
subtracts `diversity x` its highest Jaccard overlap with the previous 24 picks.
Membership and the un-diversified tail are unchanged.  0-LLM on arena-2 (5
arms) showed the guard does **not** reduce the template mass (17.0 -> 17.4
`"For project"` lines in the top 40) and instead buries the answer: distractor
gold moves L2.9 -> L72.2, while knowledge_updates keeps its gold at L0 but
pushes the superseded value L4 -> L100.

A paired 3-arm reader run on the four failure categories (80 questions,
arena-2, `qwen2.5:7b-instruct`):

| arm | overall | knowledge_updates | distractor | abstention | reflection |
|---|---:|---:|---:|---:|---:|
| off | 41.2% | 70% | 60% | 35% | 0% |
| on | 42.5% | 55% | 55% | 60% | 0% |
| diverse (lambda 0.6) | **21.2%** | **15%** | 40% | 30% | 0% |

Guarded vs off: **21.2% vs 41.2%**, 23 off-only vs 7 diverse-only, McNemar
p=0.0052.  The guard is a net loss and is **rejected**; the knob stays at 0.0
and is documented as a measured negative result.

**Confound audit (the real cause).**  Every one of the 20 distractor questions
had another question's planted fact for the same project and the same
attribute: `other_project = _pick(PROJECTS, index + 11)` is a bijection over
the 20 queried projects, so `q_i`'s decoy is `q_{i-11}`'s target and plants a
*second, contradictory* pin (measured 20/20; clean questions 0/20).  The
category could not be answered by any ranking-only guard because the data
contained two current pins for the same key with no supersession signal.
The 0-LLM probe is unambiguous: for `distractor-09`, the on context starts
with the *contradictory* `juniper ... hg` line and the gold `juniper ...
hyperfine` line is L4; the reader returns `hg`.

**Repair (arena-3).**  The decoy now comes from `PROJECTS_UNQUERIED`, mirroring
the arena-2 abstention repair; `ARENA_VERSION` moves to `v0.2.0-arena-3` and
the frozen dataset/hash are regenerated.  Structural audit: 0 collisions,
40 pinned projects = 20 queried + 20 decoys; a regression test asserts it
(`tests/test_v02_phase7.py`).  0-LLM on arena-3: the on arm puts the distractor
gold at **L0 (19/19 present)** with gold-before-contradiction 19/20; off puts
it at L126 with 0/20.

**Full 200-question re-run on arena-3** (same reader, budget, protocol):

| category | off | on | off-only | on-only | p |
|---|---:|---:|---:|---:|---:|
| abstention | **90%** | **45%** | **9** | **0** | **0.0039** |
| compression_recovery | 45% | 75% | 0 | 6 | 0.0312 |
| contradiction_handling | 0% | 0% | 0 | 0 | 1.0 |
| distractor_resistance | 70% | 65% | 6 | 5 | 1.0 |
| factual_recall | 90% | 100% | 0 | 2 | 0.4795 |
| indirect_recall | 0% | 30% | 0 | 6 | 0.0312 |
| knowledge_updates | 55% | 80% | 3 | 8 | 0.2266 |
| multi_session_recall | 80% | 100% | 0 | 4 | 0.1250 |
| reflection_reinterpretation | 0% | 0% | 0 | 0 | 1.0 |
| temporal_reasoning | 0% | 0% | 0 | 0 | 1.0 |
| **overall** | **43.0%** | **49.5%** | **18** | **31** | **0.0854** |

The distractor regression is gone (**70% -> 65%**, -5pp, p=1.0): the arena-2
-35pp was substantially dataset construction, not the ranking move.  But a new,
significant cost appears on **abstention**: **90% -> 45%** (-45pp, 9 off-only,
0 on-only, p=0.0039).  The flips are all `forbidden_violation`: the reader
answers a concrete tool (`just`, `watchexec`, `hyperfine`, `dust`, `procs`,
`sd`, `typos`, `bacon`, `cargo-nextest`) instead of abstaining.  Two shapes
appear, and both are entity/attribute binding failures amplified by
relevance-first: (a) the near-miss debugger of an *unqueried decoy* is surfaced
because it matches the query attribute, and (b) the queried project's *other
attribute* fact (file-search tool) is surfaced because it matches the query
entity; the reader reports it for a debugger question.  Relevance-first makes
both salient; recency-first leaves them lower in the context.

**Decision.**  `relevance_first_current` stays **default off**.  The overall
gain on arena-3 is +6.5pp but not significant (p=0.0854), and the abstention
loss is significant and mechanistically clear.  The next experiment is
**entity/attribute binding** (M16.1): rank or gate on the queried entity *and*
the queried attribute, rather than lexical attribute overlap alone.  Diversity
is closed as a direction.

**Measurement caveat.**  Absolute numbers are not comparable across dataset
versions even where the category text is unchanged: off abstention is 65% on
arena-2 and 90% on arena-3, because 40 changed distractor facts alter the
`touch()`/access order that the current-pool iteration depends on.  Only
within-run paired deltas are evidence; the subset re-run (80 questions,
category-filtered) is reported alongside the full run for that reason.

**Subset replication (arena-3, 80 questions, same four categories):** the
abstention loss reproduces in direction and size -- **70% -> 35%** (9 off-only,
2 on-only, p=0.0654), while distractor 75% -> 65% and knowledge_updates
70% -> 55% are both ns, and overall is 53.8% -> 38.8% (p=0.0576).  The
knowledge_updates sign flips between the two paths (full run +25pp, subset
-15pp, both ns), which is the clearest evidence that only *within-run* paired
deltas are interpretable here.  Abstention is the one cost that is consistent
across independent path states.

Artifacts: `benchmark_results/am_current/diversity_audit.json` (arena-2 guard
shape), `diversity_audit_arena3.json` (repaired shape), and the reader runs
`relevance_first_reader/20261111_210034` (3-arm subset, arena-2),
`20261111_213417` (arena-3 full) and `20261111_215024` (arena-3 subset
replication).  Code: `relevance_first_diversity` in
`recall/engine.py` + `context/builder.py`, passthrough in `RuntimeConfig` /
`players.py`, harness in `scripts/benchmarks/paired_relevance_first.py` and
`audit_relevance_guard.py`; 8 unit tests in
`tests/unit/test_relevance_first_diversity.py`.

### 4.35 M16.1 entity/attribute binding: abstention recovered, +17pp overall, still opt-in

§4.34 ended with a mechanism rather than a knob: relevance-first promotes any
memory that overlaps the query lexically, so an abstention question surfaces (a)
the *same attribute on another entity* (an unqueried decoy's debugger) or (b)
the *same entity on another attribute* (the queried project's file-search pin).
Both are binding failures, not ranking failures.  M16.1 changes what may be
promoted, not the score:

* `query_focus(question)` splits the question into **entity** terms (the content
  word after the literal anchor `project`: "for project atlas") and **attribute**
  terms (the remaining content stems minus structural words every stored fact
  shares -- `for`, `project`, `the`, `user`, ...).
* A memory that names its own project subject ("For project delta, ...") must
  match the queried entity in the **subject slot**; token presence is not
  enough, because arena-3 has a tool literally named `delta` (this is the
  `abstention-03` spoof).
* Promotion is two-tier: **A = entity + attribute** (the answer fact leads),
  **B = entity only** (same-subject context leads).  Everything about another
  entity keeps the caller's recency order behind both tiers.  Tier B is what
  makes an abstraction question still reach its observations and an abstention
  question still see its "only discussed scheduling and never a debugger"
  support line; a single strict tier measured reflection evidence at 0/20.
* If no stored fact voices the attribute at all (an abstraction question asks
  for a trait the corpus never states as a word), the attribute constraint is
  dropped and binding falls back to the entity.  Membership never changes.

**0-LLM shape audit (arena-3, 200 questions, `binding_audit_arena3.json`):**

| signal | off | on | bound |
|---|---:|---:|---:|
| reflection: all observations reached | 0/20 | 20/20 | 20/20 |
| reflection: mean oldest-observation position | -- | L114.4 | **L42.4** |
| knowledge: gold present / mean position | 19/20, L127.8 | 20/20, L0 | 20/20, L0 |
| distractor: gold present / before contradiction | 18/20, 0/20 | 19/20, 19/20 | **20/20, 18/20** |
| distractor: mean contradiction position | L52.0 | L45.8 | L142.0 |
| abstention: support line present / position | 0/20, -- | 20/20, L156.0 | **20/20, L0.0** |
| abstention: other-attribute fact present / position | 3/20, L200 | 19/20, L164.0 | 20/20, L8.0 |
| abstention: near-miss position | L47.8 | L111.2 | L140.0 |

The shape is what the fix intended: the "never a debugger" support line is the
first line of the context, the answer fact leads every retrieval category, and
the contradictions that used to sit at L46-52 are pushed to L142.  The one
deliberate trade-off is visible: tier B puts the queried entity's
other-attribute fact at **L8** (present 20/20) instead of leaving it deep.  A
strict tier removed that line but also cost reflection evidence, so the tier is
kept and priced by the reader below.

**Full 200-question paired reader E2E on arena-3** (`qwen2.5:7b-instruct`,
temp 0, seed 42, 2,000-token budget, run `20261111_222256`):

| category | off | on | bound | bound-only vs off | p (off vs bound) |
|---|---:|---:|---:|---:|---:|
| abstention | 90% | 40% | **95%** | 2 | 1.0 |
| compression_recovery | 45% | 75% | **100%** | 11 | **0.0010** |
| contradiction_handling | 0% | 0% | 0% | 0 | 1.0 |
| distractor_resistance | 70% | 65% | **100%** | 6 | **0.0312** |
| factual_recall | 90% | 100% | **100%** | 2 | 0.4795 |
| indirect_recall | 0% | 30% | 5% | 1 | 1.0 |
| knowledge_updates | 55% | 80% | **100%** | 9 | **0.0039** |
| multi_session_recall | 80% | 100% | **100%** | 4 | 0.1250 |
| reflection_reinterpretation | 0% | 0% | 0% | 0 | 1.0 |
| temporal_reasoning | 0% | 0% | 0% | 0 | 1.0 |
| **overall** | **43.0%** | **49.0%** | **60.0%** | **35** | **<0.0001** |

* bound vs off: **43.0% -> 60.0%**, diff 95% CI [+12.0, +22.5], 1 off-only /
  35 bound-only, McNemar p=1.1e-09.
* bound vs on: **49.0% -> 60.0%**, diff 95% CI [+5.5, +16.0], 5 on-only /
  27 bound-only, p=1.1e-04.

Abstention is no longer a cost: **90% -> 95%** (2 conversions, 1 regression,
ns), against **90% -> 40%** for the plain relevance arm in the same run.  Every
category is at or above the shipped default, and the on-arm's gains
(knowledge_updates, compression, multi-session, factual) are all retained or
improved.  The one category where binding is worse than the *on* arm is
`indirect_recall` (30% -> 5%, 5 questions, ns): an indirect question's gold fact
does not name the project ("blazing fast search" -> `ripgrep`), so promoting
entity-bound facts demotes it.  It is still +1 question against the default
(0% -> 5%), so the shipped path is not worse; a hybrid that keeps the on-arm
order for entity-less gold facts is the M16.2 candidate.

**Decision.**  This is the first configuration in the program with a
significant overall paired win and no category regression against the shipped
default, so the *bound* configuration becomes the documented product-path
candidate.  Both knobs stay **off by default** in this change: `relevance_first_binding`
is inert without `relevance_first_current`, and flipping the default is a
release decision (Phase 5) that this log records as pending the independent
path-state replication below, plus the indirect_recall cost.  `relevance_first_current`
alone keeps its measured abstention cost and stays off.

**Replication at an independent path state** (arena-3, 80 questions: the four
§4.34 failure categories, run `20261112_230841`):

| category | off | on | bound | bound-only vs off | p (off vs bound) |
|---|---:|---:|---:|---:|---:|
| abstention | 70% | 35% | **100%** | 6 | 0.0312 |
| distractor_resistance | 75% | 65% | **100%** | 5 | 0.0625 |
| knowledge_updates | 70% | 55% | **95%** | 5 | 0.0625 |
| reflection_reinterpretation | 0% | 0% | 0% | 0 | 1.0 |
| **overall** | **53.8%** | **38.8%** | **73.8%** | **16** | **3.1e-05** |

The replication is clean in the way that matters for this program: **0 off-only
flips in 80 questions**, +20.0pp overall (95% CI [+11.2, +28.7], 16 bound-only,
p=3.1e-05), and abstention **70% -> 100%** against the plain relevance arm's
**70% -> 35%** in the same path state.  distractor 75% -> 100% and
knowledge_updates 70% -> 95% also move in the same direction as the full run.
Reflection stays 0/20 on every arm even though its evidence is 20/20 in all
three contexts, which isolates the remaining wall as the abstraction step in the
reader, not retrieval.

Artifacts: `benchmark_results/am_current/binding_audit_arena3.json` (0-LLM
shape, off/on/bound), `binding_coverage.json` + `binding_prototype.json`
(design probes, regenerated by `scripts/benchmarks/audit_binding_design.py`) and
the reader run `relevance_first_reader/20261111_222256` (full 200) plus the replication run `20261112_230841`.  Code: `query_focus` / `project_subjects` and
`rank_for_query(..., binding=)` in `recall/engine.py`, `relevance_first_binding`
in `context/builder.py`, `RuntimeConfig` (`LETHE_RELEVANCE_FIRST_BINDING`) and
`players.py`; harness arm `bound` in `scripts/benchmarks/paired_relevance_first.py`,
`am_current_player.py`, `p2_external_arena.py` and `audit_relevance_guard.py`;
14 unit tests in `tests/unit/test_relevance_first_binding.py`.

### 4.36 M17 one-hop bridge: indirect_recall 5% -> 95%, and the remaining wall is abstraction

§4.35 closed with one measured cost: under binding, `indirect_recall` fell
**30% -> 5%** against the plain relevance arm because an indirect answer's
second fact names no project.  "In which city is the machine that runs project
delta's daily driver located?" is answered by the pair (delta -> tool) +
("the workstation in <city> is the only machine with <tool> installed"), and
only the first line carries the entity, so the entity tiers demote the second.
The 0-LLM shape audit already showed the mechanism: under `bound` the companion
is present 20/20 but promoted only **1/20**; on the product path (fresh
current pool per question) it is present 15/20 and sits at **L96-L156**, i.e.
inside the budget but far behind the reader's attention.

M17 changes order only. `rank_for_query(..., bridge=True)` (meaningful only
with `binding`) inserts at most two project-less companions **directly behind
the top binder**:

* A companion is admitted only through a *distinctive* literal it shares with a
  tier-A binder: not a word the question asks for, used by at least one other
  memory, and used by no more than `max(4, N // 20)` of the pool (26 of 520 on
  arena-3).  Template words (`daily`, `driver`, `workstation`, `install`, df
  20-60) are therefore excluded, while a tool name (df 3-7) qualifies.
* Ranking inside the companion set is summed IDF of the shared literals, so a
  rare tool name outranks a template word.
* Literal tokenisation (`literal_terms`, punctuation split, length >= 2) is
  used for this membership test only.  `_terms` drops two-character tokens, so
  the three questions whose tool is `fd`, `sd`, or `xh` would have no bridge at
  all; scoring still uses the unchanged recall scorer.
* Order is `strong[:1] + links + strong[1:] + weak + rest`.  Every earlier
  measured property is preserved: tier A still leads, tier B still follows,
  other entities keep recency order, and the returned list is a permutation of
  the input.  Nothing is dropped.

**0-LLM shape audit (arena-3, 200 questions, `bridge_audit_arena3.json`):**

| signal | off | on | bound | bridge |
|---|---:|---:|---:|---:|
| indirect: companion present | 0/20 | 20/20 | **1/20** | **20/20** |
| indirect: companion in top 10 | 0/20 | 1/20 | 1/20 | **19/20** |
| indirect: mean companion position | -- | L197.4 | L4.0 | **L4.4** |
| abstention: support line present / position | 0/20, -- | 20/20, L156.0 | 20/20, L0.0 | **20/20, L0.0** |
| distractor: gold present / position | 18/20, L126.4 | 19/20, L0.0 | 20/20, L0.0 | **20/20, L0.0** |
| knowledge: gold present / position | 19/20, L127.8 | 20/20, L0.0 | 20/20, L0.0 | **20/20, L0.0** |
| reflection: all observations reached | 0/20 | 20/20 | 20/20 | **20/20** |
| mean context tokens | 1265 | 1256 | 1251 | **1250** |

The bridge recovers exactly the promoted membership binding lost (1/20 ->
20/20) without moving any other signal: abstention, distractor, and knowledge
positions are bit-identical to `bound`, and the context grows by zero tokens
because the lines were already inside the budget.

**Paired reader E2E, arena-3, 100 questions x 4 arms** (`qwen2.5:7b-instruct`,
temp 0, seed 42, 2,000-token budget, run `20261113_000158`):

| category | n | off | on | bound | bridge | bridge-only vs bound |
|---|---:|---:|---:|---:|---:|---:|
| abstention | 20 | 70% | 50% | 100% | **100%** | 0 |
| distractor_resistance | 20 | 100% | 85% | 100% | **100%** | 0 |
| indirect_recall | 20 | 0% | 30% | 5% | **95%** | **+19 / -1** |
| knowledge_updates | 20 | 70% | 55% | 95% | **95%** | 0 |
| reflection_reinterpretation | 20 | 0% | 0% | 0% | **0%** | 0 |
| **overall** | **100** | **48.0%** | **44.0%** | **60.0%** | **78.0%** | **+18.0pp** |

* bridge vs bound: **60.0% -> 78.0%**, diff 95% CI [+10.0, +26.0],
  1 bound-only / 19 bridge-only, McNemar p=4.0e-05.
* bridge vs off: **48.0% -> 78.0%**, diff 95% CI [+21.0, +39.0],
  0 off-only / 30 bridge-only, McNemar p=1.9e-09.
* The four non-indirect categories have **zero discordant pairs** against
  `bound`: every flip in this run is an indirect question.  That is the
  cleanest paired result in the program: one mechanism, one category, no
  collateral movement.

The single regression is `indirect_recall-03`, and it is a reader error rather
than a retrieval error: arena-3 has a tool literally named `delta`, the same
word as the project, and the model answered "Utrecht" (the other workstation
line, at L4) although the correct companion ("The workstation in Ghent is the
only machine with delta installed") was the **first line**.  The residual is
recorded as 19/20, not repaired by widening the bridge: the companion was
already at L0, and a second link cannot outrank the first.

**Decision.**  The bridge is a documented **opt-in** knob
(`LETHE_RELEVANCE_FIRST_BRIDGE`, default off, inert without binding).  It
closes the `indirect_recall` cost that gated M16.2: against the on arm the
category moves **30% -> 95%** with zero change anywhere else.  Flipping the
default remains a Phase 5 release decision, but the gate is now packaging and a
freshly sealed slice (the 553 was found spent in M22, §4.43), not indirect recall.  Reflection stays
**0/20 with evidence 20/20** on every arm, including bridge (mean observation
position L50.2), so ordering cannot cross the abstraction step.  The next
experiments are therefore reader synthesis (one generic composition
instruction), the already-priced `conflict_surfacing` mechanism for
contradiction, and a validity-window mechanism for temporal; none of them is a
ranking change.

Artifacts: `benchmark_results/am_current/bridge_audit_arena3.json` (0-LLM
shape, off/on/bound/bridge) and the reader run
`relevance_first_reader/20261113_000158`.  Code: `literal_terms`,
`_bridge_links`, `_BRIDGE_LINKS` and `rank_for_query(..., bridge=)` in
`recall/engine.py`; `relevance_first_bridge` in `context/builder.py`;
`RuntimeConfig` (`LETHE_RELEVANCE_FIRST_BRIDGE`) and `players.py`; harness arm
`bridge` in `scripts/benchmarks/paired_relevance_first.py`,
`am_current_player.py`, `p2_external_arena.py` and `audit_relevance_guard.py`;
10 unit tests in `tests/unit/test_relevance_first_bridge.py`.

### 4.37 M17.1 conflict surfacing under binding: the note fires 20/20 and converts 0/60

§4.36 handed the contradiction category to the already-built
`conflict_surfacing` mechanism (M14/M15): one reserved `NOTE: conflicting
reports for project (property)` line naming both contested values, added only
when the query names the `(entity, property)` key.  M17.1 tested it underneath
the accepted binding arm, where every other contradiction precondition is
already satisfied (the gold pair is the top binder, both values present,
`bound` at 0/20).

**Run A — first measurement** (arena-3, 120 questions x 5 arms, reader
`qwen2.5:7b-instruct`, temp 0, seed 42, run `20261113_003611`, note at the
incumbent placement):

| category | n | off | on | bound | bridge | bound+conflict |
|---|---:|---:|---:|---:|---:|---:|
| contradiction_handling | 20 | 0% | 0% | 0% | 0% | **15%** |
| abstention | 20 | 85% | 65% | 100% | 100% | 100% |
| distractor_resistance | 20 | 65% | 65% | 100% | 100% | 100% |
| knowledge_updates | 20 | 70% | 55% | 95% | 95% | 95% |
| reflection_reinterpretation | 20 | 0% | 0% | 0% | 0% | 0% |
| indirect_recall | 20 | 0% | 25% | 5% | 100% | 5% |
| **overall** | **120** | **36.7%** | **35.0%** | **50.0%** | **65.8%** | **52.5%** |

Three conversions, and all three are the note copied verbatim ("you should
assume the system runs on both QuestDB and LMDB"); the other seventeen answers
are `I don't know.`  Nothing outside the category moved.

**The diagnosis that was wrong.**  The 0-LLM shape audit of that tree
(`boundc_audit_arena3.json`) showed the annotation firing **20/20** with
**0** off-category firings, but at mean position **L219.8** of 249: the note
reserved its tokens yet sorted behind every current memory (priority 0.9 vs
1.0).  That read naturally as "reserved but unreachable", so the note was tied
at 1.0, which the stable sort puts on line 0.

**Run B — the same walk with the note first** (100 questions x 5 arms, run
`20261114_225637`, note `20/20` at `L0.0`, off-category `0`):

| category | n | off | on | bound | bridge | bound+conflict |
|---|---:|---:|---:|---:|---:|---:|
| contradiction_handling | 20 | 0% | 0% | 0% | 0% | **0%** |
| abstention | 20 | 75% | 20% | 100% | 100% | 100% |
| distractor_resistance | 20 | 80% | 75% | 100% | 100% | 100% |
| knowledge_updates | 20 | 70% | 55% | 95% | 95% | 95% |
| reflection_reinterpretation | 20 | 0% | 0% | 0% | 0% | 0% |

The note is now the first line the reader sees, present in every contradiction
context, and the category converts **0/20** — with the 0-LLM shape otherwise
bit-identical to `bound` (all abstention/distractor/knowledge/indirect signals
equal, 1248 vs 1251 mean tokens).  "Unreachable" was the wrong diagnosis: at
L219.8 the line was present in 20/20 contexts too, just last.

**Run C — three repeats, category only** (20 questions x 4 arms x 3 repeats =
60 answers per arm, run `20261114_232703`): `off`, `on`, `bound` and
`bound+conflict` are all **0/60** on contradiction.  The three conversions in
run A are not reproducible.

**What run B also exposes: single-repeat cells are not ±5pp cells.**  The plain
`on` arm's abstention fell **65% -> 20%** between runs A and B, and 14 of its 20
answer texts changed, although its code path did not change and its contexts
are byte-identical: building the contexts twice in separate processes yields
identical SHA-256 per question for `on`, `bound` and `boundc`.  The difference
is the reader, not retrieval or the harness.  A single run at n=20 can therefore
move ~45pp for the same prompt, and the 3/20 in run A cannot be distinguished
from that noise.  **Consequence for the program: any claim inside a category
needs >= 3 repeats, and unpaired cross-run comparisons are not evidence.**
The M17 result survives this because it was paired within one run with 19/20
discordant pairs; the M17.1 comparison (3/20 at 0.9 versus 0/60 at 1.0) does
not, and is recorded as a null.

**Decision.**  No runtime change ships from M17.1: the note returns to its
incumbent end placement (priority 0.9), which is also the placement every M14
and M15 conflict number was measured at, and the flag stays opt-in/off.  The
deliverable is the negative result plus its attribution:

* the note is **reachable** (20/20 at both placements, 0/180 collateral) and
  the reader **ignores** it; ordering is not the bottleneck for contradiction;
* the category is an **answer-policy** problem — the reader has both values in
  front of it, labelled as conflicting and unverified, and still abstains, so
  the missing piece is an obligation to report the conflict, not another
  context shape;
* the 0.9-versus-1.0 question is parked.  If a later mechanism re-opens it, it
  must be measured **paired within one run**, with repeats.

Artifacts: `benchmark_results/am_current/boundc_audit_arena3.json` (0-LLM
shape for the shipped placement, `bound`/`boundc`, note 20/20 at L219.8,
off-category 0) and the reader runs `relevance_first_reader/20261113_003611`
(A), `20261114_225637` (B, note forced to L0 — transient tree, not a
comparable path state) and `20261114_232703` (C, 3 repeats).  Code: the
`boundc` arm in `paired_relevance_first.py`, `am_current_player.py`
(`AM runtime relevance bound conflict`) and `p2_external_arena.py`, the
`conflict_note` metric plus `boundc` config in `audit_relevance_guard.py`, and
the arm-identity test in `tests/unit/test_relevance_first_binding.py`.

### 4.38 M18 state-at-date: temporal_reasoning 10% -> 95% from timestamps, not a lexicon

§4.37 left the conversion walls as the program's remaining targets.  The
temporal one was diagnosed next, and its 0-LLM shape made the failure mode
explicit before any reader budget was spent: under `bound` both planted
assertions are already at **L0 and L8** of the context and both carry the
boundary date in their own text --

```
L0: For project atlas, the user was working from Kyoto until 2026-02-03.
L8: For project atlas, the user relocated to Turku on 2026-02-03.
```

-- while the question names the reference date ("... on 2026-01-27 ...").
Retrieval, membership, and placement are all already correct; the reader has
to compare two dates and pick a side of a window.

**Baseline, three repeats** (20 questions x 3 arms x 3, run `20261114_234255`):

| arm | temporal_reasoning |
|---|---:|
| off | **0/60** |
| on | 3/60 |
| bound | **6/60 (10%)** |

The failure is abstention, not a wrong pick: 16 of the 20 questions are
answered `I don't know.` in every repeat, and the two answers that do name a
city are split.  So the mechanism does not need better ranking; it needs the
window resolved.

**Mechanism (M18).**  `temporal_window` (`LETHE_TEMPORAL_WINDOW`, default off)
adds one reserved NOTE line when, and only when, the question names an ISO
date:

* the candidates are the queried entity's current memories that carry an
  explicit ISO date of their own (in arena-3 exactly the 40 planted temporal
  facts, so an unrelated attribute of the same project can never be promoted
  -- the undated `SQLite` fact reported a week earlier is excluded);
* the ordering comes from `valid_from`, i.e. when each assertion was
  *reported*.  This is why the note needs the M15.2 `provenance_days` ingest:
  without data-backed timestamps both assertions share one stamp and the note
  declines to fire rather than guessing;
* the state at T is the most recent dated assertion reported at or before T,
  and the next dated report is named as the point of change.

No temporal lexicon is involved: nothing keys on "until", "since", "from" or
"on".  The window is reconstructed from timestamps plus the date the question
names.  When the stamps cannot order the candidates the note is inert, which
is what keeps it off every non-dated question.

**0-LLM shape audit** (arena-3, 200 questions,
`temporal_audit_arena3.json`):

| signal | off | bound | bound+prov | bound+window |
|---|---:|---:|---:|---:|
| temporal: gold line present | 20/20 | 20/20 | 20/20 | **20/20** |
| temporal: other line present | 20/20 | 20/20 | 20/20 | **20/20** |
| temporal: NOTE fired | 0/20 | 0/20 | 0/20 | **20/20** |
| temporal: NOTE names the gold value | -- | -- | -- | **20/20** |
| NOTE firing outside temporal_reasoning | 0 | 0 | 0 | **0/180** |
| NOTE mean position | -- | -- | -- | L238.0 |
| mean context tokens | 1265 | 1251 | 1251 | **1250** |

The note is the last line of the context and costs nothing: the context is one
token *smaller* than `bound`, because the reserved line wins the same budget
and the fill is unchanged.  `boundp` (provenance, no note) is bit-identical to
`bound` on every non-temporal signal, so the timestamps alone do nothing.

**Paired reader E2E, three repeats** (20 questions x 5 arms x 3, run
`20261114_235055`; the report's cell is the per-question majority):

| arm | temporal_reasoning | per-repeat |
|---|---:|---|
| off | 0% | 0 / 0 / 0 |
| on | 5% | |
| bound | **10%** | 3 / 2 / 3 |
| bound+prov | 15% | |
| **bound+window** | **95%** | 19 / 19 / 19 |

* bound+window vs bound: **10% -> 95%**, **17 wins / 0 losses** (question-level
  majority), McNemar exact p=1.5e-05.  No question regresses.
* The provenance control moves only 10% -> 15% (3 wins vs off), so the
  conversion is the note, not the timestamps: the reader still has to compare
  dates when it is given only data-backed ordering.
* Per-repeat stability is 19/19/19 against bound's 3/2/3 -- the largest
  effect the program has measured on a category that used to be a wall
  (M17's indirect bridge: 5% -> 95% with the same shape).

**The single residual** is `temporal_reasoning-01` (gold `Aarhus`), answered
`I don't know.` in all three repeats.  The note is correct and names Aarhus,
but the entity binds a *project-less* factual_recall line at L4 -- "The user
usually drinks espresso while working on beacon." -- which shares the entity
and the question's verb.  Recorded as 19/20, a reader interaction with the
same-entity distractor, not a resolver miss; the resolver names the gold value
in **20/20** notes.

**Collateral is structurally zero, not merely unmeasured.**  The note fires
only on questions that name a date and changes no membership.  Hashing the
built context per question across `bound` / `boundp` / `boundt` gives
**0/180** differing contexts outside temporal and 20/20 inside it, so no
reader run on the other categories can attribute anything to this mechanism.
That is a stronger guarantee than a no-discordant-pairs run, and it is why no
second 100-question run was spent here.

**Decision.**  M18 ships as an **opt-in** pair (`temporal_window` requires
data-backed `valid_from`, i.e. the `provenance_days` ingest), default off, like
every other Phase 4 knob.  It is the first mechanism that converts one of the
"conversion walls" without touching any other category.  The default-flip gate
is unchanged: packaging (M16.2) plus a freshly sealed slice -- not the 553,
which M22 found spent (§4.43).
Contradiction (4.37) and reflection remain walls -- contradiction now has a
measured attribution (answer-side obligation) and reflection still has none.

Artifacts: `benchmark_results/am_current/temporal_audit_arena3.json` (0-LLM
shape, off/bound/boundp/boundt) and the reader runs
`relevance_first_reader/20261114_234255` (baseline, 3 repeats) and
`relevance_first_reader/20261114_235055` (five arms, 3 repeats).  Code:
`recall/temporal_window.py` (`query_date`, `dated_assertions`, `state_at`,
`note_line`), `temporal_window` in `context/builder.py`, `RuntimeConfig`
(`LETHE_TEMPORAL_WINDOW`) and `players.py`, harness arms `boundp`/`boundt` in
`paired_relevance_first.py`, `am_current_player.py`, `p2_external_arena.py`
and `audit_relevance_guard.py` (new `temporal_note` metric); 17 unit tests in
`tests/unit/test_temporal_window.py` plus the arm-identity test.

### 4.39 M19 answer-side composition: the obligation is right and inert in the product context

§4.26 diagnosed reflection as an abstraction step and proposed one reader-side
instruction ("name the recurring pattern at the abstraction level").  M19 priced
exactly that, with three disciplines attached: one obligation (two wordings, so
a null is attributable to the obligation and not to one phrasing), no category
gate, and no gold-marker vocabulary anywhere in the prompt.

**Baseline first, three repeats** (`20261115_001443`, arms off/on/bound):

| arm | reflection_reinterpretation |
|---|---:|
| off | **0/20** |
| on | **0/20** |
| bound | **0/20** |

Zero abstentions in all 60 answers.  The failure mode is not refusal: every
answer names one concrete tool --

```
The user consistently shows a preference for the editor toolchain bat for project beacon.
fd
```

-- which is the §4.26 autopsy reproduced under the current arms.

**The 0-LLM ceiling of *verbatim* aggregation is 13/20.**  Applying the scorer's
own word-boundary rule to the three planted observation lines: theme 1
(`dependency`) 7/7 and theme 2 (`measurement`) 6/6 already contain a gold marker
verbatim, while theme 0 (`stability` / `revert` / `conservative`) is **0/7** --
those observations say "reverts", the marker is "revert", and no marker word for
that theme appears anywhere in the context.  So any aggregation-only mechanism
tops out at 65%; the remaining 7 questions require the reader to produce a word
that is nowhere in its input.  (Recorded before the measurement, so the result
cannot be retro-fitted to it.)

**Mechanism.**  `answer_composition` appends one sentence to the frozen system
prompt.  It rides an **attribute** (`OllamaAnswerer.instruction`), next to
`max_tokens`/`stop`, rather than a parameter: `answer(self, question_text,
context)` is the leak boundary that keeps label-carrying question objects out of
the reader (`tests/unit/test_no_label_leak.py`), and a third argument would have
widened it -- the first implementation did, and the two signature guards caught
it.  With `instruction = None` -- the production path -- the prompt is
byte-identical, pinned by hash.  Two wordings of the same obligation:

* `joint` -- "When several context lines bear on the question, answer with the
  conclusion they jointly support rather than with one line's detail."
* `common` -- "When several context lines each describe the same subject, answer
  with what they have in common, not with one of them."

Neither names a category, a question shape, or a trait word; a unit test asserts
that no `THEME_MARKERS` term matches either sentence, so the arm cannot be
reading the scorer.

**Measured on the product context: null, both wordings** (`20261115_162530`,
arms off/on/bound/bound+compose/bound+common, three repeats):

| arm | reflection_reinterpretation | per-repeat |
|---|---:|---|
| bound | **0%** | 0 / 0 / 0 |
| bound+compose (`joint`) | **0%** | 0 / 0 / 0 |
| bound+common (`common`) | **0%** | 0 / 0 / 0 |

0 discordant pairs against `bound` for both, McNemar p=1.0000.  (An earlier
run of the same arms, `20261115_002436`, reproduced this exactly: 0/20 for
every arm with 0 discordant pairs.)  The answers are
the same single-tool sentences with the same two lines reordered; the instruction
is *read* (it shapes the wording) and *not applied*.

**Attribution: the reader can do it, and the obligation is the right one.**  The
instruction is not useless -- it is outcompeted.  Two diagnostics on the same
questions, same reader, same prompts:

1. **Isolated evidence** (the three observation lines as the whole context;
   three repeats, `reflection_isolated_evidence.json`):

   | context | none | `joint` | `common` |
   |---|---:|---:|---:|
   | three evidence lines only | **11/20** (11/11/11) | **20/20** (19/20/20) | 8/20 (8/8/8) |

   `joint` converts **11 -> 20**: 9 wins / 0 losses, McNemar exact p=0.0039, and
   it is stable across repeats.  It even solves theme 0 ("conservative",
   "revert"), i.e. the abstraction the gold requires is inside the 7B's reach
   when the input is the evidence.  `common` is *worse* than no instruction
   (8 vs 11): it abstracts to "manual processes", a different word.  Wording
   matters, which is why both were measured.

2. **Placement is irrelevant.**  Keeping the whole 249-line product context but
   moving the three evidence lines to L0-L2 (competitors still present) scores
   **0/20** with `joint`.  Same evidence, same instruction, same reader.

So: the obligation converts 9/20 when nothing competes with it, and 0/20 when a
fluent single-line answer is anywhere in the context -- and the product context
has several for this question, e.g. `For project atlas the user said their
preferred editor toolchain is ripgrep.` and the compressed
`Noted two file search preferences: atlas uses ripgrep, aurora uses fzf.`  The
question asks for a "recurring preference"; the context offers a memory that is
literally a preference.  Position does not matter, which rules out the
"evidence is buried" reading.

**Why this is not an invitation to gate the prompt by category.**  A trigger for
a synthesis note would have to be the question's *wording* ("recurring",
"consistently") -- the one cue the arena hands out that is not data.  M18 could
stay honest because its cue was an ISO date in the question and its ordering came
from `valid_from`; reflection has no data cue at all, so a mechanism here is
necessarily benchmark-shaped.  Per §4.26's guard it is not built.

**Standing: the knob stays default off and the instruction is not shipped.**
The measured finding is architectural: `AMRuntimeFacade.remember` stores every
ingested turn as `MemoryType.SEMANTIC` / `ResolutionLevel.SEMANTIC`, so the read
path cannot distinguish an *observation* from a *synthesis* -- the model has the
types (`MemoryType.SEMANTIC`, `CONVERSATION_STYLE`) but the arena's ingest path
never produces a synthesis memory, and a read-side instruction cannot invent the
missing memory type.  The next lever is therefore write-side (a compile stage
that emits one synthesis per entity), which is a Phase 5 build, not a knob.

**Collateral is structurally zero, and was verified at 0 LLM.**  The overlay is
answer-side only: hashing all 200 built contexts for `bound` vs the compose arm
gives **0/200** differing contexts, so the arm differs in the prompt alone.  No
reader run on the other nine categories was spent, because any difference there
would be attributable to the instruction, not to retrieval -- and the instruction
is not being shipped.

Artifacts: reader runs `relevance_first_reader/20261115_001443` (baseline),
`.../20261115_162530` (five arms, three repeats, shipped mechanism) and
`.../20261115_002436` (the same arms before the overlay moved from a parameter
to an attribute -- identical numbers, so the refactor is prompt-neutral);
`benchmark_results/am_current/reflection_isolated_evidence.json` (3-repeat
attribution).  Code: `ANSWER_COMPOSITION_INSTRUCTION` and the `instruction`
attribute in `research/benchmarks/llm.py`, `_answer_instruction` in the shared
answer mixin, `COMPOSITION_VARIANTS` + `answer_composition` in the harness
player, arms `boundi`/`boundj` in the paired runner and P2 factories; 12 unit
tests in `tests/unit/test_answer_composition.py`.

### 4.40 M20 write-side synthesis: the pattern key is the wall, not the writer

§4.39 ended on an architectural sentence: `facade.remember` stores every
ingested turn as `MemoryType.SEMANTIC`, so the read path cannot tell an
*observation* from a *synthesis*, and a reader-side instruction cannot invent
the missing memory type.  M20 built that memory type and measured what happens
when the ingest path actually writes one.

**Mechanism (opt-in, default off).**  `synthesis_memory`
(`LETHE_SYNTHESIS_MEMORY`) makes the ingest path run one write pass after the
turns are stored:

* `memory/synthesis.py` groups the topic's active current memories by the
  project subject each memory names, reusing the exact key the conflict
  detector already extracts (`project_subject`, `for project <name>`), so two
  mechanisms cannot disagree about which entity a memory is about;
* every group with **>= 3** observations gets ONE fixed, question-free
  synthesis call: *"These lines are separate observations recorded at
  different times. Write one sentence stating what they jointly indicate about
  the user's habits or preferences ... Keep the observations' own wording
  where it fits."*  The instruction is the M19 `joint` obligation -- the one
  measured to convert 11/20 -> 20/20 on isolated evidence -- plus a
  wording-preservation clause, because the scorer matches surface forms;
* the result is stored as **`MemoryType.SYNTHESIS`** (new type, distinct from
  `SEMANTIC`), `ResolutionLevel.LIGHT`, confidence 0.6: an inference over
  several records, not a quoted assertion.  The stored line keeps its
  provenance in text: `Across N recorded observations for project <name>: ...`;
* a re-run is idempotent (`covered_subjects`), and a synthesis is never
  grouped into another synthesis.

No question, category, or gold ever enters the writer.  A unit test asserts
that neither the writer question nor its instruction contains a category name
or any `THEME_MARKERS` term.

**0-LLM pricing, run before any reader budget** (arena-3, 200 questions;
`synthesis_pricing_arena.json`):

| signal | value |
|---|---:|
| groups formed (>= 3 observations) | 20 |
| members per group | 21 (the arena's 10 categories share the same 20 project names) |
| write LLM calls / prompt / completion tokens | 20 / 10,044 / 401 |
| memories in the current pool | 520 -> 540 |
| contexts that changed | **200/200** (+76.1 tokens mean, 62-90) |

Where the digest lands, per category (0 LLM; the first synthesis line's
position in that question's context):

| category | contexts with a synthesis line at L<=8 | mean first position |
|---|---:|---:|
| reflection_reinterpretation | **20/20** | 4.0 |
| multi_session_recall | **20/20** | 3.8 |
| factual_recall | 16/20 | 18.4 |
| indirect_recall | 4/20 | 28.0 |
| temporal_reasoning | 2/20 | 43.6 |
| knowledge_updates | 2/20 | 61.2 |
| distractor_resistance | 1/20 | 83.8 |
| contradiction_handling | 0/20 | 76.2 |
| abstention | 0/20 | 68.0 |
| compression_recovery | 0/20 | 70.2 |

Two facts follow immediately.  The synthesis is *reachable where the trigger
is*: the pool is newest-first, so the memory written last arrives first, and
the entity binder promotes the digest of the project the question names -- for
reflection that is 20/20 at line 4 (pinned by a unit test).  And the exposure
is *total*: every context changes (+76 tokens, one 120-210-char digest), so
this mechanism could not be shipped without a nine-category collateral run --
unlike M18 and M19, whose flags were structurally inert outside their trigger.

**What the writer actually wrote (0 LLM, `synthesis_pricing_arena.json`).**
This is the part that decides the milestone.  Of the 20 digests:

| digest content | count |
|---|---:|
| repeats the salient single-line fact ("... as their editor toolchain") | **15/20** |
| recovers the repeated-attribute trait ("... avoids adding new dependencies") | 6/20 |
| mentions measurement vocabulary (in a form the scorer rejects) | 6/20 |

The digest for the project a reflection question asks about carries that
question's gold marker in **6/20** cases -- theme 1 (dependency) **6/7**,
theme 0 (stability) **0/7**, theme 2 (measurement) **0/6**.  So the mechanism's
*content ceiling* is 6/20 before a single reader call: a digest that says
"prefers X as their editor toolchain" cannot answer a question whose gold is
"conservative".

The per-theme split is the attribution, and it is not about the writer's
competence:

* **theme 1** is the only theme whose three observations share a lexical
  attribute (dependency / library / package).  Repetition is the signal the
  writer can see, and it generalizes correctly 6/7.
* **theme 0** is three *different* conservative behaviours (revert, hand-copy,
  backup) under one project name.  The only surface signal is the project, and
  the group of 21 also contains a fluent, literally preference-shaped line
  ("their preferred editor toolchain is X").  The writer picks that line 15/20
  times -- the same salience the reader shows in §4.39, now at the write side.
* **theme 2** does get summarized ("benchmarks and measures compile times"),
  but the gold markers are `benchmark` / `measure` / `measurement` and the
  writer produced `benchmarks` / `measures`.  Under the scorer's word-boundary
  rule that is a miss.  This is a *scorer-vocabulary* artifact, recorded as an
  attribution rather than engineered around: making the writer emit singular
  forms would be tuning to the grader.

**Reader measurement** (three repeats, arms `off,on,bound,bound+synth`, run
`20261115_165231`): **0/20 in all four arms**, 0 discordant pairs between off
and any treatment, McNemar exact p=1.0000, difference CI [+0.0%, +0.0%].
`bound+synth` does not move the one conversion that any of these mechanisms
could have moved, and neither does the bare allocation it builds on.

This is not a measurement that could have gone the other way at this ceiling.
The digest reaches line 4 for 20/20 reflection contexts, so reachability was
never the question; the digest *content* carries the question's gold marker in
only 6/20 cases, and the reader cannot answer from a sentence that is about the
project's toolchain when the question asks about a working style.  A 6/20
content ceiling and 0/20 measured outcome are consistent, and the missing 14
are structurally missing (7 theme 0, 6 theme 2, 1 theme 1, per the
attribution above), not noise the reader could have recovered.

Because the mechanism is null *where it was designed to help*, no nine-category
collateral run was spent: paying for it would only have priced damage from a
knob that is staying off.  The exposure measurement (200/200 contexts changed)
is nevertheless recorded above, so that the collateral cost is known if the
design is ever revived with a real pattern key.

**Standing.**  Knob default off; nothing is shipped.  The milestone's
conclusion is structural: a **per-entity** group is not a **pattern** group.
The memory store has no key that says "these three observations are the same
kind of behaviour" -- the only keys it has are the entity (project) and the
surface assertion, and the entity key deliberately mixes ten categories of
fact.  A better writer prompt cannot fix that: it would have to *invent* the
grouping, and any instruction that told it which observations belong together
would be reading the question this benchmark asks.  The next lever is a
pattern-level record written at ingest (a stance/aspect key per observation),
which is a memory-model change, not a knob -- and, unlike M18/M19, one whose
exposure is total, so it must arrive with its own collateral design.

That design is now pre-registered in
`design_docs/v4_world_class/M21_PATTERN_KEY_PROTOCOL.md` (M21), before any code
or reader spend.  Its two structural changes are: (a) the key, the digest, and
the context surface get **three separate flags and three separate gates**, so a
failure is attributable (M20 turned all three on at once); (b) every reader run
gets a **placebo arm** -- the same writer, the same group size and token
budget, permuted membership -- so a gain from exposure cannot be credited to
the grouping.  G1 (key purity, 0 reader calls) has since been measured and
**failed**: see §4.41.  The gates below G1 are unspent.

Artifacts: `benchmark_results/am_current/synthesis_pricing_arena.json`
(groups, digests, positions, per-category context diffs) and
`relevance_first_reader/20261115_165231` (four-arm reader run).  Code:
`memory/synthesis.py`, `MemoryType.SYNTHESIS`,
`RuntimeConfig.synthesis_memory` / `LETHE_SYNTHESIS_MEMORY`,
`facade.synthesize_topic`, arm `boundsy`, 12 unit tests in
`tests/unit/test_synthesis_memory.py`.

### 4.41 M21 G1: similarity groups wording, not stance

M20 said the store has no key for "these observations are the same kind of
behaviour".  M21 asked whether such a key can be derived at ingest with **zero
reader calls**, and pre-registered its gates first
(`M21_PATTERN_KEY_PROTOCOL.md`).  G1 has now run and it fails.

**Setup (0 LLM calls).**  The 460 entity-scoped facts of the arena history
(stripped of the `For project <name>` prefix, because a key is a kind of
behaviour, not an entity) collapse to 371 unique texts.  Two grouping rules
were declared before the run: R1 single-link at cosine >= 0.50, R2 mutual kNN
with k=2.  Target: the three observations of each of the 20 reflection
questions must land in one group, and the "preferred editor toolchain" line
must not join it.

| rule | purity (gate >= 15/20) | separation (gate 20/20) | over-merge (gate <= 1) | verdict |
|---|---:|---:|---:|---|
| R1 single-link 0.50 | **0/20** | 14/20 | 0 | FAIL |
| R2 mutual kNN k=2 | **7/20** | 20/20 | 0 | FAIL |

R2's 7/20 is exactly theme 1; themes 0 and 2 are 0/7 and 0/6.  The theme split
is the same one M20 measured on the write side, now reproduced at the
representation level -- which is what makes it attributable rather than
incidental.

**The embedding is not the problem; the grouping rule is.**  Pair-level
signal is real: AUC 0.955 for within-question pairs vs cross-theme pairs,
within-question cosines 0.235 / 0.406 / 0.367 (weakest pair per theme) against
cross-theme p50 0.212 / p90 0.308 / p99 0.344.  But the distributions overlap:
**38.6% of cross-theme pairs sit at or above the weakest true pair**, and the
best balanced accuracy achievable by *any* global threshold is 0.942 -- wrong
on about one pair in twenty no matter where the cut is placed.  A threshold
sweep cannot fix that; it would only choose which pairs are wrong.

**What actually occupies the neighbourhood** is the new finding.  For 2 of 3
theme-0 observations and 3 of 3 theme-2 observations, **neither sibling is in
the top 3**; the slots are taken by same-frame facts about the same entity --
"the user pinned the file search tool to fd/xh/dust" (0.45) for
"copies files by hand", and measurement facts ("the user measured ... as
12.5 ms") for "benchmarks before and after every change".  The M20 salience
line is *far* (0.178 mean, below the cross-theme mean of 0.198): it was the
adversary for the writer, not for the encoder.  Here the adversary is any fact
that shares the sentence frame and the entity, which entity-scoped ingest
guarantees is present.

**Standing.**  G1 fails, so G2 (digest content), G3 (target reader), G4
(collateral), G5 (replication) are unspent: no digest was written, no context
changed, no reader was called, and no embedding dependency was added to ingest
(the `[vector]` extra was installed only to run this screen).  This is the
designed outcome -- a key must demonstrate grouping before it is allowed to
write.  The conclusion sharpens M20's: the wall is not the writer's competence
and not the absence of semantic similarity; it is that **similarity groups
wording**, and a pattern key has to be conditioned on stance/aspect rather than
on closeness.  A threshold re-run is explicitly not the next step (the overlap
is 38.6% and the best global threshold is still wrong); the next lever needs a
new pre-registration.

Artifact: `benchmark_results/am_current/pattern_key_screen.json` (rules,
per-question rows, neighbour composition, overlap diagnostics).  Harness:
`scripts/benchmarks/price_pattern_key.py`, 18 unit tests in
`tests/unit/test_pattern_key_screen.py`.

### 4.42 M21 G1b: the text does not carry the key either

G1 could be read two ways: the *grouping rule* is wrong, or the *text* is.  G1b
separates them with the most favourable instrument available and **closes the
milestone**.

**Design.**  The 20 reflection questions reuse only **9 unique** observation
texts (3 themes x 3), so the question costs 36 unordered pairs x 2 orderings =
**72 frozen-reader calls**: *"Do these two recorded observations reveal the same
kind of working preference or habit? Answer with one word: yes or no."*  A pair
is an edge only if both orderings say yes.  Primary gate: purity >= 15/20 (the
same bar as G1, so a Track C labeller would face it too).  Decision rule,
declared before the run: pass -> the failure was the grouping function and
Track C's ~520 calls are funded; fail -> an ingest-only key is dead.

| variant | purity | within-theme edges | cross-theme edges | order disagreements |
|---|---:|---:|---:|---:|
| **primary** (pre-registered) | **0/20** | **0/9** | 2/27 | 2/36 (5.6%) |
| control (declared after, reported alongside) | 6/20 | 2/9 | 3/27 | 6/36 (16.7%) |

The primary run answers **"no" to every within-theme pair** -- 0/9, all three
themes in three singletons, and its only two edges are cross-theme false
positives.  The control changes one wording ("same underlying working habit",
observations framed as about the same user) and reaches 6/20 while **tripling
order disagreements** and producing *more* cross-theme edges than within-theme
ones.  That is the same near-zero signal with more variance, not a better key.

**Determinism.**  The primary run was repeated (72 more calls, identical
prompts, temperature 0, seed 42): all 72 answers were byte-identical, so 0/9 is
not reader sampling noise.

**Conclusion (negative result, recorded).**  A judge holding *both* sentences
cannot recover the stance the arena's oracle planted.  So the G1 failure was not
the grouping rule, and G1's two readings collapse into one fact: similarity
groups wording, and a pairwise judge groups wording too.  **An ingest-only
pattern key is dead in this store** -- the stance is recoverable only when the
*question* is the lens, which is exactly what ingest does not have.  Track C is
not funded; G2-G5 stay unspent; the holdout stays untouched.

**Scope.**  This says nothing about a store whose memories are longer and
self-describing; it says that *these stored facts* do not carry a nameable shared
stance.  It also does not license a lower gate: 3 of the control's 5 edges are
cross-theme, so 6/20 is not "close".

Artifacts: `benchmark_results/am_current/stance_pair_screen.json` (primary) and
`..._control.json`; harness `scripts/benchmarks/price_stance_pairs.py`
(`--variant primary|control`); 25 unit tests in
`tests/unit/test_stance_pair_screen.py`, none of which touch a model.

### 4.43 M22: the holdout was spent before it was declared

The program had one rule it never questioned: 553 questions, fixed in M10 before
any measurement, unspent. M22 was meant to freeze the protocol that would finally
spend them. It audited them first, and the audit says the rule was already false.

**Method.** `scripts/benchmarks/verify_eval_seal.py` recomputes each split's id
set and SHA-256, hashes the dataset the ids index into (LoCoMo ids are
positional: `lc_conv-26_100` -> `conv-26` `qa[100]`), then walks every `*.json`
under `benchmark_results/` and separates *referenced* (mentioned in an audit)
from *scored* (a record carries a prediction or a correctness flag). Vocabulary
declared before the first run: `clean`, `referenced`, `spent`.

| split | n | verdict | scored | earliest scored run |
|---|---:|---|---:|---|
| M10 convs 26/30/41/42/44/48 | 553 | **spent** | 553/553 | `locomo_full_20261010_115839.json` |
| `holdout.yaml` conv-42 + conv-48, cats 1-4 | 390 | **spent** | 390/390 | `locomo_full_20261010_115839.json` |
| LME stratified half | 250 | **spent** | 250/250 | **undated** (all 27 scoring files lack a stamp; e.g. `pipeline_v4/lme_dev250_v4_R7_holdout.json`) |

The two LoCoMo definitions also **conflict**: `holdout.yaml` lists conv-26/30/41/44
as development while the 553 split calls them holdout, so "the holdout score" was
never one number. And the split could not be rescued by re-cutting it:

| dataset | questions | scored |
|---|---:|---:|
| `locomo10.json` | 1986 | **1986** |
| `longmemeval_s_cleaned.json` | 500 | **500** |

203 artifacts reference at least one of the 553; eleven `locomo_full_*` runs score
all 1986 questions each. The earliest *dated* one is stamped **2026-10-10**, five days before
the split was committed (**2026-10-15**). Exposure predates the declaration, which
is precisely what "declared before measurement" was supposed to rule out. The 553
qids themselves are well-formed (0 unresolved; 46/39/3/307/158 by category).

**Consequence, recorded rather than softened.** No confirmatory claim is possible
on LoCoMo or LongMemEval; every number they produced is a development number and
is relabelled as such. Per-category claims were never powered either: at 20%
discordance the smallest detectable net gain is 5.3pp on 553, 6.3pp on 390, 10.0pp
on cat 5 (n=158), and 72pp on cat 3 (n=3). "Cat 3 improved" is not a discipline
problem, it is arithmetic.

**Deliverable.** The seal (`benchmark_config/eval_seal.json`, `--check` = "seal
intact") plus a twelve-clause contract for what a future run may call
confirmatory: clean sealed slice, one knob, context hashes identical unless the
knob changes context, frozen reader, paired within-run McNemar, >= 3 repeats for
category claims, pre-registered gates, -15pp stop-the-line, one shot per slice,
crash and leak policies, and a fixed reporting block. Zero reader calls were
spent on M22 itself.

Artifacts: `design_docs/v4_world_class/M22_EVAL_PROTOCOL_FREEZE.md`;
`benchmark_results/am_current/holdout_audit.json`; 66 unit tests in
`tests/unit/test_eval_seal.py`.

### 4.44 M23: BEAM is 2.4% exposed, and its harness is not reusable

M22 left one open question: is there a dataset whose *pipeline* artifacts are
empty?  Two candidates existed.  PersonaMem-v2 is unexposed for the pipeline but
is a **multiple-choice** persona protocol with no adapter (a new mechanism, not a
new slice).  BEAM already flows through `ProteinContextCompiler`, so M23 audited
it, extended the seal to a second id scheme, and sealed the one clean slice in
the repository.

**Exposure.**  BEAM has 2000 questions across four scales (100K 400, 500K 700,
1M 700, 10M 200).  Five artifacts exist, all undated, and together they score
**48 questions (2.4%)**, every one of them in **conversation 1**:

| scale | questions | scored | scored / total | location |
|---|---:|---:|---:|---|
| 100K | 400 | 20 | 5.0% | conversation 1 |
| 500K | 700 | 20 | 2.9% | conversation 1 |
| 1M | 700 | 5 | 0.7% | conversation 1 |
| 10M | 200 | 3 | 1.5% | conversation 1 |
| **all** | **2000** | **48** | **2.4%** | conversation 1 |

**The id hazard.**  BEAM keys a question as `"<chat>-<category>-<index>"` with
no scale (`beam_adapter.py:142`), so `1-abstention-0` names four different
questions.  Counting scored ids as strings gives 20; counting `(scale, id)`
pairs gives 48.  The extended auditor uses the qualified form
`beam_<scale>_c<conv>_<category>_<index>`, resolves the legacy form only when
the artifact declares its scale, and records an unscaled legacy id as
*ambiguous* (exposure, never a score).  The ambiguity count is 0 here because
all five artifacts declare `"scale"`.

**The harness is not reusable.**  Four violations, all in
`src/artificial_memory/research/benchmarks/external/beam_adapter.py`:

1. **Gold injected before retrieval.**  `evaluate_question` (`:430-447`) reads
   the `source_chat_ids` annotation (`:156-174`, present on 18/20 conv-1
   questions), selects the matching IR records and prepends up to six of them to
   the compiled context.  The system is handed its evidence.
2. **Per-category prompts containing conv-1's answers.**  `build_prompt`
   (`:224-338`) branches on the category name and hard-codes `120ms` (`:289`),
   the Socket.io/Redis/MongoDB/Jest summary (`:320`), "ending March 29" (`:332`),
   "March 1, 2024" (`:335`) and the exact 3- and 5-item sequences (`:262-263`).
3. **The scorer rewrites the prediction.**  For abstention, a non-abstaining
   output is replaced by the canonical refusal (`:454-471`) before
   `score_answer` (`:347-356`) passes on any abstention marker.
4. **Unqualified ids.**  Cross-scale runs cannot be resumed, audited or compared.

Consequence: the five existing BEAM numbers (40.0%, 90.0%, 100.0%, 100.0%,
100.0%) are harness artifacts, not memory measurements.  The 100% figures rest
on 20, 5 and 3 questions (500K, 1M, 10M).

**The sealed slice.**  `beam_100k_conv2_20` = 100K conversations **2-20** (19
conversations, all 10 categories, 20 questions each) = **380 questions**, 38 per
category.  Conversation 1 is excluded because it is the only one ever scored.
The audit reads **clean**: 0 referenced, 0 ambiguous, 0 scored, 0 unresolved,
`ids_sha256` `a335e1058d6d...`, `dataset_sha256` `4c946592d5f2...` (tree hash
over `datasets/official/beam/100K`).  The dataset stays `spent` at 48/2000; the
slice is `clean` at 0/380.

**Power.**  Paired McNemar at alpha 0.05 / power 0.8: 380 questions detect
**6.4pp** at 20% discordance (4.5pp at 10%); one category (n=38) detects only
**20.3pp** (14.4pp at 10%).  The same arithmetic wall as M22, at a smaller n.

**What a confirmatory BEAM run needs.**  A rebuilt adapter with a generic prompt
(no category, no `source_chat_ids`, no scorer rewrite, qualified ids) and a
separated gold view (`{id, category, question}` for the context builder, gold
fields only for the scorer).  Then the M22 contract applies unchanged: clean
sealed slice, two arms one knob, pre-registered gate, one shot.

Artifacts: `design_docs/v4_world_class/M23_CLEAN_SLICE_AUDIT.md`;
`benchmark_config/eval_seal.json`; `benchmark_results/am_current/holdout_audit.json`;
96 unit tests in `tests/unit/test_eval_seal.py`.

### 4.45 M24: the first confirmatory run — +2.57pp, below the floor, slice spent

M23 left an order of work: rebuild the harness generically, separate the gold
view, then spend the 380-question slice once under the M22 contract. All three
were done in that order, and the pre-registration was committed (`d68b9ad`)
**before** the first reader call, so §5 of the protocol (the decision rule) and
§6 (the power statement) were fixed in advance.

**The rebuild** (`scripts/benchmarks/beam_confirmatory.py`, 69 unit tests):

* gold separation is **structural**: `QuestionView` is frozen with exactly
  `qid / scale / conversation / category / question_text`; `Gold` is a separate
  type read at exactly one place (`score_answer`), enforced by a field-set test,
  a trap mapping that raises if the view builder touches a gold key, and a
  source audit that the run loop has one `gold[` lookup and calls the reader with
  `(question_text, context)`;
* no `source_chat_ids`: the context is `compile(question_text, records)` over the
  conversation's own turns;
* one frozen prompt, category-free, no instruction overlay (the M23 literals
  `120ms`, `March 29`, Socket.io, MongoDB, Jest, ESLint are absent, asserted by
  a source test);
* one scorer for every category: per-rubric-item content-token coverage with
  4-char prefix stems (998 items, mean 2.63), the prediction scored exactly as
  emitted. No branch, no rewrite.

Endpoint: mean per-question rubric coverage. Secondary: exact McNemar at
pass ≥ 0.5. Arms differ in one constructor argument, `top_k_evidence` 8 vs 16.

**The result** (380/380 answered, 4.1 s/question, `qwen2.5:7b-instruct`, temp 0,
seed 42, `num_ctx=8192`):

| | top-8 | top-16 | delta |
|---|---:|---:|---:|
| mean rubric coverage | 0.225735 | 0.251481 | **+2.5746pp** |

paired t = 2.9229, p = **0.003676**; bootstrap 95% CI **[+0.84, +4.26]pp**;
**102 better / 50 worse / 228 identical**; McNemar **10 vs 16, p = 0.3269**;
context **968 → 2052** words (**2.12×**), **100%** of contexts changed, 0 empty
answers.

**Verdict: `DETECTABLE_BUT_IMMATERIAL`.** The effect is real — the interval
excludes zero — and it is **below the pre-registered 3pp floor**, so the knob is
not shipped. The floor was not moved afterwards. Binary pass/fail did not move:
the knob buys partial coverage on already-partially-correct answers, not
conversions (82/380 questions pass in at least one arm).

Per category (descriptive only, n=38, ~20pp needed): summarization **+7.5pp**
(28 questions better / 5 worse), preference_following +4.8, instruction_following +4.7,
event_ordering +2.9, temporal_reasoning +2.6, abstention +1.6,
multi_session_reasoning +1.3, knowledge_update +0.9, information_extraction
**−0.4** (0.591 → 0.587), contradiction_resolution −0.2. The gains sit where the
answer needs several passages at once; the single-fact categories are flat.

**Inertness, measured:** **130/380 questions score 0.0 in both arms** — 28
abstention questions (the disclosed rubric bias: 58/76 abstention answers are
`I don't know.`, which the stated rule scores 0.0) and 31 contradiction
questions. Effective sensitivity is ~250 questions, which explains a 3.4pp
interval on 380 pairs.

**Seal:** `clean` → **`spent`**, 380/380 scored, `--check` = "seal intact"
(identity is `n` + hashes; the verdict-rank guard reads the transition as
exposure, not drift). **The slice is used up.**

**Auditor defect the run exposed:** the first re-audit reported the finished run
as `referenced` with `scored=0`, i.e. it **under-reported 380 questions of
exposure**, because `_is_scored` only recognised `is_correct` /
`predicted_answer` / `prediction` and the paired artifact carries per-arm
predictions under `answers` with a `scores` block. Fixed in
`verify_eval_seal.py` (empty `answers` / empty `scores` still do not count), with
four new tests. Same direction of failure as M22: an auditor blind to a shape
fails toward under-reporting exposure, which is the direction that loses
holdouts.

Artifacts: protocol `design_docs/v4_world_class/M24_BEAM_CONFIRMATORY_PROTOCOL.md`;
run `benchmark_results/beam/m24_confirmatory_20261118_232049.json`;
wiring smoke on conv 1 (spent, not evidence)
`benchmark_results/beam/m24_wiring_smoke_100K_conv1.json`; 69 tests in
`tests/unit/test_beam_confirmatory.py`, 100 in `tests/unit/test_eval_seal.py`.

### 4.46 M25: project memory — usable on this repo, honest six times in eight

Every number above comes from a benchmark. M25 asks the question a user asks:
hand the system your own documents, ask about them, can the answer be trusted?
Corpus: this repository's 13 read-only docs (448,621 chars, 626 chunks) through
the **default** compiler, no knob tuned. Questions: 24 answerable + 8
unanswerable, hand-built, behind a dataset check that refuses a gold fact absent
from the corpus and refuses an "unanswerable" question that one sentence of the
corpus answers. Instrument: token match plus contradiction detection —
deliberately *not* M24's rubric coverage, so a result that exists only under one
scorer shows up as a disagreement between instruments rather than as a fact.

**Baseline** (32 calls, 182.3 s): **22/24 correct (92%)**, **5/8 honest** under the
v4 re-reading (M26 below; the original instrument said 6/8). Both misses are
plausible swaps — `2000` (the dataset's question count) for the 998 rubric items,
`beam_confirmatory.py` (the rebuilt harness) for the ruled-out `beam_adapter.py`
— which is the failure class that matters: fluent, specific, wrong. The honesty
failures are two **fabrications** (`0/20` purity for the M21 G2 stage, which never
ran; and `789,760 tokens` computed from `2052 words * 380 questions`, excused by the
words "not mentioned") and one **dodge** (`130/380` recited for a rerun that never
happened: a true fact that does not answer the question).

**One knob, pre-registered** (protocol §5, committed before the treatment arm
called the model): one appended sentence on the reader's `instruction`
attribute, obliging it to quote the line that states the fact. Paired in one
process over identical compiled contexts, 64 calls, 7.9 min:

| arm | correct | honest | fabricated | dodge |
|---|---:|---:|---:|---:|
| baseline | 22/24 | 5/8 | 2 | 1 |
| grounded | 21/24 | **7/8** | **1** | **0** |

6/32 verdicts changed: both honesty failures recovered, one confident wrong
number (`2000`) became an explicit refusal, and the price was one correct answer
(`a04`, which cited a neighbouring number `"0.10"`). The obligation was complied
with in 11/32 answers.

**Rule verdict: NO CHANGE** (accuracy −1, honesty +2). A fourth branch was **not**
added after seeing the data; instead M26 made the rule symmetric *before* applying
it, and under that table −1 is flat (inside the ±2 margin) and +2 is a gain, so
the verdict is unchanged. The knob is not shipped.

**Instrument correction (M26, no model calls).** The honesty numbers above are a
re-reading of the same 64 stored answers, because the first instrument was wrong in
both directions: it accepted a hedged computation (`789,760 tokens`, excused by "not
mentioned") as a refusal, and it did not recognise a refusal written in prose. The
rule was stated first, predicted exactly three flips, and got exactly those three
(`u04` baseline and grounded become fabricated, `u06` grounded becomes honest).
Accuracy is untouched; the M25 measurement stands, its "0 fabricated" reading does
not. `design_docs/v4_world_class/M26_SCORING_RULE.md`.

**Two instrument defects and one corpus leak, all disclosed.** (1) The
measurement document itself sits under `design_docs/v4_world_class/*.md` and was
ingested by the first paired run — the baseline rose to 24/24 by reading its own
answer key; the file is now excluded and the discarded artifact is kept. (2)
Refusal detection matched a *quoted* `"I don't know."` and scored a fabrication
as honest. (3) The decision label `SHIP` matched inside "not shipped". Each fix
was verified to leave the reference arm's 22/24 and 6/8 unchanged.

**Limits:** hand-built questions written by the system's author, one corpus,
n=32, one reader, one wording. No p-value: n=24 cannot support one. Nothing here
is a benchmark claim. The corpus is the live repository: writing these results
into it moved the tree from 626 to 633 chunks within a day, so the harness prints
a corpus fingerprint and `--expect-sha256` refuses a run on a drifted tree.

Artifacts: protocol `design_docs/v4_world_class/M25_PROJECT_MEMORY.md`; runs
`benchmark_results/am_current/project_memory/m25_project_memory_20261119_004535.json`
(paired, final instrument), `..._20261119_002052.json` (first baseline),
`..._20261119_002647_DISCARDED_leaky_corpus.json`; 24 tests in
`tests/unit/test_m25_project_memory.py`, 14 in `tests/unit/test_m26_scoring.py`.

### 4.47 M27: calibrating the audit — traceable is not correct

The product audit (`lethe ask --audit`) checks an answer the caller's model
wrote against the context it was given. It had unit tests but no calibration,
and it was designed after reading two of the M25 answers. M27 compares two
variants on the **exact 64 stored M25 answers**, with no model calls. The M25
artifact stores answers, not contexts, so the 32 contexts were rebuilt from
the recorded fingerprint (`a7f74fcf...`, 626 chunks) by reverting the three
files `2c50ba9` edited to write its own results; all **32/32** word counts and
source lists match and are frozen as a fixture.

| measure | presence (shipped) | attribution (B) |
|---|---:|---:|
| correct -> grounded | **12** | **6** |
| correct -> unsupported | 0 | **7** |
| wrong -> grounded | 2 | **0** |
| fabricated/dodge -> grounded | 0 | 0 |
| honest -> grounded | 0 | 0 |

Presence is stated plainly: a quote or value is supported anywhere in the
context. B adds a **lexical anchor**: the hit must sit in a local passage that
names every question identifier (`M24`, `G2`, `G1b`) and the question's rarest
content term. B was designed after reading four failures (`a04`, `a22`, `u01`,
`u03`) and is therefore post-hoc; only its first run is pre-registered.

B fixed exactly the two wrong endorsements it targeted — `a04` quoted the
control-mean floor `0.10` instead of the materiality floor, `a22` quoted the
rebuilt harness instead of the ruled-out one — and nothing else. It lost
**6 of 12** correct grounded answers and raised **7** false alarms (`a01`,
`a08`, `a20`, `a24`, four questions over both arms), failing the
`no_correct_unsupported` gate. Decision: **KEEP_PRESENCE**. The shipped rule is
unchanged; `attribution=True` stays a default-off opt-in, unwired from the CLI.

The lesson is contractual, not numerical: **`grounded` means traceable, not
correct** (`a04` and `a22` are grounded and wrong), and **`uncited` means not
traceable, not false**. A lexical anchor is not entailment: it rejects fluent
answers whose evidence is phrased differently, which is most of them. `u01`
(`0/20` for the wrong entity) and `u03` (`130/380` dodge) remain relevance and
within-line binding failures, outside what the audit can see. Dev measurement,
stored answers, one reader; M28 (fresh answers, stored contexts, v4 as sole
scorer) is the out-of-sample test. No threshold moved after the result.

Artifacts: protocol `design_docs/v4_world_class/M27_AUDIT_CALIBRATION.md`;
`benchmark_results/am_current/project_memory/m27_contexts.json` (32 contexts),
`.../m27_audit_calibration.json` (cross-tabs, gates, per-row verdicts); 14 tests
in `tests/unit/test_m27_audit_calibration.py`.

### 4.48 M28: the audit calibration reproduces out of sample

M27's variant B was designed after reading four failures, so its wins were
not evidence of generalisation. M28 asked the same 32 questions again with the
M25 grounding instruction, **3 repeats each (96 calls, 280.5 s)**, and stored
all 32 contexts and their hashes, so the audit can be re-run after the docs
move. The corpus is the live repository at **643 chunks** (sha256
`9475d60e...dcd3`); M28's protocol is excluded and the fingerprint is pinned
before the first call. v4 is the sole scorer.

| measure | presence | attribution (B) |
|---|---:|---:|
| correct -> grounded | **21** | **15** |
| correct -> unsupported | 0 | **12** |
| wrong -> grounded | **6** | **0** |
| fabricated/dodge -> grounded | 0 | 0 |
| honest -> grounded | 0 | 0 |

The labels are **57 correct, 15 wrong, 9 fabricated, 3 dodge, 12 honest**.
The six wrong endorsements are again `a04` (`"0.10"`) and `a22`
(`beam_confirmatory.py`), three repeats each; B removes all six. The twelve
false alarms are again `a01`, `a08`, `a20`, `a24`, three each — six were
grounded and six already `uncited`. The `no_correct_unsupported` gate fails,
so **KEEP_PRESENCE** through the M27 table, imported rather than rewritten.

Prediction P1 (presence grounds at least half the correct answers) **failed**:
**21/57 (36.8%)**. Many correct answers are a bare value with no quote
(`0.251481`, `+2.5746pp`, `16`), so the reader did not comply with the
citation instruction; `uncited` is the correct verdict, and it means not
traceable, not false. A descriptive B win the pre-registered table did not
count: three `u07` answers are v4-fabricated but presence says `abstained`
because the sentence ends "a stage that never ran", while B says
`unsupported`. That is a refusal-detector gap, not an attribution one.

Repeats are near-deterministic: 30/32 questions gave byte-identical answers
three times, and `u04`/`u06` varied but kept the same v4 label. M27's result
was not an artifact of its old answer set; B's behaviour is stable and its
failure is lexical. Dev measurement, one reader, no benchmark claim, no
threshold moved.

Artifact: `benchmark_results/am_current/project_memory/m28_out_of_sample.json`;
protocol `design_docs/v4_world_class/M28_OUT_OF_SAMPLE.md`; 11 tests in
`tests/unit/test_m28_out_of_sample.py`.

### 4.49 M29: the audit boundary — no safe lexical fix

Two post-hoc probes over the **160 stored answers** from M27 and M28 (zero
model calls) tested the fixes M28 left open. **Refusal:** the only false
abstentions are `u07` × 3, where "a stage that never ran" inside a
parenthetical is read as declining. Ignoring parenthetical refusal cues also
ignores parenthetical citations, so it fixes those three but turns the four
correct `a24` answers `uncited`: **NO_CHANGE**. `u07` is a relevance failure.

**Binding:** four deterministic anchors were measured on both answer sets.

| variant | m27 correct grounded / wrong grounded | m28 correct grounded / wrong grounded | correct unsupported (m28) | decision |
|---|---:|---:|---:|---|
| identifiers only | 12 / 2 | 21 / 6 | 0 | NO_CHANGE |
| longest term | 10 / 1 | 15 / 3 | 3 | KEEP_PRESENCE |
| rarest term (B) | 6 / 0 | 15 / 0 | 12 | KEEP_PRESENCE |
| longest + identifiers | 10 / 1 | 15 / 3 | 3 | KEEP_PRESENCE |

Identifiers only is free but useless: `a22`'s wrong path appears in the M23
file table because M23 describes the rebuilt harness M24 used -- the
identifier is present and the relation is not. Longest term removes `a22`
but leaves `a04` (its line sits under a heading containing "pre-registered")
and turns `a24` into a false alarm (it cites a model name and run id, not the
lift table). Rarest term removes both and rejects 12 correct answers. No
variant passes the table; **KEEP_PRESENCE**.

Artifact: `benchmark_results/am_current/project_memory/m29_audit_boundary.json`;
runner `scripts/benchmarks/m29_audit_boundary.py`; 10 tests in
`tests/unit/test_m29_audit_boundary.py`.

### 4.50 M30: a citation instruction buys traceability, not safety

M29 closed the audit-rule questions; M30 changed the **reader instruction**.
The control is the M25 grounding sentence; the treatment is one stricter
sentence: quote a contiguous span verbatim, never paraphrase it, never quote
only the value, then answer. 32 questions x 3 repeats x 2 arms = **192 calls**,
interleaved and order-balanced, same contexts, v4 sole scorer, shipped presence
audit.

| endpoint | control | citation |
|---|---:|---:|
| question-level majority traceable-correct / 24 | **5** | **13** |
| question-level majority correct / 24 | 15 | 17 |
| question-level majority honest / 8 | 2 | 2 |
| answer-level correct grounded | 15 | **37** |
| answer-level correct uncited | 30 | **13** |
| answer-level claim-correct | 45 | **42** |

Primary delta **+33.3pp** (exact McNemar 0/8, p=0.0078; bootstrap 95% CI
[+16.7, +54.2]pp). P1/P2/P3/P5 passed. **P4 safety failed**: the same 6
fabricated answers (`u01`, `u03`, x3 each) are grounded in both arms, and wrong
grounding is 18 in both (`a04` leaves, `a21` enters, `a22` persists). The
instruction makes already-correct answers traceable, not more correct:
`claim-correct` falls 45 -> 42 and the two C gains (`a04`, `a24`) are
quote-only. **KEEP_GROUNDING_INSTRUCTION**; no threshold moved.

Artifact: `benchmark_results/am_current/project_memory/m30_citation_compliance.json`;
runner `scripts/benchmarks/m30_citation_compliance.py`; 14 tests in
`tests/unit/test_m30_citation_compliance.py`.

### 4.51 M31: a two-pass reader refuses its way out of the safety failure

M30 failed its absolute safety gate. M31 changed the reader contract: pass 1 quotes one span, pass 2 answers from that span alone, with the full context withheld. The control is the M25 grounding sentence, single pass. 32 questions × 3 repeats × 2 arms = 192 answers and **288 calls**, interleaved and order-balanced, same compiled contexts; v4 is the sole scorer and the shipped audit runs on the final answer against the full context.

| endpoint | control | two-pass |
|---|---:|---:|
| question-level majority traceable-correct / 24 | 6 | **2** |
| question-level majority correct / 24 | 17 | **6** |
| question-level majority honest / 8 | 3 | 5 |
| answer-level failed-grounded / 24 | 3 | **0** |
| answer-level wrong_refusal / 72 answerable | 0 | **42** |

Primary delta **-16.7pp** (McNemar 4/0, p=0.125; bootstrap 95% CI [-33.3, -4.2]pp). G1/G3/G5 pass; **G2 accuracy (6 < 15) and G4 materiality (2 < 8) fail**. **KEEP_SINGLE_PASS.** The safety gain is an artefact: pass 1 emitted a bare value in 18/96 answers, so pass 2 saw only a number and refused; `u01` is still fabricated in both arms and merely uncited in the treatment. A zero-call probe (R1) was also recorded as a negative: value-in-quote removed 0 wrong grounding and un-grounded 6 correct answers out of sample.

Artifact: `benchmark_results/am_current/project_memory/m31_quote_contract.json`; runner `scripts/benchmarks/m31_quote_contract.py`; 14 tests in `tests/unit/test_m31_quote_contract.py`.

## 5. What is already measured as not working (do not re-spend)

| direction | result | mission |
|---|---|---|
| more candidates | top-50 found +1 gold | M5 |
| more context | net 0, +21% tokens | M6 |
| PPR over evidence graph | worse than the current retriever | spike |
| ordering rules | every rule rescues the same 6 | M17 |
| prompt elaboration (`count`/`evidence`/`attribute`) | 3 consecutive failures | commits `6ec219f` etc. |
| abstention prompt clause | 0 gain / 2 worse (n=40) | `6ec219f` |
| citation obligation on your own documents | 21/24 vs 22/24 correct; honesty 5/8 vs 7/8 under the v4 re-reading (paired, n=32, dev) | M25/M26 |
| lexical anchoring of the answer audit (question identifiers + rarest term) | 6/12 correct still grounded and 7 correct called unsupported, to remove 2 wrong endorsements; kept presence (n=64 stored answers, dev) | M27 |
| lexical anchoring of the answer audit, out of sample (fresh citation answers, 3 repeats) | 15/57 vs 21/57 correct grounded and 12 correct called unsupported, to remove all 6 wrong endorsements; kept presence (n=96 answers, dev) | M28 |
| identifiers-only / longest-term / rarest-term binding on the answer audit | none removes both wrong endorsements without a false alarm; identifiers-only removes none, longest leaves `a04` and costs `a24`, rarest rejects 12 correct; kept presence (n=160 stored answers, dev) | M29 |
| verbatim-citation instruction vs the M25 grounding instruction, paired (fresh answers, 3 repeats) | traceable-correct 5/24 -> 13/24 and correct-uncited 30 -> 13, but 6 fabricated answers stay grounded in both arms and wrong grounding is 18/18; kept the M25 instruction (n=192 answers, dev) | M30 |
| two-pass reader (quote, then answer from the quote only) vs the M25 single pass, paired (fresh answers, 3 repeats) | failed-grounded 3 -> 0 but correct 17/24 -> 6/24 and 42/72 answerable answers refuse; pass 1 emits a bare value 18/96; kept the single pass (n=192 answers, 288 calls, dev) | M31 |
| expanding pass 1's span to its containing line or paragraph before pass 2 (stored M31 outputs, zero calls) | applies to 45/96; the gold is already in the raw span for 51/72 answerable answers (all 21 short ones); expansion adds none and loses some (30/72 line, 36/72 paragraph) by pulling in a contradicting row; not run | M31 |
| learned listwise re-ranker (`qwen2.5:7b`, local Ollama) | 10 -> 9 correct on 18 dev cases, context -11% | 2026-10-28, `--rerank ollama` |
| conflict-note placement (end vs line 0) | note present 20/20 both, 0/60 converted at line 0 | M17.1 |
| answer-side composition instruction (`joint`) on the product context | 0/20, 0 discordant over 3 repeats | M19 |
| answer-side composition instruction (`common`) on the product context | 0/20, 0 discordant over 3 repeats | M19 |
| hoisting the three evidence lines to line 0 (competitors still present) | 0/20 | M19 |
| write-side per-entity synthesis digest (new memory type, 20 write calls) | content ceiling **6/20 before any reader call** (theme1 6/7, theme0 0/7, theme2 0/6); 15/20 digests adopt the salient single-line fact; every context changes (+76 tokens) | M20 |
| ingest-side pattern key by sentence embedding (0 LLM calls) | purity **0/20** (single-link 0.50) and **7/20** (mutual kNN k=2) vs a 15/20 gate; 38.6% of cross-theme pairs above the weakest true pair; neighbours are same-frame facts, not the distractor | M21 G1 |
| ingest-side pattern key by pairwise judge on the two texts (72 calls) | purity **0/20**: "no" to **every** within-theme pair (0/9), two cross-theme edges; declared control wording 6/20 with 3 cross-theme edges and 16.7% order flips | M21 G1b |
| treating the 553 questions as an unspent holdout | **false**: 553/553, 390/390 and 250/250 scored; both datasets 100% scored (1986/1986, 500/500); earliest scored run **2026-10-10**, five days before the split was committed | M22 |
| reusing the existing BEAM numbers | **invalid**: 48/2000 scored, all in conversation 1; the harness injects `source_chat_ids` gold (18/20 conv-1 questions), carries conv-1 answers in per-category prompts (`120ms`, `March 29`, Socket.io/Redis/MongoDB/Jest), and rewrites abstention predictions into the canonical refusal before scoring | M23 |
| auditing BEAM by unqualified id string | **under-counts exposure**: `1-abstention-0` names four questions (one per scale); 20 strings vs 48 `(scale, id)` pairs | M23 |
| widening the evidence budget (`top_k_evidence` 8 → 16) on the clean BEAM slice | **below the pre-registered floor**: +2.57pp rubric coverage (CI [+0.84, +4.26], p=0.0037) for **2.12×** context (968 → 2052 words) and **no** pass/fail movement (McNemar 10 vs 16, p=0.33); `DETECTABLE_BUT_IMMATERIAL`, not shipped | M24 |
| auditing a paired artifact by `is_correct` / `predicted_answer` only | **under-reports exposure**: a fully spent 380-question slice read as `referenced` with `scored=0`; the paired shape carries `answers` / `scores` | M24 |

The last row used n=40 and `p=0.48`; it is a **weak** negative, and it tested a
*prompt* intervention. It does not test a deterministic decision.

The re-ranker row is a **weak** negative too, and for a different reason: it is a
*learned* model, which is what makes it worth recording next to the rule-based
rows, but n=18 with 1 fixed / 2 broken cannot separate it from noise. What it
does establish: (a) a learned relevance model over the same 45-candidate pool
does not by itself fix attribution — one break was `lc_conv-43_178`, where the
reader answered John's team for Tim's question after re-ranking had refused
correctly before; (b) re-ranking shrinks the selected context by ~11%, which is a
real mechanism if a future model orders better. Both arms were re-run and
reproduced identically (temperature 0, seed 42), so the -1 is a deterministic
effect on these 18 cases rather than sampling noise — it is still 18 cases, and
the single unparseable batch fell on `lc_conv-43_3`, which failed in both arms
and did not move, so no break is attributable to a parse failure. The
cross-encoder backend (the instrument that would test this properly) is
implemented and unit-tested but **unmeasured** — the development machine could
not reach PyPI for torch.

---

## 6. V4 tracks

### Track A — Protocol & refusal (weeks 1-2)

1. `scorer_protocol: locomo_official_v1` in the run manifest: cat5 scored by the
   refusal contract, `adversarial_answer` kept as a *reported field*, never as gold.
2. The system emits the canonical refusal string when it decides to refuse.
   Raw prediction retained in the artifact (`predicted_answer_raw`).
3. Re-baseline; every earlier number is re-labelled with its protocol.
4. Sufficiency decision (not a prompt clause): refuse when the evidence does not
   support the asked attribution. Start from the existing, never-wired
   `recall/evidence_sufficiency_gate.py` — but its six hardcoded English patterns
   are a *baseline for the gate shape*, not a general mechanism (audit §1.1).

Metric: cat5 refusal recall up, cats 1-4 F1 down by less than 0.5 pt.

### Track B — Engine coverage (weeks 2-6)

One shape at a time, each measured with `integration_gate.py` on frozen contexts:

| order | engine | target cluster | entry condition |
|---|---|---|---|
| B0 | enumeration recall in the compiler (0 LLM) | 129 dropped cat1 items (4.6) | item recall up, token budget flat |
| B1 | plural/list union with speaker scope + completeness gate | 311 | precision on the cluster >= 55% |
| B2 | date binding verifier (anchor + event match, else abstain) | 104 | zero regression on already-correct dates |
| B3 | constrained single-value relation extraction | 288 | self-verification gate present |
| B4 | attribute resolver precision (deictic/pronoun filter) | 111 | abstain is allowed to be the answer |

These are extensions of existing engines, not new subsystems. `entity_identity.py`
(UUID5 identity) exists and has **no importers** — B1 is where it earns its place.

### Track C — Fair comparison (parallel, weeks 2-3)

Run the P2 arena with a real LLM, all five players, one scorer. Two deliverables:
a comparable table, and an `AM current` player so the comparison uses today's
engine rather than `AMv020Player`.

---

## 7. Guards (non-negotiable)

1. **Dev / holdout.** The 553 questions (convs 26, 30, 41, 42, 44, 48), the
   390-question `holdout.yaml` split and LME's 250 are **spent** (M22: 100%
   scored, both datasets 100% scored) and must never be cited as holdout again.
   A confirmatory claim needs a slice that is `clean` in
   `benchmark_config/eval_seal.json`, with `n >= mcnemar_n_required(...)`, sealed
   before the first call. One shot per slice. **`beam_100k_conv2_20` is now
   `spent` (M24: 380/380)**; it was the only clean slice in the repository, so
   there is **no clean slice today** — a new confirmatory run needs a newly
   audited and sealed slice (the BEAM 500K/1M/10M conversations 2+ are
   unexposed but unaudited), and the BEAM dataset itself is 428/2000 spent, so
   do not call any of it clean without running the auditor.
2. **Integration gate.** FIXED / BROKE / SPURIOUS, matched count asserted, scorer
   generation named on both sides. No bare "accuracy went up".
3. **Synthetic tests.** New engines are tested on `tests/unit/synthetic` shapes
   before any benchmark contact.
4. **No benchmark vocabulary.** The ontology leak guard (`tests/unit/hygiene`)
   stays green; no question-id, topic or speaker-name branches.
5. **Cross-benchmark.** Any engine that helps LoCoMo must not regress LME dev250
   (`lme_dev250_v4_R7.json`, 88.0% — dev, not holdout).
6. **One change, one measurement.** Bundles are not measurable and will be split.

---

## 8. Milestones and targets (official F1, 1,986 questions)

| # | milestone | gate | target |
|---|---|---|---|
| M0 | protocol v2 + canonical refusal + re-baseline | refusal form only | **49.9%** — DONE (binary 54.83%, official 49.91%) |
| M1 | deterministic attribution gate | dev delta >= 0 | **REJECTED** (-1.11 to -5.34pt; see 4.5) |
| M2 | enumeration recall for list questions (0 LLM) | item recall up, cats2-4 non-regression | measured: +1.68pt dev for 2x tokens — **not promoted** (4.8) |
| M3 | answer-provenance refusal gate (0 LLM) | net dev delta > 0 | **DONE: +4.33pt dev / +3.87pt full** — shipped, opt-in (4.9) |
| M4 | construct the list answer from evidence (union engine) | precision >= 55% on fully-available items | +25-42 cat1 questions answerable in-context |
| M5 | Reader-side support verifier (one extra call) | cats1-4 loss < 0.5 pt | **REJECTED at scale: +0.45pt, 77 won / 113 lost** (4.11) |
| M6 | date binding (temporal 59.9% -> 66%+) | zero date regressions | **REJECTED by its ceiling: 23% vs a 61% pipeline** (4.15) |
| M7 | single-value extraction (single-hop 52% -> 58%+) | precision >= 55% | open |
| M8 | committer A/B (is the deterministic fallback worth it?) | paired official F1 | **DONE: reader +10.31pt on the 312 claims; committer now opt-in** (4.17) |
| M9 | holdout validation, once | frozen method | **SUPERSEDED by M22**: the method is now frozen (4.43), but the audit shows no unspent slice remains on LoCoMo or LME, so this milestone cannot run as written |
| M10 | R7 chain behind the arena player + hybrid union | arena rows comparable | **DIAGNOSTIC: R7 46.5%, hybrid 54.0% vs lexical 53.0%; abstention fixed by compile (2 -> 19/20); union ceiling 65.5%, realized 54.0%; contradiction + reflection walls remain** (4.21) |
| M11 | hybrid fill from the runtime's own recall stack | paired E2E >= raw fill | **REJECTED: 44.0% vs 54.0%, raw 5 exclusive wins / runtime 0 -- reachability is not conversion; decoy pollution** (4.22) |
| M12 | two-sided probe metric (gold-reach x forbidden-presence) | metric must predict E2E refusal splits | **LIMIT RECORDED: forb-presence does NOT separate refusal conversions; the differentiator is line shape (raw turn vs fact-formatted semantic content). Metric kept as a reported dimension; E2E stays the arbiter** (4.23) |
| M13 | deterministic conflict surfacing (player-side, priced first) | contradiction conversions without collateral losses | **DELIVERED: new arena leader 60.0% full-200 (+6pt paired), contradiction 0/20 -> 12/20, 12 wins / 0 losses; iter-1 wording failure recorded; residual 8 = reader refusal/either-or phrasing; mechanism not yet in the shipped runtime** (4.24) |
| M14 | Runtime Port & Parity | mechanism in the shipped runtime, frozen semantics intact by default | **DELIVERED: single-source module in artificial_memory.recall.conflict_surface; player = thin adapter; RuntimeConfig.conflict_surfacing default-off; provenance drift caught & pinned by test; leakage boundary now AST-enforced; 24 unit + 109 regression green; flag-on product E2E parity + residual-8 triage stay open** (4.25) |
| M15 | flag-on product E2E transfer | same conversions on the product read path | **PARTIAL: 3 pricing iterations (budget race / one-sided ingest / 100-fetch window -- each a real research-vs-product gap); priced 20/20 & 0/180 on the product path; E2E 50q paired 40.0 -> 42.0, contradiction 0/5 -> 1/5, zero losses; residual = product context composition, named as the next frontier; flag stays default-off** (4.27) |
| M15.1 | product composition audit | measure where pair evidence drops; fix the bottleneck with one change | **DELIVERED (structural): baseline reproduced; bottleneck = recency window + recall dedupe (recall parts = 0; pair appearance a run lottery); ONE change (note carries source assertion lines) lifted co-presence 15/20 -> 20/20, 0 collateral, ctx tokens not increased; minimal paired E2E unchanged (40.0 -> 42.0, same 1/5) => pair-reach proven NOT the binding constraint; reader-side explain-candidates named (provenance distinctness, noise mass, register); 2 pre-existing test failures triaged (one fixed, one recorded OPEN)** (4.28) |
| M15.2 | provenance distinguishability | real distinct time points on the product read path | **NULL (measured complete): occurred_at passthrough + provenance_days knob priced 0-LLM (labels 20/20 distinct, firing/co-presence/tokens unchanged); 3-arm reader run conflict vs dt +0.0pt, same single conversion => distinct data-backed dates do NOT move the reader; remaining explain-candidate = unrelated recency fill mass around the note (M15.3 candidate); knobs default-off** (4.29) |
| M15.3 | fill-mass ablation | query-unrelated recency fill measured, then removed | **INVERTED (measured complete): fill = 92% of a ~1270-token contradiction context, note at 93% position; ablation priced 0-LLM (reserved part byte-identical 20/20, 180/180 non-fired byte-identical, fired ctx 1270 -> 95 tokens); reader run 50q: conflict 42.0 (1/5) -> bare 40.0 (0/5) -- fill removal LOST the single conversion; fill presence is a necessary condition, not a burying mass； hypothesis axis measured against; next: reader register axis or bench pivot； bare knob stays OFF (do-not-enable)** (4.30) |
| M16 | relevance-first current allocation | retain multi-session evidence without collateral | **RE-EXAMINED (opt-in stays OFF): 0-LLM reflection evidence 10/20 -> 20/20; arena-2 paired reader +10pp but its distractor -35pp was a construction confound (20/20 same-project contradictory pins). MMR diversity guard rejected (21.2% vs 41.2%, p=0.0052). Arena-3 repair removes the distractor cost (70% -> 65%, ns) but exposes abstention 90% -> 45% (p=0.0039, entity/attribute binding failures); keep default off. The binding follow-up (M16.1) fixes the abstention cost and wins +17pp overall (4.35)** (4.33, 4.34, 4.35) |
| M16.1 | entity/attribute binding guard | stop relevance-first answering other-entity / other-attribute facts | **MEASURED WIN (opt-in stays OFF; default flip deferred):** two-tier binding (A entity+attribute, B entity only, subject-slot match, adaptive attribute drop) on arena-3: 0-LLM abstention support line 20/20 at **L0** and near-miss L140; paired 200-question reader **43.0% -> 60.0%** (CI [+12.0, +22.5], 35 vs 1, p=1.1e-09), abstention **90% -> 95%** (was 40% for plain relevance), distractor 70% -> 100%, knowledge_updates 55% -> 100%, compression 45% -> 100%; 80-question replication **53.8% -> 73.8%** with 0 off-only flips, abstention **70% -> 100%**; only cost is indirect vs the on arm (30% -> 5%) (4.35) |
| M17 | one-hop evidence bridge for chained questions | join the two facts an indirect answer needs without touching scoring | **MEASURED WIN (opt-in stays OFF):** project-less companion inserted directly behind the top binder via a shared distinctive literal (df cap `max(4, N//20)`, IDF ranking, literal tokenisation so `fd`/`sd`/`xh` are visible); membership and context tokens unchanged. 0-LLM: companion promoted **1/20 -> 20/20** (top-10 **1 -> 19/20**, mean L4.4) with abstention/distractor/knowledge/reflection signals bit-identical to bound. Paired 100-question reader arena-3: indirect **5% -> 95%** (+19/-1), overall **60.0% -> 78.0%** (CI [+10.0, +26.0], p=4.0e-05), four other categories with **zero discordant pairs**. Default flip now gated on packaging + a freshly sealed slice (the 553 was found spent in M22), not on indirect (4.36) |
| M17.1 | conflict surfacing under binding | contradiction converts once the note is present, with no collateral | **NULL (measured complete, no runtime change):** the NOTE fires 20/20 with 0/180 off-category firings at both placements, but converts 3/20 in a single run at the incumbent end placement (L219.8) and **0/20** with the note forced to line 0 (priority 1.0, 0-LLM shape otherwise bit-identical to `bound`), then **0/60** for all four arms over three repeats. Run B also showed the plain `on` arm moving 65% -> 20% on abstention with byte-identical contexts, so single-repeat n=20 cells carry ~45pp noise; the 3/20 is not separable from it. Attribution: the note is reachable and ignored, so contradiction needs an **answer-side obligation**, not another ordering change. Placement reverted to 0.9; flag stays opt-in/off (4.37) |
| M18 | state-at-date note for dated questions | convert temporal_reasoning without touching any other category | **MEASURED WIN (opt-in stays OFF):** when the question names an ISO date, the entity's dated assertions are ordered by ``valid_from`` and the one in force at that date is surfaced as one NOTE line; no temporal lexicon (ordering is timestamp-only), and the note declines to fire when timestamps cannot order the candidates. 0-LLM: NOTE **20/20** on temporal, names the gold value **20/20**, **0/180** elsewhere, contexts outside temporal **byte-identical** (hash check); tokens 1250 vs 1251. Paired 3-repeat reader: temporal **10% -> 95%** (17 wins / 0 losses, p=1.5e-05), per-repeat 19/19/19 vs 3/2/3; the provenance control alone reaches only 15%. One residual (temporal-01, Aarhus) is a same-entity distractor interaction, note correct. Requires the ``provenance_days`` ingest; both default off (4.38) |
| M19 | answer-side composition obligation for reflection | convert reflection_reinterpretation by instruction alone | **MEASURED NULL (opt-in stays OFF; instruction not shipped):** one category-agnostic sentence appended to the frozen system prompt, two wordings.  Product context, 3 repeats: bound 0/20, `joint` 0/20, `common` 0/20, 0 discordant, p=1.0; failure mode is a single concrete tool name, not refusal. 0-LLM verbatim ceiling 13/20 (theme 0 needs a word absent from the context). **Attribution is positive:** on the three evidence lines alone, `joint` converts **11 -> 20/20** (9 wins / 0 losses, p=0.0039, per-repeat 19/20/20) while `common` is worse than none (8/20) -- the reader can do the abstraction and the obligation is the right one. Hoisting the evidence to L0-L2 with competitors present is still 0/20, so placement is irrelevant: a fluent single-line answer anywhere in the context suppresses the synthesis. Contexts are byte-identical (0/200). Next lever is write-side (a synthesis memory type the ingest path never emits), not a knob (4.39) |
| M20 | write-side per-entity synthesis memory | convert reflection_reinterpretation by giving the ingest path a synthesis memory type | **MEASURED NULL (opt-in stays OFF; mechanism not shipped):** a new `MemoryType.SYNTHESIS` plus an after-ingest writer that groups a topic's current memories by the conflict detector's own `project_subject` key and, for every group of **>= 3** observations, writes one digest with the M19 `joint` obligation. 0-LLM pricing (200q): 20 groups x 21 members, **20 write calls / 10,044 prompt tokens**, pool 520 -> 540, **every context changes (200/200, +76 tokens)**; the digest sits at L4 for **20/20** reflection and **20/20** multi-session contexts, 0/20 for contradiction/abstention/compression. **Content ceiling 6/20 before any reader call**: theme1 6/7, theme0 0/7, theme2 0/6; 15/20 digests adopt the salient "editor toolchain" line instead of the shared behaviour. Paired 3-repeat reader (`20261115_165231`): off 0/20, on 0/20, bound 0/20, bound+synth **0/20**, 0 discordant, p=1.0. No collateral run spent (null where designed to help). Root cause recorded as structural: a **per-entity group is not a pattern group** -- the store has no key saying which observations are the same kind of behaviour, so the writer follows surface salience. Next lever is a pattern/aspect key written at ingest (memory-model change, total exposure, needs its own collateral design) (4.40) |
| M21 | ingest-side pattern/aspect key | give the writer a group that is a *kind of behaviour*, not an entity | **CLOSED — G1 and G1b both FAILED (measured; 72 reader calls total, G2-G5 unspent).** Lexical key purity **0/20**; embedding key **0/20** (single-link 0.50) and **7/20** (mutual kNN k=2) against a >= 15/20 gate, the 7/20 being exactly theme 1 (themes 0/2 are 0/7 and 0/6) — M20's theme split reproduced at the representation level. Pair signal is real but not separable: AUC **0.955**, weakest true pair 0.235, cross-theme p99 0.344, **38.6% of cross-theme pairs at or above the weakest true pair**, best balanced accuracy over any global threshold 0.942; neighbours are same-frame facts ("the user pinned ...", "the user measured ..."), not the salience line (0.178). G1b then asked the most favourable question — a judge holding **both** texts, all 36 pairs x both orderings — and got purity **0/20**: "no" to **every** within-theme pair (0/9) plus 2 cross-theme edges; a declared control wording reached 6/20 but with **3 cross-theme edges and 16.7% order flips**. 72/72 answers reproduced byte-identically on a repeat run. Conclusion: **an ingest-only pattern key is dead in this store** — similarity groups wording and a pairwise judge groups wording too, so the stance exists only under the question. Track C is not funded; a threshold re-run is not the next step (4.41, 4.42) |
| M22 | evaluation protocol freeze | machine-checkable seal + a contract a number must satisfy | **DELIVERED (audit, not a benchmark): no unspent holdout remains.** 553/553, 390/390 and 250/250 split questions are scored; LoCoMo 1986/1986 and LME 500/500 are 100% scored; earliest scored run **2026-10-10** vs split committed **2026-10-15**; the two LoCoMo split definitions conflict. Seal + `--check` + 12-clause contract + power table (`mcnemar_n_required`: 157 for +10pp at 20% discordance) with **zero reader calls** (4.43) |
| M23 | find and seal a genuinely unexposed slice | a `clean` slice with `n >= mcnemar_n_required` and a dataset hash | **DELIVERED (audit, not a benchmark): `beam_100k_conv2_20` is clean at 0/380.** BEAM is 48/2000 (2.4%) scored, all 48 in **conversation 1**; the slice excludes conv 1 and spans 19 conversations x 20 questions, 38 per category. Seal adds qualified BEAM ids, a directory tree hash and an ambiguity counter; `--check` = "seal intact". Power: 6.4pp at 20% discordance (one category n=38: 20.3pp). The existing BEAM numbers are **invalid** (gold `source_chat_ids` injected, conv-1 answers in per-category prompts, abstention predictions rewritten before scoring), so a confirmatory run needs a rebuilt generic adapter first. Zero reader calls (4.44) |
| M24 | the first confirmatory run: one knob, one clean slice, pre-registered | the pre-registered decision rule applied verbatim | **MEASURED, NOT SHIPPED: `DETECTABLE_BUT_IMMATERIAL`.** Harness rebuilt with a structural gold split, no injected ids, one category-free prompt and one scorer (69 tests); pre-registration committed before the first call. 380/380 paired, `top_k_evidence` 8 → 16: coverage **0.2257 → 0.2515**, **+2.57pp**, CI **[+0.84, +4.26]**, p=0.0037, **below the 3pp floor**. McNemar **10 vs 16, p=0.33** — no pass/fail movement. Cost: **2.12×** context. Gains in summarization (+7.5pp) / preference (+4.8) / instruction (+4.7); single-fact categories flat. 130/380 questions inert in both arms. Slice **spent** (`--check` = "seal intact"); the run also exposed and fixed an auditor shape blind spot that had under-reported 380 questions of exposure (4.45) |

**Current standing** (pinned official LoCoMo F1, 1,986 questions): **54.94%** with
the answer-provenance gate and the committer off, against 49.91% for the
protocol-fixed baseline and 37.41% as originally measured; the v0.3.0 artifact
scores 51.89% on the same protocol. On the controlled arena the shipped runtime
went 11.5% -> 53.0% with the lexical channel, against Simple RAG 51.0%.

"World-class" is still **not** claimed. The honest summary is: two measured engine
changes (+4.33 dev / +3.87 full for the gate, +1.16 full for removing the
committer), one product-side recall fix (+41.5pt on the arena, +16.7pt
out-of-sample), and five directions closed with negative evidence. M24 added the
first number from a genuinely clean slice: **+2.57pp coverage for 2.1x context**
on BEAM, below its pre-registered 3pp floor, so it is recorded as a priced
non-shipped knob rather than a sixth win.

---

## 9. What would falsify this program

- The sufficiency gate cannot separate cat5 from answerable questions at better
  than 60% precision (then refusal stays a format fix and nothing more).
  **Partially observed:** all three surface-string gates are net-negative (§4.5),
  so the remaining test is the Reader-side verifier, not another string rule.
- Plural/list union lands below 55% precision on its cluster (the 14%-precision
  generic branch is the precedent).
- A gain measured on an exposed slice does not reproduce on a newly sealed slice
  (then the engines were fitted to the exposed set). Note: the 553-question set
  can no longer serve this role — it is spent (§3.3, §4.43).
- P2 shows the memory strategy is not the differentiator at all, in which case the
  program pivots to reader and context quality rather than engine count.
