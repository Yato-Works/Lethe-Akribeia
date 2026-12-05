"""Re-score the stored gate-note A/B/C answers with the fixed scorer.

Writes a compact artifact and prints the majority counts, the per-question
changes, and the paired discordant counts.  No reader call, no stored answer
mutated.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"C:\Users\smily\Lethe-Akribeia")
spec = importlib.util.spec_from_file_location(
    "eval_locomo_full", ROOT / "scripts/benchmarks/eval_locomo_full.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules["eval_locomo_full"] = mod
try:
    spec.loader.exec_module(mod)
except SystemExit:
    pass

ART = ROOT / "benchmark_results/audit_gate_note/20261203_000817_gate_note_fix_ab.json"
OUT = ROOT / "benchmark_results/audit_gate_note/20261205_gate_note_rescore_fixed_scorer.json"
d = json.loads(ART.read_text(encoding="utf-8"))
rows = d["rows"]


def majority(votes: list[bool]) -> bool | None:
    c = Counter(votes)
    top = c.most_common()
    if len(top) == 1 or top[0][1] > top[1][1]:
        return top[0][0]
    return None


def mcnemar_exact(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    # two-sided exact binomial
    from math import comb

    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2 * tail)


old = {arm: {} for arm in "ABC"}
new = {arm: {} for arm in "ABC"}
changed = []
per_repeat_changes = 0
for row in rows:
    qid = row["question_id"]
    per_arm_old = defaultdict(list)
    per_arm_new = defaultdict(list)
    for r in row["results"]:
        per_arm_old[r["arm"]].append(bool(r["correct"]))
        new_ok = bool(
            mod.score_question(
                r["pred"], {"category": row["category"], "answer": row["gold"]}
            )
        )
        per_arm_new[r["arm"]].append(new_ok)
        if bool(r["correct"]) != new_ok:
            per_repeat_changes += 1
    for arm in "ABC":
        old[arm][qid] = majority(per_arm_old[arm])
        new[arm][qid] = majority(per_arm_new[arm])
    if any(old[arm][qid] != new[arm][qid] for arm in "ABC"):
        changed.append(
            {
                "question_id": qid,
                "category": row["category"],
                "old": {arm: old[arm][qid] for arm in "ABC"},
                "new": {arm: new[arm][qid] for arm in "ABC"},
                "gold": row["gold"],
            }
        )


def counts(dct):
    return {arm: sum(1 for v in dct[arm].values() if v is True) for arm in "ABC"}


def discordant(x, y):
    a_only = sum(1 for q in x if x[q] is True and y[q] is not True)
    b_only = sum(1 for q in x if y[q] is True and x[q] is not True)
    return {
        "a_only": a_only,
        "b_only": b_only,
        "p_exact": round(mcnemar_exact(a_only, b_only), 5),
    }


result = {
    "label": "gate-note A/B/C re-scored with the fixed binary scorer",
    "source_artifact": str(ART.relative_to(ROOT)),
    "protocol": "design_docs/v4_world_class/GATE_NOTE_FIX_PROTOCOL.md",
    "scorer_fix_protocol": "design_docs/v4_world_class/SCORER_DEFECT_PROTOCOL.md",
    "population": len(rows),
    "per_repeat_verdict_changes": per_repeat_changes,
    "stored_majority_correct": d["majority_correct"],
    "old_majority_correct": counts(old),
    "new_majority_correct": counts(new),
    "changed_questions": changed,
    "paired_old": {
        "A_vs_B": discordant(old["A"], old["B"]),
        "A_vs_C": discordant(old["A"], old["C"]),
        "B_vs_C": discordant(old["B"], old["C"]),
    },
    "paired_new": {
        "A_vs_B": discordant(new["A"], new["B"]),
        "A_vs_C": discordant(new["A"], new["C"]),
        "B_vs_C": discordant(new["B"], new["C"]),
    },
}
OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({k: result[k] for k in (
    "stored_majority_correct", "old_majority_correct", "new_majority_correct",
    "per_repeat_verdict_changes", "paired_new")}, indent=2))
print("\nchanged questions:")
for c in changed:
    print(" ", c["question_id"], c["category"], c["old"], "->", c["new"], "|", c["gold"][:60])
print("\nwritten:", OUT)
