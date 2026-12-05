"""Re-score the broadened offset guard (F3) over stored runs and the gate-note rows.

Protocol: ``design_docs/v4_world_class/SCORER_OFFSET_BROAD_PROTOCOL.md``.
The old scorer is loaded from a git ref (the protocol commit), the new scorer
from the working tree.  Nothing is mutated; the artifact is the measurement.

Usage::

    python scripts/benchmarks/rescore_offset_broad.py --old-ref 5775147
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORER_REL = "scripts/benchmarks/eval_locomo_full.py"
SCORER_PATH = ROOT / SCORER_REL
GATE_NOTE = (
    ROOT / "benchmark_results" / "audit_gate_note"
    / "20261203_000817_gate_note_fix_ab.json"
)
OUT = (
    ROOT / "benchmark_results" / "scorer_audit"
    / "20261205_offset_broad_rescore.json"
)
OFFICIAL_SCORERS = (
    ROOT / "scripts" / "benchmarks" / "score_locomo_official.py",
    ROOT / "scripts" / "benchmarks" / "locomo_scorer.py",
)


def load_module(name: str, source: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__["__file__"] = str(SCORER_PATH)
    sys.modules[name] = mod
    try:
        exec(compile(source, str(SCORER_PATH), "exec"), mod.__dict__)
    except SystemExit:
        pass
    return mod


def norm(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def contains_anchor(pred_norm: str, anchor: str | None) -> bool:
    if not anchor:
        return False
    return re.search(rf"(?<!\d){re.escape(anchor)}(?!\d)", pred_norm) is not None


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
    from math import comb

    k = min(a_only, b_only)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def discordant(x: dict, y: dict) -> dict:
    a_only = sum(1 for q in x if x[q] is True and y[q] is not True)
    b_only = sum(1 for q in x if y[q] is True and x[q] is not True)
    return {
        "a_only": a_only,
        "b_only": b_only,
        "p_exact": round(mcnemar_exact(a_only, b_only), 5),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-ref", default="HEAD", help="git ref of the pre-F3 scorer")
    parser.add_argument("--json-out", default=str(OUT))
    args = parser.parse_args(argv)

    old_source = subprocess.check_output(
        ["git", "show", f"{args.old_ref}:{SCORER_REL}"],
        cwd=str(ROOT),
        text=True,
        encoding="utf-8",
    )
    new_source = SCORER_PATH.read_text(encoding="utf-8")
    old = load_module("scorer_old", old_source)
    new = load_module("scorer_new", new_source)

    runs = sorted((ROOT / "benchmark_results").glob("locomo_full_*.json"))
    run_rows: list[dict] = []
    unique: dict[tuple[str, str], str] = {}
    total_pairs = 0

    for path in runs:
        data = json.loads(path.read_text(encoding="utf-8"))
        results = data.get("results") or []
        if not results:
            continue
        old_correct = new_correct = 0
        run_flips = 0
        for r in results:
            pred = r.get("predicted_answer") or ""
            gold = r.get("ground_truth") or ""
            total_pairs += 1
            unique.setdefault((pred, gold), path.name)
            old_ok = bool(pred) and bool(gold) and old.score(pred, gold)
            new_ok = bool(pred) and bool(gold) and new.score(pred, gold)
            old_correct += old_ok
            new_correct += new_ok
            if old_ok != new_ok:
                run_flips += 1
        run_rows.append(
            {
                "run": path.name,
                "n": len(results),
                "old_correct": old_correct,
                "new_correct": new_correct,
                "delta": new_correct - old_correct,
                "flips": run_flips,
            }
        )

    # --- de-duplicated stored population ------------------------------------
    unique_old_correct = unique_new_correct = 0
    unique_flips: list[dict] = []
    unique_wrong_to_correct = 0
    relation_keeping = 0
    relation_keeping_changed = 0
    for (pred, gold), src in unique.items():
        old_ok = bool(pred) and bool(gold) and old.score(pred, gold)
        new_ok = bool(pred) and bool(gold) and new.score(pred, gold)
        unique_old_correct += old_ok
        unique_new_correct += new_ok
        if not old_ok and new_ok:
            unique_wrong_to_correct += 1
        pn, gn = norm(pred), norm(gold)
        anchor = new._offset_anchor(gn)
        keeps = new._OFFSET_SPLIT.search(pn) is not None
        if contains_anchor(pn, anchor) and keeps:
            relation_keeping += 1
            if old_ok != new_ok:
                relation_keeping_changed += 1
        if old_ok != new_ok:
            unique_flips.append(
                {
                    "source": src,
                    "pred": pred,
                    "gold": gold,
                    "old": "correct" if old_ok else "wrong",
                    "new": "correct" if new_ok else "wrong",
                    "offset_relation_missing": new._offset_relation_missing(pn, gn),
                    "anchor": anchor,
                    "pred_contains_anchor": contains_anchor(pn, anchor),
                    "pred_keeps_relation": keeps,
                }
            )

    # --- gate-note population ------------------------------------------------
    gn_data = json.loads(GATE_NOTE.read_text(encoding="utf-8"))
    gn_rows = gn_data.get("rows") or []
    old_arm: dict[str, dict] = {arm: {} for arm in "ABC"}
    new_arm: dict[str, dict] = {arm: {} for arm in "ABC"}
    gn_changed: list[dict] = []
    gn_pairs = 0
    gn_flips: list[dict] = []
    for row in gn_rows:
        qid = row["question_id"]
        per_old: dict[str, list[bool]] = defaultdict(list)
        per_new: dict[str, list[bool]] = defaultdict(list)
        for r in row.get("results") or []:
            pred = r.get("pred") or ""
            gold = row.get("gold") or ""
            gn_pairs += 1
            old_ok = bool(
                old.score_question(
                    pred, {"category": row["category"], "answer": gold}
                )
            )
            new_ok = bool(
                new.score_question(
                    pred, {"category": row["category"], "answer": gold}
                )
            )
            per_old[r["arm"]].append(old_ok)
            per_new[r["arm"]].append(new_ok)
            if old_ok != new_ok:
                pn, gnn = norm(pred), norm(gold)
                anchor = new._offset_anchor(gnn)
                gn_flips.append(
                    {
                        "source": f"gate-note:{qid}:{r['arm']}",
                        "pred": pred,
                        "gold": gold,
                        "old": "correct" if old_ok else "wrong",
                        "new": "correct" if new_ok else "wrong",
                        "offset_relation_missing": new._offset_relation_missing(pn, gnn),
                        "anchor": anchor,
                        "pred_contains_anchor": contains_anchor(pn, anchor),
                        "pred_keeps_relation": new._OFFSET_SPLIT.search(pn) is not None,
                    }
                )
        for arm in "ABC":
            old_arm[arm][qid] = majority(per_old[arm])
            new_arm[arm][qid] = majority(per_new[arm])
        if any(old_arm[arm][qid] != new_arm[arm][qid] for arm in "ABC"):
            gn_changed.append(
                {
                    "question_id": qid,
                    "category": row["category"],
                    "old": {arm: old_arm[arm][qid] for arm in "ABC"},
                    "new": {arm: new_arm[arm][qid] for arm in "ABC"},
                    "gold": row.get("gold"),
                }
            )

    def arm_counts(dct: dict[str, dict]) -> dict[str, int]:
        return {
            arm: sum(1 for v in dct[arm].values() if v is True) for arm in "ABC"
        }

    gate_note = {
        "population": len(gn_rows),
        "pairs": gn_pairs,
        "stored_majority_correct": gn_data.get("majority_correct"),
        "old_majority_correct": arm_counts(old_arm),
        "new_majority_correct": arm_counts(new_arm),
        "changed_questions": gn_changed,
        "flips": gn_flips,
        "paired_old": {
            "A_vs_B": discordant(old_arm["A"], old_arm["B"]),
            "A_vs_C": discordant(old_arm["A"], old_arm["C"]),
            "B_vs_C": discordant(old_arm["B"], old_arm["C"]),
        },
        "paired_new": {
            "A_vs_B": discordant(new_arm["A"], new_arm["B"]),
            "A_vs_C": discordant(new_arm["A"], new_arm["C"]),
            "B_vs_C": discordant(new_arm["B"], new_arm["C"]),
        },
    }

    # --- pre-registered gates ------------------------------------------------
    all_flips = unique_flips + gn_flips
    g1 = {
        "wrong_to_correct": unique_wrong_to_correct,
        "pass": unique_wrong_to_correct == 0,
    }
    g2_bad = [
        f
        for f in all_flips
        if not (
            f["offset_relation_missing"]
            and f["pred_contains_anchor"]
            and not f["pred_keeps_relation"]
        )
    ]
    g2 = {
        "flips": len(all_flips),
        "all_are_relation_missing_anchor_echoes": len(g2_bad) == 0,
        "violations": g2_bad,
        "pass": len(g2_bad) == 0,
    }
    g3 = {
        "relation_keeping_pairs": relation_keeping,
        "changed_verdicts": relation_keeping_changed,
        "pass": relation_keeping_changed == 0,
    }
    official_imports = {
        path.name: SCORER_REL.split("/")[-1] in path.read_text(encoding="utf-8")
        for path in OFFICIAL_SCORERS
    }
    full = [row for row in run_rows if row["n"] >= 1900]
    newest = full[-1] if full else None
    g4 = {
        "official_scorers": official_imports,
        "official_path_imports_score": any(official_imports.values()),
        "newest_full_run": newest,
        "pass": not any(official_imports.values()),
    }

    artifact = {
        "label": "broadened offset guard (F3) re-score",
        "protocol": "design_docs/v4_world_class/SCORER_OFFSET_BROAD_PROTOCOL.md",
        "old_ref": args.old_ref,
        "new_source": "working tree",
        "population": {
            "stored_runs": len(run_rows),
            "stored_pairs": total_pairs,
            "stored_unique": len(unique),
            "gate_note_rows": len(gn_rows),
            "gate_note_pairs": gn_pairs,
        },
        "gates": {"G1": g1, "G2": g2, "G3": g3, "G4": g4},
        "unique_pair_summary": {
            "old_correct": unique_old_correct,
            "new_correct": unique_new_correct,
            "flips": len(unique_flips),
            "wrong_to_correct": unique_wrong_to_correct,
        },
        "runs": run_rows,
        "unique_flips": unique_flips,
        "gate_note": gate_note,
    }

    target = Path(args.json_out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"runs={len(run_rows)} stored_pairs={total_pairs} "
        f"stored_unique={len(unique)} gate_note_pairs={gn_pairs}"
    )
    print(
        f"stored unique: {unique_old_correct}->{unique_new_correct} "
        f"({len(unique_flips)} flips, {unique_wrong_to_correct} wrong->correct)"
    )
    print(f"gate-note flips={len(gn_flips)}")
    for name, g in (("G1", g1), ("G2", g2), ("G3", g3), ("G4", g4)):
        print(f"{name}: {'PASS' if g['pass'] else 'FAIL'}")
    if newest:
        print(
            f"newest full: {newest['run']} "
            f"{newest['old_correct']}->{newest['new_correct']} "
            f"({newest['delta']:+d}, {newest['flips']} flips)"
        )
    print("gate-note:", gate_note["new_majority_correct"])
    print("written:", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
