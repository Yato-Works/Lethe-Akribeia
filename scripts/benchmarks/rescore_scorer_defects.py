"""Re-score every stored LoCoMo run under the pre-fix and post-fix binary scorer.

Protocol: ``design_docs/v4_world_class/SCORER_DEFECT_PROTOCOL.md``.
The two fixes are independent:

  F1  the fuzzy token rule ignores ``_NON_CONTENT`` on both sides;
  F2  an offset-anchor-echo guard rejects a prediction that is exactly the date
      anchor of a gold that says "the week before <date>".

The old scorer is loaded from a git ref (the protocol commit), the new scorer
from the working tree.  Nothing is mutated; the artifact is the measurement.

Usage::

    python scripts/benchmarks/rescore_scorer_defects.py --old-ref 7753162
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORER_REL = "scripts/benchmarks/eval_locomo_full.py"
SCORER_PATH = ROOT / SCORER_REL
OUT = ROOT / "benchmark_results" / "scorer_audit" / "20261204_scorer_defect_rescore.json"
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


def content_words(s: str, non_content: set[str]) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z]+", str(s).lower())
        if len(w) > 2 and w not in non_content
    }


def anchor_of(gold: str, mod: types.ModuleType) -> str | None:
    m = mod._OFFSET_SPLIT.search(gold)
    if not m:
        return None
    anchor = gold[m.end():].strip(" .,;:!?")
    return anchor if re.search(r"\d", anchor) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-ref", default="HEAD", help="git ref of the pre-fix scorer")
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
    flips: list[dict] = []
    unique: set[tuple[str, str]] = set()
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
            unique.add((pred, gold))
            old_ok = bool(pred) and bool(gold) and old.score(pred, gold)
            new_ok = bool(pred) and bool(gold) and new.score(pred, gold)
            old_correct += old_ok
            new_correct += new_ok
            if old_ok == new_ok:
                continue
            run_flips += 1
            pn, gn = norm(pred), norm(gold)
            is_offset = new._offset_anchor_echo(pn, gn)
            cw = content_words(pred, new._NON_CONTENT) & content_words(
                gold, new._NON_CONTENT
            )
            flips.append(
                {
                    "run": path.name,
                    "question_id": r.get("question_id"),
                    "category": r.get("category"),
                    "pred": pred,
                    "gold": gold,
                    "old": "correct" if old_ok else "wrong",
                    "new": "correct" if new_ok else "wrong",
                    "guard": "offset_anchor_echo" if is_offset else "fuzzy_stopword",
                    "content_overlap": sorted(cw),
                    "anchor": anchor_of(gn, new),
                    "pred_equals_anchor": anchor_of(gn, new) == pn,
                }
            )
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

    unique_rows = []
    unique_old_correct = unique_new_correct = 0
    for pred, gold in unique:
        old_ok = bool(pred) and bool(gold) and old.score(pred, gold)
        new_ok = bool(pred) and bool(gold) and new.score(pred, gold)
        unique_old_correct += old_ok
        unique_new_correct += new_ok
        if old_ok != new_ok:
            pn, gn = norm(pred), norm(gold)
            unique_rows.append(
                {
                    "pred": pred,
                    "gold": gold,
                    "old": "correct" if old_ok else "wrong",
                    "new": "correct" if new_ok else "wrong",
                    "guard": "offset_anchor_echo"
                    if new._offset_anchor_echo(pn, gn)
                    else "fuzzy_stopword",
                    "content_overlap": sorted(
                        content_words(pred, new._NON_CONTENT)
                        & content_words(gold, new._NON_CONTENT)
                    ),
                    "pred_equals_anchor": anchor_of(gn, new) == pn,
                }
            )

    # --- pre-registered gates -------------------------------------------------
    def gate(rows: list[dict], guard: str) -> dict:
        selected = [row for row in rows if row["guard"] == guard]
        correct_to_wrong = [
            row for row in selected if row["old"] == "correct" and row["new"] == "wrong"
        ]
        no_content = [row for row in correct_to_wrong if not row["content_overlap"]]
        if guard == "fuzzy_stopword":
            rule = len(no_content) == len(correct_to_wrong)
        else:
            rule = all(row["pred_equals_anchor"] for row in selected)
        return {
            "guard": guard,
            "flips": len(selected),
            "correct_to_wrong": len(correct_to_wrong),
            "without_content_overlap": len(no_content),
            "all_flips_are_correct_to_wrong": len(correct_to_wrong) == len(selected),
            "rule": rule,
            "pass": len(correct_to_wrong) == len(selected) and rule,
        }

    g1 = gate(unique_rows, "fuzzy_stopword")
    g2 = gate(unique_rows, "offset_anchor_echo")
    wrong_to_correct = sum(
        1 for row in unique_rows if row["old"] == "wrong" and row["new"] == "correct"
    )
    for gate_result in (g1, g2):
        gate_result["wrong_to_correct"] = wrong_to_correct
        gate_result["pass"] = gate_result["pass"] and wrong_to_correct == 0

    official_imports = {
        path.name: SCORER_REL.split("/")[-1] in path.read_text(encoding="utf-8")
        for path in OFFICIAL_SCORERS
    }
    g3 = {
        "official_scorers": official_imports,
        "official_path_imports_score": any(official_imports.values()),
        "pass": not any(official_imports.values()),
    }

    full = [row for row in run_rows if row["n"] >= 1900]
    newest = full[-1] if full else None

    artifact = {
        "label": "scorer-defect-rescore",
        "protocol": "design_docs/v4_world_class/SCORER_DEFECT_PROTOCOL.md",
        "old_ref": args.old_ref,
        "new_source": "working tree",
        "population": {
            "runs": len(run_rows),
            "pairs": total_pairs,
            "unique_pairs": len(unique),
        },
        "gates": {"G1_fuzzy": g1, "G2_offset": g2, "G3_headline": g3},
        "unique_pair_summary": {
            "old_correct": unique_old_correct,
            "new_correct": unique_new_correct,
            "flips": len(unique_rows),
        },
        "newest_full_run": newest,
        "runs": run_rows,
        "unique_pair_flips": unique_rows,
        "flips": flips,
    }

    target = Path(args.json_out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"runs={len(run_rows)} pairs={total_pairs} unique={len(unique)}")
    print(f"unique flips={len(unique_rows)} (wrong->correct={wrong_to_correct})")
    print(f"G1 fuzzy     : {'PASS' if g1['pass'] else 'FAIL'} ({g1['flips']} flips)")
    print(f"G2 offset    : {'PASS' if g2['pass'] else 'FAIL'} ({g2['flips']} flips)")
    print(f"G3 headline  : {'PASS' if g3['pass'] else 'FAIL'} {official_imports}")
    if newest:
        print(
            f"newest full  : {newest['run']} "
            f"{newest['old_correct']}->{newest['new_correct']} "
            f"({newest['delta']:+d}, {newest['flips']} flips)"
        )
    print(f"written: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
