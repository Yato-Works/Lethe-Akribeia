"""Audit and seal evaluation splits (M22 protocol freeze).

The program has three things called "holdout" in it:

* `benchmark_results/evidence_audit/v4_holdout_split.json` -- 553 LoCoMo
  question ids, declared at M10 by conversation;
* `benchmark_config/holdout.yaml` -- 390 LoCoMo questions (conv-42 + conv-48,
  categories 1-4), the older tiered split;
* `benchmark_results/splits/lme_holdout_qids.json` -- 250 LongMemEval ids from a
  stratified split of the 500-item set.

A holdout is only worth its name if it has never been *scored*.  This script
makes that checkable instead of asserted:

1. recompute the exact question-id set and its SHA-256 (a split is a list of
   strings; if the list changes, the hash changes);
2. recompute the SHA-256 of the dataset file the ids index into -- LoCoMo ids are
   **positional** (`lc_conv-26_100` -> `conv-26` conversation, `qa[100]`), so a
   dataset edit silently re-points the split at different questions;
3. walk `benchmark_results/**` for records that carry those ids, and separate
   *referenced* (an audit looked at it) from *scored* (a run produced a
   prediction or a correctness flag);
4. write one verdict per split and fail (`--check`) when a sealed value drifts.

The verdict vocabulary is deliberately small and pre-declared:

* ``clean``      -- no result artifact mentions a single id;
* ``referenced`` -- ids appear in audits/manifests, none with a prediction;
* ``spent``      -- at least one id has a prediction or correctness flag;
                    the report states ``scored / n``.

``spent`` is not an accusation about *intent*: a full-set run before the split
existed is still exposure, because per-question correctness is in the repository.

Usage::

    python scripts/benchmarks/verify_eval_seal.py --audit
    python scripts/benchmarks/verify_eval_seal.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SEAL_PATH = ROOT / "benchmark_config" / "eval_seal.json"
AUDIT_PATH = ROOT / "benchmark_results" / "am_current" / "holdout_audit.json"
RESULTS_ROOT = ROOT / "benchmark_results"

LOCOMO_ID = re.compile(r"^lc_(conv-\d+)_(\d+)$")
LOCOMO_RUN_ID = re.compile(r"^(conv-\d+)-qa-(\d+)$")


# ---------------------------------------------------------------- ids


def canonical_ids(ids: Iterable[str]) -> list[str]:
    """Sorted, de-duplicated ids.  The seal hashes exactly this list."""
    return sorted(set(ids))


def sha256_of_ids(ids: Iterable[str]) -> str:
    payload = "\n".join(canonical_ids(ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalise_id(raw: str) -> str | None:
    """Map a run-side id onto the split's id scheme.

    Two LoCoMo id schemes exist in this repository: the split uses
    ``lc_conv-26_100`` and the 1540-question artifact uses
    ``conv-26-qa-100``.  They address the same question, so the audit must treat
    them as one id or it would under-report exposure.
    """
    raw = raw.strip()
    if LOCOMO_ID.match(raw):
        return raw
    match = LOCOMO_RUN_ID.match(raw)
    if match:
        return f"lc_{match.group(1)}_{match.group(2)}"
    return None


# ---------------------------------------------------------------- datasets


def load_locomo(path: Path) -> dict[str, list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {conversation["sample_id"]: conversation["qa"] for conversation in raw}


def resolve_locomo(qid: str, data: dict[str, list[dict[str, Any]]]) -> dict[str, Any] | None:
    match = LOCOMO_ID.match(qid)
    if match is None:
        return None
    conversation, index = match.group(1), int(match.group(2))
    questions = data.get(conversation)
    if questions is None or index >= len(questions):
        return None
    return questions[index]


def locomo_ids_for(
    data: dict[str, list[dict[str, Any]]],
    conversations: Iterable[str],
    categories: Iterable[int],
) -> list[str]:
    """All ids of ``conversations`` whose category is in ``categories``."""
    wanted = set(categories)
    ids = [
        f"lc_{conversation}_{index}"
        for conversation in conversations
        for index, item in enumerate(data.get(conversation, []))
        if item["category"] in wanted
    ]
    return canonical_ids(ids)


# ---------------------------------------------------------------- scan


@dataclass
class Reference:
    """One artifact's view of a split."""

    path: str
    referenced: set[str] = field(default_factory=set)
    scored: set[str] = field(default_factory=set)
    stamp: str = ""


def _records(node: Any, out: list[dict[str, Any]]) -> None:
    if isinstance(node, dict):
        if isinstance(node.get("question_id"), str):
            out.append(node)
        for value in node.values():
            _records(value, out)
    elif isinstance(node, list):
        for value in node:
            _records(value, out)


def _is_scored(record: dict[str, Any]) -> bool:
    return any(key in record for key in ("is_correct", "predicted_answer", "prediction"))


def _raw_tokens(ids: Iterable[str]) -> set[str]:
    """Strings whose presence makes a file worth parsing.

    A file may carry either id scheme, and the 1540-question artifact zero-pads
    the index (``conv-26-qa-000``), so the run form is registered unpadded: it is
    then a prefix of the padded form.  These tokens are a *prefilter* only --
    scoring is decided by exact id comparison after parsing.
    """
    tokens: set[str] = set()
    for qid in ids:
        tokens.add(qid)
        match = LOCOMO_ID.match(qid)
        if match:
            tokens.add(f"{match.group(1)}-qa-{int(match.group(2))}")
    return tokens


def scan_file(path: Path, wanted: set[str]) -> Reference | None:
    """Collect the wanted ids a file mentions, and which of them it scored."""
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    if not any(token in raw for token in _raw_tokens(wanted)):
        return None
    try:
        document = json.loads(raw)
    except ValueError:
        # Not JSON we can parse: record the reference but never claim a score.
        mentioned: set[str] = set()
        for qid in wanted:
            match = LOCOMO_ID.match(qid)
            run_form = f"{match.group(1)}-qa-{int(match.group(2))}" if match else None
            if qid in raw or (run_form and run_form in raw):
                mentioned.add(qid)
        return Reference(path=str(path), referenced=mentioned) if mentioned else None

    buckets: list[dict[str, Any]] = []
    _records(document, buckets)
    reference = Reference(path=str(path))
    stamp = document.get("run_stamp") if isinstance(document, dict) else None
    if not isinstance(stamp, str) or not stamp:
        # Older artifacts predate the `run_stamp` field; the filename carries it.
        match = re.search(r"(\d{8}_\d{6})", path.name)
        stamp = match.group(1) if match else ""
    reference.stamp = stamp
    for record in buckets:
        qid = normalise_id(record["question_id"]) or record["question_id"].strip()
        if qid not in wanted:
            continue
        reference.referenced.add(qid)
        if _is_scored(record):
            reference.scored.add(qid)
    return reference if reference.referenced else None


def scan_results(root: Path, wanted: set[str], skip: Iterable[Path] = ()) -> list[Reference]:
    skip_set = {path.resolve() for path in skip}
    found: list[Reference] = []
    for path in sorted(root.rglob("*.json")):
        if path.resolve() in skip_set:
            continue
        reference = scan_file(path, wanted)
        if reference is not None:
            found.append(reference)
    return found


def verdict(reference: list[Reference], total: int) -> str:
    if any(item.scored for item in reference):
        return "spent"
    return "referenced" if reference else "clean"


def restrict(reference: Iterable[Reference], ids: set[str]) -> list[Reference]:
    """Narrow a scan to one split's ids (the scan itself is done once)."""
    narrowed: list[Reference] = []
    for item in reference:
        referenced = item.referenced & ids
        if not referenced:
            continue
        narrowed.append(
            Reference(
                path=item.path,
                referenced=referenced,
                scored=item.scored & ids,
                stamp=item.stamp,
            )
        )
    return narrowed


def summarise(reference: list[Reference], total: int) -> dict[str, Any]:
    scored: set[str] = set()
    for item in reference:
        scored |= item.scored
    scored_files = [item for item in reference if item.scored]
    # `run_stamp` is `YYYYMMDD_HHMMSS`, so lexicographic order is chronological.
    # Artifacts without a stamp cannot be dated; they are counted, never called first.
    stamped = sorted((item for item in scored_files if item.stamp), key=lambda r: r.stamp)
    return {
        "verdict": verdict(reference, total),
        "files_referencing": len(reference),
        "qids_referenced": len(set().union(*[item.referenced for item in reference]))
        if reference
        else 0,
        "qids_scored": len(scored),
        "coverage": round(len(scored) / total, 4) if total else None,
        "files_scoring": len(scored_files),
        "files_scoring_undated": sum(1 for item in scored_files if not item.stamp),
        "earliest_scored_artifact": stamped[0].path if stamped else None,
        "earliest_scored_stamp": stamped[0].stamp if stamped else None,
        "top_files": [
            {
                "path": item.path,
                "referenced": len(item.referenced),
                "scored": len(item.scored),
                "stamp": item.stamp,
            }
            for item in sorted(
                reference, key=lambda r: (-len(r.scored), -len(r.referenced), r.path)
            )[:8]
        ],
    }


# ---------------------------------------------------------------- power


def mcnemar_n_required(
    p10: float,
    p01: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Questions needed for a paired McNemar test to detect a net gain.

    ``p10`` is the probability a question flips off->on, ``p01`` on->off, so the
    net effect is ``p10 - p01``.  Uses the standard normal approximation
    ``n = (z_a/2 * sqrt(p10+p01) + z_b * sqrt(p10+p01))^2 / (p10-p01)^2`` with
    the discordance rate as the shared scale.  Returns the ceiling, minimum 1.

    This is the number a *new* slice must reach to be worth spending: a slice
    below it cannot separate the mechanism from noise no matter how it scores.
    """
    if not (0 <= p01 < p10 <= 1):
        raise ValueError("need 0 <= p01 < p10 <= 1")
    z_alpha = _normal_quantile(1 - alpha / 2)
    z_power = _normal_quantile(power)
    discordance = p10 + p01
    numerator = (z_alpha + z_power) ** 2 * discordance
    return max(1, math.ceil(numerator / (p10 - p01) ** 2))


def mcnemar_delta_detectable(
    n: int,
    discordance: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """The smallest net gain a paired McNemar at ``n`` can detect.

    Inverse of :func:`mcnemar_n_required`: with discordance ``p10 + p01`` fixed,
    ``delta = sqrt((z_a + z_b)^2 * discordance / n)``.  Use this to say what a
    slice of a given size can and cannot support *before* running on it.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 < discordance <= 1:
        raise ValueError("discordance must be in (0, 1]")
    z_alpha = _normal_quantile(1 - alpha / 2)
    z_power = _normal_quantile(power)
    return math.sqrt((z_alpha + z_power) ** 2 * discordance / n)


def _normal_quantile(p: float) -> float:
    """Inverse standard normal CDF (Acklam-style rational approximation)."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    a = (  # noqa: PLR2004 - published coefficient table
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1
    )


# ---------------------------------------------------------------- specs


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: str
    ids: list[str]


@dataclass(frozen=True)
class SplitSpec:
    name: str
    note: str
    dataset: str
    ids: list[str]


def build_datasets(root: Path) -> list[DatasetSpec]:
    """Every question id in each dataset file, so exposure can be stated as a fraction."""
    locomo_path = root / "datasets" / "external" / "locomo10.json"
    locomo = load_locomo(locomo_path)
    locomo_ids = canonical_ids(
        f"lc_{conversation}_{index}"
        for conversation, items in locomo.items()
        for index in range(len(items))
    )
    lme_path = root / "datasets" / "external" / "longmemeval_s_cleaned.json"
    lme = json.loads(lme_path.read_text(encoding="utf-8"))
    lme_ids = canonical_ids(item["question_id"] for item in lme)
    return [
        DatasetSpec("locomo10", str(locomo_path.relative_to(root)), locomo_ids),
        DatasetSpec("longmemeval_s_cleaned", str(lme_path.relative_to(root)), lme_ids),
    ]


def build_specs(root: Path) -> list[SplitSpec]:
    locomo_path = root / "datasets" / "external" / "locomo10.json"
    locomo = load_locomo(locomo_path)
    m10 = root / "benchmark_results" / "evidence_audit" / "v4_holdout_split.json"
    m10_ids = canonical_ids(json.loads(m10.read_text(encoding="utf-8"))["holdout_qids"])
    lme = root / "benchmark_results" / "splits" / "lme_holdout_qids.json"
    lme_ids = canonical_ids(json.loads(lme.read_text(encoding="utf-8")))
    return [
        SplitSpec(
            name="locomo_m10_553",
            note="M10 conversation split (convs 26,30,41,42,44,48); the '553' guard",
            dataset=str(locomo_path.relative_to(root)),
            ids=m10_ids,
        ),
        SplitSpec(
            name="locomo_config_390",
            note="benchmark_config/holdout.yaml: conv-42 + conv-48, categories 1-4",
            dataset=str(locomo_path.relative_to(root)),
            ids=locomo_ids_for(locomo, ("conv-42", "conv-48"), (1, 2, 3, 4)),
        ),
        SplitSpec(
            name="lme_250",
            note="stratified LongMemEval holdout (250 of 500)",
            dataset="datasets/external/longmemeval_s_cleaned.json",
            ids=lme_ids,
        ),
    ]


# ---------------------------------------------------------------- audit

#: Split ids deliberately excluded from the scan of their own split file.
EXCLUDED_FILES = {
    "benchmark_results/evidence_audit/v4_holdout_split.json",
    "benchmark_results/splits/lme_holdout_qids.json",
    "benchmark_results/splits/lme_dev_500_split.json",
    "benchmark_results/am_current/holdout_audit.json",
    "benchmark_config/eval_seal.json",
}


def audit(root: Path = ROOT, scan_root: Path | None = None) -> dict[str, Any]:
    """One scan pass over ``benchmark_results``, then sliced per split and per dataset."""
    specs = build_specs(root)
    datasets = build_datasets(root)
    skip = [root / name for name in EXCLUDED_FILES if (root / name).exists()]
    wanted: set[str] = set()
    for spec in specs:
        wanted |= set(spec.ids)
    for dataset in datasets:
        wanted |= set(dataset.ids)
    references = scan_results(scan_root or (root / "benchmark_results"), wanted, skip=skip)

    payload: dict[str, Any] = {
        "milestone": "M22",
        "step": "evaluation protocol freeze -- holdout consumption audit",
        "created_at": _now(),
        "vocabulary": {
            "clean": "no result artifact mentions an id",
            "referenced": "ids appear in audits/manifests, none with a prediction",
            "spent": "at least one id has a prediction or correctness flag",
        },
        "splits": {},
        "datasets": {},
    }
    for spec in specs:
        dataset_path = root / spec.dataset
        data = load_locomo(dataset_path) if spec.name.startswith("locomo") else None
        unresolved = (
            sum(1 for qid in spec.ids if resolve_locomo(qid, data) is None)
            if data is not None
            else 0
        )
        payload["splits"][spec.name] = {
            "note": spec.note,
            "n": len(spec.ids),
            "ids_sha256": sha256_of_ids(spec.ids),
            "dataset": spec.dataset,
            "dataset_sha256": sha256_of_file(dataset_path) if dataset_path.exists() else None,
            "unresolved_ids": unresolved,
            **summarise(restrict(references, set(spec.ids)), len(spec.ids)),
        }
    for dataset in datasets:
        path = root / dataset.path
        payload["datasets"][dataset.name] = {
            "path": dataset.path,
            "n": len(dataset.ids),
            "sha256": sha256_of_file(path) if path.exists() else None,
            **summarise(restrict(references, set(dataset.ids)), len(dataset.ids)),
        }
    return payload


def _now() -> str:
    from datetime import datetime

    return datetime.now().isoformat(timespec="seconds")


def build_seal(payload: dict[str, Any]) -> dict[str, Any]:
    """The seal is the audit's identity fields plus its verdict, nothing else."""
    return {
        "milestone": payload["milestone"],
        "note": (
            "Written by scripts/benchmarks/verify_eval_seal.py. A changed n, ids_sha256 "
            "or dataset_sha256 means the split is no longer the one that was audited."
        ),
        "created_at": payload["created_at"],
        "splits": {
            name: {
                "n": split["n"],
                "ids_sha256": split["ids_sha256"],
                "dataset_sha256": split["dataset_sha256"],
                "verdict": split["verdict"],
                "qids_scored": split["qids_scored"],
                "coverage": split["coverage"],
            }
            for name, split in payload["splits"].items()
        },
    }


def check(root: Path = ROOT, seal_path: Path = SEAL_PATH) -> list[str]:
    """Return drift messages; empty means the seal still describes the data."""
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    current = {name: value for name, value in audit(root)["splits"].items()}
    problems: list[str] = []
    for name, expected in seal["splits"].items():
        actual = current.get(name)
        if actual is None:
            problems.append(f"{name}: split disappeared")
            continue
        for key in ("n", "ids_sha256", "dataset_sha256"):
            if expected.get(key) != actual.get(key):
                problems.append(
                    f"{name}.{key}: sealed {expected.get(key)!r} != actual {actual.get(key)!r}"
                )
        if expected.get("verdict") != actual.get("verdict"):
            problems.append(
                f"{name}.verdict: sealed {expected.get('verdict')!r} != actual "
                f"{actual.get('verdict')!r}"
            )
    for name in sorted(set(current) - set(seal["splits"])):
        problems.append(f"{name}: unsealed split present")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit", action="store_true", help="scan and write the audit artifact")
    group.add_argument("--check", action="store_true", help="fail when a sealed value drifted")
    group.add_argument(
        "--power",
        nargs=2,
        metavar=("P10", "P01"),
        type=float,
        help="questions required for a paired McNemar at alpha=0.05, power=0.8",
    )
    group.add_argument(
        "--detect",
        nargs=2,
        metavar=("N", "DISCORDANCE"),
        type=float,
        help="smallest net gain (as a fraction) that a slice of N can detect",
    )
    parser.add_argument("--out", type=Path, default=AUDIT_PATH)
    parser.add_argument("--seal", type=Path, default=SEAL_PATH)
    parser.add_argument(
        "--write-seal",
        action="store_true",
        help="with --audit: (re)write the seal from this audit",
    )
    args = parser.parse_args(argv)

    if args.power:
        p10, p01 = args.power
        print(f"n required: {mcnemar_n_required(p10, p01)}")
        return 0

    if args.detect:
        n, discordance = args.detect
        delta = mcnemar_delta_detectable(int(n), discordance)
        print(f"smallest detectable net gain at n={int(n)}: {delta:.4f} ({delta:.1%})")
        return 0

    if args.check:
        problems = check(seal_path=args.seal)
        for problem in problems:
            print(f"DRIFT: {problem}")
        print("seal intact" if not problems else f"{len(problems)} drift(s)")
        return 0 if not problems else 1

    payload = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.write_seal:
        args.seal.parent.mkdir(parents=True, exist_ok=True)
        args.seal.write_text(
            json.dumps(build_seal(payload), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"sealed: {args.seal}")
    for name, split in payload["splits"].items():
        print(
            f"{name}: n={split['n']} verdict={split['verdict']}"
            f" scored={split['qids_scored']} referenced={split['qids_referenced']}"
            f" unresolved={split['unresolved_ids']}"
        )
        if split["earliest_scored_artifact"]:
            print(
                f"    earliest scored run {split['earliest_scored_stamp']}: "
                f"{split['earliest_scored_artifact']}"
            )
    for name, dataset in payload["datasets"].items():
        print(
            f"dataset {name}: n={dataset['n']} scored={dataset['qids_scored']}"
            f" ({dataset['coverage']:.1%}) verdict={dataset['verdict']}"
        )
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
