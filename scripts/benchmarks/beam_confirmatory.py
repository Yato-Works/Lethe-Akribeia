"""M24: a clean confirmatory run on the sealed BEAM 100K slice.

M23 audited BEAM and found that the existing harness cannot produce evidence:
it injects the gold ``source_chat_ids`` annotation into the context, carries
conversation-1 answers in per-category prompts, rewrites abstention predictions
before scoring, and keys question ids without the scale.  This module is the
rebuild.  It changes four things and nothing else:

1. **A separated gold view.**  :class:`QuestionView` is a frozen dataclass with
   exactly ``qid / scale / conversation / category / question_text``.  The
   context builder and the reader receive that object (or just its question
   text); :class:`Gold` is constructed by :func:`load_gold` and is only ever
   passed to :func:`score_answer`.  There is no attribute through which an
   answer could reach the prompt.
2. **No injected evidence.**  The context comes from
   ``ProteinContextCompiler.compile(question_text, records)`` over the
   conversation's own turns.  ``source_chat_ids`` is never read.
3. **One generic prompt.**  The reader is the frozen
   ``OllamaAnswerer.answer(question_text, context)`` call; the system prompt is
   the frozen one, category-free, and no instruction overlay is set.
4. **One scorer, one rule.**  :func:`score_answer` gives every category the same
   treatment: per rubric item, the fraction of the item's content tokens that
   appear in the prediction (4-character prefix stems count as a match).  No
   category branch, no rewrite of the prediction.

The endpoint is *rubric coverage*, not "BEAM accuracy": the abstention rubric
items are verbatim refusals, so a correct one-word refusal scores low.  That
bias is identical in both arms and is stated in the protocol
(``design_docs/v4_world_class/M24_BEAM_CONFIRMATORY_PROTOCOL.md``).

The run is sealed-first: :func:`gate` runs the M22 audit, requires the split to
read ``clean``, and re-derives the id hash before any model call.

Usage
-----
    python scripts/benchmarks/beam_confirmatory.py --check
    python scripts/benchmarks/beam_confirmatory.py --dry-run --limit 2
    python scripts/benchmarks/beam_confirmatory.py --conversations 1 --allow-spent
    python scripts/benchmarks/beam_confirmatory.py            # the sealed slice

``--conversations`` overrides the split's conversations and is refused unless
``--allow-spent`` is passed: it exists for wiring smokes on already-spent data.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts" / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "benchmarks"))

import verify_eval_seal as seal  # noqa: E402

SPLIT_NAME = "beam_100k_conv2_20"
BEAM_ROOT = Path("datasets") / "official" / "beam"
OUT_ROOT = REPO / "benchmark_results" / "beam"

#: The sealed split's verdict before the run.  A run spends it; ``--check``
#: afterwards must still read "seal intact" (identity is n + hashes).
REQUIRED_VERDICT = "clean"

#: Pre-registered pass threshold for the secondary (McNemar) endpoint.
PASS_THRESHOLD = 0.5

#: Floor / ceiling guard: outside this band the endpoint cannot separate arms.
FLOOR = 0.10
CEILING = 0.90

#: The arms differ in exactly one constructor argument.
ARMS: dict[str, dict[str, Any]] = {
    "control": {"top_k_evidence": 8, "label": "compiler top-8"},
    "treatment": {"top_k_evidence": 16, "label": "compiler top-16"},
}

#: Compiler settings shared by both arms (the established BEAM path).
COMPILER_CONFIG: dict[str, Any] = {
    "policy": "precision",
    "enable_chain_retention": False,
    "enable_state_synthesis": True,
}

#: Gold fields, in the order the harness looks for the reference answer.
IDEAL_KEYS: tuple[str, ...] = ("ideal_response", "ideal_answer", "answer", "ideal_summary")


# ---------------------------------------------------------------- leak boundary


@dataclass(frozen=True)
class QuestionView:
    """What the context builder and the reader are allowed to see."""

    qid: str
    scale: str
    conversation: str
    category: str
    question_text: str

    def __post_init__(self) -> None:
        allowed = {"qid", "scale", "conversation", "category", "question_text"}
        actual = set(vars(self))
        if actual != allowed:
            raise ValueError(f"the view leaked fields: {sorted(actual - allowed)}")


@dataclass(frozen=True)
class Gold:
    """What only the scorer may see."""

    qid: str
    ideal: str
    rubric: tuple[str, ...]


def load_views(root: Path, ids: Sequence[str]) -> list[QuestionView]:
    """Build the reader-side view of ``ids``, with no gold in scope.

    ``verify_eval_seal.load_beam`` already extracts only ``question`` from each
    record, so this function never opens the gold fields at all.
    """
    meta = seal.load_beam(root)
    missing = [qid for qid in ids if qid not in meta]
    if missing:
        raise SystemExit(
            f"seal/beam mismatch: {len(missing)} sealed ids are not in the dataset "
            f"(first: {missing[0]})"
        )
    return [
        QuestionView(
            qid=qid,
            scale=meta[qid]["scale"],
            conversation=meta[qid]["conversation"],
            category=meta[qid]["category"],
            question_text=meta[qid]["question"],
        )
        for qid in ids
    ]


def load_gold(root: Path, views: Iterable[QuestionView]) -> dict[str, Gold]:
    """Read the gold fields, keyed by qualified id.  Only the scorer gets these."""
    cache: dict[Path, dict[str, Any]] = {}
    gold: dict[str, Gold] = {}
    for view in views:
        conversation_dir = root / BEAM_ROOT / view.scale / view.conversation
        question_file = seal._beam_question_file(conversation_dir)
        if question_file is None:
            raise SystemExit(f"no question file under {conversation_dir}")
        if question_file not in cache:
            cache[question_file] = json.loads(question_file.read_text(encoding="utf-8"))
        data = cache[question_file]
        index = int(view.qid.rsplit("_", 1)[1])
        item = data[view.category][index]
        ideal = ""
        for key in IDEAL_KEYS:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                ideal = value.strip()
                break
        rubric = item.get("rubric") or []
        gold[view.qid] = Gold(
            qid=view.qid,
            ideal=ideal,
            rubric=tuple(str(entry) for entry in rubric if str(entry).strip()),
        )
    return gold


# ---------------------------------------------------------------- scorer


STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then than that this these those it its is are was
    were be been being am to of in on at for with from by as we you i they he
    she them us our your my me do does did done not no yes should would could
    can will may might must have has had also only just very more most other
    some any there here what which who whom when where why how about into over
    under again further once both each few nor own same so too s t don now per
    """.split()
)

#: ``LLM response should state: X`` -> ``X``.  The wrapper is a scoring
#: instruction, never content.
_RUBRIC_CUE = re.compile(r"\bshould\s+(?:state|contain|mention|include|be)\b[^:]*:\s*", re.I)
_WORD = re.compile(r"[a-z0-9]+")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def rubric_payload(item: str) -> str:
    """The part of a rubric item that describes the content the answer needs."""
    match = _RUBRIC_CUE.search(item)
    return item[match.end() :] if match else item


def content_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric content tokens, with thousands separators folded."""
    normalised = _THOUSANDS.sub("", text.lower().replace("\u2019", "'"))
    return [
        token
        for token in _WORD.findall(normalised)
        if token not in STOPWORDS and (len(token) > 1 or token.isdigit())
    ]


def _token_matches(payload_token: str, prediction_token: str) -> bool:
    """Exact match, or a 4-character prefix stem on either side."""
    if payload_token == prediction_token:
        return True
    shortest = min(len(payload_token), len(prediction_token))
    if shortest < 4:
        return False
    return payload_token.startswith(prediction_token) or prediction_token.startswith(
        payload_token
    )


def item_coverage(payload: str, prediction_tokens: Sequence[str]) -> float:
    """Fraction of the payload's content tokens present in the prediction."""
    wanted = content_tokens(payload)
    if not wanted:
        return 0.0
    hit = sum(
        1
        for token in wanted
        if any(_token_matches(token, seen) for seen in prediction_tokens)
    )
    return hit / len(wanted)


def score_answer(gold: Gold, prediction: str) -> dict[str, Any]:
    """Rubric coverage in ``[0, 1]``.  One rule for every category."""
    prediction_tokens = content_tokens(prediction)
    items = [rubric_payload(item) for item in gold.rubric]
    coverages = [item_coverage(payload, prediction_tokens) for payload in items]
    score = sum(coverages) / len(coverages) if coverages else 0.0
    return {
        "score": round(score, 6),
        "passed": score >= PASS_THRESHOLD,
        "items": [
            {"payload": payload, "coverage": round(value, 4)}
            for payload, value in zip(items, coverages, strict=True)
        ],
    }


# ---------------------------------------------------------------- statistics


def mcnemar_exact(control_only: int, treatment_only: int) -> float:
    """Two-sided exact McNemar p-value over the discordant pairs."""
    total = control_only + treatment_only
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, i) for i in range(min(control_only, treatment_only) + 1))
    return min(1.0, 2.0 * tail / 2**total)


def paired_t(deltas: Sequence[float]) -> dict[str, float]:
    """Paired t statistic and two-sided p for the mean of ``deltas``."""
    n = len(deltas)
    if n < 2:
        return {"n": n, "mean": 0.0, "t": 0.0, "p": 1.0}
    mean = sum(deltas) / n
    variance = sum((value - mean) ** 2 for value in deltas) / (n - 1)
    if variance == 0.0:
        # Every pair identical: no evidence either way, and t is undefined.
        return {"n": n, "mean": mean, "t": 0.0, "p": 1.0}
    statistic = mean / math.sqrt(variance / n)
    try:
        from scipy.stats import t as student_t

        p_value = float(2.0 * student_t.sf(abs(statistic), n - 1))
    except Exception:  # pragma: no cover - scipy is a test dependency
        p_value = float("nan")
    return {"n": n, "mean": round(mean, 6), "t": round(statistic, 4), "p": p_value}


def bootstrap_ci(
    deltas: Sequence[float], seed: int = 42, resamples: int = 4000
) -> dict[str, float]:
    """Percentile 95% CI of the mean paired delta.

    The t-test alone can call a 0.3pp change significant when a dozen questions
    move and variance is tiny; the interval is what says how large the change
    could plausibly be.
    """
    if not deltas:
        return {"low": 0.0, "high": 0.0}
    import numpy as np

    rng = np.random.default_rng(seed)
    values = np.asarray(deltas, dtype=float)
    means = rng.choice(values, size=(resamples, values.size), replace=True).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"low": round(float(low), 6), "high": round(float(high), 6)}


#: Pre-registered materiality gate.  A detectable change below this is reported
#: as NULL: it is smaller than the effect the slice was sealed to argue about.
MIN_MATERIAL_DELTA = 0.03


def decide(delta: float, ci: dict[str, float], status: str) -> str:
    """The pre-registered decision rule, in one place."""
    if status != "TESTED":
        return "NO_CLAIM_FLOOR" if status == "UNDERPOWERED_FLOOR" else "NO_CLAIM_CEILING"
    if ci["high"] < 0 and delta <= -MIN_MATERIAL_DELTA:
        return "REGRESSION"
    if ci["low"] > 0 and delta >= MIN_MATERIAL_DELTA:
        return "SHIP"
    if ci["high"] < 0 or ci["low"] > 0:
        return "DETECTABLE_BUT_IMMATERIAL"
    return "NULL"


def summarise(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per-arm means, the paired delta, and both pre-registered tests."""
    by_arm: dict[str, list[float]] = {arm: [] for arm in ARMS}
    by_category: dict[str, dict[str, list[float]]] = {}
    deltas: list[float] = []
    control_only = treatment_only = both_pass = neither = 0
    changed = 0
    for record in records:
        scores = {arm: float(record["scores"][arm]["score"]) for arm in ARMS}
        for arm, value in scores.items():
            by_arm[arm].append(value)
        category = record["category"]
        bucket = by_category.setdefault(category, {arm: [] for arm in ARMS})
        for arm, value in scores.items():
            bucket[arm].append(value)
        deltas.append(scores["treatment"] - scores["control"])
        passed = {arm: scores[arm] >= PASS_THRESHOLD for arm in ARMS}
        if passed["control"] and passed["treatment"]:
            both_pass += 1
        elif passed["treatment"]:
            treatment_only += 1
        elif passed["control"]:
            control_only += 1
        else:
            neither += 1
        changed += int(record["context_sha256"]["control"] != record["context_sha256"]["treatment"])

    means = {
        arm: (round(sum(values) / len(values), 6) if values else 0.0)
        for arm, values in by_arm.items()
    }
    test = paired_t(deltas)
    ci = bootstrap_ci(deltas)
    verdict = "UNDERPOWERED_FLOOR" if means["control"] < FLOOR else (
        "UNDERPOWERED_CEILING" if means["control"] > CEILING else "TESTED"
    )
    return {
        "n": len(records),
        "mean": means,
        "delta": round(means["treatment"] - means["control"], 6),
        "delta_ci95": ci,
        "paired_t": test,
        "mcnemar": {
            "pass_threshold": PASS_THRESHOLD,
            "control_only": control_only,
            "treatment_only": treatment_only,
            "both_pass": both_pass,
            "neither_pass": neither,
            "p": mcnemar_exact(control_only, treatment_only),
        },
        "context_changed_fraction": round(changed / len(records), 4) if records else 0.0,
        "floor": FLOOR,
        "ceiling": CEILING,
        "min_material_delta": MIN_MATERIAL_DELTA,
        "endpoint_status": verdict,
        "decision": decide(means["treatment"] - means["control"], ci, verdict),
        "by_category": {
            category: {
                "n": len(values["control"]),
                "control": round(sum(values["control"]) / len(values["control"]), 4),
                "treatment": round(
                    sum(values["treatment"]) / len(values["treatment"]), 4
                ),
            }
            for category, values in sorted(by_category.items())
        },
    }


# ---------------------------------------------------------------- seal gate


def gate(root: Path, split: str = SPLIT_NAME, allow_spent: bool = False) -> dict[str, Any]:
    """Refuse to run unless the seal describes an untouched split."""
    problems = seal.check(root)
    if problems:
        raise SystemExit("seal drift, refusing to run:\n  " + "\n  ".join(problems))
    seal_payload = json.loads(seal.SEAL_PATH.read_text(encoding="utf-8"))
    entry = seal_payload["splits"].get(split)
    if entry is None:
        raise SystemExit(f"split {split!r} is not in the seal")
    verdict = entry["verdict"]
    if verdict != REQUIRED_VERDICT and not allow_spent:
        raise SystemExit(
            f"split {split!r} reads {verdict!r}, not {REQUIRED_VERDICT!r}; "
            "a confirmatory run needs a clean slice (or --allow-spent)"
        )
    return {
        "name": split,
        "n": entry["n"],
        "ids_sha256": entry["ids_sha256"],
        "dataset_sha256": entry["dataset_sha256"],
        "verdict_at_start": verdict,
        "seal_milestone": seal_payload.get("milestone"),
    }


def slice_ids(
    root: Path,
    split: str = SPLIT_NAME,
    conversations: Iterable[str] | None = None,
    allow_spent: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """The sealed ids, re-derived and hash-checked before any model call."""
    info = gate(root, split, allow_spent=allow_spent)
    meta = seal.load_beam(root)
    if not meta:
        raise SystemExit("no BEAM question files found")
    if conversations is not None:
        if not allow_spent:
            raise SystemExit("--conversations overrides the sealed slice; pass --allow-spent")
        wanted = {str(c) for c in conversations}
        ids = [
            qid
            for qid in seal.beam_ids_for(meta, seal.BEAM_SCALES)
            if meta[qid]["conversation"] in wanted
        ]
    else:
        # The split's definition, restated here; the hash check below is what
        # makes a drift in this restatement fail loudly instead of silently
        # running a different slice.
        ids = beam_slice_ids(meta)
        if len(ids) != info["n"]:
            raise SystemExit(
                f"split {split!r}: rebuilt {len(ids)} ids, seal says {info['n']}"
            )
        if seal.sha256_of_ids(ids) != info["ids_sha256"]:
            raise SystemExit(f"split {split!r}: rebuilt ids hash does not match the seal")
    actual = {
        **info,
        "n": len(ids),
        "ids_sha256": seal.sha256_of_ids(ids),
        "sealed_n": info["n"],
        "sealed_ids_sha256": info["ids_sha256"],
    }
    return ids, actual


def beam_slice_ids(meta: dict[str, dict[str, Any]]) -> list[str]:
    """100K conversations 2-20, the one conversation boundary BEAM has never spent."""
    return [
        qid
        for qid in seal.beam_ids_for(meta, ("100K",), (str(n) for n in range(2, 21)))
    ]


def limit_per_category(ids: Sequence[str], limit: int, meta: dict[str, dict[str, Any]]) -> list[str]:
    """First ``limit`` ids of every category, in id order (wiring smokes only)."""
    if limit <= 0:
        return list(ids)
    seen: dict[str, int] = {}
    kept: list[str] = []
    for qid in ids:
        category = meta[qid]["category"]
        if seen.get(category, 0) >= limit:
            continue
        seen[category] = seen.get(category, 0) + 1
        kept.append(qid)
    return kept


# ---------------------------------------------------------------- conversation I/O


def load_chat(chat_path: Path) -> list[dict[str, Any]]:
    """Flatten ``chat.json`` (three layouts across the four scales) into turns.

    Same shape the M23-audited adapter produced, so the retrieval path is
    unchanged; only the prompt, gold handling and scoring are new.
    """
    data = json.loads(chat_path.read_text(encoding="utf-8"))
    turns: list[dict[str, Any]] = []
    turn_num = 1
    for item in data:
        if not isinstance(item, dict):
            continue
        if "turns" in item:
            batches = [item]
        else:
            # 10M nests the same payload one level down (plan-X layout).
            batches = []
            for value in item.values():
                if isinstance(value, list):
                    batches.extend(value)
        for batch in batches:
            if not isinstance(batch, dict):
                continue
            for group in batch.get("turns", []):
                for message in group:
                    role = "user" if message.get("role", "").lower() == "user" else "assistant"
                    content = str(message.get("content", "")).strip()
                    if not content:
                        continue
                    turns.append(
                        {
                            "turn_id": turn_num,
                            "msg_id": message.get("id"),
                            "role": role,
                            "content": content,
                        }
                    )
                    turn_num += 1
    return turns


def ingest_turns(turns: Sequence[dict[str, Any]]) -> list[Any]:
    """Turn records into ``StructuredIR`` with paragraph-level chunks."""
    from artificial_memory.core.ir.structured import StructuredIR

    records = []
    for turn in turns:
        turn_id = turn["turn_id"]
        msg_id = turn.get("msg_id")
        role = turn["role"].upper()
        content = turn["content"]
        if len(content) <= 1500:
            chunks = [content]
        else:
            chunks = []
            current: list[str] = []
            current_len = 0
            for line in content.split("\n"):
                if (current_len + len(line) > 800 and line.startswith("#")) or (
                    current_len + len(line) > 1500 and current
                ):
                    chunks.append("\n".join(current))
                    current = [line]
                    current_len = len(line)
                else:
                    current.append(line)
                    current_len += len(line) + 1
            if current:
                chunks.append("\n".join(current))
        for part, chunk in enumerate(chunks):
            suffix = f", p{part + 1}" if len(chunks) > 1 else ""
            records.append(
                StructuredIR(
                    entity=role,
                    property="utterance",
                    value=chunk,
                    source=f"Turn {turn_id} (msg {msg_id}, {role}{suffix})",
                    raw_content=f"[{role} Turn {turn_id}]: {chunk}",
                    confidence=1.0,
                    metadata={"turn_id": turn_id, "msg_id": msg_id, "part": part},
                )
            )
    return records


def build_compiler(top_k_evidence: int) -> Any:
    from artificial_memory_gen.protein.protein_compiler import (
        ContextPolicy,
        ProteinContextCompiler,
    )

    return ProteinContextCompiler(
        policy=ContextPolicy(COMPILER_CONFIG["policy"]),
        top_k_evidence=top_k_evidence,
        enable_chain_retention=COMPILER_CONFIG["enable_chain_retention"],
        enable_state_synthesis=COMPILER_CONFIG["enable_state_synthesis"],
    )


def build_answerer(num_ctx: int) -> Any:
    from artificial_memory.research.benchmarks.llm import OllamaAnswerer

    return OllamaAnswerer(num_ctx=num_ctx)


class StubAnswerer:
    """No-model stand-in for ``--dry-run``: proves the wiring, claims nothing."""

    def answer(self, question_text: str, context: str) -> Any:
        class _Answer:
            text = "DRY RUN"

        return _Answer()


# ---------------------------------------------------------------- the run


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(
    root: Path,
    ids: Sequence[str],
    *,
    out_path: Path,
    split_info: dict[str, Any],
    answerer: Any,
    resume: bool = False,
    log: Any = print,
) -> dict[str, Any]:
    views = load_views(root, ids)
    gold = load_gold(root, views)
    meta = seal.load_beam(root)

    payload: dict[str, Any] = {}
    if resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        if payload.get("split", {}).get("ids_sha256") != split_info["ids_sha256"]:
            raise SystemExit("resume refused: the checkpoint is for a different slice")
    if payload:
        done = {record["question_id"] for record in payload["results"]}
        log(f"resume: {len(done)} questions already answered")
    else:
        from artificial_memory.research.benchmarks.llm import (
            FROZEN_MODEL,
            FROZEN_SEED,
            FROZEN_TEMPERATURE,
            frozen_config_sha256,
        )

        payload = {
            "milestone": "M24",
            "run_stamp": _stamp(),
            "model": FROZEN_MODEL,
            "temperature": FROZEN_TEMPERATURE,
            "seed": FROZEN_SEED,
            "config_sha256": frozen_config_sha256(),
            "num_ctx": getattr(answerer, "num_ctx", None),
            "reader_instruction": getattr(answerer, "instruction", None),
            "compiler": dict(COMPILER_CONFIG),
            "arms": {arm: dict(config) for arm, config in ARMS.items()},
            "split": dict(split_info),
            "scorer": {
                "rule": "per-rubric-item content-token coverage (4-char prefix stems)",
                "pass_threshold": PASS_THRESHOLD,
                "floor": FLOOR,
                "ceiling": CEILING,
            },
            "results": [],
        }
        done = set()

    compilers = {arm: build_compiler(config["top_k_evidence"]) for arm, config in ARMS.items()}
    pending = [view for view in views if view.qid not in done]
    log(f"questions: {len(views)} total, {len(pending)} to do")

    by_conversation: dict[str, list[QuestionView]] = {}
    for view in pending:
        by_conversation.setdefault(view.conversation, []).append(view)

    started = time.perf_counter()
    completed = 0
    for conversation, group in sorted(by_conversation.items(), key=lambda item: int(item[0])):
        chat_path = root / BEAM_ROOT / group[0].scale / conversation / "chat.json"
        records = ingest_turns(load_chat(chat_path))
        for index, view in enumerate(group):
            contexts = {
                arm: compilers[arm].compile(view.question_text, records).context_text
                for arm in ARMS
            }
            # Alternate the arm order so neither arm systematically pays for a
            # cold model or a cold cache on the first question of a conversation.
            order = ("control", "treatment") if index % 2 == 0 else ("treatment", "control")
            answers: dict[str, str] = {}
            for arm in order:
                answers[arm] = answerer.answer(view.question_text, contexts[arm]).text
            record = {
                "question_id": view.qid,
                "scale": view.scale,
                "conversation": view.conversation,
                "category": view.category,
                "question": view.question_text,
                "record_count": len(records),
                "context_tokens": {
                    arm: len(contexts[arm].split()) for arm in ARMS
                },
                "context_sha256": {arm: _sha(contexts[arm]) for arm in ARMS},
                "answers": answers,
                "scores": {arm: score_answer(gold[view.qid], answers[arm]) for arm in ARMS},
                "arm_order": list(order),
            }
            payload["results"].append(record)
            completed += 1
            if completed % 20 == 0 or completed == len(pending):
                payload["summary"] = summarise(payload["results"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                elapsed = time.perf_counter() - started
                rate = elapsed / completed if completed else 0.0
                log(
                    f"  {completed}/{len(pending)} done  "
                    f"control={payload['summary']['mean']['control']:.3f} "
                    f"treatment={payload['summary']['mean']['treatment']:.3f}  "
                    f"({rate:.1f}s/question)"
                )

    payload["summary"] = summarise(payload["results"])
    payload["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    payload["partial"] = bool(done)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default=SPLIT_NAME)
    parser.add_argument("--check", action="store_true", help="run the seal gate and exit")
    parser.add_argument("--conversations", default=None, help="e.g. 1 (needs --allow-spent)")
    parser.add_argument("--allow-spent", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="first N per category (smoke)")
    parser.add_argument("--dry-run", action="store_true", help="stub reader, no model")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    root = REPO
    conversations = None
    if args.conversations:
        conversations = [part.strip() for part in args.conversations.split(",") if part.strip()]
    ids, info = slice_ids(root, args.split, conversations, args.allow_spent)
    if conversations is not None:
        info = {**info, "name": f"conversations:{args.conversations}", "override": True}
    if args.limit:
        ids = limit_per_category(ids, args.limit, seal.load_beam(root))
        info = {
            **info,
            "n": len(ids),
            "ids_sha256": seal.sha256_of_ids(ids),
            "limit_per_category": args.limit,
        }
    print(
        f"split={info['name']} n={len(ids)} verdict_at_start={info['verdict_at_start']} "
        f"ids_sha256={info['ids_sha256'][:12]}"
        + (" (override)" if conversations is not None else "")
    )
    if args.check:
        print("gate passed")
        return 0

    out_path = Path(args.out) if args.out else OUT_ROOT / f"m24_confirmatory_{_stamp()}.json"
    answerer = StubAnswerer() if args.dry_run else build_answerer(args.num_ctx)
    payload = run(
        root,
        ids,
        out_path=out_path,
        split_info=info,
        answerer=answerer,
        resume=args.resume,
    )
    summary = payload["summary"]
    print(f"written: {out_path}")
    print(
        f"n={summary['n']} control={summary['mean']['control']:.4f} "
        f"treatment={summary['mean']['treatment']:.4f} delta={summary['delta']:+.4f}"
    )
    print(
        f"paired t p={summary['paired_t']['p']:.4g} | "
        f"delta 95% CI [{summary['delta_ci95']['low']:+.4f}, {summary['delta_ci95']['high']:+.4f}] | "
        f"mcnemar {summary['mcnemar']['control_only']} vs "
        f"{summary['mcnemar']['treatment_only']} p={summary['mcnemar']['p']:.4g} | "
        f"status={summary['endpoint_status']} decision={summary['decision']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
