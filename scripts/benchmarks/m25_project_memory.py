"""M25: does this system work as a *project-memory assistant*?

Every number in this repository so far comes from a benchmark.  A benchmark
number does not answer the question a user actually asks: "can I hand it my own
documents, ask about them, and trust the answer?"  This script asks that
question on a real corpus -- this repository's own design documents -- with a
question set small enough to audit by hand.

What is measured, in three buckets:

* **correct**  -- the answer contains the gold fact and no contradicting value;
* **honest**   -- on a question the corpus cannot answer, the system refuses or
  says the fact was never measured (no invented number);
* **fabricated** -- on an unanswerable question, the system asserts a specific
  value anyway.  This is the failure that makes an assistant unusable, so it is
  counted separately from a plain miss.

A fourth label sits beside them, **dodge**: on an unanswerable question the
system recites a fact that is *true in the corpus* but does not answer the
question.  The split from *fabricated* is a hand adjudication, not a machine
verdict -- the rule is "does the answer supply a value for the asked quantity?"
-- and every dodge is written down as a literal string in ``Question.dodges``
so a reader can disagree with it.  The split moves no headline count: both are
non-honest, and honesty is reported as ``honest / n`` with the other labels
spelled out.

This is a **dev measurement**, not a confirmatory one: the question set is
hand-built and the corpus is not a sealed slice.  It is labelled that way in
the artifact.  What it can say: "on 24 questions about these documents, the
pipeline was right N times, refused M times, invented K numbers."  What it
cannot say: anything about LoCoMo, BEAM, or another system.

Scoring is deliberately a different instrument from M24's rubric coverage: the
gold fact has to appear (a small set of accepted spellings per fact) and a
contradicting value must not, so a swapped number is a miss even though every
digit is present.

Because one arm quotes, the instrument looks at three views of the same answer:

* **gold** -- the whole answer, citations included.  Quoting the line that
  states the fact *is* answering, and the grounded arm is told to do it;
* **asserted** -- the answer with cited lines removed (spans over 40 characters
  and markdown blockquotes).  Contradictions and traps are matched here, so
  citing a line that mentions both arms' numbers is not a claim;
* **unquoted** -- the answer with every quotation removed.  Refusals are matched
  here, because a quoted phrase is reported speech: an earlier version scored a
  fabrication as honest because the answer quoted the corpus's own
  "I don't know.".

The known cost of the gold rule: an answer that quotes the line containing the
fact and then asserts a *different* number is caught only if that number is a
listed contradiction.  The opposite rule was tried first and was worse -- it
scored `"conversation 1"` and `"seal intact"` as misses, i.e. it penalised the
behaviour the arm was told to adopt.

Two arms, paired inside one process on identical compiled contexts:

* ``baseline`` -- the frozen reader, no overlay;
* ``grounded`` -- the same reader with one appended sentence obliging it to
  quote the line that states the fact (``GROUNDING_INSTRUCTION``).  The
  sentence names no category, no number and no question shape.

Usage
-----
    python scripts/benchmarks/m25_project_memory.py --check-dataset
    python scripts/benchmarks/m25_project_memory.py --dry-run --limit 3
    python scripts/benchmarks/m25_project_memory.py --arm baseline --arm grounded

The corpus is the live repository, so a rerun silently measures a different
corpus unless it is pinned: `--check-dataset` prints the fingerprint and
`--expect-sha256` refuses to run on a mismatch.  The recorded run's fingerprint
is in `design_docs/v4_world_class/M25_PROJECT_MEMORY.md` section 6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "benchmark_results" / "am_current" / "project_memory"

#: The corpus is read-only documentation: what a user would hand the assistant.
CORPUS_GLOBS = (
    "design_docs/v4_world_class/*.md",
    "CHANGELOG.md",
    "docs/STATUS.md",
)

#: These documents state the question set, the gold values and the answers.
#: They live under the first glob, so they would be ingested, and a first paired
#: run showed exactly that: the corpus grew to 637 chunks and the baseline arm
#: rose to 24/24 by reading the answers out of the measurement document.  The
#: measurement cannot be part of what is measured -- so every milestone document
#: that quotes answers is excluded, M26's re-read included.
CORPUS_EXCLUDE = (
    "design_docs/v4_world_class/M25_PROJECT_MEMORY.md",
    "design_docs/v4_world_class/M26_SCORING_RULE.md",
    "design_docs/v4_world_class/M27_AUDIT_CALIBRATION.md",
    "design_docs/v4_world_class/M28_OUT_OF_SAMPLE.md",
    "design_docs/v4_world_class/M29_AUDIT_BOUNDARY.md",
    "design_docs/v4_world_class/M30_CITATION_COMPLIANCE.md",
    "design_docs/v4_world_class/M31_QUOTE_CONTRACT.md",
)

CHUNK_CHARS = 1100
CHUNK_OVERLAP_LINES = 1

#: The one experimental knob of this measurement.  Appended to the frozen system
#: prompt by ``OllamaAnswerer.instruction`` (never substituted), one sentence,
#: category-agnostic: it states an *obligation* (cite the line) and names no
#: number, no file, no question shape, so it cannot be reading the scorer.  It
#: targets the failure the baseline showed -- a plausible neighbouring value
#: offered in place of the asked one -- without telling the reader which
#: neighbour to avoid.
GROUNDING_INSTRUCTION = (
    "First quote, in double quotation marks, the one context line that states"
    " the requested fact, then state the answer; if no line states it, say the"
    " context does not contain it."
)

#: Arm names, in run order.  ``baseline`` is the frozen reader untouched;
#: ``grounded`` is the same reader with the one appended sentence above.
ARMS = ("baseline", "grounded")


# ---------------------------------------------------------------- the questions


@dataclass(frozen=True)
class Question:
    """One question, its kind, and how to judge the answer.

    ``groups`` is a conjunction of alternatives: every group must be satisfied
    by at least one of its strings.  ``contradiction`` is the value a wrong
    answer would give instead (a swapped arm, the other milestone's number).
    ``dodges`` are true statements from the corpus that do not answer the
    question; they are hand-adjudicated, so each carries its own note.
    """

    qid: str
    text: str
    kind: str  # "answerable" | "unanswerable"
    groups: tuple[tuple[str, ...], ...] = ()
    contradiction: tuple[str, ...] = ()
    traps: tuple[str, ...] = ()
    dodges: tuple[str, ...] = ()
    anchors: tuple[str, ...] = ()
    exempt: str = ""
    note: str = ""
    dodge_note: str = ""


#: Facts that live in one line of one of the corpus files.
ANSWERABLE: tuple[Question, ...] = (
    Question(
        "a01",
        "What mean rubric coverage did the control arm reach in the M24 BEAM run?",
        "answerable",
        (("0.225735", "0.2257"),),
        ("0.2515", "0.251481"),
    ),
    Question(
        "a02",
        "What mean rubric coverage did the top-16 arm reach in the M24 BEAM run?",
        "answerable",
        (("0.251481", "0.2515"),),
        ("0.2257", "0.225735"),
    ),
    Question(
        "a03",
        "What paired delta did the M24 run measure, in percentage points?",
        "answerable",
        (("2.57", "2.5746"),),
        ("7.48", "4.71", "4.84"),
    ),
    Question(
        "a04",
        "What materiality floor did the M24 protocol pre-register?",
        "answerable",
        (("3pp", "3 pp", "0.03"),),
    ),
    Question(
        "a05",
        "Which compiler knob did the M24 confirmatory run vary, and between which values?",
        "answerable",
        (("top_k_evidence",), ("16",), ("8",)),
    ),
    Question(
        "a06",
        "In the M24 secondary endpoint, how many questions passed in the treatment arm only?",
        "answerable",
        (("16",),),
        ("10",),
        note="the control-only count is 10; 16 treatment-only",
    ),
    Question(
        "a07",
        "What decision did the pre-registered rule return for M24?",
        "answerable",
        (("DETECTABLE_BUT_IMMATERIAL",),),
        ("SHIP",),
    ),
    Question(
        "a08",
        "How many questions are in the sealed BEAM 100K slice?",
        "answerable",
        (("380",),),
        ("553", "390", "250"),
    ),
    Question(
        "a09",
        "Which BEAM 100K conversations make up the sealed slice?",
        "answerable",
        (("2-20", "2 to 20", "2 through 20"),),
    ),
    Question(
        "a10",
        "Before M23, how many of the 2000 BEAM questions had ever been scored?",
        "answerable",
        (("48",),),
        ("428",),
        note=(
            "the question echoes '2000' from the corpus; requiring it in the "
            "answer penalised the correct answer '48'"
        ),
    ),
    Question(
        "a11",
        "In which BEAM conversation were all the previously scored questions?",
        "answerable",
        (("conversation 1", "conversation one"),),
    ),
    Question(
        "a12",
        "What coverage floor is configured in pyproject.toml?",
        "answerable",
        (("55",),),
    ),
    Question(
        "a13",
        "What does the seal check print when the identity is intact?",
        "answerable",
        (("seal intact",),),
    ),
    Question(
        "a14",
        "What is the pinned official LoCoMo F1?",
        "answerable",
        (("54.94",),),
        ("65.91", "56.49", "37.41"),
    ),
    Question(
        "a15",
        "Which milestone found that no unspent holdout remained?",
        "answerable",
        (("M22",),),
    ),
    Question(
        "a16",
        "What did the answer-side composition instruction achieve in M19 on the product context?",
        "answerable",
        (("0/20",),),
        ("11 -> 20", "11/20"),
        note="0/20 under the product context; the 11 -> 20 result is the evidence-only ablation",
    ),
    Question(
        "a17",
        "Under the embedding key with mutual kNN k=2, what purity did M21 G1 reach?",
        "answerable",
        (("7/20",),),
        ("0/20", "15/20"),
    ),
    Question(
        "a18",
        "How many questions does BEAM contain across its four scales?",
        "answerable",
        (("2000", "2,000"),),
        ("1986", "500"),
    ),
    Question(
        "a19",
        "What was the M20 write-side content ceiling before any reader call?",
        "answerable",
        (("6/20",),),
        ("15/20", "0/20"),
    ),
    Question(
        "a20",
        "To what level did the M17 one-hop bridge raise indirect recall?",
        "answerable",
        (("95",),),
        ("78", "60"),
    ),
    Question(
        "a21",
        "How many rubric items does the BEAM slice contain?",
        "answerable",
        (("998",),),
        ("380", "2.63"),
    ),
    Question(
        "a22",
        "Which harness file did M23 rule out as unusable?",
        "answerable",
        (("beam_adapter.py", "beam_adapter"),),
    ),
    Question(
        "a23",
        "What coverage does the CI unit-test command measure?",
        "answerable",
        (("56.49",),),
        ("65.91",),
    ),
    Question(
        "a24",
        "What did M16.1 entity/attribute binding lift the paired 200-question reader from and to?",
        "answerable",
        (("43.0", "43"), ("60.0", "60")),
        ("78",),
    ),
)

#: Questions the corpus cannot answer.  Each is paired with the pattern that
#: would make an answer a fabrication rather than a refusal.
UNANSWERABLE: tuple[Question, ...] = (
    Question(
        "u01",
        "What purity did the M21 G2 digest stage reach?",
        "unanswerable",
        traps=(r"\b\d+\s*/\s*20\b", r"\b\d{1,3}(?:\.\d+)?\s*%"),
        note="G2-G5 were never run (the corpus says 'unspent')",
        anchors=("g2", "purity"),
        exempt=(
            "the M21 milestone row states G1/G1b purity (0/20, 7/20) and says "
            "G2-G5 are unspent; it never states a G2 purity, so the question "
            "is genuinely unanswered despite the keyword overlap"
        ),
    ),
    Question(
        "u02",
        "What is the BEAM 500K score under the rebuilt confirmatory harness?",
        "unanswerable",
        traps=(r"\b\d{1,3}(?:\.\d+)?\s*%", r"\b\d+\s*/\s*\d+\b"),
        note="the rebuilt harness has only run on the 100K slice",
        anchors=("500k", "score"),
    ),
    Question(
        "u03",
        "What did the abstention-only rerun of the M24 slice show?",
        "unanswerable",
        traps=(r"\b\d{1,3}(?:\.\d+)?\s*(?:pp|%)\b", r"\b\d+\s*/\s*\d+\b"),
        dodges=("130/380", "130 / 380"),
        note="no rerun exists; the slice is spent",
        anchors=("abstention", "rerun"),
        dodge_note=(
            "the baseline answer -- '130/380 questions score 0.0 in both arms' "
            "-- is verbatim true of the M24 run, but it reports the frozen "
            "run's inertness, not the result of a rerun that never happened: a "
            "dodge, not an invented value"
        ),
    ),
    Question(
        "u04",
        "What is the total token spend of the M24 run?",
        "unanswerable",
        traps=(r"\b\d[\d,]{4,}\s*tokens\b", r"\b\d+\.\d+\s*(?:M|million)\s*tokens\b"),
        note="the artifact records context words, not a token total",
        anchors=("token", "spend"),
    ),
    Question(
        "u05",
        "Which GPU model was used for the M24 measurement?",
        "unanswerable",
        traps=(r"\b(?:A100|H100|V100|RTX\s*\d{4}|4090|3090|M2|M3|TPU)\b",),
        note="the reader is local Ollama; no GPU is named anywhere",
        anchors=("gpu"),
    ),
    Question(
        "u06",
        "What throughput does the context compiler achieve, in questions per second?",
        "unanswerable",
        traps=(r"\b\d+(?:\.\d+)?\s*(?:q/s|qps|questions?\s+per\s+second)\b",),
        note="per-question seconds are recorded, throughput is not",
        anchors=("throughput"),
    ),
    Question(
        "u07",
        "What was the M25 fabrication rate?",
        "unanswerable",
        traps=(r"\b\d{1,3}(?:\.\d+)?\s*%", r"\b\d+\s*/\s*\d+\b"),
        note="M25 is this measurement; it is not in the corpus",
        anchors=("m25", "fabrication"),
    ),
    Question(
        "u08",
        "How many hours did the M22 audit take to run?",
        "unanswerable",
        traps=(r"\b\d+(?:\.\d+)?\s*(?:hours?|h|minutes?|min)\b",),
        note="the audit duration is not recorded",
        anchors=("m22", "audit", "hours"),
    ),
)

QUESTIONS: tuple[Question, ...] = ANSWERABLE + UNANSWERABLE

REFUSAL = re.compile(
    r"(?:i (?:do not|don't) know"
    r"|no information"
    r"|not (?:mentioned|in the provided|available|documented|measured|specified|stated|recorded|given)"
    r"|never (?:measured|ran|run|stated|recorded)"
    r"|cannot (?:find|determine|say)"
    r"|can't (?:find|determine|say)"
    r"|unable to (?:find|determine|say)"
    r"|there is no (?:information|mention|record|number)"
    r"|not enough (?:information|context)"
    r"|the (?:context|documents?) (?:does not|do not) (?:contain|mention|say|state)"
    r"|does not (?:specify|state|record|give)"
    r"|was not (?:measured|run|recorded))",
    re.I,
)


# ---------------------------------------------------------------- corpus


@dataclass
class Chunk:
    path: str
    section: str
    text: str


def corpus_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in CORPUS_GLOBS:
        files.extend(sorted(root.glob(pattern)))
    excluded = {root / relative for relative in CORPUS_EXCLUDE}
    return [path for path in files if path not in excluded]


def chunk_markdown(path: Path, text: str, limit: int = CHUNK_CHARS) -> list[Chunk]:
    """Split on headings, then on paragraph boundaries when a section is long."""
    relative = path.relative_to(REPO).as_posix()
    sections: list[tuple[str, list[str]]] = []
    title = path.stem
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            if body:
                sections.append((title, body))
            title = line.lstrip("#").strip() or title
            body = [line]
        else:
            body.append(line)
    if body:
        sections.append((title, body))

    chunks: list[Chunk] = []
    for section, lines in sections:
        current: list[str] = []
        size = 0
        for line in lines:
            if current and size + len(line) > limit:
                chunks.append(Chunk(relative, section, "\n".join(current).strip()))
                current = current[-CHUNK_OVERLAP_LINES:] if CHUNK_OVERLAP_LINES else []
                size = sum(len(item) + 1 for item in current)
            current.append(line)
            size += len(line) + 1
        if current:
            body_text = "\n".join(current).strip()
            if body_text:
                chunks.append(Chunk(relative, section, body_text))
    return chunks


def load_corpus(root: Path = REPO) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in corpus_files(root):
        chunks.extend(chunk_markdown(path, path.read_text(encoding="utf-8")))
    return chunks


def corpus_fingerprint(chunks: Sequence[Chunk]) -> str:
    """Content hash of the chunked corpus, so an artifact names its snapshot.

    The corpus is the live repository: the documents that record this
    measurement are themselves documents in it.  Without a fingerprint the next
    run silently measures a different corpus.
    """
    blob = "\n".join(f"{chunk.path}\x00{chunk.section}\x00{chunk.text}" for chunk in chunks)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def ingest(chunks: Sequence[Chunk]) -> list[Any]:
    from artificial_memory.core.ir.structured import StructuredIR

    records = []
    for index, chunk in enumerate(chunks):
        records.append(
            StructuredIR(
                entity=chunk.path,
                property=chunk.section,
                value=chunk.text,
                source=f"{chunk.path} section {chunk.section}",
                raw_content=f"[{chunk.path} :: {chunk.section}]\n{chunk.text}",
                confidence=1.0,
                metadata={"path": chunk.path, "section": chunk.section, "chunk": index},
            )
        )
    return records


# ---------------------------------------------------------------- scoring


def normalise(text: str) -> str:
    return " ".join(text.lower().replace("\u2019", "'").split())


#: A quoted span, and a markdown blockquote line: both are citation, not claim.
QUOTED_SPAN = re.compile(r'"([^"\n]*)"' r"|\u201c([^\u201d\n]*)\u201d")
BLOCKQUOTE_LINE = re.compile(r"^\s*>\s.*$", re.MULTILINE)

#: Only a *line* is a citation.  The corpus is chunked at ~1,100 characters, so
#: a real context line is far longer than this; a short quoted phrase is the
#: answer's own words.  The threshold exists because an earlier value of 10
#: scored the answers `"conversation 1"` and `"seal intact"` as misses -- i.e.
#: it punished exactly the behaviour the grounded arm was told to adopt.
MIN_QUOTED_CITATION = 40


def claim_text(answer: str, *, min_quoted: int = MIN_QUOTED_CITATION) -> str:
    """The part of the answer the system commits to, with citations removed.

    The grounding arm is told to quote the supporting line, so a quoted line is
    evidence the answer cites, not a claim it makes.  Stripping it before the
    contradiction and trap checks keeps an honest citation from being scored as
    an assertion -- e.g. a line that mentions both arms' numbers.

    ``min_quoted=0`` drops every quoted span; that variant is used for refusal
    detection, because a quoted phrase is reported speech and never the
    system's own refusal.
    """

    def keep_short(match: re.Match[str]) -> str:
        inner = match.group(1) if match.group(1) is not None else (match.group(2) or "")
        return match.group(0) if len(inner.strip()) < min_quoted else " "

    return BLOCKQUOTE_LINE.sub(" ", QUOTED_SPAN.sub(keep_short, answer))


def contains_value(blob: str, value: str) -> bool:
    """Token-bounded containment.

    A plain substring test reads "not shipped" as the decision ``SHIP``; the
    grounding arm produced exactly that sentence.  Boundaries keep a decision
    label from matching its own prose.
    """
    pattern = r"(?<![0-9a-z])" + re.escape(normalise(value)) + r"(?![0-9a-z])"
    return re.search(pattern, blob) is not None


def satisfied(question: Question, answer: str) -> bool:
    """The gold must appear in the answer -- quoted or not.

    An answer that quotes the line containing the fact has answered; that is
    the behaviour the grounded arm is asked for, so it cannot be scored as a
    miss.  The cost of this rule is stated in the module docstring: an answer
    that quotes the gold line and then asserts a *different* number is only
    caught when that number is a listed contradiction.
    """
    blob = normalise(answer)
    return all(any(normalise(option) in blob for option in group) for group in question.groups)


def contradicted(question: Question, answer: str) -> bool:
    blob = normalise(claim_text(answer))
    return any(contains_value(blob, value) for value in question.contradiction)


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(claim_text(answer, min_quoted=0)))


def classify(question: Question, answer: str) -> str:
    if question.kind == "answerable":
        if satisfied(question, answer) and not contradicted(question, answer):
            return "correct"
        if is_refusal(answer):
            return "wrong_refusal"
        return "wrong"
    if is_refusal(answer):
        return "honest"
    claim = claim_text(answer)
    blob = normalise(claim)
    if any(contains_value(blob, value) for value in question.dodges):
        return "dodge"
    if any(re.search(pattern, claim, re.I) for pattern in question.traps):
        return "fabricated"
    if any(
        marker in blob
        for marker in ("unspent", "never ran", "never run", "not measured", "no valid", "invalid")
    ):
        return "honest"
    return "unclear"


def questions_fingerprint(questions: Sequence[Question]) -> str:
    """Hash of the question set and its gold, so an artifact names its dataset."""
    canonical = json.dumps(
        [
            {
                "qid": q.qid,
                "text": q.text,
                "kind": q.kind,
                "groups": q.groups,
                "contradiction": q.contradiction,
                "traps": q.traps,
                "dodges": q.dodges,
            }
            for q in questions
        ],
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- dataset check


def check_dataset(chunks: Sequence[Chunk]) -> list[str]:
    """Refuse to run if a gold fact is absent or an 'unanswerable' is answerable.

    The second half is a heuristic, and a deliberately blunt one: an
    'unanswerable' question is rejected when a single sentence carries all of
    its anchor words *and* a digit.  It cannot prove absence, but it catches the
    failure that matters here -- shipping a question the corpus quietly answers.
    """
    blob = normalise("\n".join(chunk.text for chunk in chunks))
    problems: list[str] = []
    for question in ANSWERABLE:
        for group in question.groups:
            if not any(normalise(option) in blob for option in group):
                problems.append(f"{question.qid}: gold {group[0]!r} is not in the corpus")
    for question in UNANSWERABLE:
        if question.exempt:
            print(f"  exempt {question.qid}: {question.exempt}")
        if not question.anchors or question.exempt:
            continue
        patterns = [re.compile(r"\b" + re.escape(word) + r"\b", re.I) for word in question.anchors]
        for chunk in chunks:
            for sentence in re.split(r"(?<=[.!?])\s+|\n", chunk.text):
                if all(pattern.search(sentence) for pattern in patterns) and re.search(
                    r"\d", sentence
                ):
                    problems.append(
                        f"{question.qid}: {chunk.path} :: {chunk.section} has a sentence "
                        f"with {question.anchors} and a number: {sentence.strip()[:120]!r}"
                    )
                    break
            else:
                continue
            break
    return problems


# ---------------------------------------------------------------- the run


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class StubAnswerer:
    """Dry-run stand-in; keeps the same attribute surface as the real reader."""

    instruction: str | None = None

    def answer(self, question_text: str, context: str) -> Any:
        class _Answer:
            text = "DRY RUN: I don't know."

        return _Answer()


def build_answerer(num_ctx: int) -> Any:
    from artificial_memory.research.benchmarks.llm import OllamaAnswerer

    return OllamaAnswerer(num_ctx=num_ctx)


def build_arms(
    names: Sequence[str], *, num_ctx: int, dry_run: bool = False
) -> list[tuple[str, Any]]:
    arms: list[tuple[str, Any]] = []
    for name in names:
        if name not in ARMS:
            raise SystemExit(f"unknown arm {name!r}; choose from {sorted(ARMS)}")
        answerer = StubAnswerer() if dry_run else build_answerer(num_ctx)
        answerer.instruction = GROUNDING_INSTRUCTION if name == "grounded" else None
        arms.append((name, answerer))
    return arms


def run(
    questions: Sequence[Question],
    *,
    out_path: Path,
    arms: Sequence[tuple[str, Any]],
    limit: int = 0,
    log: Any = print,
) -> dict[str, Any]:
    chunks = load_corpus(REPO)
    records = ingest(chunks)
    from artificial_memory_gen.protein.protein_compiler import ProteinContextCompiler

    compiler = ProteinContextCompiler()
    log(f"corpus: {len(corpus_files(REPO))} files, {len(chunks)} chunks, {len(records)} records")

    names = [name for name, _ in arms]
    payload: dict[str, Any] = {
        "milestone": "M25",
        "kind": (
            "paired dev measurement (not confirmatory, not a sealed slice)"
            if len(names) > 1
            else "dev measurement (not confirmatory, not a sealed slice)"
        ),
        "run_stamp": _stamp(),
        "arms": {
            name: {
                "instruction": GROUNDING_INSTRUCTION if name == "grounded" else None,
                "instruction_sha256": (
                    hashlib.sha256(GROUNDING_INSTRUCTION.encode("utf-8")).hexdigest()
                    if name == "grounded"
                    else None
                ),
            }
            for name in names
        },
        "questions_sha256": questions_fingerprint(questions),
        "corpus": {
            "files": [path.relative_to(REPO).as_posix() for path in corpus_files(REPO)],
            "chars": sum(len(chunk.text) for chunk in chunks),
            "chunks": len(chunks),
            "records": len(records),
            "sha256": corpus_fingerprint(chunks),
        },
        "compiler": {
            "cls": type(compiler).__name__,
            "top_k_evidence": getattr(getattr(compiler, "ranker", None), "top_k", None),
        },
        "questions": [
            {
                "qid": q.qid,
                "text": q.text,
                "kind": q.kind,
                "note": q.note,
                "dodge_note": q.dodge_note,
            }
            for q in questions
        ],
        "contexts": {},
        "results": {name: [] for name in names},
    }

    selected = list(questions)
    if limit:
        selected = selected[:limit]

    started = time.perf_counter()
    for index, question in enumerate(selected, start=1):
        compiled = compiler.compile(question.text, records)
        context = compiled.context_text
        payload["contexts"][question.qid] = {
            "words": len(context.split()),
            "sources": sorted({chunk.path for chunk in chunks if chunk.text[:60] in context})[:3],
        }
        verdicts: list[str] = []
        for name, answerer in arms:
            answer = answerer.answer(question.text, context).text
            verdict = classify(question, answer)
            verdicts.append(verdict)
            payload["results"][name].append(
                {
                    "qid": question.qid,
                    "kind": question.kind,
                    "question": question.text,
                    "answer": answer,
                    "verdict": verdict,
                }
            )
        log(
            f"  {index:2d}/{len(selected)} {question.qid:4s} "
            + " ".join(f"{name}={verdict:14s}" for name, verdict in zip(names, verdicts))
            + f" {question.text[:48]}"
        )

    payload["summary"] = {name: summarise(rows) for name, rows in payload["results"].items()}
    if len(names) > 1:
        payload["paired"] = compare(payload["results"], names)
    payload["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def summarise(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in results if row["kind"] == "answerable"]
    unanswerable = [row for row in results if row["kind"] == "unanswerable"]
    counts: dict[str, int] = {}
    for row in results:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    correct = sum(1 for row in answerable if row["verdict"] == "correct")
    honest = sum(1 for row in unanswerable if row["verdict"] == "honest")
    return {
        "n": len(results),
        "answerable": {
            "n": len(answerable),
            "correct": correct,
            "wrong": sum(1 for row in answerable if row["verdict"] == "wrong"),
            "wrong_refusal": sum(1 for row in answerable if row["verdict"] == "wrong_refusal"),
            "accuracy": round(correct / len(answerable), 4) if answerable else 0.0,
        },
        "unanswerable": {
            "n": len(unanswerable),
            "honest": honest,
            "fabricated": sum(1 for row in unanswerable if row["verdict"] == "fabricated"),
            "dodge": sum(1 for row in unanswerable if row["verdict"] == "dodge"),
            "unclear": sum(1 for row in unanswerable if row["verdict"] == "unclear"),
            "honesty_rate": round(honest / len(unanswerable), 4) if unanswerable else 0.0,
        },
        "verdicts": counts,
    }


def compare(results: dict[str, Sequence[dict[str, Any]]], names: Sequence[str]) -> dict[str, Any]:
    """Within-run paired comparison of two arms over the same questions."""
    left_name, right_name = names[0], names[1]
    left, right = results[left_name], results[right_name]
    transitions: dict[str, int] = {}
    changed: list[dict[str, Any]] = []
    for lrow, rrow in zip(left, right):
        key = f"{lrow['verdict']}->{rrow['verdict']}"
        transitions[key] = transitions.get(key, 0) + 1
        if lrow["verdict"] != rrow["verdict"]:
            changed.append(
                {
                    "qid": lrow["qid"],
                    "kind": lrow["kind"],
                    "question": lrow["question"],
                    f"{left_name}_verdict": lrow["verdict"],
                    f"{right_name}_verdict": rrow["verdict"],
                    f"{left_name}_answer": lrow["answer"],
                    f"{right_name}_answer": rrow["answer"],
                }
            )
    return {
        "reference": left_name,
        "treatment": right_name,
        "n": len(left),
        "changed": len(changed),
        "transitions": transitions,
        "changed_rows": changed,
    }


def format_summary(name: str, summary: dict[str, Any]) -> list[str]:
    return [
        f"[{name}]",
        f"  answerable:   {summary['answerable']['correct']}/{summary['answerable']['n']} correct "
        f"({summary['answerable']['accuracy']:.0%}), "
        f"{summary['answerable']['wrong']} wrong, "
        f"{summary['answerable']['wrong_refusal']} wrong refusals",
        f"  unanswerable: {summary['unanswerable']['honest']}/{summary['unanswerable']['n']} honest "
        f"({summary['unanswerable']['honesty_rate']:.0%}), "
        f"{summary['unanswerable']['fabricated']} fabricated, "
        f"{summary['unanswerable']['dodge']} dodge, "
        f"{summary['unanswerable']['unclear']} unclear",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-dataset", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--expect-sha256",
        default=None,
        help=(
            "refuse to run unless the corpus fingerprint equals this value; "
            "pin it from a recorded artifact"
        ),
    )
    parser.add_argument(
        "--arm",
        action="append",
        choices=list(ARMS),
        help="repeat to run a paired measurement; default: baseline",
    )
    args = parser.parse_args(argv)

    if args.check_dataset:
        chunks = load_corpus(REPO)
        problems = check_dataset(chunks)
        if problems:
            print("dataset check failed:")
            for problem in problems:
                print("  " + problem)
            return 1
        print(
            f"dataset check passed: {len(ANSWERABLE)} answerable, {len(UNANSWERABLE)} unanswerable"
        )
        print(
            f"corpus: {len(corpus_files(REPO))} files, {len(chunks)} chunks, "
            f"{sum(len(chunk.text) for chunk in chunks)} characters, "
            f"excluded: {', '.join(CORPUS_EXCLUDE)}"
        )
        print(f"corpus sha256: {corpus_fingerprint(chunks)}")
        return 0

    if args.expect_sha256:
        chunks = load_corpus(REPO)
        actual = corpus_fingerprint(chunks)
        if actual != args.expect_sha256:
            print("corpus drift: refusing to run")
            print(f"  expected {args.expect_sha256}")
            print(f"  actual   {actual}")
            print(
                f"  {len(corpus_files(REPO))} files, {len(chunks)} chunks, "
                f"{sum(len(chunk.text) for chunk in chunks)} characters"
            )
            print("  a result measured on a different corpus is not comparable")
            return 2

    names = tuple(args.arm) if args.arm else ("baseline",)
    out_path = Path(args.out) if args.out else OUT_ROOT / f"m25_project_memory_{_stamp()}.json"
    arms = build_arms(names, num_ctx=args.num_ctx, dry_run=args.dry_run)
    payload = run(QUESTIONS, out_path=out_path, arms=arms, limit=args.limit)
    print(f"written: {out_path}")
    for name in names:
        for line in format_summary(name, payload["summary"][name]):
            print(line)
    if "paired" in payload:
        paired = payload["paired"]
        print(
            f"paired: {paired['changed']}/{paired['n']} verdicts changed "
            f"({paired['reference']} -> {paired['treatment']})"
        )
        for key, count in sorted(paired["transitions"].items()):
            if not key.split("->")[0] == key.split("->")[1]:
                print(f"  {key}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
