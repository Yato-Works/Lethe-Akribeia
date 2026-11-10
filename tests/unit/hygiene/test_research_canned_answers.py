"""Canned-answer guard for the research package.

``artificial_memory_gen`` grew around a specific benchmark corpus, and some
fallbacks answer from hard-coded strings instead of deriving the value from
the record (e.g. ``"my cousin's wedding"``).  The watched-token guard does
not catch these because they are not persona names.

This guard scans executable lines only (comments and docstrings may discuss
examples) and uses a shrinking allowlist.  A listed file that no longer has a
canned answer must be removed from the allowlist, so the debt cannot hide
after it is fixed.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

_RESEARCH_ROOT = Path(__file__).resolve().parents[3] / "src" / "artificial_memory_gen"
_ALLOWLIST_FILE = Path(__file__).resolve().parent / "research_canned_answer_allowlist.yaml"

#: Exact corpus answers, plus the generic ``direct_ans = "..."`` shape that
#: introduced them.  Keep patterns narrow: derived f-strings are fine.
_CANNED_PATTERNS = (
    re.compile(r"my cousin'?s wedding", re.IGNORECASE),
    re.compile(r"I signed a contract with my first client", re.IGNORECASE),
    re.compile(r"I got my own set of sculpting tools", re.IGNORECASE),
    re.compile(r"direct_ans\s*=\s*[\"']", re.IGNORECASE),
)


def _load_allowlist() -> dict[str, str]:
    doc = yaml.safe_load(_ALLOWLIST_FILE.read_text(encoding="utf-8")) or {}
    allowed: dict[str, str] = {}
    for section, entries in doc.items():
        if isinstance(entries, dict):
            for rel_path, meta in entries.items():
                allowed[str(rel_path).replace("\\", "/")] = str(
                    (meta or {}).get("reason", section)
                )
    return allowed


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc and node.body and isinstance(node.body[0], ast.Expr):
                const = node.body[0]
                if isinstance(const.value, ast.Constant) and isinstance(const.value.value, str):
                    lines.update(
                        range(const.lineno, getattr(const, "end_lineno", const.lineno) + 1)
                    )
    return lines


def _scan() -> dict[str, list[tuple[int, str]]]:
    """Return ``{relative_path: [(line_no, line), ...]}`` for canned answers."""
    hits: dict[str, list[tuple[int, str]]] = {}
    for path in sorted(_RESEARCH_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            doc_lines = _docstring_lines(ast.parse(text))
        except SyntaxError:
            doc_lines = set()
        for line_no, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#") or line_no in doc_lines:
                continue
            if any(pattern.search(line) for pattern in _CANNED_PATTERNS):
                rel = str(path.relative_to(_RESEARCH_ROOT)).replace("\\", "/")
                hits.setdefault(rel, []).append((line_no, line.strip()))
    return hits


def test_no_unlisted_canned_answers() -> None:
    allowlist = _load_allowlist()
    hits = _scan()
    unlisted = {rel: rows for rel, rows in hits.items() if rel not in allowlist}
    assert not unlisted, (
        "Canned corpus answers leaked into research executable code:\n"
        + "\n".join(
            f"  - {rel}:{line_no}: {line}"
            for rel, rows in unlisted.items()
            for line_no, line in rows
        )
        + "\n\nDerive the value from the record, or add a justified temporary "
        "entry to tests/unit/hygiene/research_canned_answer_allowlist.yaml."
    )


def test_allowlist_is_shrinking() -> None:
    """A listed file that no longer has a canned answer must be removed."""
    allowlist = _load_allowlist()
    hits = _scan()
    stale = [rel for rel in allowlist if rel not in hits]
    assert not stale, (
        "Stale canned-answer allowlist entries (the debt is gone): "
        f"{stale}. Remove them to keep the allowlist shrinking."
    )


def test_allowlist_entries_point_at_existing_files() -> None:
    allowlist = _load_allowlist()
    stale = [rel for rel in allowlist if not (_RESEARCH_ROOT / rel).is_file()]
    assert not stale, f"Allowlist references missing files: {stale}"
