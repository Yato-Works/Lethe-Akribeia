"""The mypy ratchet must parse mypy's summary format, including singular forms."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_mypy_ratchet.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_mypy_ratchet", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parses_plural_error_summary() -> None:
    module = _load_script()

    summary = module.parse_summary(
        "Found 1087 errors in 98 files (checked 176 source files)"
    )

    assert summary == {"errors": 1087, "files": 98, "checked": 176}


def test_parses_singular_error_summary() -> None:
    module = _load_script()

    summary = module.parse_summary(
        "Found 1 error in 1 file (checked 1 source file)"
    )

    assert summary == {"errors": 1, "files": 1, "checked": 1}


def test_parses_clean_summary() -> None:
    module = _load_script()

    summary = module.parse_summary("Success: no issues found in 176 source files")

    assert summary == {"errors": 0, "files": 0, "checked": 176}


def test_rejects_output_without_a_summary() -> None:
    module = _load_script()

    with pytest.raises(ValueError, match="summary line"):
        module.parse_summary("mypy crashed before writing a summary")
