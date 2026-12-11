"""Import-time guards for the lazy top-level package and the CLI.

Importing ``artificial_memory`` must not build the model/interface graph, and
``python -m artificial_memory --help`` must not build the runtime graph or pull
in the memory package. Both are resolved on use via PEP 562 / deferred imports.
"""

from __future__ import annotations

import subprocess
import sys
import json

import pytest

import artificial_memory
from artificial_memory.core.models import Project as _Project


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )


def test_importing_the_package_does_not_load_models() -> None:
    result = _run(
        "import sys\n"
        "import artificial_memory\n"
        "assert 'artificial_memory.core.models' not in sys.modules\n"
        "assert 'artificial_memory.core.interfaces' not in sys.modules\n"
    )
    assert result.returncode == 0, result.stderr


def test_from_import_resolves_lazily() -> None:
    result = _run(
        "import sys\n"
        "from artificial_memory import Project, MemoryStore\n"
        "assert 'artificial_memory.core.models' in sys.modules\n"
        "assert Project.__name__ == 'Project'\n"
        "assert MemoryStore.__name__ == 'MemoryStore'\n"
    )
    assert result.returncode == 0, result.stderr


def test_help_does_not_build_the_runtime_graph() -> None:
    result = _run(
        "import sys\n"
        "from click.testing import CliRunner\n"
        "from artificial_memory.cli.main import cli\n"
        "res = CliRunner().invoke(cli, ['--help'])\n"
        "assert res.exit_code == 0, res.output\n"
        "assert 'Usage' in res.output\n"
        "assert 'artificial_memory.runtime.facade' not in sys.modules\n"
        "assert 'artificial_memory.core.models' not in sys.modules\n"
        "assert 'artificial_memory.memory' not in sys.modules\n"
    )
    assert result.returncode == 0, result.stderr


def test_module_entrypoint_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "artificial_memory", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout


def test_setup_prints_json_without_initializing_storage(tmp_path) -> None:
    from click.testing import CliRunner
    from artificial_memory.cli.main import cli

    database = tmp_path / "setup-must-not-create.db"
    result = CliRunner().invoke(
        cli,
        ["setup"],
        env={
            "DATABASE_PATH": str(database),
            "MEMORY_FILES_PATH": str(tmp_path / "files"),
            "VECTOR_INDEX_PATH": str(tmp_path / "vectors"),
        },
    )

    assert result.exit_code == 0, result.output
    config = json.loads(result.stdout)
    assert config["mcpServers"]["lethe-akribeia"]["args"] == [
        "-m", "artificial_memory.mcp"
    ]
    assert not database.exists()


def test_attribute_is_cached_after_first_access() -> None:
    artificial_memory.__dict__.pop("Project", None)
    first = artificial_memory.Project
    assert first is _Project
    assert artificial_memory.__dict__["Project"] is first
    assert artificial_memory.Project is first


def test_all_exports_resolve() -> None:
    missing = [
        name for name in artificial_memory.__all__ if not hasattr(artificial_memory, name)
    ]
    assert missing == []


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="has no attribute"):
        artificial_memory.not_a_real_export
