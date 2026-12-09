"""Import-time guards for the lazy runtime package.

``import artificial_memory.runtime`` must not build the engine graph. The facade
and its result types load on first attribute access via PEP 562.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

import artificial_memory.runtime as runtime_package
from artificial_memory.runtime.config import RuntimeConfig


def test_importing_the_package_does_not_load_the_facade() -> None:
    code = (
        "import sys\n"
        "import artificial_memory.runtime as rt\n"
        "assert 'ArtificialMemoryRuntime' in dir(rt)\n"
        "assert 'artificial_memory.runtime.facade' not in sys.modules\n"
        "assert 'artificial_memory.runtime.composition' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_config_is_imported_eagerly() -> None:
    assert runtime_package.__dict__["RuntimeConfig"] is RuntimeConfig


def test_attribute_access_loads_and_caches_the_facade() -> None:
    runtime_package.__dict__.pop("ArtificialMemoryRuntime", None)
    first = runtime_package.ArtificialMemoryRuntime
    assert "artificial_memory.runtime.facade" in sys.modules
    assert runtime_package.__dict__["ArtificialMemoryRuntime"] is first
    assert runtime_package.ArtificialMemoryRuntime is first


def test_all_exports_resolve() -> None:
    missing = [
        name for name in runtime_package.__all__ if not hasattr(runtime_package, name)
    ]
    assert missing == []


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="has no attribute"):
        runtime_package.not_a_real_export
