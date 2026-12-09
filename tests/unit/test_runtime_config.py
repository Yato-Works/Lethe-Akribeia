"""Structural guards for the extracted ``RuntimeConfig`` module.

The config used to live in ``runtime/facade.py``. It now lives in
``runtime/config.py`` and is re-exported from both the facade and the package so
existing imports keep working.
"""

from __future__ import annotations

from pathlib import Path

import artificial_memory.runtime.config as config_module
import artificial_memory.runtime.facade as facade_module
from artificial_memory.runtime import RuntimeConfig as PackageRuntimeConfig
from artificial_memory.runtime.config import RuntimeConfig
from artificial_memory.runtime.facade import RuntimeConfig as FacadeRuntimeConfig


def test_config_is_the_same_class_everywhere() -> None:
    assert RuntimeConfig is FacadeRuntimeConfig
    assert RuntimeConfig is PackageRuntimeConfig


def test_facade_no_longer_defines_the_config() -> None:
    source = Path(facade_module.__file__).read_text(encoding="utf-8")
    assert "class RuntimeConfig:" not in source
    assert "from artificial_memory.runtime.config import RuntimeConfig" in source


def test_config_module_owns_environment_parsing() -> None:
    source = Path(config_module.__file__).read_text(encoding="utf-8")
    assert "def from_env" in source
    assert "def __post_init__" in source


def test_config_keeps_the_documented_defaults() -> None:
    config = RuntimeConfig()
    assert config.database_path == "memory.db"
    assert config.retrieval_strategy == "classic"
    assert config.lexical_recall is True
    assert config.conflict_surfacing is False
    assert config.enable_deterministic is True
