"""Packaging guard: runtime data files must ship with the wheel.

The ontology registry is strict: a missing table raises ``OntologyError``
instead of silently returning an empty mapping. A wheel that omits these YAML
files is therefore not merely incomplete, it is broken at startup. These tests
pin the two places that make the data travel with the package: setuptools
``package-data`` and ``MANIFEST.in``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from artificial_memory.ontology.registry import _TABLE_NAMES, get_ontology

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _REPO_ROOT / "src" / "artificial_memory" / "ontology" / "data"
_SCHEMA = _REPO_ROOT / "src" / "artificial_memory" / "storage" / "schema.sql"


def test_every_declared_table_file_exists() -> None:
    missing = [
        f"{name}.yaml"
        for name in _TABLE_NAMES
        if not (_DATA_DIR / f"{name}.yaml").is_file()
    ]
    assert missing == []


def test_registry_loads_all_declared_tables() -> None:
    registry = get_ontology()
    assert set(_TABLE_NAMES) <= set(registry.table_names())


def test_pyproject_ships_ontology_data() -> None:
    doc = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = doc["tool"]["setuptools"]["package-data"]

    assert "data/*.yaml" in package_data["artificial_memory.ontology"]


def test_manifest_includes_ontology_data() -> None:
    manifest = (_REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "recursive-include src/artificial_memory/ontology/data *.yaml" in manifest


def test_sqlite_schema_is_packaged_for_installed_wheels() -> None:
    doc = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = doc["tool"]["setuptools"]["package-data"]
    manifest = (_REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert _SCHEMA.is_file()
    assert "schema.sql" in package_data["artificial_memory.storage"]
    assert "recursive-include src/artificial_memory/storage *.sql" in manifest
