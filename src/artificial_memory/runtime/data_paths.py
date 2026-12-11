"""Stable per-user paths for local Lethe data."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LocalDataPaths:
    database: Path
    files: Path
    vector_index: Path


def user_data_directory() -> Path:
    """Return the OS-standard per-user application data directory."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "Lethe-Akribeia"
        return Path.home() / "AppData" / "Local" / "Lethe-Akribeia"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Lethe-Akribeia"
    base = os.environ.get("XDG_DATA_HOME")
    return (Path(base) if base else Path.home() / ".local" / "share") / "lethe-akribeia"


def resolve_local_data_paths(
    *,
    database: str | Path | None = None,
    files: str | Path | None = None,
    vector_index: str | Path | None = None,
    legacy_working_directory: str | Path | None = None,
) -> LocalDataPaths:
    """Resolve overrides, preserving existing working-directory installs.

    New installs store their data under the user's application data directory.
    Existing default-path data is preferred so upgrading does not silently make
    a user's memories appear to disappear.
    """
    root = user_data_directory()
    legacy_root = Path(legacy_working_directory or Path.cwd())

    raw_database = database or os.environ.get("DATABASE_PATH")
    if raw_database:
        db_path = Path(raw_database).expanduser()
    else:
        legacy_db = legacy_root / "memory.db"
        db_path = legacy_db if legacy_db.is_file() else root / "memory.db"

    raw_files = files or os.environ.get("MEMORY_FILES_PATH")
    if raw_files:
        files_path = Path(raw_files).expanduser()
    else:
        legacy_files = legacy_root / "memory_files"
        files_path = legacy_files if legacy_files.is_dir() else root / "files"

    raw_vector = vector_index or os.environ.get("VECTOR_INDEX_PATH")
    if raw_vector:
        vector_path = Path(raw_vector).expanduser()
    else:
        legacy_vector = legacy_root / "vector_index"
        vector_path = legacy_vector if legacy_vector.is_dir() else root / "vector-index"

    return LocalDataPaths(db_path, files_path, vector_path)
