"""CLI backup/restore integration checks use only temporary SQLite files."""

from __future__ import annotations

import sqlite3

from click.testing import CliRunner

from artificial_memory.cli.main import cli
from artificial_memory.storage.sqlite_store import SQLiteMemoryStore


def _paths(tmp_path, database) -> dict[str, str]:
    return {
        "DATABASE_PATH": str(database),
        "MEMORY_FILES_PATH": str(tmp_path / "memory-files"),
        "VECTOR_INDEX_PATH": str(tmp_path / "vector-index"),
    }


def _make_database(path, value: str) -> None:
    store = SQLiteMemoryStore(path)
    with store._transaction() as connection:
        connection.execute("CREATE TABLE backup_probe (value TEXT NOT NULL)")
        connection.execute("INSERT INTO backup_probe (value) VALUES (?)", (value,))
    store.close()


def test_backup_restore_round_trip_and_corrupt_backup_rejection(tmp_path) -> None:
    source = tmp_path / "source.db"
    destination = tmp_path / "restored.db"
    backup_path = tmp_path / "backup" / "snapshot.db"
    corrupt_path = tmp_path / "corrupt.db"
    _make_database(source, "source data")
    _make_database(destination, "old destination data")
    runner = CliRunner()

    backup_result = runner.invoke(
        cli,
        ["--db", str(source), "backup", str(backup_path)],
        env=_paths(tmp_path, source),
    )
    assert backup_result.exit_code == 0, backup_result.output
    assert backup_path.is_file()

    corrupt_path.write_text("not a SQLite database", encoding="utf-8")
    invalid_restore = runner.invoke(
        cli,
        ["--db", str(destination), "restore", str(corrupt_path), "--yes"],
        env=_paths(tmp_path, destination),
    )
    assert invalid_restore.exit_code != 0

    valid_restore = runner.invoke(
        cli,
        ["--db", str(destination), "restore", str(backup_path), "--yes"],
        env=_paths(tmp_path, destination),
    )
    assert valid_restore.exit_code == 0, valid_restore.output
    with sqlite3.connect(destination) as restored:
        value = restored.execute("SELECT value FROM backup_probe").fetchone()[0]
    assert value == "source data"
