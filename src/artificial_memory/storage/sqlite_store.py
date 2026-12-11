from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from artificial_memory.core.models import (
    Association,
    AssociationType,
    BeliefState,
    CompressionEvent,
    CompressionMethod,
    ContextIRRecord,
    Conversation,
    ConversationStatus,
    Decision,
    EvolutionEventRecord,
    IRType,
    LegacyOwnerClaim,
    Memory,
    MemoryStatus,
    MemoryType,
    MemoryVersion,
    Message,
    MessageRole,
    Project,
    RecallEvent,
    RecallLevel,
    ResolutionLevel,
    TokenUsage,
    Topic,
    monotonic_now,
)

logger = logging.getLogger(__name__)


class SQLiteMemoryStore:
    """SQLite implementation of MemoryStore."""

    dialect = "sqlite"

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # A single connection is shared across threads (``check_same_thread``
        # is off). SQLite serialises individual statements, but a multi-
        # statement transaction is not atomic from another thread's view, so
        # every statement takes this re-entrant lock. RLock lets the code
        # inside ``_transaction`` keep issuing statements on the held handle.
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self) -> None:
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._execute("PRAGMA foreign_keys = ON")
        self._execute("PRAGMA journal_mode = WAL")
        self._execute("PRAGMA synchronous = NORMAL")
        # Wait instead of failing immediately when another process holds the
        # write lock; WAL still allows concurrent readers.
        self._execute("PRAGMA busy_timeout = 5000")
        self._apply_schema_if_needed()

    def _apply_schema_if_needed(self) -> None:
        # Check if tables already exist
        cursor = self._execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='projects'"
        )
        if cursor.fetchone() is None:
            self._apply_schema()
        else:
            self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Lightweight forward migrations for existing databases.

        - Adds owner-scoped projects/topics (per-user isolation)
        - Creates belief_states / evolution_events tables if missing (P0-4, P0-5)
        - Adds policy_version / algorithm_version to memory_versions (P0-7)
        """
        self._migrate_owner_isolation()

        with self._transaction() as conn:
            # New tables (safe if they already exist)
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS belief_states (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    belief_key TEXT NOT NULL UNIQUE,
                    proposition TEXT NOT NULL,
                    status TEXT DEFAULT 'accepted',
                    confidence REAL DEFAULT 0.5,
                    supporting_evidence TEXT,
                    contradicting_evidence TEXT,
                    source_memories TEXT,
                    valid_from TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    valid_until TIMESTAMP,
                    revision INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_belief_states_key ON belief_states(belief_key);
                CREATE INDEX IF NOT EXISTS idx_belief_states_status ON belief_states(status);

                CREATE TABLE IF NOT EXISTS evolution_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                    operation TEXT NOT NULL,
                    source_memory_ids TEXT,
                    target_memory_id INTEGER REFERENCES memories(id) ON DELETE SET NULL,
                    description TEXT,
                    old_content TEXT,
                    new_content TEXT,
                    metadata_json TEXT,
                    triggered_by TEXT DEFAULT 'auto',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_evolution_events_memory ON evolution_events(memory_id);
                CREATE INDEX IF NOT EXISTS idx_evolution_events_operation ON evolution_events(operation);
                CREATE INDEX IF NOT EXISTS idx_evolution_events_created ON evolution_events(created_at);
            """)

            # Add new columns to memory_versions if missing
            existing_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(memory_versions)").fetchall()
            }
            if "policy_version" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memory_versions ADD COLUMN policy_version TEXT DEFAULT 'decision-v1'"
                )
            if "algorithm_version" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memory_versions ADD COLUMN algorithm_version TEXT DEFAULT 'rule-compressor-v1'"
                )

    @staticmethod
    def _has_unique_constraint(
        conn: sqlite3.Connection, table: str, column: str
    ) -> bool:
        """True if ``table`` has an inline single-column UNIQUE constraint.

        SQLite cannot drop an inline ``UNIQUE`` constraint, so this detection
        is what triggers the table rebuild. Only constraint-backed indexes
        (``origin == 'u'``) count; user-created indexes are left alone.
        """
        for index in conn.execute(f"PRAGMA index_list({table})").fetchall():
            if not index["unique"] or index["origin"] != "u":
                continue
            columns = [
                info["name"]
                for info in conn.execute(f"PRAGMA index_info({index['name']})")
            ]
            if columns == [column]:
                return True
        return False

    def _migrate_owner_isolation(self) -> None:
        """Rebuild projects/topics with ``owner_id`` and scoped uniqueness.

        ``projects.name`` and ``topics.path`` used to be globally unique. The
        tables are copied into new definitions and renamed back, preserving
        ids and all dependent rows; foreign keys are disabled only for the
        swap and verified before the migration commits.
        """
        conn = self._conn
        if conn is None:
            raise RuntimeError("SQLite store is not initialized")
        table_names = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        # ``_migrate_schema`` is also called directly on old databases that may
        # predate projects/topics entirely (e.g. a memory_versions-only file).
        if "projects" not in table_names or "topics" not in table_names:
            return
        project_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(projects)")
        }
        topic_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(topics)")
        }
        needs_rebuild = (
            "owner_id" not in project_columns
            or "owner_id" not in topic_columns
            or self._has_unique_constraint(conn, "projects", "name")
            or self._has_unique_constraint(conn, "topics", "path")
        )
        if not needs_rebuild:
            return

        project_owner = "owner_id" if "owner_id" in project_columns else "NULL"
        topic_owner = "owner_id" if "owner_id" in topic_columns else "NULL"

        def quote(identifier: str) -> str:
            return '"' + identifier.replace('"', '""') + '"'

        # Views are validated whenever a table they reference is dropped or
        # renamed, so they must be removed for the swap and restored after.
        drop_views = "\n".join(
            f"DROP VIEW IF EXISTS {quote(row['name'])};"
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='view'"
            ).fetchall()
        )
        restore_views = "\n".join(
            f"{row['sql']};"
            for row in conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='view' AND sql IS NOT NULL"
            ).fetchall()
        )
        # Explicit indexes/triggers are dropped with the tables; replay them
        # before (re)creating the standard indexes so nothing is lost.
        restore_indexes = "\n".join(
            f"{row['sql']};"
            for row in conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL "
                "AND tbl_name IN ('projects', 'topics')"
            ).fetchall()
        )
        restore_triggers = "\n".join(
            f"{row['sql']};"
            for row in conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND sql IS NOT NULL "
                "AND tbl_name IN ('projects', 'topics')"
            ).fetchall()
        )

        conn.execute("PRAGMA foreign_keys = OFF")
        try:
            conn.executescript(
                f"""
                BEGIN;

                {drop_views}

                DROP TABLE IF EXISTS projects_owner_migration;
                CREATE TABLE projects_owner_migration (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner_id INTEGER,
                    name TEXT NOT NULL,
                    display_name TEXT,
                    description TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_active BOOLEAN DEFAULT 1
                );
                INSERT INTO projects_owner_migration
                    (id, owner_id, name, display_name, description,
                     created_at, updated_at, is_active)
                SELECT id, {project_owner}, name, display_name, description,
                       created_at, updated_at, is_active
                FROM projects;

                DROP TABLE IF EXISTS topics_owner_migration;
                CREATE TABLE topics_owner_migration (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    parent_id INTEGER REFERENCES topics(id) ON DELETE SET NULL,
                    owner_id INTEGER,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL,
                    description TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                INSERT INTO topics_owner_migration
                    (id, project_id, parent_id, owner_id, name, path,
                     description, created_at, updated_at)
                SELECT id, project_id, parent_id, {topic_owner}, name, path,
                       description, created_at, updated_at
                FROM topics;

                DROP TABLE topics;
                DROP TABLE projects;
                ALTER TABLE projects_owner_migration RENAME TO projects;
                ALTER TABLE topics_owner_migration RENAME TO topics;

                {restore_indexes}
                {restore_triggers}

                CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_owner_name
                    ON projects(COALESCE(owner_id, 0), name);
                CREATE INDEX IF NOT EXISTS idx_projects_name ON projects(name);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_topics_owner_path
                    ON topics(COALESCE(owner_id, 0), path);
                CREATE INDEX IF NOT EXISTS idx_topics_project ON topics(project_id);
                CREATE INDEX IF NOT EXISTS idx_topics_path ON topics(path);
                CREATE INDEX IF NOT EXISTS idx_topics_parent ON topics(parent_id);
                CREATE INDEX IF NOT EXISTS idx_topics_owner ON topics(owner_id);

                {restore_views}
                """
            )
            violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise RuntimeError(
                    "owner isolation migration introduced foreign key "
                    f"violations: {[tuple(row) for row in violations[:5]]}"
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON")

    def _apply_schema(self) -> None:
        schema_path = Path(__file__).parent.parent.parent.parent / "scripts" / "schema.sql"
        if schema_path.exists():
            with open(schema_path) as f:
                script = f.read()
            with self._lock:
                assert self._conn is not None
                self._conn.executescript(script)
        else:
            raise FileNotFoundError(f"Schema file not found: {schema_path}")

    @contextmanager
    def _transaction(self):
        # Hold the lock for the whole transaction so another thread cannot
        # slip a statement in between ``BEGIN`` and ``COMMIT``. This is an
        # RLock, so the statements issued on the yielded connection below do
        # not deadlock.
        with self._lock:
            try:
                yield self._conn
                assert self._conn is not None
                self._conn.commit()
            except Exception:
                if self._conn is not None:
                    self._conn.rollback()
                raise

    def _execute(self, sql: str, params: Any = ()) -> sqlite3.Cursor:
        """Execute a statement on the shared connection under the lock."""
        with self._lock:
            assert self._conn is not None
            return self._conn.execute(sql, params)

    def _row_to_project(self, row: sqlite3.Row) -> Project:
        return Project(
            id=row["id"],
            owner_id=row["owner_id"],
            name=row["name"],
            display_name=row["display_name"],
            description=row["description"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            is_active=bool(row["is_active"]),
        )

    def _row_to_topic(self, row: sqlite3.Row) -> Topic:
        return Topic(
            id=row["id"],
            project_id=row["project_id"],
            parent_id=row["parent_id"],
            owner_id=row["owner_id"],
            name=row["name"],
            path=row["path"],
            description=row["description"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def _row_to_conversation(self, row: sqlite3.Row) -> Conversation:
        metadata = {}
        if row["metadata_json"]:
            try:
                parsed = yaml.safe_load(row["metadata_json"])
                metadata = parsed if isinstance(parsed, dict) else {}
            except (yaml.YAMLError, TypeError, ValueError):
                logger.warning(
                    "Discarding unparseable conversation metadata (id=%s)",
                    row["id"],
                    exc_info=True,
                )
        return Conversation(
            id=row["id"],
            topic_id=row["topic_id"],
            title=row["title"],
            started_at=datetime.fromisoformat(row["started_at"]),
            ended_at=datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None,
            message_count=row["message_count"],
            token_count=row["token_count"],
            metadata=metadata,
            status=ConversationStatus(row["status"]),
        )

    def _row_to_message(self, row: sqlite3.Row) -> Message:
        metadata = {}
        if row["metadata_json"]:
            try:
                parsed = yaml.safe_load(row["metadata_json"])
                metadata = parsed if isinstance(parsed, dict) else {}
            except (yaml.YAMLError, TypeError, ValueError):
                logger.warning(
                    "Discarding unparseable message metadata (id=%s)",
                    row["id"],
                    exc_info=True,
                )
        return Message(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=MessageRole(row["role"]),
            content=row["content"],
            token_count=row["token_count"],
            sequence_num=row["sequence_num"],
            created_at=datetime.fromisoformat(row["created_at"]),
            metadata=metadata,
        )

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            topic_id=row["topic_id"],
            memory_type=MemoryType(row["memory_type"]),
            content=row["content"],
            resolution=ResolutionLevel(row["resolution"]),
            importance=row["importance"],
            confidence=row["confidence"],
            status=MemoryStatus(row["status"]),
            valid_from=datetime.fromisoformat(row["valid_from"]) if row["valid_from"] else None,
            valid_until=datetime.fromisoformat(row["valid_until"]) if row["valid_until"] else None,
            is_current=bool(row["is_current"]),
            source_conversation_id=row["source_conversation_id"],
            source_message_id=row["source_message_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]) if row["last_accessed"] else None,
            access_count=row["access_count"],
        )

    def _row_to_memory_version(self, row: sqlite3.Row) -> MemoryVersion:
        return MemoryVersion(
            id=row["id"],
            memory_id=row["memory_id"],
            resolution=ResolutionLevel(row["resolution"]),
            content=row["content"],
            compression_ratio=row["compression_ratio"],
            created_at=datetime.fromisoformat(row["created_at"]),
            source=row["source"],
            policy_version=row["policy_version"] if "policy_version" in row.keys() else "decision-v1",
            algorithm_version=row["algorithm_version"] if "algorithm_version" in row.keys() else "rule-compressor-v1",
        )

    def _row_to_decision(self, row: sqlite3.Row) -> Decision:
        rejected = []
        if row["rejected_options"]:
            try:
                parsed = json.loads(row["rejected_options"])
                rejected = parsed if isinstance(parsed, list) else []
            except (json.JSONDecodeError, TypeError, ValueError):
                logger.warning(
                    "Discarding unparseable decision options (id=%s)",
                    row["id"],
                    exc_info=True,
                )
        return Decision(
            id=row["id"],
            topic_id=row["topic_id"],
            memory_id=row["memory_id"],
            decision_text=row["decision_text"],
            rejected_options=rejected,
            reason=row["reason"],
            confidence=row["confidence"],
            decided_at=datetime.fromisoformat(row["decided_at"]),
            valid_from=datetime.fromisoformat(row["valid_from"]),
            valid_until=datetime.fromisoformat(row["valid_until"]) if row["valid_until"] else None,
            is_current=bool(row["is_current"]),
        )

    def _row_to_association(self, row: sqlite3.Row) -> Association:
        return Association(
            id=row["id"],
            source_memory_id=row["source_memory_id"],
            target_memory_id=row["target_memory_id"],
            association_type=AssociationType(row["association_type"]),
            strength=row["strength"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def _row_to_recall(self, row: sqlite3.Row) -> RecallEvent:
        return RecallEvent(
            id=row["id"],
            query=row["query"],
            topic_id=row["topic_id"],
            recall_level=RecallLevel(row["recall_level"]),
            memories_retrieved=row["memories_retrieved"],
            tokens_returned=row["tokens_returned"],
            latency_ms=row["latency_ms"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def _row_to_compression(self, row: sqlite3.Row) -> CompressionEvent:
        return CompressionEvent(
            id=row["id"],
            source_memory_id=row["source_memory_id"],
            target_memory_id=row["target_memory_id"],
            from_resolution=ResolutionLevel(row["from_resolution"]),
            to_resolution=ResolutionLevel(row["to_resolution"]),
            original_tokens=row["original_tokens"],
            compressed_tokens=row["compressed_tokens"],
            compression_ratio=row["compression_ratio"],
            method=CompressionMethod(row["method"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def _row_to_context_ir(self, row: sqlite3.Row) -> ContextIRRecord:
        return ContextIRRecord(
            id=row["id"],
            conversation_id=row["conversation_id"],
            ir_type=IRType(row["ir_type"]),
            ir_key=row["ir_key"],
            ir_value=row["ir_value"],
            sequence_num=row["sequence_num"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def _row_to_token_usage(self, row: sqlite3.Row) -> TokenUsage:
        return TokenUsage(
            id=row["id"],
            conversation_id=row["conversation_id"],
            operation=row["operation"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            total_tokens=row["total_tokens"],
            model=row["model"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # Project operations
    def create_project(self, project: Project) -> Project:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO projects (owner_id, name, display_name, description, created_at, updated_at, is_active)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (project.owner_id, project.name, project.display_name, project.description,
                 project.created_at.isoformat(), project.updated_at.isoformat(),
                 int(project.is_active))
            )
            project.id = cursor.lastrowid
        return project

    def get_project(self, project_id: int, owner_id: int | None = None) -> Project | None:
        query = "SELECT * FROM projects WHERE id = ?"
        params: list[Any] = [project_id]
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        row = self._execute(query, params).fetchone()
        return self._row_to_project(row) if row else None

    def get_project_by_name(self, name: str, owner_id: int | None = None) -> Project | None:
        # ``owner_id=None`` means "any owner"; unowned rows win ties so that
        # local/CLI callers keep the pre-isolation behaviour on mixed databases.
        query = "SELECT * FROM projects WHERE name = ?"
        params: list[Any] = [name]
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        query += " ORDER BY (owner_id IS NOT NULL), id LIMIT 1"
        row = self._execute(query, params).fetchone()
        return self._row_to_project(row) if row else None

    def list_projects(self, active_only: bool = True, owner_id: int | None = None) -> list[Project]:
        query = "SELECT * FROM projects WHERE 1=1"
        params: list[Any] = []
        if active_only:
            query += " AND is_active = 1"
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        query += " ORDER BY name"
        rows = self._execute(query, params).fetchall()
        return [self._row_to_project(r) for r in rows]

    def update_project(self, project: Project) -> Project:
        project.updated_at = datetime.now()
        with self._transaction() as conn:
            conn.execute(
                """UPDATE projects SET display_name = ?, description = ?, updated_at = ?, is_active = ?
                   WHERE id = ?""",
                (project.display_name, project.description, project.updated_at.isoformat(),
                 int(project.is_active), project.id)
            )
        return project

    def claim_unowned_projects_and_topics(self, owner_id: int) -> LegacyOwnerClaim:
        """Adopt owner-less projects/topics for ``owner_id``.

        Rows that would collide with an existing owned project name or topic
        path are left unowned rather than merged or renamed. The operation is
        idempotent, so it is safe to retry on every startup.
        """
        with self._transaction() as conn:
            before_projects = conn.execute(
                "SELECT COUNT(*) FROM projects WHERE owner_id IS NULL"
            ).fetchone()[0]
            before_topics = conn.execute(
                "SELECT COUNT(*) FROM topics WHERE owner_id IS NULL"
            ).fetchone()[0]

            conn.execute(
                """UPDATE projects SET owner_id = ?
                   WHERE owner_id IS NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM projects AS owned
                         WHERE owned.owner_id = ? AND owned.name = projects.name
                     )""",
                (owner_id, owner_id),
            )
            conn.execute(
                """UPDATE topics SET owner_id = ?
                   WHERE owner_id IS NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM topics AS owned
                         WHERE owned.owner_id = ? AND owned.path = topics.path
                     )""",
                (owner_id, owner_id),
            )

            after_projects = conn.execute(
                "SELECT COUNT(*) FROM projects WHERE owner_id IS NULL"
            ).fetchone()[0]
            after_topics = conn.execute(
                "SELECT COUNT(*) FROM topics WHERE owner_id IS NULL"
            ).fetchone()[0]

        return LegacyOwnerClaim(
            projects_claimed=before_projects - after_projects,
            topics_claimed=before_topics - after_topics,
            projects_skipped=after_projects,
            topics_skipped=after_topics,
        )

    # Topic operations
    def create_topic(self, topic: Topic) -> Topic:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO topics (project_id, parent_id, owner_id, name, path, description, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (topic.project_id, topic.parent_id, topic.owner_id, topic.name, topic.path,
                 topic.description, topic.created_at.isoformat(), topic.updated_at.isoformat())
            )
            topic.id = cursor.lastrowid
        return topic

    def get_topic(self, topic_id: int, owner_id: int | None = None) -> Topic | None:
        query = "SELECT * FROM topics WHERE id = ?"
        params: list[Any] = [topic_id]
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        row = self._execute(query, params).fetchone()
        return self._row_to_topic(row) if row else None

    def get_topic_by_path(self, path: str, owner_id: int | None = None) -> Topic | None:
        # ``owner_id=None`` means "any owner"; unowned rows win ties so that
        # local/CLI callers keep the pre-isolation behaviour on mixed databases.
        query = "SELECT * FROM topics WHERE path = ?"
        params: list[Any] = [path]
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        query += " ORDER BY (owner_id IS NOT NULL), id LIMIT 1"
        row = self._execute(query, params).fetchone()
        return self._row_to_topic(row) if row else None

    def list_topics(
        self,
        project_id: int | None = None,
        parent_id: int | None = None,
        owner_id: int | None = None,
    ) -> list[Topic]:
        query = "SELECT * FROM topics WHERE 1=1"
        params: list[Any] = []
        if project_id is not None:
            query += " AND project_id = ?"
            params.append(project_id)
        if parent_id is not None:
            query += " AND parent_id = ?"
            params.append(parent_id)
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        query += " ORDER BY path"
        rows = self._execute(query, params).fetchall()
        return [self._row_to_topic(r) for r in rows]

    def update_topic(self, topic: Topic) -> Topic:
        topic.updated_at = datetime.now()
        with self._transaction() as conn:
            conn.execute(
                """UPDATE topics SET parent_id = ?, name = ?, path = ?, description = ?, updated_at = ?
                   WHERE id = ?""",
                (topic.parent_id, topic.name, topic.path, topic.description,
                 topic.updated_at.isoformat(), topic.id)
            )
        return topic

    # Conversation operations
    def create_conversation(self, conversation: Conversation) -> Conversation:
        metadata_json = yaml.dump(conversation.metadata) if conversation.metadata else None
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO conversations (topic_id, title, started_at, ended_at, message_count, token_count, metadata_json, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (conversation.topic_id, conversation.title, conversation.started_at.isoformat(),
                 conversation.ended_at.isoformat() if conversation.ended_at else None,
                 conversation.message_count, conversation.token_count,
                 metadata_json, conversation.status.value)
            )
            conversation.id = cursor.lastrowid
        return conversation

    def get_conversation(self, conversation_id: int) -> Conversation | None:
        row = self._execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        return self._row_to_conversation(row) if row else None

    def list_conversations(self, topic_id: int | None = None, status: ConversationStatus | None = None) -> list[Conversation]:
        query = "SELECT * FROM conversations WHERE 1=1"
        params = []
        if topic_id is not None:
            query += " AND topic_id = ?"
            params.append(topic_id)
        if status is not None:
            query += " AND status = ?"
            status_val = status.value if hasattr(status, "value") else status
            params.append(status_val)
        query += " ORDER BY started_at DESC"
        rows = self._execute(query, params).fetchall()
        return [self._row_to_conversation(r) for r in rows]

    def update_conversation(self, conversation: Conversation) -> Conversation:
        metadata_json = yaml.dump(conversation.metadata) if conversation.metadata else None
        with self._transaction() as conn:
            conn.execute(
                """UPDATE conversations SET title = ?, ended_at = ?, message_count = ?, token_count = ?, metadata_json = ?, status = ?
                   WHERE id = ?""",
                (conversation.title, conversation.ended_at.isoformat() if conversation.ended_at else None,
                 conversation.message_count, conversation.token_count, metadata_json,
                 conversation.status.value, conversation.id)
            )
        return conversation

    def end_conversation(self, conversation_id: int) -> Conversation:
        conversation = self.get_conversation(conversation_id)
        if conversation:
            conversation.ended_at = datetime.now()
            conversation.status = ConversationStatus.COMPLETED
            return self.update_conversation(conversation)
        raise ValueError(f"Conversation {conversation_id} not found")

    # Message operations
    def add_message(self, message: Message) -> Message:
        metadata_json = yaml.dump(message.metadata) if message.metadata else None
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO messages (conversation_id, role, content, token_count, sequence_num, created_at, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (message.conversation_id, message.role.value, message.content,
                 message.token_count, message.sequence_num, message.created_at.isoformat(), metadata_json)
            )
            message.id = cursor.lastrowid

            # Update conversation message count
            conn.execute(
                "UPDATE conversations SET message_count = message_count + 1 WHERE id = ?",
                (message.conversation_id,)
            )
        return message

    def get_messages(self, conversation_id: int, limit: int | None = None, offset: int = 0) -> list[Message]:
        query = "SELECT * FROM messages WHERE conversation_id = ? ORDER BY sequence_num"
        params = [conversation_id]
        if limit:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        rows = self._execute(query, params).fetchall()
        return [self._row_to_message(r) for r in rows]

    def get_message_count(self, conversation_id: int) -> int:
        row = self._execute(
            "SELECT COUNT(*) as cnt FROM messages WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()
        return row["cnt"] if row else 0

    # Memory operations
    def create_memory(self, memory: Memory) -> Memory:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO memories (topic_id, memory_type, content, resolution, importance, confidence, status,
                   valid_from, valid_until, is_current, source_conversation_id, source_message_id, created_at, updated_at, last_accessed, access_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (memory.topic_id, memory.memory_type.value, memory.content, memory.resolution.value,
                 memory.importance, memory.confidence, memory.status.value,
                 memory.valid_from.isoformat() if memory.valid_from else None,
                 memory.valid_until.isoformat() if memory.valid_until else None,
                 int(memory.is_current), memory.source_conversation_id, memory.source_message_id,
                 memory.created_at.isoformat(), memory.updated_at.isoformat(),
                 memory.last_accessed.isoformat() if memory.last_accessed else None,
                 memory.access_count)
            )
            memory.id = cursor.lastrowid
        return memory

    def get_memory(self, memory_id: int) -> Memory | None:
        row = self._execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def get_memories(
        self,
        topic_id: int | None = None,
        memory_type: MemoryType | None = None,
        resolution: ResolutionLevel | None = None,
        status: MemoryStatus | None = None,
        is_current: bool | None = None,
        limit: int | None = None,
        offset: int = 0,
        owner_id: int | None = None,
    ) -> list[Memory]:
        query = "SELECT * FROM memories WHERE 1=1"
        params = []
        if topic_id is not None:
            query += " AND topic_id = ?"
            params.append(topic_id)
        if owner_id is not None:
            # Scope to topics owned by this user; unowned topics stay in the
            # local/CLI namespace and are invisible to authenticated callers.
            query += " AND topic_id IN (SELECT id FROM topics WHERE owner_id = ?)"
            params.append(owner_id)
        if memory_type is not None:
            query += " AND memory_type = ?"
            params.append(memory_type.value)
        if resolution is not None:
            query += " AND resolution = ?"
            params.append(resolution.value)
        if status is not None:
            query += " AND status = ?"
            status_val = status.value if hasattr(status, "value") else status
            params.append(status_val)
        if is_current is not None:
            query += " AND is_current = ?"
            params.append(int(is_current))
        # ``id DESC`` is a required tiebreaker, not decoration: ``touch()``
        # stamps every memory selected by one recall with ``datetime.now()``,
        # and on coarse clocks (Windows ~1ms) a whole recall batch shares one
        # timestamp.  Without a deterministic tiebreak, ``ORDER BY updated_at
        # DESC`` returns the tie group in an unspecified order, so paged
        # reads and recall candidate order differ between processes.  Measured
        # on the 520-memory arena: 8 tie groups, largest 39 rows.
        query += " ORDER BY updated_at DESC, id DESC"
        if limit is None:
            # SQLite spells "no limit" as LIMIT -1; OFFSET still applies.
            query += " LIMIT -1 OFFSET ?"
            params.append(offset)
        else:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        rows = self._execute(query, params).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memories_by_ids(self, memory_ids: list[int]) -> list[Memory]:
        """Batch-fetch memories, preserving the caller's id order."""
        if not memory_ids:
            return []
        placeholders = ",".join("?" for _ in memory_ids)
        rows = self._execute(
            f"SELECT * FROM memories WHERE id IN ({placeholders})",
            list(memory_ids),
        ).fetchall()
        by_id = {row["id"]: self._row_to_memory(row) for row in rows}
        return [by_id[memory_id] for memory_id in memory_ids if memory_id in by_id]

    def update_memory(self, memory: Memory) -> Memory:
        memory.updated_at = monotonic_now()
        with self._transaction() as conn:
            conn.execute(
                """UPDATE memories SET topic_id = ?, memory_type = ?, content = ?, resolution = ?, importance = ?,
                   confidence = ?, status = ?, valid_from = ?, valid_until = ?, is_current = ?,
                   source_conversation_id = ?, source_message_id = ?, updated_at = ?, last_accessed = ?, access_count = ?
                   WHERE id = ?""",
                (memory.topic_id, memory.memory_type.value, memory.content, memory.resolution.value,
                 memory.importance, memory.confidence, memory.status.value,
                 memory.valid_from.isoformat() if memory.valid_from else None,
                 memory.valid_until.isoformat() if memory.valid_until else None,
                 int(memory.is_current), memory.source_conversation_id, memory.source_message_id,
                 memory.updated_at.isoformat(),
                 memory.last_accessed.isoformat() if memory.last_accessed else None,
                 memory.access_count, memory.id)
            )
        return memory

    def delete_memory(self, memory_id: int) -> bool:
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cursor.rowcount > 0

    def delete_project(self, project_id: int) -> bool:
        """Delete a project and, via ``ON DELETE CASCADE``, its topics/memories."""
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return bool(cursor.rowcount > 0)

    # Memory version operations
    def add_memory_version(self, version: MemoryVersion) -> MemoryVersion:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO memory_versions (memory_id, resolution, content, compression_ratio, created_at, source, policy_version, algorithm_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (version.memory_id, version.resolution.value, version.content,
                 version.compression_ratio, version.created_at.isoformat(), version.source,
                 version.policy_version, version.algorithm_version)
            )
            version.id = cursor.lastrowid
        return version

    def get_memory_versions(self, memory_id: int) -> list[MemoryVersion]:
        rows = self._execute(
            "SELECT * FROM memory_versions WHERE memory_id = ? ORDER BY resolution", (memory_id,)
        ).fetchall()
        return [self._row_to_memory_version(r) for r in rows]

    def get_memory_version(self, memory_id: int, resolution: ResolutionLevel) -> MemoryVersion | None:
        row = self._execute(
            "SELECT * FROM memory_versions WHERE memory_id = ? AND resolution = ?",
            (memory_id, resolution.value)
        ).fetchone()
        return self._row_to_memory_version(row) if row else None

    # Decision operations
    def create_decision(self, decision: Decision) -> Decision:
        rejected_json = json.dumps(decision.rejected_options) if decision.rejected_options else None
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO decisions (topic_id, memory_id, decision_text, rejected_options, reason, confidence,
                   decided_at, valid_from, valid_until, is_current)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (decision.topic_id, decision.memory_id, decision.decision_text, rejected_json,
                 decision.reason, decision.confidence, decision.decided_at.isoformat(),
                 decision.valid_from.isoformat(),
                 decision.valid_until.isoformat() if decision.valid_until else None,
                 int(decision.is_current))
            )
            decision.id = cursor.lastrowid
        return decision

    def get_decisions(self, topic_id: int, current_only: bool = True) -> list[Decision]:
        query = "SELECT * FROM decisions WHERE topic_id = ?"
        params = [topic_id]
        if current_only:
            query += " AND is_current = 1"
        query += " ORDER BY decided_at DESC"
        rows = self._execute(query, params).fetchall()
        return [self._row_to_decision(r) for r in rows]

    def update_decision(self, decision: Decision) -> Decision:
        rejected_json = json.dumps(decision.rejected_options) if decision.rejected_options else None
        with self._transaction() as conn:
            conn.execute(
                """UPDATE decisions SET memory_id = ?, decision_text = ?, rejected_options = ?, reason = ?,
                   confidence = ?, valid_from = ?, valid_until = ?, is_current = ?
                   WHERE id = ?""",
                (decision.memory_id, decision.decision_text, rejected_json, decision.reason,
                 decision.confidence, decision.valid_from.isoformat(),
                 decision.valid_until.isoformat() if decision.valid_until else None,
                 int(decision.is_current), decision.id)
            )
        return decision

    # Association operations
    def create_association(self, association: Association) -> Association:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO associations (source_memory_id, target_memory_id, association_type, strength, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (association.source_memory_id, association.target_memory_id,
                 association.association_type.value, association.strength, association.created_at.isoformat())
            )
            association.id = cursor.lastrowid
        return association

    def get_associations(self, memory_id: int, association_type: AssociationType | None = None) -> list[Association]:
        query = "SELECT * FROM associations WHERE (source_memory_id = ? OR target_memory_id = ?)"
        params = [memory_id, memory_id]
        if association_type:
            query += " AND association_type = ?"
            params.append(association_type.value)
        rows = self._execute(query, params).fetchall()
        return [self._row_to_association(r) for r in rows]

    def get_related_memories(self, memory_id: int, min_strength: float = 0.3) -> list[tuple[Memory, Association]]:
        query = """
            SELECT m.*, a.* FROM memories m
            JOIN associations a ON (a.source_memory_id = m.id OR a.target_memory_id = m.id)
            WHERE (a.source_memory_id = ? OR a.target_memory_id = ?) AND a.strength >= ? AND m.id != ?
        """
        params = [memory_id, memory_id, min_strength, memory_id]
        rows = self._execute(query, params).fetchall()
        results = []
        for row in rows:
            memory = self._row_to_memory(row)
            assoc = Association(
                id=row["id"],
                source_memory_id=row["source_memory_id"],
                target_memory_id=row["target_memory_id"],
                association_type=AssociationType(row["association_type"]),
                strength=row["strength"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            results.append((memory, assoc))
        return results

    # Recall event operations
    def log_recall(self, recall: RecallEvent) -> RecallEvent:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO recalls (query, topic_id, recall_level, memories_retrieved, tokens_returned, latency_ms, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (recall.query, recall.topic_id, recall.recall_level.value,
                 recall.memories_retrieved, recall.tokens_returned, recall.latency_ms,
                 recall.created_at.isoformat())
            )
            recall.id = cursor.lastrowid
        return recall

    def get_recent_recalls(self, topic_id: int | None = None, limit: int = 50) -> list[RecallEvent]:
        query = "SELECT * FROM recalls WHERE 1=1"
        params = []
        if topic_id is not None:
            query += " AND topic_id = ?"
            params.append(topic_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        rows = self._execute(query, params).fetchall()
        return [self._row_to_recall(r) for r in rows]

    # Compression event operations
    def log_compression(self, event: CompressionEvent) -> CompressionEvent:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO compression_events (source_memory_id, target_memory_id, from_resolution, to_resolution,
                   original_tokens, compressed_tokens, compression_ratio, method, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (event.source_memory_id, event.target_memory_id, event.from_resolution.value,
                 event.to_resolution.value, event.original_tokens, event.compressed_tokens,
                 event.compression_ratio, event.method.value, event.created_at.isoformat())
            )
            event.id = cursor.lastrowid
        return event

    def get_compression_history(self, memory_id: int) -> list[CompressionEvent]:
        rows = self._execute(
            "SELECT * FROM compression_events WHERE source_memory_id = ? ORDER BY created_at",
            (memory_id,)
        ).fetchall()
        return [self._row_to_compression(r) for r in rows]

    # Context IR operations
    def add_context_ir(self, ir: ContextIRRecord) -> ContextIRRecord:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO context_ir (conversation_id, ir_type, ir_key, ir_value, sequence_num, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (ir.conversation_id, ir.ir_type.value, ir.ir_key, ir.ir_value,
                 ir.sequence_num, ir.created_at.isoformat())
            )
            ir.id = cursor.lastrowid
        return ir

    def get_context_ir(self, conversation_id: int) -> list[ContextIRRecord]:
        rows = self._execute(
            "SELECT * FROM context_ir WHERE conversation_id = ? ORDER BY sequence_num",
            (conversation_id,)
        ).fetchall()
        return [self._row_to_context_ir(r) for r in rows]

    # Token usage operations
    def log_token_usage(self, usage: TokenUsage) -> TokenUsage:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO token_usage (conversation_id, operation, input_tokens, output_tokens, total_tokens, model, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (usage.conversation_id, usage.operation, usage.input_tokens,
                 usage.output_tokens, usage.total_tokens, usage.model, usage.created_at.isoformat())
            )
            usage.id = cursor.lastrowid
        return usage

    def get_token_usage(self, conversation_id: int | None = None, operation: str | None = None) -> list[TokenUsage]:
        query = "SELECT * FROM token_usage WHERE 1=1"
        params = []
        if conversation_id is not None:
            query += " AND conversation_id = ?"
            params.append(conversation_id)
        if operation is not None:
            query += " AND operation = ?"
            params.append(operation)
        query += " ORDER BY created_at DESC"
        rows = self._execute(query, params).fetchall()
        return [self._row_to_token_usage(r) for r in rows]

    # ==================== Belief state persistence (P0-4) ====================

    def _row_to_belief_state(self, row: sqlite3.Row) -> BeliefState:
        def _loads(value: str | None) -> list[int]:
            if not value:
                return []
            try:
                return list(json.loads(value))
            except Exception:
                return []
        return BeliefState(
            id=row["id"],
            belief_key=row["belief_key"],
            proposition=row["proposition"],
            status=row["status"],
            confidence=row["confidence"],
            supporting_evidence=_loads(row["supporting_evidence"]),
            contradicting_evidence=_loads(row["contradicting_evidence"]),
            source_memories=_loads(row["source_memories"]),
            valid_from=datetime.fromisoformat(row["valid_from"]),
            valid_until=datetime.fromisoformat(row["valid_until"]) if row["valid_until"] else None,
            revision=row["revision"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def upsert_belief_state(self, belief: BeliefState) -> BeliefState:
        """Insert or update a persisted belief (keyed by belief_key hash)."""
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO belief_states
                   (belief_key, proposition, status, confidence, supporting_evidence,
                    contradicting_evidence, source_memories, valid_from, valid_until,
                    revision, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(belief_key) DO UPDATE SET
                     proposition = excluded.proposition,
                     status = excluded.status,
                     confidence = excluded.confidence,
                     supporting_evidence = excluded.supporting_evidence,
                     contradicting_evidence = excluded.contradicting_evidence,
                     source_memories = excluded.source_memories,
                     valid_from = excluded.valid_from,
                     valid_until = excluded.valid_until,
                     revision = excluded.revision,
                     updated_at = excluded.updated_at""",
                (
                    belief.belief_key, belief.proposition, belief.status,
                    belief.confidence,
                    json.dumps(belief.supporting_evidence),
                    json.dumps(belief.contradicting_evidence),
                    json.dumps(belief.source_memories),
                    belief.valid_from.isoformat(),
                    belief.valid_until.isoformat() if belief.valid_until else None,
                    belief.revision,
                    belief.created_at.isoformat(),
                    belief.updated_at.isoformat(),
                )
            )
            if belief.id is None:
                belief.id = cursor.lastrowid
        return belief

    def get_all_belief_states(self) -> list[BeliefState]:
        rows = self._execute("SELECT * FROM belief_states ORDER BY id").fetchall()
        return [self._row_to_belief_state(r) for r in rows]

    def get_belief_state_by_key(self, belief_key: str) -> BeliefState | None:
        row = self._execute(
            "SELECT * FROM belief_states WHERE belief_key = ?", (belief_key,)
        ).fetchone()
        return self._row_to_belief_state(row) if row else None

    def get_belief_state(self, belief_id: int) -> BeliefState | None:
        row = self._execute(
            "SELECT * FROM belief_states WHERE id = ?", (belief_id,)
        ).fetchone()
        return self._row_to_belief_state(row) if row else None

    # ==================== Evolution event persistence (P0-5) ====================

    def add_evolution_event(self, event: EvolutionEventRecord) -> EvolutionEventRecord:
        with self._transaction() as conn:
            cursor = conn.execute(
                """INSERT INTO evolution_events
                   (memory_id, operation, source_memory_ids, target_memory_id,
                    description, old_content, new_content, metadata_json,
                    triggered_by, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.memory_id, event.operation,
                    json.dumps(event.source_memory_ids),
                    event.target_memory_id, event.description,
                    event.old_content, event.new_content,
                    json.dumps(event.metadata), event.triggered_by,
                    event.created_at.isoformat(),
                )
            )
            event.id = cursor.lastrowid
        return event

    def get_evolution_events(
        self,
        memory_id: int | None = None,
        operation: str | None = None,
        limit: int = 100,
    ) -> list[EvolutionEventRecord]:
        query = "SELECT * FROM evolution_events WHERE 1=1"
        params: list[Any] = []
        if memory_id is not None:
            query += " AND memory_id = ?"
            params.append(memory_id)
        if operation is not None:
            query += " AND operation = ?"
            params.append(operation)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        rows = self._execute(query, params).fetchall()
        events = []
        for row in rows:
            try:
                source_ids = json.loads(row["source_memory_ids"]) if row["source_memory_ids"] else []
                metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            except Exception:
                source_ids, metadata = [], {}
            events.append(EvolutionEventRecord(
                id=row["id"],
                memory_id=row["memory_id"],
                operation=row["operation"],
                source_memory_ids=source_ids,
                target_memory_id=row["target_memory_id"],
                description=row["description"] or "",
                old_content=row["old_content"] or "",
                new_content=row["new_content"] or "",
                metadata=metadata,
                triggered_by=row["triggered_by"] or "auto",
                created_at=datetime.fromisoformat(row["created_at"]),
            ))
        return events

    # Health/management
    def health_check(self) -> bool:
        try:
            self._execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    def close(self) -> None:
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> SQLiteMemoryStore:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
