from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import click
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from artificial_memory.runtime.data_paths import resolve_local_data_paths

if TYPE_CHECKING:
    from artificial_memory.core.models import Conversation, Topic

# Everything the command bodies need (models, tiktoken, the memory package) is
# imported inside the commands so `--help` and argument parsing stay light.
# `import artificial_memory.cli.main` used to pull the whole runtime graph in.

console = Console()


@dataclass(frozen=True)
class MCPSetupConfig:
    """Resolved MCP settings; constructing them must not initialize storage."""

    database_path: Path
    memory_files_path: Path
    vector_index_path: Path
    use_postgres: bool


def _verify_sqlite_database(path: Path) -> None:
    """Reject corrupt or unrelated SQLite files before restore/backup success."""
    try:
        with closing(sqlite3.connect(path)) as database:
            result = database.execute("PRAGMA integrity_check").fetchone()
            tables = {
                row[0]
                for row in database.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
    except sqlite3.Error as exc:
        raise click.ClickException(f"Cannot read SQLite database: {exc}") from exc
    if not result or result[0] != "ok":
        raise click.ClickException(f"SQLite integrity check failed: {result}")
    required_tables = {"memories", "topics", "conversations"}
    missing = sorted(required_tables - tables)
    if missing:
        raise click.ClickException(
            "This is not a Lethe database; required tables are missing: "
            + ", ".join(missing)
        )


class ArtificialMemoryCLI:
    """Main CLI application."""

    def __init__(
        self,
        db_path: Path | None,
        memory_files_path: Path,
        use_postgres: bool = False,
        lexical_recall: bool | None = None,
        vector_index_path: Path | None = None,
    ):
        # Heavy imports are deferred to construction: `--help` and command
        # parsing must not build the runtime graph or load psycopg/faiss.
        from artificial_memory.context.ir_compiler import IRCompressor
        from artificial_memory.memory.compiler import CompilerPipelineWrapper
        from artificial_memory.memory.file_writer import (
            ConversationFileWriter,
            MemoryFileWriter,
        )
        from artificial_memory.runtime import ArtificialMemoryRuntime, RuntimeConfig

        self.db_path = db_path
        self.memory_files_path = memory_files_path
        self.use_postgres = use_postgres

        # Unified Runtime Facade. Env vars set the defaults; an explicit CLI flag
        # wins over them (None means "not given").
        config = RuntimeConfig.from_env(
            database_path=str(db_path) if db_path else "memory.db",
            use_postgres=use_postgres,
            database_url=os.environ.get("DATABASE_URL") if use_postgres else None,
            memory_files_path=str(memory_files_path),
            vector_index_path=str(vector_index_path or Path("vector_index")),
        )
        if lexical_recall is not None:
            config.lexical_recall = lexical_recall
        self.runtime = ArtificialMemoryRuntime(config)
        self.lexical_recall = config.lexical_recall

        # Delegate sub-components to the runtime facade
        self.store = self.runtime.store
        self.conversation_manager = self.runtime.conversation_manager
        self.topic_classifier = self.runtime.topic_classifier
        self.compressor = self.runtime.compressor
        self.recall_engine = self.runtime.recall_engine
        self.context_builder = self.runtime.context_builder
        self.memory_compiler = self.runtime.memory_compiler
        self.pipeline_wrapper = CompilerPipelineWrapper(
            self.store, self.compressor, self.topic_classifier
        )
        self.association_engine = self.runtime.association_engine
        self.temporal_engine = self.runtime.temporal_engine
        self.confidence_engine = self.runtime.confidence_engine
        self.style_engine = self.runtime.style_engine
        self.human_recall_engine = self.runtime.human_recall_engine
        self.vector_search_engine = self.runtime.vector_search_engine
        self.ir_compiler = self.runtime.ir_compiler
        self.ir_compressor = IRCompressor(max_tokens=4000)
        self.consolidation_engine = self.runtime.consolidation_engine
        self.consolidation_scheduler = self.runtime.consolidation_scheduler
        self.memory_writer = MemoryFileWriter(self.store, memory_files_path / "topics")
        self.conversation_writer = ConversationFileWriter(self.store, memory_files_path / "conversations")

        self._current_topic: str | None = None
        self._current_conversation: Conversation | None = None
        self._load_active_conversation()

    def _load_active_conversation(self):
        """Load active conversation from database."""
        from artificial_memory.core.models import ConversationStatus

        # Find the most recent active conversation
        conversations = self.store.list_conversations(status=ConversationStatus.ACTIVE)
        if conversations:
            self._current_conversation = conversations[0]

    def _save_active_conversation(self):
        """Refresh the in-memory conversation from the store.

        Message counts and token counts are persisted eagerly by
        ``ConversationLogger``; writing the cached object back here could
        regress them with stale values.
        """
        if self._current_conversation:
            fresh = self.store.get_conversation(self._current_conversation.id)
            if fresh is not None:
                self._current_conversation = fresh

    def resolve_topic(self, topic_path: str | None = None) -> Topic | None:
        """Topic for a query: explicit path, active conversation, else most recent.

        Returns None when the database has no topic at all. The fallback exists
        because `end` clears the active conversation, which used to make
        `recall`/`timeline` unusable in a fresh process even though the memories
        were still there.
        """
        if topic_path:
            return self.store.get_topic_by_path(topic_path)
        current = self._current_conversation
        if current:
            return self.store.get_topic(current.topic_id)
        topics = self.store.list_topics()
        if not topics:
            return None
        return max(topics, key=lambda t: t.updated_at or t.created_at)

    def close(self):
        self._save_active_conversation()
        self.runtime.close()


@click.group()
@click.option('--db', default=None, help='Database file path (SQLite)')
@click.option('--memory-dir', default=None, help='Memory files directory')
@click.option('--postgres/--sqlite', default=False, help='Use PostgreSQL instead of SQLite', envvar='USE_POSTGRES')
@click.option(
    '--lexical/--no-lexical',
    'lexical_recall',
    default=None,
    help=(
        'IDF-weighted lexical recall channel. On by default (arena: 53.0% vs '
        '11.5% off, ~3x read tokens). Env: LETHE_LEXICAL_RECALL=0/1.'
    ),
)
@click.pass_context
def cli(ctx, db, memory_dir, postgres, lexical_recall):
    """Artificial Memory / Context Runtime - Cognitive Runtime for LLMs"""
    paths = resolve_local_data_paths(database=db, files=memory_dir)
    if ctx.invoked_subcommand == "setup":
        ctx.obj = MCPSetupConfig(
            paths.database, paths.files, paths.vector_index, postgres
        )
        return
    db_path = paths.database if not postgres else None
    memory_files_path = paths.files

    ctx.obj = ArtificialMemoryCLI(
        db_path, memory_files_path, use_postgres=postgres,
        lexical_recall=lexical_recall,
        vector_index_path=paths.vector_index,
    )
    ctx.call_on_close(lambda: ctx.obj.close())


@cli.command()
@click.pass_obj
def setup(app: MCPSetupConfig) -> None:
    """Print a ready-to-copy MCP server entry for this Python environment."""
    if app.use_postgres:
        raise click.ClickException(
            "MCP setup currently emits a local SQLite configuration. "
            "Run without --postgres or configure PostgreSQL manually."
        )
    config = {
        "mcpServers": {
            "lethe-akribeia": {
                "command": str(Path(sys.executable).resolve()),
                "args": ["-m", "artificial_memory.mcp"],
                "env": {
                    "DATABASE_PATH": str(app.database_path.resolve()),
                    "MEMORY_FILES_PATH": str(app.memory_files_path.resolve()),
                    "VECTOR_INDEX_PATH": str(app.vector_index_path.resolve()),
                },
            }
        }
    }
    try:
        from importlib.util import find_spec

        mcp_installed = find_spec("mcp") is not None
    except (ImportError, ValueError):
        mcp_installed = False
    if not mcp_installed:
        click.echo(
            "MCP support is missing in this Python environment. Install it with:\n"
            f'  "{sys.executable}" -m pip install "lethe-akribeia[mcp]"',
            err=True,
        )
    click.echo(
        "Copy this entry into your MCP client's configuration, then restart it:",
        err=True,
    )
    click.echo(json.dumps(config, ensure_ascii=False, indent=2))


@cli.command()
@click.argument("destination", type=click.Path(path_type=Path, dir_okay=False))
@click.pass_obj
def backup(app: ArtificialMemoryCLI, destination: Path) -> None:
    """Create a consistent SQLite backup at DESTINATION."""
    if app.use_postgres or app.db_path is None:
        raise click.ClickException("The backup command currently supports SQLite only.")
    source_path = app.db_path.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if source_path == destination:
        raise click.ClickException("Backup destination must differ from the active database.")
    if destination.exists() and not click.confirm(f"Replace existing backup {destination}?"):
        raise click.Abort()

    app._save_active_conversation()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        with app.store._lock:
            assert app.store._conn is not None
            with closing(sqlite3.connect(temporary_path)) as target:
                app.store._conn.backup(target)
        _verify_sqlite_database(temporary_path)
        os.replace(temporary_path, destination)
    except (OSError, sqlite3.Error) as exc:
        raise click.ClickException(f"Could not create backup: {exc}") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    console.print(f"[green]Backup created and verified:[/green] {destination}")


@cli.command()
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt.")
@click.pass_obj
def restore(app: ArtificialMemoryCLI, source: Path, yes: bool) -> None:
    """Restore the active SQLite database from SOURCE (replaces its contents)."""
    if app.use_postgres or app.db_path is None:
        raise click.ClickException("The restore command currently supports SQLite only.")
    source = source.expanduser().resolve()
    destination = app.db_path.expanduser().resolve()
    if source == destination:
        raise click.ClickException("Restore source must differ from the active database.")
    try:
        _verify_sqlite_database(source)
    except OSError as exc:
        raise click.ClickException(f"Cannot read SQLite backup: {exc}") from exc
    if not yes and not click.confirm(
        f"Replace all data in {destination} with the verified backup {source}?"
    ):
        raise click.Abort()

    app._save_active_conversation()
    try:
        with app.store._lock:
            assert app.store._conn is not None
            with closing(sqlite3.connect(source)) as backup_db:
                backup_db.backup(app.store._conn)
    except sqlite3.Error as exc:
        raise click.ClickException(f"Could not restore backup: {exc}") from exc
    console.print(f"[green]Database restored from:[/green] {source}")


@cli.command()
@click.argument('topic_path')
@click.option('--project', default='default', help='Project name')
@click.option('--title', help='Conversation title')
@click.pass_obj
def start(app: ArtificialMemoryCLI, topic_path: str, project: str, title: str | None):
    """Start a new conversation."""
    conversation = app.conversation_manager.start_conversation(topic_path, project, title)
    app._current_conversation = conversation
    app._current_topic = topic_path
    console.print(f"[green]Started conversation:[/green] {conversation.id}")
    console.print(f"Topic: {topic_path} (Project: {project})")
    if title:
        console.print(f"Title: {title}")


@cli.command()
@click.argument('topic_path')
@click.option('--project', default='default', help='Project name')
@click.option('--title', help='Conversation title')
@click.pass_obj
def resume(app: ArtificialMemoryCLI, topic_path: str, project: str, title: str | None):
    """Continue an existing topic in a new conversation.

    Unlike `start`, this refuses to create a topic: it prints the topic's recent
    conversations first, then opens a new one so new messages append to the same
    memory space.
    """
    existing = app.store.get_topic_by_path(topic_path)
    if existing is None:
        console.print(f"[red]Unknown topic:[/red] {topic_path}")
        recent = sorted(
            app.store.list_topics(), key=lambda t: t.updated_at or t.created_at,
            reverse=True,
        )[:5]
        if recent:
            console.print("[dim]Recent topics:[/dim]")
            for t in recent:
                console.print(f"  - {t.path}")
        else:
            console.print("[dim]No topics yet. Use 'start'.[/dim]")
        return

    conversations = app.store.list_conversations(topic_id=existing.id)
    if conversations:
        console.print(f"[dim]Last conversations on {topic_path}:[/dim]")
        for conv in conversations[:3]:
            when = (conv.started_at or conv.ended_at)
            console.print(
                f"  - #{conv.id} {when:%Y-%m-%d %H:%M} "
                f"{conv.status.value} ({conv.message_count} msgs)"
            )

    conversation = app.conversation_manager.start_conversation(topic_path, project, title)
    app._current_conversation = conversation
    app._current_topic = topic_path
    console.print(f"[green]Resumed topic in conversation:[/green] {conversation.id}")
    console.print(f"Topic: {topic_path} (Project: {project})")


@cli.command()
@click.argument('message')
@click.pass_obj
def user(app: ArtificialMemoryCLI, message: str):
    """Log a user message."""
    from artificial_memory.core.models import MemoryStatus

    if not app._current_conversation:
        console.print("[red]No active conversation. Use 'start' first.[/red]")
        return

    conversation = app._current_conversation
    msg = app.conversation_manager.log_user(
        message, conversation_id=conversation.id
    )
    console.print(f"[blue]User:[/blue] {message[:100]}...")

    # Process with memory compiler
    current_memories = app.store.get_memories(
        topic_id=conversation.topic_id,
        is_current=True,
        status=MemoryStatus.ACTIVE
    )
    new_memories = app.memory_compiler.process_message(msg, conversation, current_memories)
    if new_memories:
        console.print(f"[dim]Created {len(new_memories)} new memories[/dim]")


@cli.command()
@click.argument('message')
@click.pass_obj
def assistant(app: ArtificialMemoryCLI, message: str):
    """Log an assistant message."""
    from artificial_memory.core.models import MemoryStatus

    if not app._current_conversation:
        console.print("[red]No active conversation. Use 'start' first.[/red]")
        return

    conversation = app._current_conversation
    msg = app.conversation_manager.log_assistant(
        message, conversation_id=conversation.id
    )
    console.print(f"[green]Assistant:[/green] {message[:100]}...")

    # Process with memory compiler
    current_memories = app.store.get_memories(
        topic_id=conversation.topic_id,
        is_current=True,
        status=MemoryStatus.ACTIVE
    )
    new_memories = app.memory_compiler.process_message(msg, conversation, current_memories)
    if new_memories:
        console.print(f"[dim]Created {len(new_memories)} new memories[/dim]")


@cli.command()
@click.pass_obj
def end(app: ArtificialMemoryCLI):
    """End current conversation and compile memories."""
    if not app._current_conversation:
        console.print("[red]No active conversation.[/red]")
        return

    active = app._current_conversation
    conversation = app.conversation_manager.end_conversation(active.id)
    app._current_conversation = None
    console.print(f"[green]Ended conversation:[/green] {conversation.id}")

    # Compile full conversation
    new_memories = app.memory_compiler.compile_conversation(conversation)
    console.print(f"[dim]Compiled {len(new_memories)} memories from conversation[/dim]")

    # Write memory files
    topic = app.store.get_topic(conversation.topic_id)
    if topic:
        files = app.memory_writer.write_all(topic)
        console.print(f"[dim]Wrote {len(files)} memory files[/dim]")

        # Write conversation file
        conv_file = app.conversation_writer.write_conversation(conversation.id)
        console.print(f"[dim]Wrote conversation file: {conv_file.name}[/dim]")

    # Run consolidation cycle
    stats = app.consolidation_scheduler.force_run()
    console.print(f"[dim]Consolidation: {stats}[/dim]")


@cli.command()
@click.option('--topic', help='Topic path to update')
@click.pass_obj
def update_hierarchy(app: ArtificialMemoryCLI, topic: str | None):
    """Update resolution hierarchy for topic (rebuild current/timeline/decisions)."""
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topics = [t]
    else:
        topics = app.store.list_topics()

    for t in topics:
        console.print(f"[bold]Updating hierarchy for {t.path}...[/bold]")

        # Recompile all conversations in topic
        conversations = app.store.list_conversations(topic_id=t.id)
        total_memories = 0
        for conv in conversations:
            if conv.status.value == "completed":
                memories = app.memory_compiler.compile_conversation(conv)
                total_memories += len(memories)

        # Write memory files
        files = app.memory_writer.write_all(t)

        # Run consolidation
        stats = app.consolidation_engine.consolidate_topic(t.id)

        console.print(f"  [green]Done:[/green] {len(conversations)} conversations, {total_memories} memories, {len(files)} files")
        console.print(f"  [dim]Consolidation: {stats}[/dim]")


@cli.command()
@click.pass_obj
def memory(app: ArtificialMemoryCLI):
    """Show current memory state (/memory command)."""
    from artificial_memory.core.models import MemoryStatus

    if not app._current_conversation:
        console.print("[red]No active conversation.[/red]")
        return

    topic_id = app._current_conversation.topic_id
    memories = app.store.get_memories(topic_id=topic_id, is_current=True, status=MemoryStatus.ACTIVE)

    table = Table(title="Current Memories")
    table.add_column("Type", style="cyan")
    table.add_column("Resolution", style="magenta")
    table.add_column("Importance", style="yellow")
    table.add_column("Confidence", style="green")
    table.add_column("Preview", style="white")

    for mem in memories:
        preview = mem.content[:80].replace('\n', ' ') + "..." if len(mem.content) > 80 else mem.content
        table.add_row(
            mem.memory_type.value,
            mem.resolution.name,
            f"{mem.importance:.2f}",
            f"{mem.confidence:.2f}",
            preview
        )

    console.print(table)


@cli.command()
@click.pass_obj
def context(app: ArtificialMemoryCLI):
    """Show current context being sent to LLM (/context command)."""
    from artificial_memory.core.models import MemoryStatus

    if not app._current_conversation:
        console.print("[red]No active conversation.[/red]")
        return

    topic_id = app._current_conversation.topic_id
    current_memories = app.store.get_memories(
        topic_id=topic_id,
        is_current=True,
        status=MemoryStatus.ACTIVE
    )

    # Build context
    query = "current context"
    context_str = app.context_builder.build_context(query, topic_id, max_tokens=4000, current_memories=current_memories)
    stats = app.context_builder.get_context_stats()

    console.print(Panel(
        f"[bold]Raw Tokens:[/bold] {stats.raw_tokens}\n"
        f"[bold]Effective Tokens:[/bold] {stats.effective_tokens}\n"
        f"[bold]Compression Ratio:[/bold] {stats.compression_ratio:.2f}x\n"
        f"[bold]Parts:[/bold] {stats.parts_count} \u2192 {stats.selected_parts}\n"
        f"[bold]Tier Distribution:[/bold] {stats.tier_distribution}\n"
        f"[bold]Truncated:[/bold] {stats.truncated_parts}",
        title="Context Stats"
    ))

    console.print(Panel(context_str[:3000] + ("..." if len(context_str) > 3000 else ""), title="Context Preview"))


@cli.command()
@click.argument('query')
@click.option('--topic', help='Topic path (default: active conversation, else most recent topic)')
@click.option('--level', type=click.Choice(['0', '1', '2', '3', '4']), default='0', help='Recall level')
@click.option('--max-tokens', default=4000, help='Max tokens to return')
@click.pass_obj
def recall(app: ArtificialMemoryCLI, query: str, topic: str | None, level: str, max_tokens: int):
    """Recall memories (/recall command)."""
    from artificial_memory.core.models import RecallLevel

    target = app.resolve_topic(topic)
    if target is None:
        console.print("[red]No topic found. Use 'start' to log a conversation first.[/red]")
        return

    recall_level = RecallLevel(int(level))

    memories, tokens = app.recall_engine.recall(query, target.id, recall_level, max_tokens)

    console.print(f"[bold]Query:[/bold] {query}")
    console.print(f"[bold]Topic:[/bold] {target.path}")
    console.print(f"[bold]Level:[/bold] {recall_level.name} ({recall_level.value})")
    console.print(f"[bold]Retrieved:[/bold] {len(memories)} memories, ~{tokens} tokens")
    console.print()

    for i, mem in enumerate(memories):
        console.print(Panel(
            mem.content,
            title=f"[{i+1}] {mem.memory_type.value} | {mem.resolution.name} | Imp: {mem.importance:.2f} | Conf: {mem.confidence:.2f}",
            border_style="blue"
        ))


@cli.command()
@click.argument('query')
@click.option('--topic', help='Topic path (default: active conversation, else most recent topic)')
@click.option('--level', type=click.Choice(['0', '1', '2', '3', '4']), default='4',
              help='Recall level (4 = widest candidate set)')
@click.option('--max-tokens', default=2000, help='Token budget for evidence/context')
@click.option('--context/--no-context', 'show_context', default=True,
              help='Also print the compiled MSC context an LLM would receive')
@click.option('--audit', metavar='ANSWER', default=None,
              help='Audit an answer produced outside Lethe against that context (no LLM call)')
@click.pass_obj
def ask(app: ArtificialMemoryCLI, query: str, topic: str | None, level: str,
        max_tokens: int, show_context: bool, audit: str | None):
    """Retrieve the evidence for a question, without calling an LLM.

    This is the read path an agent would use: the memories that matched, their
    provenance, and (optionally) the compiled context. Lethe does not generate
    the answer itself here; the calling agent's model does.

    With ``--audit ANSWER`` the answer the calling model produced is checked
    against the compiled context instead: is it quoted from the evidence, is it
    a refusal, or does it commit to a value the context does not contain? The
    audit is deterministic and also makes no LLM call.
    """
    from artificial_memory.core.models import RecallLevel
    from artificial_memory.recall.answer_audit import audit_answer

    target = app.resolve_topic(topic)
    if target is None:
        console.print("[red]No topic found. Use 'start' to log a conversation first.[/red]")
        return

    recall_level = RecallLevel(int(level))
    memories, tokens = app.recall_engine.recall(query, target.id, recall_level, max_tokens)

    console.print(f"[bold]Question:[/bold] {query}")
    console.print(f"[bold]Topic:[/bold] {target.path}")
    console.print(
        f"[bold]Evidence:[/bold] {len(memories)} memories, ~{tokens} tokens "
        f"(level {recall_level.name})"
    )
    if not memories:
        console.print("[yellow]No memories matched. Try --level 4 or check the topic.[/yellow]")
    for i, mem in enumerate(memories[:10], 1):
        source = f" (conv {mem.source_conversation_id})" if mem.source_conversation_id else ""
        console.print(f"  [{i}] {mem.memory_type.value}/{mem.resolution.name}{source}: {mem.content[:160]}")

    context = None
    if show_context or audit is not None:
        context = app.context_builder.build_context(
            query, topic_id=target.id, max_tokens=max_tokens
        )

    if audit is not None:
        if not (context or "").strip():
            console.print(
                "[yellow]Nothing to audit against: the compiled context is empty.[/yellow]"
            )
        result = audit_answer(audit, context or "", question=query)
        colour = {
            "grounded": "green",
            "abstained": "cyan",
            "uncited": "yellow",
            "unsupported": "red",
        }[result.verdict]
        lines = [
            f"[bold]{result.verdict.upper()}[/bold] -- {escape(result.summary())}"
        ]
        lines.extend(f"  - {escape(reason)}" for reason in result.reasons())
        if result.citations:
            lines.append("  cited:")
            lines.extend(f"    \"{escape(span)}\"" for span in result.citations[:5])
        if result.uncited_spans:
            lines.append("  not usable as a citation:")
            lines.extend(f"    \"{escape(span)}\"" for span in result.uncited_spans[:5])
        console.print(Panel(
            "\n".join(lines),
            title="Answer audit (deterministic, no LLM call)",
            border_style=colour,
        ))
        if result.verdict == "unsupported":
            raise click.exceptions.Exit(1)

    if show_context and context is not None:
        console.print(Panel(
            context[:4000] + ("..." if len(context) > 4000 else ""),
            title="Compiled context (no LLM call)",
            border_style="green",
        ))


@cli.command()
@click.argument('memory_id', type=int)
@click.option('--target', type=click.Choice(['0', '1', '2', '3', '4', '5']), help='Target resolution level')
@click.pass_obj
def expand(app: ArtificialMemoryCLI, memory_id: int, target: str | None):
    """Expand memory to higher resolution (/expand command)."""
    from artificial_memory.core.models import ResolutionLevel

    memory = app.store.get_memory(memory_id)
    if not memory:
        console.print(f"[red]Memory {memory_id} not found[/red]")
        return

    if target is None:
        # Show available versions
        versions = app.store.get_memory_versions(memory_id)
        console.print(f"Available resolutions for memory {memory_id}:")
        for v in versions:
            console.print(f"  {v.resolution.name} (ratio: {v.compression_ratio:.2f}x)")
        return

    target_res = ResolutionLevel(int(target))
    expanded = app.recall_engine.expand_resolution(memory, target_res)

    if expanded:
        console.print(Panel(
            expanded.content,
            title=f"Expanded to {target_res.name}",
            border_style="green"
        ))
    else:
        console.print(f"[yellow]No version available at {target_res.name}[/yellow]")


@cli.command()
@click.option('--topic', help='Topic path (default: active conversation, else most recent topic)')
@click.pass_obj
def timeline(app: ArtificialMemoryCLI, topic: str | None):
    """Show topic timeline (/timeline command)."""
    from artificial_memory.core.models import MemoryStatus, MemoryType

    target = app.resolve_topic(topic)
    if target is None:
        console.print("[red]No topic found. Use 'start' to log a conversation first.[/red]")
        return

    console.print(f"[dim]Topic: {target.path}[/dim]")
    memories = app.store.get_memories(
        topic_id=target.id,
        memory_type=MemoryType.TIMELINE,
        status=MemoryStatus.ACTIVE
    )
    memories.sort(key=lambda m: m.valid_from or m.created_at)

    if not memories:
        console.print("[yellow]No timeline entries yet (run 'end' to compile).[/yellow]")

    for mem in memories:
        date_str = (mem.valid_from or mem.created_at).strftime('%Y-%m-%d')
        console.print(f"[bold]{date_str}[/bold]: {mem.content[:200]}")


@cli.command()
@click.argument('memory_id', type=int)
@click.option('--full', is_flag=True, help='Show full provenance including source conversation')
@click.pass_obj
def trace(app: ArtificialMemoryCLI, memory_id: int, full: bool):
    """Trace memory provenance (/trace command)."""
    memory = app.store.get_memory(memory_id)
    if not memory:
        console.print(f"[red]Memory {memory_id} not found[/red]")
        return

    if full:
        provenance = app.recall_engine.get_full_provenance(memory)

        console.print(f"[bold]Full Provenance for Memory {memory_id}:[/bold]")
        console.print(f"  Type: {memory.memory_type.value}")
        console.print(f"  Current Resolution: {memory.resolution.name}")
        console.print(f"  Status: {memory.status.value}")
        console.print(f"  Importance: {memory.importance:.2f}")
        console.print(f"  Confidence: {memory.confidence:.2f}")
        console.print()

        # Show version chain
        console.print("[bold]Version Chain (Progressive Recall):[/bold]")
        for i, mem in enumerate(provenance["versions"]):
            marker = " → " if i > 0 else "   "
            console.print(f"  {marker}{mem.resolution.name}: {mem.content[:120]}...")
        console.print()

        # Show source conversation
        if provenance["source_conversation"]:
            conv = provenance["source_conversation"]
            console.print("[bold]Source Conversation:[/bold]")
            console.print(f"  ID: {conv.id}")
            console.print(f"  Title: {conv.title}")
            console.print(f"  Date: {conv.started_at.strftime('%Y-%m-%d %H:%M')}")
            console.print(f"  Messages: {conv.message_count}")
            console.print()

            if provenance["source_messages"]:
                console.print("[bold]Source Messages:[/bold]")
                for msg in provenance["source_messages"]:
                    role_label = "[User]" if msg.role.value == "user" else "[Asst]"
                    preview = msg.content[:100].replace('\n', ' ')
                    console.print(f"  {role_label} [{msg.sequence_num}] {preview}...")

                if provenance.get("exact_source_message"):
                    msg = provenance["exact_source_message"]
                    console.print("\n  [yellow]^^ Exact source message for this memory[/yellow]")
        else:
            console.print("[yellow]No source conversation linked[/yellow]")
    else:
        chain = app.recall_engine.get_memory_provenance(memory)

        console.print(f"[bold]Provenance for Memory {memory_id}:[/bold]")
        for i, mem in enumerate(chain):
            console.print(f"  {i}. {mem.resolution.name}: {mem.content[:100]}...")


@cli.command()
@click.option('--compile', is_flag=True, help='Compile current conversation to IR')
@click.option('--compress', is_flag=True, help='Show compressed IR')
@click.option('--decompile', is_flag=True, help='Decompile IR back to natural language')
@click.pass_obj
def dump_ir(app: ArtificialMemoryCLI, compile: bool, compress: bool, decompile: bool):
    """Dump Context IR (/dump_ir command)."""
    from artificial_memory.core.tokens import estimate_tokens_raw

    if not app._current_conversation:
        console.print("[red]No active conversation.[/red]")
        return

    conv = app._current_conversation

    if compile or not app.store.get_context_ir(conv.id):
        # Compile conversation to IR
        messages = app.store.get_messages(conv.id)
        if not messages:
            console.print("[yellow]No messages to compile[/yellow]")
            return

        console.print(f"[dim]Compiling {len(messages)} messages to IR...[/dim]")
        ir_sequence = app.ir_compiler.compile_to_ir(messages)
        ir_sequence.conversation_id = conv.id
        ir_sequence.topic_id = conv.topic_id

        # Store IR units in database
        for unit in ir_sequence.units:
            from artificial_memory.core.models import ContextIRRecord
            ir = ContextIRRecord(
                conversation_id=conv.id,
                ir_type=unit.ir_type,
                ir_key=unit.ir_key,
                ir_value=unit.ir_value,
                sequence_num=unit.sequence_num,
            )
            app.store.add_context_ir(ir)

        console.print(f"[green]Compiled {len(ir_sequence.units)} IR units[/green]")

        if compress:
            compressed = app.ir_compressor.compress(ir_sequence)
            console.print(f"[dim]Compressed: {ir_sequence.total_tokens()} → {compressed.total_tokens()} tokens ({len(ir_sequence.units)} → {len(compressed.units)} units)[/dim]")
            ir_sequence = compressed

        if decompile:
            reconstructed = app.ir_compiler.decompile_from_ir(ir_sequence)
            console.print(Panel(reconstructed[:3000] + ("..." if len(reconstructed) > 3000 else ""), title="Decompiled"))
            return

    # Display stored IR
    ir_units = app.store.get_context_ir(conv.id)

    if not ir_units:
        console.print("[yellow]No IR units found. Use --compile to generate.[/yellow]")
        return

    # Summary stats
    total_tokens = sum(estimate_tokens_raw(u.ir_key + (u.ir_value or "")) for u in ir_units)
    by_type = {}
    for ir in ir_units:
        by_type[ir.ir_type] = by_type.get(ir.ir_type, 0) + 1

    console.print(Panel(
        f"[bold]Conversation:[/bold] {conv.id}\n"
        f"[bold]Total IR Units:[/bold] {len(ir_units)}\n"
        f"[bold]Estimated Tokens:[/bold] ~{total_tokens}\n"
        f"[bold]Types:[/bold] {', '.join(f'{k}({v})' for k,v in by_type.items())}",
        title="Context IR Summary"
    ))

    # Detailed table
    table = Table(title="IR Units")
    table.add_column("Seq", style="yellow", width=4)
    table.add_column("Type", style="cyan", width=12)
    table.add_column("Key", style="magenta", width=10)
    table.add_column("Value", style="white")

    for ir in ir_units:
        value = ir.ir_value or ""
        if len(value) > 80:
            value = value[:77] + "..."
        table.add_row(str(ir.sequence_num), ir.ir_type, ir.ir_key, value)

    console.print(table)

    # Show compact representation
    if ir_units:
        compact = ' '.join(f"{u.ir_key}:{u.ir_value}" if u.ir_value else u.ir_key for u in ir_units)
        console.print(Panel(compact[:500] + ("..." if len(compact) > 500 else ""), title="Compact Representation"))


@cli.command()
@click.pass_obj
def stats(app: ArtificialMemoryCLI):
    """Show system statistics."""
    if not app._current_conversation:
        console.print("[red]No active conversation.[/red]")
        return

    topic_id = app._current_conversation.topic_id

    # Memory stats
    all_memories = app.store.get_memories(topic_id=topic_id, limit=1000)

    table = Table(title="Memory Statistics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Total Memories", str(len(all_memories)))

    by_type = {}
    by_resolution = {}
    by_status = {}

    for mem in all_memories:
        by_type[mem.memory_type.value] = by_type.get(mem.memory_type.value, 0) + 1
        by_resolution[mem.resolution.name] = by_resolution.get(mem.resolution.name, 0) + 1
        by_status[mem.status.value] = by_status.get(mem.status.value, 0) + 1

    for k, v in sorted(by_type.items()):
        table.add_row(f"  Type: {k}", str(v))
    for k, v in sorted(by_resolution.items()):
        table.add_row(f"  Resolution: {k}", str(v))
    for k, v in sorted(by_status.items()):
        table.add_row(f"  Status: {k}", str(v))

    console.print(table)

    # Token usage
    usage = app.store.get_token_usage()
    if usage:
        total_in = sum(u.input_tokens for u in usage)
        total_out = sum(u.output_tokens for u in usage)
        console.print(f"\n[bold]Token Usage:[/bold] In: {total_in}, Out: {total_out}, Total: {total_in + total_out}")


@cli.command()
@click.pass_obj
def compress(app: ArtificialMemoryCLI):
    """Force consolidation (/compress command)."""
    results = app.consolidation_scheduler.force_run()
    console.print(f"[green]Consolidation complete:[/green] {results}")


@cli.command()
@click.pass_obj
def consolidation_status(app: ArtificialMemoryCLI):
    """Show consolidation engine status and statistics."""
    stats = app.consolidation_engine.run_consolidation_cycle()  # Dry run to get stats
    console.print(Panel.fit(
        f"[bold]Topics Processed:[/bold] {stats['topics_processed']}\n"
        f"[bold]Memories Evaluated:[/bold] {stats['evaluated']}\n"
        f"[bold]Status Changed:[/bold] {stats['status_changed']}\n"
        f"[bold]Compressed:[/bold] {stats['compressed']}\n"
        f"[bold]Archived:[/bold] {stats['archived']}\n"
        f"[bold]Deep Archived:[/bold] {stats['deep_archived']}",
        title="Consolidation Status"
    ))


@cli.command()
@click.option('--topic', help='Topic path to consolidate')
@click.pass_obj
def consolidate_topic(app: ArtificialMemoryCLI, topic: str | None):
    """Run consolidation for specific topic."""
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        stats = app.consolidation_engine.consolidate_topic(t.id)
    else:
        stats = app.consolidation_scheduler.force_run()
    console.print(f"[green]Consolidation complete:[/green] {stats}")


@cli.command()
@click.option('--topic', help='Topic path to analyze')
@click.pass_obj
def associate(app: ArtificialMemoryCLI, topic: str | None):
    """Analyze and create semantic associations for topic."""
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topics = [t]
    else:
        topics = app.store.list_topics()

    total_created = 0
    for t in topics:
        console.print(f"[bold]Analyzing associations for {t.path}...[/bold]")
        associations = app.association_engine.analyze_and_create_associations(t.id)
        console.print(f"  [green]Created {len(associations)} associations[/green]")
        total_created += len(associations)

    console.print(f"[green]Total associations created: {total_created}[/green]")


@cli.command()
@click.argument('memory_id', type=int)
@click.option('--depth', default=2, help='Traversal depth')
@click.option('--min-strength', default=0.3, help='Minimum association strength')
@click.pass_obj
def associations(app: ArtificialMemoryCLI, memory_id: int, depth: int, min_strength: float):
    """Show associated memories for a memory."""
    memory = app.store.get_memory(memory_id)
    if not memory:
        console.print(f"[red]Memory {memory_id} not found[/red]")
        return

    console.print(f"[bold]Associations for Memory {memory_id} ({memory.memory_type.value}):[/bold]")

    # Get direct associations
    related = app.store.get_related_memories(memory_id, min_strength)

    if not related:
        console.print("[yellow]No associations found[/yellow]")
        return

    table = Table(title=f"Direct Associations (strength >= {min_strength})")
    table.add_column("Target ID", style="cyan")
    table.add_column("Type", style="magenta")
    table.add_column("Strength", style="yellow")
    table.add_column("Preview", style="white")

    for mem, assoc in related:
        preview = mem.content[:80].replace('\n', ' ') + "..."
        table.add_row(str(mem.id), assoc.association_type.value, f"{assoc.strength:.2f}", preview)

    console.print(table)

    # Show association path if requested
    if depth > 1:
        console.print(f"\n[bold]Exploring depth {depth}...[/bold]")
        visited = set([memory_id])
        current_level = [(memory_id, 0)]

        for d in range(1, depth + 1):
            next_level = []
            for mem_id, _ in current_level:
                related = app.store.get_related_memories(mem_id, min_strength)
                for mem, assoc in related:
                    if mem.id not in visited:
                        visited.add(mem.id)
                        next_level.append((mem.id, assoc.strength))
                        preview = mem.content[:60].replace('\n', ' ')
                        console.print(f"  {'  ' * d}└─ [{assoc.strength:.2f}] {mem.id}: {preview}...")

            current_level = next_level
            if not current_level:
                break


@cli.command()
@click.argument('source_id', type=int)
@click.argument('target_id', type=int)
@click.option('--max-depth', default=3, help='Maximum search depth')
@click.pass_obj
def assoc_path(app: ArtificialMemoryCLI, source_id: int, target_id: int, max_depth: int):
    """Find association path between two memories."""
    path = app.association_engine.find_association_path(source_id, target_id, max_depth)

    if path:
        console.print(f"[green]Found path (length {len(path)}):[/green]")
        for i, assoc in enumerate(path):
            direction = "→" if assoc.source_memory_id != target_id else "←"
            console.print(f"  {i+1}. {assoc.source_memory_id} {direction} {assoc.target_memory_id} [{assoc.association_type.value}, {assoc.strength:.2f}]")
    else:
        console.print(f"[yellow]No path found within depth {max_depth}[/yellow]")


@cli.command()
@click.option('--topic', help='Topic path')
@click.option('--timestamp', help='Timestamp (ISO format), defaults to now')
@click.option('--include-archived', is_flag=True, help='Include archived memories')
@click.pass_obj
def temporal_state(app: ArtificialMemoryCLI, topic: str | None, timestamp: str | None, include_archived: bool):
    """Show temporal state at a specific timestamp."""
    from datetime import datetime

    ts = datetime.fromisoformat(timestamp) if timestamp else datetime.now()

    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        state = app.temporal_engine.get_state_at(ts, t.id, include_archived)
    else:
        state = app.temporal_engine.get_state_at(ts, include_archived=include_archived)

    console.print(Panel.fit(
        f"[bold]Timestamp:[/bold] {ts.isoformat()}\n"
        f"[bold]Active Memories:[/bold] {len(state.active_memories)}\n"
        f"[bold]Active Decisions:[/bold] {len(state.active_decisions)}",
        title="Temporal State"
    ))

    if state.active_memories:
        table = Table(title="Active Memories")
        table.add_column("ID", style="cyan")
        table.add_column("Type", style="magenta")
        table.add_column("Resolution", style="yellow")
        table.add_column("Status", style="green")
        table.add_column("Preview", style="white")

        for mem in state.active_memories[:20]:
            table.add_row(str(mem.id), mem.memory_type.value, mem.resolution.name, mem.status.value, mem.content[:80].replace('\n', ' ') + "...")

        console.print(table)

    if state.active_decisions:
        table = Table(title="Active Decisions")
        table.add_column("ID", style="cyan")
        table.add_column("Decision", style="white")
        table.add_column("Confidence", style="yellow")

        for dec in state.active_decisions[:10]:
            table.add_row(str(dec.id), dec.decision_text[:80], f"{dec.confidence:.2f}")

        console.print(table)


@cli.command()
@click.option('--topic', required=True, help='Topic path')
@click.option('--start', required=True, help='Start timestamp (ISO format)')
@click.option('--end', required=True, help='End timestamp (ISO format)')
@click.pass_obj
def temporal_changes(app: ArtificialMemoryCLI, topic: str, start: str, end: str):
    """Show changes between two timestamps."""
    from datetime import datetime

    t = app.conversation_manager.get_or_create_topic(topic)
    start_ts = datetime.fromisoformat(start)
    end_ts = datetime.fromisoformat(end)

    changes = app.temporal_engine.get_changes_between(start_ts, end_ts, t.id)

    console.print(Panel.fit(
        f"[bold]Period:[/bold] {start} → {end}\n"
        f"[bold]Added:[/bold] {len(changes['added'])}\n"
        f"[bold]Removed:[/bold] {len(changes['removed'])}\n"
        f"[bold]Modified:[/bold] {len(changes['modified'])}",
        title="Temporal Changes"
    ))

    if changes['added']:
        console.print("[bold green]Added:[/bold green]")
        for item in changes['added']:
            console.print(f"  + {item['type']} ({item['id']}): {item['preview']}")

    if changes['removed']:
        console.print("[bold red]Removed:[/bold red]")
        for item in changes['removed']:
            console.print(f"  - {item['type']} ({item['id']}): {item['preview']}")

    if changes['modified']:
        console.print("[bold yellow]Modified:[/bold yellow]")
        for item in changes['modified']:
            console.print(f"  ~ {item['memory_id']}: content/status changed")


@cli.command()
@click.option('--topic', required=True, help='Topic path')
@click.option('--start', help='Start timestamp (ISO format)')
@click.option('--end', help='End timestamp (ISO format)')
@click.pass_obj
def temporal_timeline(app: ArtificialMemoryCLI, topic: str, start: str | None, end: str | None):
    """Show timeline of changes for a topic."""
    from datetime import datetime

    t = app.conversation_manager.get_or_create_topic(topic)

    start_ts = datetime.fromisoformat(start) if start else None
    end_ts = datetime.fromisoformat(end) if end else None

    timeline = app.temporal_engine.get_timeline_for_topic(t.id, start_ts, end_ts)

    console.print(Panel.fit(
        f"[bold]Topic:[/bold] {topic}\n"
        f"[bold]Events:[/bold] {len(timeline)}",
        title="Temporal Timeline"
    ))

    table = Table(title="Timeline")
    table.add_column("Timestamp", style="cyan")
    table.add_column("Memory ID", style="magenta")
    table.add_column("Type", style="yellow")
    table.add_column("Resolution", style="green")
    table.add_column("Status", style="blue")
    table.add_column("Preview", style="white")

    for event in timeline[:50]:
        table.add_row(
            event["timestamp"],
            str(event["memory_id"]),
            event["type"],
            event["resolution"],
            event["status"],
            event["preview"][:80]
        )

    console.print(table)


@cli.command()
@click.argument('query')
@click.option('--topic', help='Topic path')
@click.option('--level', type=click.Choice(['0', '1', '2', '3', '4']), default='2', help='Recall level')
@click.pass_obj
def confidence(app: ArtificialMemoryCLI, query: str, topic: str | None, level: str):
    """Compute and show confidence for a query."""
    from artificial_memory.core.models import RecallLevel

    recall_level = RecallLevel(int(level))

    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topic_id = t.id
    else:
        topic_id = None

    # Recall memories
    memories, tokens = app.recall_engine.recall(query, topic_id, recall_level, max_tokens=4000)

    if not memories:
        console.print("[yellow]No memories found for query[/yellow]")
        return

    # Compute confidence
    confidence = app.confidence_engine.compute_overall_confidence(query, memories, recall_level)

    console.print(Panel.fit(
        f"[bold]Query:[/bold] {query}\n"
        f"[bold]Recall Level:[/bold] {recall_level.name}\n"
        f"[bold]Memories Found:[/bold] {len(memories)}\n"
        f"[bold]Overall Confidence:[/bold] {confidence.overall:.2f} ({confidence.level.value})\n"
        f"[bold]Natural Language:[/bold] {confidence.to_natural_language()}",
        title="Confidence Assessment"
    ))

    # Show breakdown
    table = Table(title="Confidence Breakdown")
    table.add_column("Component", style="cyan")
    table.add_column("Score", style="yellow")
    table.add_column("Weight", style="magenta")

    table.add_row("Memory Confidence", f"{confidence.memory_confidence:.2f}", "40%")
    table.add_row("Retrieval Confidence", f"{confidence.retrieval_confidence:.2f}", "30%")
    table.add_row("Temporal Confidence", f"{confidence.temporal_confidence:.2f}", "15%")
    table.add_row("Source Confidence", f"{confidence.source_confidence:.2f}", "15%")

    console.print(table)

    # Show memories with individual confidence
    console.print("\n[bold]Memories with Individual Confidence:[/bold]")
    for mem in memories:
        mem_conf = app.confidence_engine.compute_memory_confidence(mem)
        console.print(f"  [{mem_conf:.2f}] {mem.id}: {mem.memory_type.value} - {mem.content[:80].replace(chr(10), ' ')}...")


@cli.command()
@click.argument('memory_id', type=int)
@click.pass_obj
def mem_confidence(app: ArtificialMemoryCLI, memory_id: int):
    """Show detailed confidence breakdown for a memory."""
    memory = app.store.get_memory(memory_id)
    if not memory:
        console.print(f"[red]Memory {memory_id} not found[/red]")
        return

    conf = app.confidence_engine.compute_memory_confidence(memory)

    console.print(Panel.fit(
        f"[bold]Memory ID:[/bold] {memory.id}\n"
        f"[bold]Type:[/bold] {memory.memory_type.value}\n"
        f"[bold]Resolution:[/bold] {memory.resolution.name}\n"
        f"[bold]Status:[/bold] {memory.status.value}\n"
        f"[bold]Base Confidence:[/bold] {memory.confidence:.2f}\n"
        f"[bold]Computed Confidence:[/bold] {conf:.2f}",
        title="Memory Confidence"
    ))

    # Show factors
    table = Table(title="Confidence Factors")
    table.add_column("Factor", style="cyan")
    table.add_column("Value", style="yellow")

    table.add_row("Base Confidence", f"{memory.confidence:.2f}")
    table.add_row("Status Modifier", f"{1.0 if memory.status.value == 'active' else 0.9 if memory.status.value == 'dormant' else 0.8 if memory.status.value == 'compressed' else 0.6 if memory.status.value == 'archived' else 0.4}")
    table.add_row("Resolution Modifier", f"{1.0 - memory.resolution.value * 0.05:.2f}")
    table.add_row("Age Modifier", f"{max(0.5, 1.0 - (datetime.now() - memory.created_at).days / 365 * 0.3):.2f}")
    table.add_row("Access Modifier", f"{min(1.0, 1.0 + memory.access_count * 0.02):.2f}")

    console.print(table)


@cli.command()
@click.option('--topic', help='Topic path')
@click.pass_obj
def style_profile(app: ArtificialMemoryCLI, topic: str | None):
    """Show conversation style profile for a topic."""
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topics = [t]
    else:
        topics = app.store.list_topics()

    for t in topics:
        console.print(f"[bold]Style Profile for {t.path}:[/bold]")
        profile = app.style_engine.build_topic_profile(t.id)

        console.print(Panel.fit(
            f"[bold]Sample Count:[/bold] {profile['sample_count']}\n"
            f"[bold]Updated:[/bold] {profile['updated_at']}",
            title=f"Style Profile: {t.name}"
        ))

        # User style
        user_style = profile['user_style']
        console.print("[bold]User Style:[/bold]")
        console.print(f"  Tone: {user_style['tone']}")
        console.print(f"  Formality: {user_style['formality']:.2f}")
        console.print(f"  Fillers: {', '.join(user_style['fillers'][:10]) or 'none'}")
        console.print(f"  Hesitations: {', '.join(user_style['hesitation_markers'][:10]) or 'none'}")
        console.print(f"  Avg Sentence Length: {user_style['avg_sentence_length']:.1f}")
        console.print(f"  Vocabulary Richness: {user_style['vocabulary_richness']:.2f}")

        # Assistant style
        assistant_style = profile['assistant_style']
        console.print("\n[bold]Assistant Style:[/bold]")
        console.print(f"  Tone: {assistant_style['tone']}")
        console.print(f"  Formality: {assistant_style['formality']:.2f}")
        console.print(f"  Fillers: {', '.join(assistant_style['fillers'][:10]) or 'none'}")
        console.print(f"  Hesitations: {', '.join(assistant_style['hesitation_markers'][:10]) or 'none'}")
        console.print(f"  Avg Sentence Length: {assistant_style['avg_sentence_length']:.1f}")
        console.print(f"  Vocabulary Richness: {assistant_style['vocabulary_richness']:.2f}")


@cli.command()
@click.argument('memory_id', type=int)
@click.option('--target-style', type=click.Choice(['user', 'assistant', 'combined']), default='combined', help='Target style to apply')
@click.pass_obj
def reconstruct_style(app: ArtificialMemoryCLI, memory_id: int, target_style: str):
    """Reconstruct memory text with a specific conversation style."""
    from artificial_memory.memory.style import ConversationStyle

    memory = app.store.get_memory(memory_id)
    if not memory:
        console.print(f"[red]Memory {memory_id} not found[/red]")
        return

    # Get style profile for the topic
    profile = app.style_engine.build_topic_profile(memory.topic_id)

    if target_style == 'user':
        target = ConversationStyle.from_dict(profile['user_style'])
    elif target_style == 'assistant':
        target = ConversationStyle.from_dict(profile['assistant_style'])
    else:
        target = ConversationStyle.from_dict(profile['combined_style'])

    reconstructed = app.style_engine.extractor.merge_styles(
        app.style_engine.extractor.extract_style(memory.content),
        target,
        0.3  # Keep 30% original, 70% target style
    )

    # Reconstruct text (simplified)
    reconstructed = app.style_engine.reconstruct_style(memory.content, target)

    console.print(Panel(memory.content[:500] + ("..." if len(memory.content) > 500 else ""), title="Original"))
    console.print(Panel(reconstructed[:500] + ("..." if len(reconstructed) > 500 else ""), title=f"Reconstructed ({target_style})"))

    # Show style differences
    console.print("\n[bold]Style Differences:[/bold]")
    console.print(f"  Tone: {memory.content[:50]}... → {target.tone}")
    console.print(f"  Formality: {memory.content[:50]}... → {target.formality:.2f}")
    console.print(f"  Fillers added: {', '.join(target.fillers[:5]) or 'none'}")


@cli.command()
@click.argument('query')
@click.option('--topic', help='Topic path')
@click.option('--max-tokens', default=4000, help='Max tokens for response')
@click.pass_obj
def human_recall(app: ArtificialMemoryCLI, query: str, topic: str | None, max_tokens: int):
    """Perform human-like recall with adaptive resolution."""
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topic_id = t.id
    else:
        topic_id = None

    response = app.human_recall_engine.simulate_human_recall(query, topic_id, max_tokens)
    console.print(Panel(response, title=f"Human-like Recall: {query}"))


@cli.command()
@click.argument('query')
@click.option('--topic', help='Topic path')
@click.pass_obj
def recall_explain(app: ArtificialMemoryCLI, query: str, topic: str | None):
    """Explain how human-like recall would work for a query."""
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topic_id = t.id
    else:
        topic_id = None

    explanation = app.human_recall_engine.get_recall_explanation(query, topic_id)

    console.print(Panel.fit(
        f"[bold]Query:[/bold] {explanation['query']}\n"
        f"[bold]Mode:[/bold] {explanation['mode']}\n"
        f"[bold]Resolution:[/bold] {explanation['resolution']}\n"
        f"[bold]Confidence:[/bold] {explanation['confidence']:.2f}\n"
        f"[bold]Memories Retrieved:[/bold] {explanation['memories_retrieved']}\n"
        f"[bold]Reasoning:[/bold] {explanation['reasoning']}",
        title="Human Recall Explanation"
    ))

    if explanation['adaptations']:
        table = Table(title="Resolution Adaptations")
        table.add_column("Memory ID", style="cyan")
        table.add_column("Mode", style="magenta")
        table.add_column("Target Resolution", style="yellow")
        table.add_column("Original Resolution", style="blue")
        table.add_column("Relevance", style="green")

        for a in explanation['adaptations']:
            table.add_row(
                str(a['memory_id']),
                a['mode'],
                a['target_resolution'],
                a['original_resolution'],
                f"{a['relevance']:.2f}"
            )

        console.print(table)


if __name__ == '__main__':
    cli()


# Vector Search Commands
@cli.command()
@click.argument('query')
@click.option('--topic', help='Topic path')
@click.option('--k', default=10, help='Number of results')
@click.option('--threshold', default=0.0, help='Similarity threshold')
@click.pass_obj
def vector_search(app: ArtificialMemoryCLI, query: str, topic: str | None, k: int, threshold: float):
    """Search memories using vector similarity."""
    topic_id = None
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topic_id = t.id

    results = app.vector_search_engine.search(query, topic_id=topic_id, k=k, threshold=threshold)

    console.print(Panel.fit(
        f"[bold]Query:[/bold] {query}\n"
        f"[bold]Results:[/bold] {len(results)}",
        title="Vector Search"
    ))

    if results:
        table = Table(title="Vector Search Results")
        table.add_column("Memory ID", style="cyan")
        table.add_column("Score", style="green")
        table.add_column("Preview", style="white")

        for r in results:
            mem = app.store.get_memory(r.memory_id)
            preview = mem.content[:100].replace('\n', ' ') + "..." if mem else "N/A"
            table.add_row(str(r.memory_id), f"{r.score:.4f}", preview)

        console.print(table)


@cli.command()
@click.argument('query')
@click.option('--topic', help='Topic path')
@click.option('--k', default=10, help='Number of results')
@click.option('--vector-weight', default=0.7, help='Vector search weight')
@click.option('--keyword-weight', default=0.3, help='Keyword search weight')
@click.pass_obj
def hybrid_search(app: ArtificialMemoryCLI, query: str, topic: str | None, k: int, vector_weight: float, keyword_weight: float):
    """Hybrid vector + keyword search."""
    topic_id = None
    if topic:
        t = app.conversation_manager.get_or_create_topic(topic)
        topic_id = t.id

    results = app.vector_search_engine.hybrid_search(query, topic_id=topic_id, k=k,
                                                      vector_weight=vector_weight, keyword_weight=keyword_weight)

    console.print(Panel.fit(
        f"[bold]Query:[/bold] {query}\n"
        f"[bold]Results:[/bold] {len(results)}",
        title="Hybrid Search"
    ))

    if results:
        table = Table(title="Hybrid Search Results")
        table.add_column("Memory ID", style="cyan")
        table.add_column("Score", style="green")
        table.add_column("Preview", style="white")

        for r in results:
            mem = app.store.get_memory(r.memory_id)
            preview = mem.content[:100].replace('\n', ' ') + "..." if mem else "N/A"
            table.add_row(str(r.memory_id), f"{r.score:.4f}", preview)

        console.print(table)


@cli.command()
@click.pass_obj
def vector_stats(app: ArtificialMemoryCLI):
    """Show vector index statistics."""
    stats = app.vector_search_engine.get_stats()
    console.print(Panel.fit(
        f"[bold]Total Vectors:[/bold] {stats['total_vectors']}\n"
        f"[bold]Dimension:[/bold] {stats['dimension']}\n"
        f"[bold]Index Type:[/bold] {stats['index_type']}\n"
        f"[bold]Memory Mappings:[/bold] {stats['memory_mappings']}",
        title="Vector Index Stats"
    ))


@cli.command()
@click.pass_obj
def vector_rebuild(app: ArtificialMemoryCLI):
    """Rebuild vector index from all memories."""
    console.print("[yellow]Rebuilding vector index...[/yellow]")
    app.vector_search_engine._rebuild_index()
    stats = app.vector_search_engine.get_stats()
    console.print(f"[green]Rebuilt index with {stats['total_vectors']} vectors[/green]")


if __name__ == '__main__':
    cli()
