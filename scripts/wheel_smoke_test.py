"""Verify a built wheel from an installed, non-editable environment."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _check_installed_package() -> Path:
    import artificial_memory

    package = Path(artificial_memory.__file__).resolve()
    source_tree = Path(__file__).resolve().parents[1] / "src"
    if package.is_relative_to(source_tree):
        raise RuntimeError(f"Imported from source checkout instead of installed wheel: {package}")
    return package


async def _check_mcp(temp_dir: Path, env: dict[str, str]) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "artificial_memory.mcp"],
        env=env,
        cwd=temp_dir,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {tool.name for tool in (await session.list_tools()).tools}
            if "memory_remember" not in tools or "memory_forget" not in tools:
                raise RuntimeError(f"Installed MCP tools are incomplete: {sorted(tools)}")
            result = await session.call_tool(
                "memory_remember",
                {"content": "Wheel install smoke check", "topic": "WheelSmoke"},
            )
            if result.isError or not result.content:
                raise RuntimeError("Installed MCP server could not store a memory")
            payload = json.loads(result.content[0].text)
            identity = payload.get("identity") or {}
            memory_id = identity.get("memory_id") or payload.get("id") or payload.get("memory_id")
            if memory_id is None:
                raise RuntimeError(f"Remember response has no memory id: {payload}")
            forgotten = await session.call_tool("memory_forget", {"memory_id": memory_id})
            if forgotten.isError or not json.loads(forgotten.content[0].text).get("deleted"):
                raise RuntimeError("Installed MCP server could not forget the stored memory")


def main() -> None:
    package = _check_installed_package()
    cli = shutil.which("lethe")
    if cli is None:
        raise RuntimeError("Installed lethe console script was not found on PATH")

    with tempfile.TemporaryDirectory(prefix="lethe-wheel-smoke-") as temp_name:
        temp_dir = Path(temp_name)
        env = os.environ.copy()
        env.update(
            {
                "DATABASE_PATH": str(temp_dir / "setup-check.db"),
                "MEMORY_FILES_PATH": str(temp_dir / "files"),
                "VECTOR_INDEX_PATH": str(temp_dir / "vectors"),
            }
        )
        help_result = subprocess.run(
            [cli, "--help"], cwd=temp_dir, env=env, capture_output=True, text=True
        )
        if help_result.returncode:
            raise RuntimeError(f"Installed CLI failed: {help_result.stderr}")
        setup = subprocess.run(
            [cli, "setup"], cwd=temp_dir, env=env, capture_output=True, text=True
        )
        if setup.returncode:
            raise RuntimeError(f"Installed lethe setup failed: {setup.stderr}")
        config = json.loads(setup.stdout)
        if not config.get("mcpServers", {}).get("lethe-akribeia"):
            raise RuntimeError("lethe setup did not emit an MCP server entry")
        if (temp_dir / "setup-check.db").exists():
            raise RuntimeError("lethe setup unexpectedly initialized a database")

        from artificial_memory.storage.sqlite_store import SQLiteMemoryStore

        store = SQLiteMemoryStore(temp_dir / "schema-check.db")
        store.close()
        asyncio.run(_check_mcp(temp_dir, env))
        print(f"Wheel smoke passed using installed package: {package}")
        print("CLI, setup JSON, SQLite schema, MCP remember, and memory_forget passed.")


if __name__ == "__main__":
    main()
