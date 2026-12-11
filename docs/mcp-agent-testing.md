# Testing Artificial Memory with Real MCP Agents

Two levels of MCP verification exist in this repo:

1. **Automated smoke test** (`scripts/mcp_smoke_test.py`) — spawns the real
   MCP server as a subprocess and exercises all 8 tools end-to-end via the
   official MCP stdio client. CI-friendly:

   ```bash
   python scripts/mcp_smoke_test.py
   # -> MCP SMOKE TEST: PASS (all tools responded)
   ```

2. **Real-agent testing** — register the server in an actual MCP client
   (Cline, Hermes, Claude Desktop, ...) and drive it conversationally.
   This is what the automated test cannot replace: the agent's tool-selection
   behavior, multi-turn memory usage, and latency feel.

## Register with an MCP client

1. Install the package and MCP extra into the Python environment that will
   run the server:

   ```bash
   pip install -e ".[mcp,vector]"
   ```

2. Generate a configuration entry for that exact environment:

   ```bash
   lethe setup
   ```

   Copy the JSON into your MCP client's server configuration. It pins the
   Python executable and uses the OS-standard per-user data directory.

3. In Cline, open the MCP settings file:

   `%APPDATA%\Code\User\globalStorage\saoudrizwan.claude-dev\settings\cline_mcp_settings.json`

4. Restart the client and confirm its MCP status reports the server connected.
   Keep write tools under the client's normal approval policy.

Protocol smoke coverage does not certify a client's UI, tool selection, or
multi-session behavior. Record the client name/version and run the checklist
below before describing that combination as verified.

## Manual E2E checklist (any agent)

Run these as a *fresh conversation* per step to test real persistence:

| Step | Say / do | Expected |
|---|---|---|
| 1 | "Remember that we chose PostgreSQL for production because of multi-region support." | Agent calls `memory_remember`, reports success |
| 2 | "Remember that release 0.2.0 ships in November with the memory debugger." | Second memory stored |
| 3 | New session: "Which database did we pick for production, and why?" | Agent calls `memory_recall`, answers PostgreSQL + multi-region with confidence |
| 4 | "Show me where that memory came from." | Agent calls `memory_trace`, cites source conversation/timestamp |
| 5 | "What do we know about the 0.2.0 release timeline?" | `memory_recall` or `memory_timeline` returns the November entry |
| 6 | "Why would you recall these memories for that question?" | `memory_explain` returns mode/resolution/reasoning |
| 7 | "Forget the release date memory." | Agent calls `memory_forget` and says the original conversation remains stored |

Pass criteria: steps 3–6 succeed **across sessions**, and provenance in step 4
traces back to the exact conversation from step 1.

## Notes

- The MCP server is stdio-based (`python -m artificial_memory.mcp`); HTTP
  transports are out of scope for V1.
- The server stores data under the OS user data directory by default. Set
  `DATABASE_PATH`, `MEMORY_FILES_PATH`, and `VECTOR_INDEX_PATH` to override it.
- `scripts/real_agent_e2e.py` sets those paths to its own temporary directory;
  it never uses the operator's normal Lethe database.
- Requires `mcp>=1.0,<2.0` (the FastMCP API moved to a separate package in
  mcp 2.x — see `pyproject.toml`).
- If a tool returns an error, re-run the smoke test first; it isolates server
  issues from agent-integration issues.
