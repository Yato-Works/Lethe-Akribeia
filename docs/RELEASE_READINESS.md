# Local Agent Release Readiness

This checklist defines the evidence required before removing the experimental
label for a Windows-first personal local-agent release.

| Gate | Current evidence | Release decision |
|---|---|---|
| Installable artifact | Windows non-editable wheel install and MCP remember/forget smoke passed locally; CI job added | Wait for hosted CI pass on the release commit |
| Supported environments | Windows CPython 3.11 primary; Ubuntu 3.11/3.12 in CI; macOS unverified | Publish only the tested support boundary |
| Local data recovery | SQLite backup/restore and corrupt-source rejection regression passes; backups contain the DB | Keep generated files and vector indexes documented as rebuildable |
| Agent compatibility | MCP stdio smoke passes with the official Python client | Record at least one real Windows MCP client/version manual run |
| Release integrity | Read-only CI default, version-matched tags, `twine check`, weekly dependency updates | Run the release workflow successfully; configure PyPI Trusted Publishing only if publishing there |
| Product quality | Full suite: 1967 passed, 25 skipped, 2 xfailed, 2 xpassed; coverage floor 55% | Review skips/expected failures and benchmark caveats for each release |

Do not change the package classifier or public status badge based only on a
local test run. Change them after the hosted release gates pass and the manual
agent run is recorded. This repository change does not publish a package or
create a release.
