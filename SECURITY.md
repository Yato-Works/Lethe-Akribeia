# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.3.x   | ✅ (current) |
| < 0.3   | ❌ |

## Reporting a Vulnerability

Please report security vulnerabilities responsibly:

1. **Do NOT open a public GitHub issue** for security vulnerabilities.
2. Open a private security advisory via GitHub:
   <https://github.com/Yato-Works/Lethe-Akribeia/security/advisories/new>
3. Include: description, affected components, reproduction steps, and
   suggested mitigation if available.

You will receive an acknowledgment within **72 hours** and a status update
within **7 days**.

## Security Notes for Operators

- **Secrets**: `RuntimeConfig` contains no hard-coded secrets. Set
  `jwt_secret`, `private_key` and `public_key` explicitly in production;
  otherwise ephemeral values are generated and sessions/keys rotate on restart.
- **Auth**: authentication is disabled by default (`enable_auth=False`) for
  local development. Always enable it when exposing the API beyond localhost.
  WebSocket clients should prefer the `Authorization` / `X-API-Key` headers;
  the `?token=` / `?api_key=` query fallback exists for browsers but query
  strings can be captured by proxy and access logs.
- **Transport**: the server serves plain HTTP unless `LETHE_SSL_CERTFILE` and
  `LETHE_SSL_KEYFILE` are both set. Set them (and terminate TLS at a proxy if you
  prefer) before exposing the service.
- **Containers**: the image's uvicorn binds `0.0.0.0` inside the container, which
  is required for published ports; the shipped compose files publish only
  `127.0.0.1:8000`. Do not widen the host mapping (for example `8000:8000`)
  without auth, TLS, or a gateway in front. The application process is
  load-tested (see `docs/STATUS.md`, blocker #4); the container image itself is
  unmeasured, so do not treat host numbers as container capacity.
- **Rate limiting**: `LETHE_RATE_LIMIT=<requests/minute>` enables a per-process
  sliding window keyed by API key, falling back to client IP. It is not distributed:
  with multiple workers or replicas each process keeps its own budget, so use a
  shared gateway limiter for a real deployment. `/health` and CORS preflight are
  exempt.
- **Isolation**: projects/topics carry an `owner_id` with per-owner uniqueness,
  and authenticated requests are scoped to the caller on topic-path routes,
  direct-id routes (conversations, memories, associations, confidence) and
  vector retrieval (the owner filter runs before `LIMIT`; the FAISS/pgvector
  index itself is still global, not one index per user).
  Global metrics/consolidation/vector-index endpoints
  require an admin, and topic-less recall/context/confidence is scoped to the
  caller's topics while auth is on. On-disk memory and conversation files are
  written under `owner-<id>/` for owned topics, so two users with the same topic
  path do not share files. Isolation depends on auth being enabled;
  auth tables and the owner-scoped projects/topics migration work on both SQLite
  and PostgreSQL. Scripted-SQL unit tests cover both dialects, and a live suite
  (`LETHE_POSTGRES_TEST_DSN`) was exercised against PostgreSQL 18.6 and runs in
  the Linux CI job against PostgreSQL 16 + pgvector. That still does not cover
  your PostgreSQL version, extensions, proxy, or backup/restore path, so run the
  suite against a pre-production deployment before treating it as verified for
  mutually untrusted tenants.
- **Data at rest**: memory stores (SQLite / PostgreSQL) are not encrypted by
  the runtime. Use disk-level encryption for sensitive deployments.
- **Federation**: memory exchange between nodes is experimental; do not rely
  on it for adversarial environments until cryptographic provenance is
  implemented (planned post-V1).
