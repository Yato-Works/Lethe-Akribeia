# HTTP API load-test protocol (release blocker #4)

**Status:** pre-registered before the first server start (2026-12-04).
**Owner:** release blocker #4 — "No worker/load test".
**Harness:** `scripts/benchmarks/load_test_api.py`.
**Artifact:** `benchmark_results/load_test/<timestamp>_api_load.json` (written by the harness).

---

## 1. The debt

`docs/STATUS.md` records that the image runs a single uvicorn process and that
no throughput, latency, backpressure or multi-worker test exists, so the image
is not a production deployment target. That statement is currently an untested
claim in both directions: nothing shows the process is fast, and nothing shows
where it breaks.

Docker and `docker compose` are **not available** in the measurement
environment (no CLI, no daemon, no Docker Desktop install). The container image
therefore cannot be exercised here. This protocol measures the **application
process** on Linux and leaves the container layer explicitly unmeasured.

## 2. Questions

**Q1 (scaling).** Does a second uvicorn worker raise throughput for the
read-only `/health` endpoint, without a large tail-latency penalty or errors?

**Q2 (backpressure).** At high concurrency on one worker, does the server queue
requests (latency grows, errors stay near zero) or drop them?

**Q3 (capacity, report-only).** What are the absolute throughput and latency
numbers at concurrency 1, 16 and 64?

`/health` is chosen because it is public (`PUBLIC_PATHS`), needs no auth, does
no writes, and calls `SELECT 1` on the store. It is the orchestrator probe, not
a proxy for `/recall` or `/context`; those heavier endpoints are **not**
measured and no claim is made about them.

## 3. Environment (declared before the run)

- WSL2 Ubuntu 22.04 on the development host; Python 3.11.18 (uv standalone
  build); 6 vCPU; ~15 GiB RAM.
- Source tree on the Windows mount, imported through `PYTHONPATH=<repo>/src`
  (no wheel, no editable install). Same code as the checkout under test.
- SQLite temp database per cell (`DATABASE_PATH`), auth disabled
  (`LETHE_ENABLE_AUTH=0`), rate limiting disabled (`LETHE_RATE_LIMIT=0`),
  PostgreSQL off (`USE_POSTGRES=0`), loopback `127.0.0.1`.
- **Not the Docker image.** No container, no Docker network, no Postgres, no
  Ollama. Results are host numbers and must not be restated as container
  numbers.

## 4. Matrix

| factor | values |
|---|---|
| workers | 1, 2 |
| concurrency | 1, 16, 64 |
| backpressure cell | workers 1, concurrency 128 |
| measured duration | 10 s per cell |
| warmup | 3 s per cell (discarded) |
| repeats | 3 per cell |

Each repeat runs the cells back to back, and the worker arms are adjacent
(`w1, w2` at each concurrency), so the worker comparison is paired within the
run. Repeats are independent runs (fresh server process and temp database).

Closed-loop clients: each of the C coroutines issues the next request only
after the previous response returns. `httpx.AsyncClient` with keep-alive and a
connection pool of C. A request that raises still contributes its elapsed time
and is counted as an error.

## 5. Metrics

Per cell and repeat: attempts, errors, success rate, requests/second, mean,
p50, p95, p99 and max latency (ms), and server startup seconds (spawn → first
`200` with `db: true`).

Aggregation: median across the 3 repeats per cell. The worker comparison uses
the median of the three **paired** per-repeat ratios, not a ratio of unpaired
medians.

## 6. Gates (fixed before the run; do not move after seeing data)

**G1 — scaling at concurrency 64.**
Pass when all three hold:
1. median paired `RPS(2 workers) / RPS(1 worker)` ≥ **1.30**;
2. median paired `p99(2 workers) / p99(1 worker)` ≤ **2.00**;
3. success rate is **100%** in both arms.

Pass ⇒ document two workers as an opt-in capacity lever (default stays one
worker). Fail ⇒ document the single-process ceiling; do not ship a worker knob.

**G2 — backpressure at workers 1, concurrency 128.**
Pass when both hold:
1. median success rate ≥ **0.99**;
2. median p99 ≤ **10,000 ms**.

Pass ⇒ the server queues under this load. Fail ⇒ record the ceiling and state
that a proxy/queue is required.

**G3 — measurement validity (concurrency 1, 16, 64 only).**
Every response must be HTTP 200 with body `{"status": "healthy", "db": true}`
and every cell must have success rate 100%. If G3 fails, the affected run is
invalid and is re-run; G1 is not evaluated on invalid data.

## 7. Decision rule

- The **load-test debt** is resolved when this protocol, the harness, and the
  artifact are committed and the artifact reproduces the numbers stated in
  `docs/STATUS.md`.
- The **image remains explicitly not a production deployment target**: the
  container layer is unmeasured and the absolute numbers do not transfer to it.
  This is a documented gap, not a pass.
- No runtime default changes. If G1 passes, a worker count is documented as an
  opt-in lever only; the default command stays single-process.
- Negative results (G1 or G2 failing) are the deliverable and are reported as
  measured.

## 8. Out of scope

- Container/image throughput and memory.
- Postgres, Ollama/OpenAI, vector search, write endpoints, `/recall`,
  `/context`, WebSocket concurrency.
- Multi-host or network-latency effects; this is loopback.
