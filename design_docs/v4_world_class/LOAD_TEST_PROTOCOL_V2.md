# HTTP API load-test protocol v2 (release blocker #4)

**Status:** pre-registered before the v2 confirmatory run (2026-12-04).
**Supersedes for evidence:** `LOAD_TEST_PROTOCOL.md` (v1).
**Harness:** `scripts/benchmarks/load_test_api.py --client raw`.
**Artifact:** `benchmark_results/load_test/<timestamp>_api_load_v2.json`.

---

## 1. Why v2 exists

v1 pre-registered an `httpx` closed-loop client and ran the full matrix. Its
result is the pilot artifact
`benchmark_results/load_test/20261204_130818_api_load.json`:

- workers=1, C=64: ~72 RPS, p50 ~624 ms, p99 ~3.5 s, 100% success.
- workers=2, C=64: ~70 RPS, p50 ~655 ms, p99 ~3.4 s, 100% success.
- automatic G1: **fail** (paired RPS ratio 1.03).
- G2 (C=128, one worker): **pass** (100% success, p99 ~6.8 s).

A post-run diagnostic showed that the **single-process `httpx` client is the
bottleneck**, not the server:

| client shape | total RPS | note |
|---|---:|---|
| 1 httpx process × 16 | 83 | |
| 2 httpx processes × 8 | 297 | |
| 4 httpx processes × 4 | 485 | |
| 1 raw-socket process × 16 | **1453** | server CPU ~1.3 cores |
| 2 raw-socket processes × 16 | **2126** | server CPU ~2.5 cores |

A trivial ASGI app (no store, no middleware) reached **8268 RPS** with one raw
client process, confirming the harness can drive far more than the app.

Therefore v1's G1 is **not evaluable as evidence about the server**: the load
generator saturated below the app's capacity. The v1 numbers are kept as a
pilot and are not used to decide the worker question.

## 2. Change from v1

1. The load generator is a **raw keep-alive HTTP/1.1 client** (`--client raw`).
   It writes a fixed request and reads the fixed response; it does not parse
   JSON per request. `--client httpx` remains available to reproduce v1.
2. A **calibration gate (C0)** runs the trivial ASGI app before the app cells,
   so a client-bound run is rejected before it can produce a gate decision.
3. G1 is kept at **C=64 with the same 1.30 threshold**. A second G1b at **C=16**
   is added because the pilot identified C=16 as the saturation point; both use
   the same rule.
4. The artifact records `matrix.client = "raw"` and the protocol SHA-256.

## 3. Environment (unchanged)

WSL2 Ubuntu 22.04, Python 3.11.18 (uv standalone), 6 vCPU, ~15 GiB RAM, source
tree through `PYTHONPATH=<repo>/src`, SQLite temp DB per cell, auth and rate
limiting off, loopback `127.0.0.1`. **Not the Docker image**; Docker is
unavailable, so the container layer remains unmeasured.

## 4. Matrix

| factor | values |
|---|---|
| client | raw keep-alive (1 process) |
| workers | 1, 2 |
| concurrency | 16, 64 |
| backpressure cell | workers 1, concurrency 128 |
| measured duration | 10 s per cell |
| warmup | 3 s per cell (discarded) |
| repeats | 3 per cell |

Cells run back to back within a repeat; the worker arms are adjacent at each
concurrency, so the comparison is paired within the run. Repeats are
independent (fresh server process and temp database).

## 5. Calibration (C0, pre-registered)

Before the app cells, run the trivial ASGI app
(`scripts/benchmarks/load_test_api.py` uses the real app; the calibration app is
a separate minimal ASGI callable) with workers=1, concurrency=16, raw client,
3 repeats.

**C0 passes when the median RPS is ≥ 4,000.** Pilot: 8,268 RPS. If C0 fails,
the v2 run is **invalid** and no G1/G1b/G2 decision is recorded.

The calibration is a harness check, not a product metric; it is stored in the
artifact under `calibration`.

## 6. Gates (fixed before the v2 run; do not move after seeing data)

**G1 — scaling at concurrency 64.**
Pass when all three hold:
1. median paired `RPS(2 workers) / RPS(1 worker)` ≥ **1.30**;
2. median paired `p99(2 workers) / p99(1 worker)` ≤ **2.00**;
3. success rate is **100%** in both arms.

**G1b — scaling at concurrency 16 (same rule as G1).**

**G2 — backpressure at workers 1, concurrency 128.**
Pass when both hold:
1. median success rate ≥ **0.99**;
2. median p99 ≤ **10,000 ms**.

**G3 — measurement validity (scaling cells, concurrency 16 and 64).**
Every response in every measured scaling cell must be HTTP 200 with
`{"status":"healthy","db":true}` and success rate 100%. Any failure invalidates
the affected run and G1/G1b are not evaluated on invalid data. The backpressure
cell (C=128) is governed by G2, not G3.

## 7. Decision rule

- **G1 and G1b pass** ⇒ document two workers as an opt-in capacity lever
  (default stays one worker; no runtime default changes).
- **G1 or G1b fails while C0 passes** ⇒ document the single-process ceiling;
  do not ship a worker knob.
- **C0 fails** ⇒ report the harness as client-bound and make no worker claim.
- The **image remains explicitly not a production deployment target**: the
  container layer is unmeasured and host numbers do not transfer to it. This is
  a documented gap, not a pass.
- Negative results are reported as measured.

## 8. Out of scope

Same as v1: container throughput/memory, Postgres, Ollama/OpenAI, vector search,
write endpoints, `/recall`, `/context`, WebSocket concurrency, multi-host and
network-latency effects.
