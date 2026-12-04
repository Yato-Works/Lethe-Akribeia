"""Closed-loop load test for the Artificial Memory HTTP API.

This harness starts the real ASGI app under uvicorn (``--workers`` is
configurable), waits for ``/health``, then drives a fixed number of concurrent
closed-loop clients for a fixed duration. It records throughput, latency
percentiles and errors, repeats each cell, and writes one JSON artifact.

It is deliberately *not* a benchmark of the container image: it runs the
application process on the host. See
``design_docs/v4_world_class/LOAD_TEST_PROTOCOL_V2.md`` for the pre-registered
matrix, gates and the container caveat.

The default ``--client raw`` writes a fixed HTTP/1.1 request over keep-alive
sockets. ``--client httpx`` reproduces the v1 pilot, whose single-process httpx
client saturated below the app's capacity (see the v2 protocol).

Usage::

    python scripts/benchmarks/load_test_api.py \
        --workers 1,2 --concurrency 1,16,64 --backpressure-concurrency 128 \
        --duration 10 --warmup 3 --repeats 3 --client raw

    # quick wiring smoke (not evidence)
    python scripts/benchmarks/load_test_api.py \
        --workers 1 --concurrency 1 --no-backpressure \
        --duration 2 --warmup 1 --repeats 1
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = "design_docs/v4_world_class/LOAD_TEST_PROTOCOL_V2.md"
DEFAULT_OUT_DIR = ROOT / "benchmark_results" / "load_test"

HOST = "127.0.0.1"
HEALTH_PATH = "/health"


# --------------------------------------------------------------------------- #
# Pure helpers (unit-tested without starting a server)
# --------------------------------------------------------------------------- #
def parse_int_csv(raw: str) -> list[int]:
    """Parse ``"1, 2,2"`` into ``[1, 2]`` (deduplicated, order preserved)."""
    values: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise argparse.ArgumentTypeError(f"values must be positive, got {value}")
        if value not in values:
            values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("at least one value is required")
    return values


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile; ``q`` in ``[0, 100]``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float | int]:
    """Return count/mean/p50/p95/p99/max for a latency sample."""
    if not latencies_ms:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": len(latencies_ms),
        "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
        "p50_ms": round(percentile(latencies_ms, 50), 3),
        "p95_ms": round(percentile(latencies_ms, 95), 3),
        "p99_ms": round(percentile(latencies_ms, 99), 3),
        "max_ms": round(max(latencies_ms), 3),
    }


def median(values: list[float]) -> float:
    """Median of a non-empty list (0.0 when empty)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


# --------------------------------------------------------------------------- #
# Server lifecycle
# --------------------------------------------------------------------------- #
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


def server_env(workdir: Path, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    src = str(ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    env["DATABASE_PATH"] = str(workdir / "memory.db")
    env["MEMORY_FILES_PATH"] = str(workdir / "memory_files")
    env["VECTOR_INDEX_PATH"] = str(workdir / "vector_index")
    env["LETHE_ENABLE_AUTH"] = "0"
    env["ENABLE_AUTH"] = "0"
    env["USE_POSTGRES"] = "0"
    env["LETHE_RATE_LIMIT"] = "0"
    (workdir / "memory_files").mkdir(parents=True, exist_ok=True)
    (workdir / "vector_index").mkdir(parents=True, exist_ok=True)
    return env


def precreate_database(python: str, env: dict[str, str]) -> None:
    """Create the SQLite schema once so worker startup does not race on DDL."""
    code = (
        "from artificial_memory.storage.sqlite_store import SQLiteMemoryStore\n"
        "store = SQLiteMemoryStore(__import__('os').environ['DATABASE_PATH'])\n"
        "store.close()\n"
    )
    completed = subprocess.run(
        [python, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "failed to pre-create the SQLite schema:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )


def start_server(
    python: str,
    port: int,
    workers: int,
    workdir: Path,
    env: dict[str, str],
    app: str = "artificial_memory.api.server:app",
    app_dir: Path | None = None,
    cwd: Path = ROOT,
) -> tuple[subprocess.Popen[bytes], Any]:
    log_path = workdir / "server.log"
    log = open(log_path, "wb")
    cmd = [
        python,
        "-m",
        "uvicorn",
        app,
        "--host",
        HOST,
        "--port",
        str(port),
        "--workers",
        str(workers),
        "--log-level",
        "warning",
    ]
    if app_dir is not None:
        cmd += ["--app-dir", str(app_dir)]
    kwargs: dict[str, Any] = {"cwd": str(cwd), "env": env, "stdout": log, "stderr": subprocess.STDOUT}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    return proc, log


def log_tail(log_path: Path, limit: int = 40) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-limit:])


def wait_ready(
    proc: subprocess.Popen[bytes],
    url: str,
    timeout: float,
    log_path: Path,
) -> float:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if proc.poll() is not None:
            raise RuntimeError(
                f"server exited before becoming ready (code {proc.returncode})\n"
                f"{log_tail(log_path)}"
            )
        try:
            response = httpx.get(url, timeout=2.0)
            if response.status_code == 200 and response.json().get("db") is True:
                return time.monotonic() - started
        except Exception:
            pass
        time.sleep(0.1)
    raise TimeoutError(f"server was not ready within {timeout:.0f}s\n{log_tail(log_path)}")


def stop_server(proc: subprocess.Popen[bytes], log: Any) -> None:
    if proc.poll() is None:
        try:
            if os.name == "nt":
                proc.terminate()
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    try:
        log.close()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Load generation
# --------------------------------------------------------------------------- #
async def _client_loop(
    client: httpx.AsyncClient,
    url: str,
    deadline: float,
    out: list[tuple[list[float], int, int, dict[str, int]]],
) -> None:
    latencies: list[float] = []
    attempts = 0
    errors = 0
    statuses: dict[str, int] = {}
    while time.monotonic() < deadline:
        attempts += 1
        started = time.perf_counter()
        try:
            response = await client.get(url)
            latencies.append((time.perf_counter() - started) * 1000.0)
            key = str(response.status_code)
            statuses[key] = statuses.get(key, 0) + 1
            if response.status_code != 200:
                errors += 1
                continue
            try:
                body = response.json()
            except Exception:
                errors += 1
                continue
            if body.get("status") != "healthy" or body.get("db") is not True:
                errors += 1
        except Exception:
            latencies.append((time.perf_counter() - started) * 1000.0)
            errors += 1
    out.append((latencies, attempts, errors, statuses))


async def _drive(
    client: httpx.AsyncClient,
    url: str,
    concurrency: int,
    seconds: float,
) -> list[tuple[list[float], int, int, dict[str, int]]]:
    deadline = time.monotonic() + seconds
    out: list[tuple[list[float], int, int, dict[str, int]]] = []
    await asyncio.gather(
        *[_client_loop(client, url, deadline, out) for _ in range(concurrency)]
    )
    return out


async def measure_httpx(
    url: str,
    concurrency: int,
    duration: float,
    warmup: float,
) -> dict[str, Any]:
    limits = httpx.Limits(
        max_connections=max(concurrency, 1),
        max_keepalive_connections=max(concurrency, 1),
    )
    timeout = httpx.Timeout(60.0, connect=10.0)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        if warmup > 0:
            await _drive(client, url, concurrency, warmup)
        started = time.monotonic()
        results = await _drive(client, url, concurrency, duration)
        elapsed = time.monotonic() - started

    latencies: list[float] = []
    attempts = 0
    errors = 0
    statuses: dict[str, int] = {}
    for local, local_attempts, local_errors, local_statuses in results:
        latencies.extend(local)
        attempts += local_attempts
        errors += local_errors
        for key, count in local_statuses.items():
            statuses[key] = statuses.get(key, 0) + count

    return {
        "attempts": attempts,
        "errors": errors,
        "success_rate": (attempts - errors) / attempts if attempts else 0.0,
        "rps": attempts / elapsed if elapsed > 0 else 0.0,
        "elapsed_seconds": round(elapsed, 3),
        "latency_ms": summarize_latencies(latencies),
        "status_codes": statuses,
    }


# --------------------------------------------------------------------------- #
# Raw keep-alive client
#
# The httpx client is convenient but its per-request overhead saturates a
# single Python process at a few hundred RPS, which is below the app's own
# capacity and hides worker scaling. The raw client writes a fixed HTTP/1.1
# request and reads the fixed response, so it can drive thousands of RPS.
# --------------------------------------------------------------------------- #
RAW_REQUEST = (
    b"GET /health HTTP/1.1\r\n"
    b"Host: 127.0.0.1\r\n"
    b"Connection: keep-alive\r\n"
    b"\r\n"
)


def content_length(header: bytes) -> int:
    """Return the ``Content-Length`` value in an HTTP header block (0 if absent)."""
    for line in header.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            return int(line.split(b":", 1)[1].strip())
    return 0


async def _raw_connection(
    host: str,
    port: int,
    deadline: float,
    out: list[tuple[list[float], int, int]],
) -> None:
    latencies: list[float] = []
    errors = 0
    attempts = 0
    while time.monotonic() < deadline:
        try:
            reader, writer = await asyncio.open_connection(host, port, limit=2**20)
        except Exception:
            await asyncio.sleep(0.01)
            continue
        try:
            while time.monotonic() < deadline:
                attempts += 1
                started = time.perf_counter()
                writer.write(RAW_REQUEST)
                await writer.drain()
                header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
                length = content_length(header)
                body = (
                    await asyncio.wait_for(reader.readexactly(length), 30)
                    if length
                    else b""
                )
                latencies.append((time.perf_counter() - started) * 1000.0)
                if not header.startswith(b"HTTP/1.1 200") or b'"db":true' not in body:
                    errors += 1
        except (
            TimeoutError,
            asyncio.IncompleteReadError,
            ConnectionResetError,
            BrokenPipeError,
        ):
            continue
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
    out.append((latencies, errors, attempts))


async def _raw_drive(
    host: str,
    port: int,
    concurrency: int,
    seconds: float,
) -> list[tuple[list[float], int, int]]:
    deadline = time.monotonic() + seconds
    out: list[tuple[list[float], int, int]] = []
    await asyncio.gather(
        *[_raw_connection(host, port, deadline, out) for _ in range(concurrency)]
    )
    return out


async def measure_raw(
    host: str,
    port: int,
    concurrency: int,
    duration: float,
    warmup: float,
) -> dict[str, Any]:
    if warmup > 0:
        await _raw_drive(host, port, concurrency, warmup)
    started = time.monotonic()
    results = await _raw_drive(host, port, concurrency, duration)
    elapsed = time.monotonic() - started
    latencies: list[float] = []
    errors = 0
    attempts = 0
    for local, local_errors, local_attempts in results:
        latencies.extend(local)
        errors += local_errors
        attempts += local_attempts
    return {
        "attempts": attempts,
        "errors": errors,
        "success_rate": (attempts - errors) / attempts if attempts else 0.0,
        "rps": attempts / elapsed if elapsed > 0 else 0.0,
        "elapsed_seconds": round(elapsed, 3),
        "latency_ms": summarize_latencies(latencies),
        "status_codes": {"200": attempts - errors} if attempts else {},
    }


def run_cell(
    python: str,
    workers: int,
    concurrency: int,
    repeat: int,
    duration: float,
    warmup: float,
    startup_timeout: float,
    client: str = "raw",
) -> dict[str, Any]:
    workdir = Path(tempfile.mkdtemp(prefix="lethe-load-"))
    log_path = workdir / "server.log"
    proc: subprocess.Popen[bytes] | None = None
    log: Any = None
    try:
        env = server_env(workdir)
        precreate_database(python, env)
        port = free_port()
        url = f"http://{HOST}:{port}{HEALTH_PATH}"
        proc, log = start_server(python, port, workers, workdir, env)
        startup_seconds = wait_ready(proc, url, startup_timeout, log_path)
        if client == "raw":
            result = asyncio.run(measure_raw(HOST, port, concurrency, duration, warmup))
        elif client == "httpx":
            result = asyncio.run(measure_httpx(url, concurrency, duration, warmup))
        else:
            raise ValueError(f"unknown client {client!r}")
        result.update(
            {
                "workers": workers,
                "concurrency": concurrency,
                "repeat": repeat,
                "startup_seconds": round(startup_seconds, 3),
                "port": port,
                "client": client,
            }
        )
        return result
    except Exception as exc:
        raise RuntimeError(f"{exc}\n--- server log tail ---\n{log_tail(log_path)}") from exc
    finally:
        if proc is not None:
            stop_server(proc, log)
        shutil.rmtree(workdir, ignore_errors=True)


CALIBRATION_APP = '''\
BODY = b'{"status":"healthy","db":true}'


async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(BODY)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": BODY})
'''


def calibrate(
    python: str,
    repeats: int,
    duration: float,
    warmup: float,
    startup_timeout: float,
    threshold: float,
) -> dict[str, Any]:
    """Drive a trivial ASGI app to prove the load generator is not the bottleneck."""
    workdir = Path(tempfile.mkdtemp(prefix="lethe-cal-"))
    log_path = workdir / "server.log"
    proc: subprocess.Popen[bytes] | None = None
    log: Any = None
    try:
        (workdir / "calibration_app.py").write_text(CALIBRATION_APP, encoding="utf-8")
        port = free_port()
        url = f"http://{HOST}:{port}{HEALTH_PATH}"
        proc, log = start_server(
            python,
            port,
            1,
            workdir,
            dict(os.environ),
            app="calibration_app:app",
            app_dir=workdir,
            cwd=workdir,
        )
        wait_ready(proc, url, startup_timeout, log_path)
        values = [
            asyncio.run(measure_raw(HOST, port, 16, duration, warmup))["rps"]
            for _ in range(repeats)
        ]
        value = median(values)
        return {
            "repeats": repeats,
            "concurrency": 16,
            "rps_values": [round(item, 3) for item in values],
            "rps_median": round(value, 3),
            "threshold": threshold,
            "pass": value >= threshold,
        }
    except Exception as exc:
        raise RuntimeError(f"calibration failed: {exc}\n{log_tail(log_path)}") from exc
    finally:
        if proc is not None:
            stop_server(proc, log)
        shutil.rmtree(workdir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Aggregation and gates
# --------------------------------------------------------------------------- #
def summarize_cells(cells: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for cell in cells:
        groups.setdefault((cell["workers"], cell["concurrency"]), []).append(cell)
    summary: dict[str, Any] = {}
    for (workers, concurrency), runs in sorted(groups.items()):
        summary[f"workers={workers},concurrency={concurrency}"] = {
            "repeats": len(runs),
            "rps_median": round(median([run["rps"] for run in runs]), 3),
            "rps_values": [round(run["rps"], 3) for run in runs],
            "p50_ms_median": round(
                median([run["latency_ms"]["p50_ms"] for run in runs]), 3
            ),
            "p99_ms_median": round(
                median([run["latency_ms"]["p99_ms"] for run in runs]), 3
            ),
            "success_rate_median": round(
                median([run["success_rate"] for run in runs]), 6
            ),
            "startup_seconds_median": round(
                median([run["startup_seconds"] for run in runs]), 3
            ),
        }
    return summary


def _scaling_gate(
    index: dict[tuple[int, int, int], dict[str, Any]],
    repeats: list[int],
    concurrency: int,
    invalid: list[dict[str, Any]],
) -> dict[str, Any]:
    ratios: list[float] = []
    p99_ratios: list[float] = []
    for repeat in repeats:
        one = index.get((1, concurrency, repeat))
        two = index.get((2, concurrency, repeat))
        if one is None or two is None:
            continue
        if one["rps"] > 0:
            ratios.append(two["rps"] / one["rps"])
        if one["latency_ms"]["p99_ms"] > 0:
            p99_ratios.append(two["latency_ms"]["p99_ms"] / one["latency_ms"]["p99_ms"])
    if not ratios:
        return {"pass": None, "reason": "workers 1 and 2 were not both run"}
    return {
        "concurrency": concurrency,
        "rps_ratio_median": round(median(ratios), 4),
        "rps_ratio_values": [round(value, 4) for value in ratios],
        "p99_ratio_median": round(median(p99_ratios), 4) if p99_ratios else None,
        "pass": (
            median(ratios) >= 1.30
            and (not p99_ratios or median(p99_ratios) <= 2.00)
            and not invalid
        ),
    }


def evaluate_gates(
    cells: list[dict[str, Any]],
    scaling_concurrency: int,
    backpressure_concurrency: int | None,
) -> dict[str, Any]:
    index = {(cell["workers"], cell["concurrency"], cell["repeat"]): cell for cell in cells}
    repeats = sorted({cell["repeat"] for cell in cells})
    gates: dict[str, Any] = {}

    scaling_cells = [
        cell for cell in cells if cell["concurrency"] != backpressure_concurrency
    ]
    invalid = [
        {
            "workers": cell["workers"],
            "concurrency": cell["concurrency"],
            "repeat": cell["repeat"],
            "success_rate": cell["success_rate"],
            "errors": cell["errors"],
        }
        for cell in scaling_cells
        if cell["success_rate"] < 1.0
    ]
    gates["G3_validity"] = {"pass": not invalid, "invalid_cells": invalid}

    gates["G1_scaling"] = _scaling_gate(index, repeats, scaling_concurrency, invalid)

    if scaling_concurrency != 16 and any(cell["concurrency"] == 16 for cell in cells):
        gates["G1b_scaling"] = _scaling_gate(index, repeats, 16, invalid)

    if backpressure_concurrency is None:
        gates["G2_backpressure"] = {"pass": None, "reason": "backpressure cell disabled"}
    else:
        runs = [
            cell
            for cell in cells
            if cell["workers"] == 1 and cell["concurrency"] == backpressure_concurrency
        ]
        success = median([run["success_rate"] for run in runs]) if runs else 0.0
        p99 = median([run["latency_ms"]["p99_ms"] for run in runs]) if runs else 0.0
        gates["G2_backpressure"] = {
            "concurrency": backpressure_concurrency,
            "success_rate_median": round(success, 6),
            "p99_ms_median": round(p99, 3),
            "pass": bool(runs) and success >= 0.99 and p99 <= 10_000.0,
        }
    return gates


def print_summary(summary: dict[str, Any], gates: dict[str, Any]) -> None:
    header = (
        f"{'workers':>7} {'conc':>5} {'n':>2} {'rps':>10} "
        f"{'p50ms':>9} {'p99ms':>9} {'ok':>7} {'start_s':>8}"
    )
    print(header)
    print("-" * len(header))
    for key, row in summary.items():
        workers, concurrency = key.split(",")
        print(
            f"{workers.split('=')[1]:>7} {concurrency.split('=')[1]:>5} "
            f"{row['repeats']:>2} {row['rps_median']:>10.1f} "
            f"{row['p50_ms_median']:>9.1f} {row['p99_ms_median']:>9.1f} "
            f"{row['success_rate_median']:>7.3f} {row['startup_seconds_median']:>8.2f}"
        )
    print()
    for name, gate in gates.items():
        print(f"{name}: {json.dumps(gate, sort_keys=True)}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="interpreter used to run uvicorn")
    parser.add_argument(
        "--client",
        choices=["raw", "httpx"],
        default="raw",
        help="load generator: raw keep-alive sockets (default) or httpx",
    )
    parser.add_argument("--workers", default="1,2", help="comma-separated worker counts")
    parser.add_argument(
        "--concurrency", default="1,16,64", help="comma-separated concurrency levels"
    )
    parser.add_argument(
        "--backpressure-concurrency",
        type=int,
        default=128,
        help="concurrency for the workers=1 backpressure cell (0 disables)",
    )
    parser.add_argument(
        "--no-backpressure",
        action="store_true",
        help="skip the backpressure cell entirely",
    )
    parser.add_argument("--duration", type=float, default=10.0, help="measured seconds per cell")
    parser.add_argument("--warmup", type=float, default=3.0, help="discarded warmup seconds")
    parser.add_argument("--repeats", type=int, default=3, help="independent repeats per cell")
    parser.add_argument(
        "--startup-timeout", type=float, default=180.0, help="seconds to wait for /health"
    )
    parser.add_argument("--label", default="", help="free-form label stored in the artifact")
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / DEFAULT_PROTOCOL,
        help="pre-registered protocol recorded (with its SHA-256) in the artifact",
    )
    parser.add_argument(
        "--calibration-repeats",
        type=int,
        default=3,
        help="repeats of the trivial-app calibration (0 skips it)",
    )
    parser.add_argument(
        "--calibration-threshold",
        type=float,
        default=4000.0,
        help="minimum median RPS for the calibration to pass",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="artifact path (default benchmark_results/load_test/<timestamp>_api_load_v2.json)",
    )
    parser.add_argument(
        "--scaling-concurrency",
        type=int,
        default=64,
        help="concurrency used to evaluate gate G1",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workers = parse_int_csv(args.workers)
    concurrency = parse_int_csv(args.concurrency)
    backpressure = None if args.no_backpressure else (args.backpressure_concurrency or None)

    out_path = args.out or (DEFAULT_OUT_DIR / f"{stamp()}_api_load_v2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    started_utc = utc_now()
    started = time.monotonic()
    calibration: dict[str, Any] = {"skipped": True}
    if args.calibration_repeats > 0:
        print(
            f"[calibration] trivial app, {args.calibration_repeats} repeats ...",
            flush=True,
        )
        calibration = calibrate(
            args.python,
            args.calibration_repeats,
            args.duration,
            args.warmup,
            args.startup_timeout,
            args.calibration_threshold,
        )
        print(f"[calibration] {json.dumps(calibration, sort_keys=True)}", flush=True)
    cells: list[dict[str, Any]] = []
    for repeat in range(1, args.repeats + 1):
        for level in concurrency:
            for worker_count in workers:
                print(
                    f"[repeat {repeat}/{args.repeats}] workers={worker_count} "
                    f"concurrency={level} ...",
                    flush=True,
                )
                cells.append(
                    run_cell(
                        args.python,
                        worker_count,
                        level,
                        repeat,
                        args.duration,
                        args.warmup,
                        args.startup_timeout,
                        args.client,
                    )
                )
        if backpressure is not None and 1 in workers:
            print(
                f"[repeat {repeat}/{args.repeats}] workers=1 "
                f"concurrency={backpressure} (backpressure) ...",
                flush=True,
            )
            cells.append(
                run_cell(
                    args.python,
                    1,
                    backpressure,
                    repeat,
                    args.duration,
                    args.warmup,
                    args.startup_timeout,
                    args.client,
                )
            )

    summary = summarize_cells(cells)
    gates = evaluate_gates(cells, args.scaling_concurrency, backpressure)
    git_commit = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        pass

    artifact = {
        "schema": "lethe-api-load-test/1",
        "label": args.label,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "wall_seconds": round(time.monotonic() - started, 3),
        "git_commit": git_commit,
        "protocol": str(args.protocol.relative_to(ROOT)),
        "protocol_sha256": sha256_file(args.protocol),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "python_executable": args.python,
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
            "host": HOST,
            "endpoint": HEALTH_PATH,
        },
        "matrix": {
            "client": args.client,
            "workers": workers,
            "concurrency": concurrency,
            "backpressure_concurrency": backpressure,
            "duration_seconds": args.duration,
            "warmup_seconds": args.warmup,
            "repeats": args.repeats,
            "scaling_concurrency": args.scaling_concurrency,
        },
        "cells": cells,
        "summary": summary,
        "calibration": calibration,
        "gates": gates,
        "valid": bool(calibration.get("pass", True)) and bool(gates["G3_validity"]["pass"]),
    }
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print_summary(summary, gates)
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
