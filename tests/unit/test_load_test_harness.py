"""The load-test harness must compute percentiles and gates deterministically."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "benchmarks" / "load_test_api.py"
)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("load_test_api", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cell(
    workers: int,
    concurrency: int,
    repeat: int,
    rps: float,
    p99: float,
    success: float = 1.0,
) -> dict:
    return {
        "workers": workers,
        "concurrency": concurrency,
        "repeat": repeat,
        "rps": rps,
        "success_rate": success,
        "errors": 0 if success == 1.0 else 1,
        "latency_ms": {"p99_ms": p99},
    }


def test_parse_int_csv_deduplicates_and_preserves_order() -> None:
    module = _load_script()
    assert module.parse_int_csv("2, 1,2, 64") == [2, 1, 64]


def test_parse_int_csv_rejects_zero() -> None:
    module = _load_script()
    with pytest.raises(Exception):
        module.parse_int_csv("0")


def test_content_length_parses_http_header() -> None:
    module = _load_script()
    header = b"HTTP/1.1 200 OK\r\nContent-Length: 27\r\n\r\n"
    assert module.content_length(header) == 27
    assert module.content_length(b"HTTP/1.1 200 OK\r\n\r\n") == 0


def test_percentile_endpoints_and_interpolation() -> None:
    module = _load_script()
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert module.percentile(values, 0) == 1.0
    assert module.percentile(values, 100) == 5.0
    assert module.percentile(values, 50) == 3.0
    assert module.percentile([10.0], 99) == 10.0
    assert module.percentile([], 99) == 0.0


def test_summarize_latencies_reports_percentiles() -> None:
    module = _load_script()
    summary = module.summarize_latencies([1.0, 2.0, 3.0, 4.0, 100.0])
    assert summary["count"] == 5
    assert summary["p50_ms"] == 3.0
    assert summary["max_ms"] == 100.0
    assert summary["p99_ms"] > summary["p95_ms"]


def test_gate_g1_passes_when_two_workers_scale() -> None:
    module = _load_script()
    cells = []
    for repeat in (1, 2, 3):
        cells.append(_cell(1, 64, repeat, rps=100.0, p99=10.0))
        cells.append(_cell(2, 64, repeat, rps=150.0, p99=15.0))
    gates = module.evaluate_gates(cells, scaling_concurrency=64, backpressure_concurrency=None)
    assert gates["G1_scaling"]["pass"] is True
    assert gates["G1_scaling"]["rps_ratio_median"] == pytest.approx(1.5)
    assert gates["G3_validity"]["pass"] is True


def test_gate_g1_fails_when_scaling_is_below_the_floor() -> None:
    module = _load_script()
    cells = []
    for repeat in (1, 2, 3):
        cells.append(_cell(1, 64, repeat, rps=100.0, p99=10.0))
        cells.append(_cell(2, 64, repeat, rps=110.0, p99=11.0))
    gates = module.evaluate_gates(cells, scaling_concurrency=64, backpressure_concurrency=None)
    assert gates["G1_scaling"]["pass"] is False


def test_gate_g1_is_invalidated_by_a_failed_response() -> None:
    module = _load_script()
    cells = []
    for repeat in (1, 2, 3):
        cells.append(_cell(1, 64, repeat, rps=100.0, p99=10.0))
        cells.append(_cell(2, 64, repeat, rps=150.0, p99=15.0))
    cells[0] = _cell(1, 64, 1, rps=100.0, p99=10.0, success=0.99)
    gates = module.evaluate_gates(cells, scaling_concurrency=64, backpressure_concurrency=None)
    assert gates["G3_validity"]["pass"] is False
    assert gates["G1_scaling"]["pass"] is False


def test_gate_g1b_is_computed_at_concurrency_16() -> None:
    module = _load_script()
    cells = []
    for repeat in (1, 2, 3):
        cells.append(_cell(1, 16, repeat, rps=100.0, p99=10.0))
        cells.append(_cell(2, 16, repeat, rps=140.0, p99=12.0))
        cells.append(_cell(1, 64, repeat, rps=100.0, p99=10.0))
        cells.append(_cell(2, 64, repeat, rps=110.0, p99=11.0))
    gates = module.evaluate_gates(cells, scaling_concurrency=64, backpressure_concurrency=None)
    assert gates["G1_scaling"]["pass"] is False
    assert gates["G1b_scaling"]["concurrency"] == 16
    assert gates["G1b_scaling"]["pass"] is True


def test_gate_g2_passes_when_the_server_queues() -> None:
    module = _load_script()
    cells = [_cell(1, 128, repeat, rps=50.0, p99=500.0) for repeat in (1, 2, 3)]
    gates = module.evaluate_gates(cells, scaling_concurrency=64, backpressure_concurrency=128)
    assert gates["G2_backpressure"]["pass"] is True


def test_gate_g2_fails_when_tail_latency_explodes() -> None:
    module = _load_script()
    cells = [_cell(1, 128, repeat, rps=50.0, p99=20_000.0) for repeat in (1, 2, 3)]
    gates = module.evaluate_gates(cells, scaling_concurrency=64, backpressure_concurrency=128)
    assert gates["G2_backpressure"]["pass"] is False
