"""Static invariants for the Docker surface.

No Docker daemon runs in CI, so these checks do not build or boot the image.
They pin the two properties that decide host exposure:

* the container process listens on ``0.0.0.0`` (required for published ports);
* both shipped compose files publish that port on host loopback only.

The container bind cannot be loopback: a published port would be unreachable.
Exposing a LAN stays an explicit mapping change, never a default.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE_FILES = (ROOT / "docker-compose.yml", ROOT / "docker-compose.kind.yml")
LOOPBACK_PUBLISH = "127.0.0.1:8000:8000"


def test_dockerfile_runs_unprivileged_and_binds_container_interface() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert re.search(r"^USER\s+appuser\s*$", text, re.MULTILINE)
    assert re.search(r"^EXPOSE\s+8000\s*$", text, re.MULTILINE)

    cmd = re.search(r"^CMD\s+\[(.*)\]\s*$", text, re.MULTILINE)
    assert cmd is not None
    assert '"--host", "0.0.0.0"' in cmd.group(1)
    assert '"--port", "8000"' in cmd.group(1)

    # Keep the rationale next to the bind so it is not "fixed" to loopback.
    assert "container-internal" in text


def _api_ports(path: Path) -> list[str]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [str(entry) for entry in document["services"]["artificial-memory"]["ports"]]


@pytest.mark.parametrize("path", COMPOSE_FILES, ids=lambda path: path.name)
def test_compose_publishes_the_api_on_loopback_only(path: Path) -> None:
    assert _api_ports(path) == [LOOPBACK_PUBLISH]
