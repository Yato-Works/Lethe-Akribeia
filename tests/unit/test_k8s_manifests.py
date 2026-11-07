"""Static validation for the Kubernetes CRDs and Helm chart.

There is no cluster in CI, so these checks do not prove the manifests apply.
They do pin the structural invariants that the API server enforces and that
the operator handlers rely on: CRD group/version/plural naming, the required
``spec.versions`` layout (printer columns belong to a version, not to ``spec``),
and that every ``.Values`` path used by a Helm template exists in
``values.yaml``. Live install/upgrade remains unverified.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CRD_DIR = ROOT / "k8s" / "crds"
CHART_DIR = ROOT / "k8s" / "helm" / "artificial-memory-operator"

API_GROUP = "memory.artificialmemory.dev"
API_VERSION = "v1"

# Mirrors the constants declared in k8s/operator/handlers/*.py. Parsing those
# files would require kopf/kubernetes, which are optional operator deps, so the
# expectation is repeated here and cross-checked against the handler sources.
EXPECTED_KINDS = {
    "01-artificialmemorycluster.yaml": ("ArtificialMemoryCluster", "artificialmemoryclusters"),
    "02-memorystore.yaml": ("MemoryStore", "memorystores"),
    "03-memoryworker.yaml": ("MemoryWorker", "memoryworkers"),
    "04-recallworker.yaml": ("RecallWorker", "recallworkers"),
    "05-vectorindex.yaml": ("VectorIndex", "vectorindexes"),
}


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _schema_problems(schema: Any, path: str = "") -> list[str]:
    """Return ``required`` names that are not declared in ``properties``."""
    problems: list[str] = []
    if not isinstance(schema, dict):
        return problems
    properties = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in properties:
            problems.append(f"{path}: required {name!r} has no property")
    for name, child in properties.items():
        problems.extend(_schema_problems(child, f"{path}/{name}"))
    items = schema.get("items")
    if isinstance(items, dict):
        problems.extend(_schema_problems(items, f"{path}[]"))
    return problems


def test_crd_files_are_structurally_valid() -> None:
    files = sorted(CRD_DIR.glob("*.yaml"))
    assert [path.name for path in files] == sorted(EXPECTED_KINDS)

    for path in files:
        document = _load(path)
        assert document["apiVersion"] == "apiextensions.k8s.io/v1"
        assert document["kind"] == "CustomResourceDefinition"

        spec = document["spec"]
        assert spec["group"] == API_GROUP
        assert spec["scope"] == "Namespaced"
        # In apiextensions.k8s.io/v1 printer columns live under each version;
        # a spec-level key is rejected by the API server.
        assert "additionalPrinterColumns" not in spec
        assert set(spec) <= {"group", "names", "scope", "versions"}

        kind, plural = EXPECTED_KINDS[path.name]
        names = spec["names"]
        assert names["plural"] == plural
        assert names["kind"] == kind
        assert names["singular"] == kind.lower()
        assert document["metadata"]["name"] == f"{plural}.{API_GROUP}"

        versions = spec["versions"]
        assert len(versions) == 1
        version = versions[0]
        assert version["name"] == API_VERSION
        assert version["served"] is True
        assert version["storage"] is True
        assert version["schema"]["openAPIV3Schema"]["type"] == "object"
        assert _schema_problems(version["schema"]["openAPIV3Schema"]) == []

        for column in version.get("additionalPrinterColumns", []):
            assert column["name"]
            assert column["type"] in {"string", "integer", "number", "boolean", "date"}
            assert column["jsonPath"].startswith((".metadata.", ".spec.", ".status."))


def test_handlers_declare_the_same_group_version_and_plural() -> None:
    for path in (ROOT / "k8s" / "operator" / "handlers").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        if 'API_GROUP = "' not in source:
            continue
        assert f'API_GROUP = "{API_GROUP}"' in source, path.name
        assert f'API_VERSION = "{API_VERSION}"' in source, path.name

        plural_match = re.search(r'_PLURAL = "([^"]+)"', source)
        assert plural_match is not None, path.name
        plural = plural_match.group(1)
        matching = [entry for entry in EXPECTED_KINDS.values() if entry[1] == plural]
        assert matching, f"{path.name} declares unknown plural {plural!r}"


def test_helm_chart_metadata_and_value_references() -> None:
    chart = _load(CHART_DIR / "Chart.yaml")
    assert chart["apiVersion"] == "v2"
    assert chart["name"] == CHART_DIR.name
    assert chart["version"]
    assert chart["appVersion"]

    values = _load(CHART_DIR / "values.yaml")
    references: set[str] = set()
    for template in (CHART_DIR / "templates").glob("*"):
        text = template.read_text(encoding="utf-8")
        references.update(
            re.findall(r"\.Values\.([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)", text)
        )

    def resolves(parts: list[str]) -> bool:
        current: Any = values
        for part in parts:
            if not isinstance(current, dict) or part not in current:
                return False
            current = current[part]
        return True

    # nameOverride/fullnameOverride are conventional optional helpers.
    optional = {"nameOverride", "fullnameOverride"}
    missing = [
        reference
        for reference in references
        if reference not in optional
        and not any(
            resolves(reference.split(".")[:depth])
            for depth in range(len(reference.split(".")), 0, -1)
        )
    ]
    assert missing == []


def test_helm_cluster_template_matches_a_declared_crd() -> None:
    text = (CHART_DIR / "templates" / "cluster.yaml").read_text(encoding="utf-8")
    api_version = re.search(r"apiVersion:\s*(\S+)", text)
    kind = re.search(r"kind:\s*(\S+)", text)
    assert api_version is not None and kind is not None
    assert api_version.group(1) == f"{API_GROUP}/{API_VERSION}"

    declared = {entry[0] for entry in EXPECTED_KINDS.values()}
    assert kind.group(1) in declared
