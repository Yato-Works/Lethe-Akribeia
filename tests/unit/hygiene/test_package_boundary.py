"""Package boundary guard: the product runtime must not depend on research.

``artificial_memory_gen`` is a frozen research compiler. The product package
(``artificial_memory``) may import it only from research/eval code; the runtime,
storage, recall, context, CLI, API, and MCP paths must stay independent so a
production install never needs the research graph.

The reverse direction is intentionally narrow: gen may import only the stable
kernel it was built against. Anything else has to move into the kernel first.

These tests are static (AST) except for one subprocess import check, so they
stay fast and do not import the research graph themselves.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

_SRC = Path(__file__).resolve().parents[3] / "src"
_PRODUCT = _SRC / "artificial_memory"
_GEN = _SRC / "artificial_memory_gen"

#: Product subtrees allowed to import the research compiler.
_PRODUCT_GEN_ALLOWED = (
    ("research",),
    ("compiler", "eval"),
)

#: Product modules the research compiler may import. This is the stable kernel:
#: IR types, tokenizer, ontology tables, the two recall helpers the compiler
#: reuses, and the deterministic temporal compiler (moved out of
#: ``research.legacy_skills`` so gen has no product-research dependency).
_GEN_KERNEL_PREFIXES = (
    "artificial_memory.core.ir",
    "artificial_memory.core.tokens",
    "artificial_memory.ontology",
    "artificial_memory.recall.temporal_resolver",
    "artificial_memory.recall.hierarchical_evidence_index",
    "artificial_memory.temporal.temporal_compiler",
)


def _iter_py(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            yield path


def _imported_modules(path: Path) -> set[str]:
    """Return every module named by an ``import``/``from`` statement."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _is_gen(module: str) -> bool:
    return module == "artificial_memory_gen" or module.startswith(
        "artificial_memory_gen."
    )


def _product_may_import_gen(path: Path) -> bool:
    rel = path.relative_to(_PRODUCT).parts
    return any(rel[: len(prefix)] == prefix for prefix in _PRODUCT_GEN_ALLOWED)


def _is_declared_kernel(module: str) -> bool:
    return any(
        module == prefix or module.startswith(prefix + ".")
        for prefix in _GEN_KERNEL_PREFIXES
    )


def test_product_runtime_does_not_import_the_research_compiler() -> None:
    offenders: list[str] = []
    for path in _iter_py(_PRODUCT):
        if _product_may_import_gen(path):
            continue
        gen_imports = sorted(m for m in _imported_modules(path) if _is_gen(m))
        if gen_imports:
            offenders.append(f"{path.relative_to(_SRC)}: {gen_imports}")
    assert not offenders, (
        "Product runtime must not import artificial_memory_gen; move the use "
        "under artificial_memory/research or artificial_memory/compiler/eval:\n"
        + "\n".join(f"  - {offender}" for offender in offenders)
    )


def test_research_compiler_imports_only_the_declared_kernel() -> None:
    offenders: list[str] = []
    for path in _iter_py(_GEN):
        for module in sorted(_imported_modules(path)):
            if not module.startswith("artificial_memory."):
                continue
            if _is_gen(module) or _is_declared_kernel(module):
                continue
            offenders.append(f"{path.relative_to(_SRC)}: {module}")
    assert not offenders, (
        "artificial_memory_gen may import only the declared kernel:\n"
        + "\n".join(f"  - {offender}" for offender in offenders)
        + f"\n\nAllowed prefixes: {_GEN_KERNEL_PREFIXES}"
    )


def test_importing_the_product_does_not_load_the_research_compiler() -> None:
    code = (
        "import sys\n"
        "import artificial_memory\n"
        "import artificial_memory.runtime\n"
        "loaded = sorted(\n"
        "    name for name in sys.modules if name.startswith('artificial_memory_gen')\n"
        ")\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_research_package_declares_its_status() -> None:
    import artificial_memory_gen as gen

    assert gen.__doc__ is not None
    lowered = gen.__doc__.lower()
    assert "research" in lowered
    assert "not part of the product api" in lowered
