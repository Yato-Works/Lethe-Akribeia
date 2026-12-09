"""Research compiler for the Lethe Akribeia memory runtime.

This package is not part of the product API. It holds the R6/R7/V4 research
compilers, arena players, and evidence engines that produced the numbers in
``benchmark_results/`` and ``design_docs/v4_world_class/``.

Dependency contract
-------------------
The boundary is enforced by ``tests/unit/hygiene/test_package_boundary.py``:

* ``artificial_memory_gen`` may import the product **kernel** only
  (``artificial_memory.core.ir``, ``core.tokens``, ``ontology``, and the two
  recall helpers it was built against). It must not grow new dependencies on
  product runtime code.
* The product runtime (facade, memory, recall, context, storage, CLI, API,
  MCP) must not import this package. Only ``artificial_memory.research`` and
  ``artificial_memory.compiler.eval`` may.

The package is **frozen for product work**: new capabilities belong in
``artificial_memory.compiler.stages``, not here. It stays importable so the
published measurements remain reproducible. A physical merge into the product
package is deferred; this contract is the supported integration point.
"""
