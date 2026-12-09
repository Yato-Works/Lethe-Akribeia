# Lethe-Akribeia — Technical Specification (v0.3.3)

> **An experimental cognitive long-term memory runtime for persistent AI systems**
> *Forget by compression. Recall by resolution. Reason with provenance.*

---

## How to read this document

This file describes **design intent and current implementation status**. It is not a
release note and it is not the measurement log.

- For **measured numbers**, the authoritative sources are [`README.md`](README.md),
  [`benchmark_results/RESULTS_REGISTRY.md`](benchmark_results/RESULTS_REGISTRY.md),
  and [`design_docs/v4_world_class/V4_PROGRAM.md`](design_docs/v4_world_class/V4_PROGRAM.md).
- Status labels used below:
  - **Implemented** — code exists in the default package and is exercised by unit tests
    or the CLI/MCP path.
  - **Partial** — code exists but a documented limitation, opt-in flag, or unmeasured
    transfer keeps it from being a default capability.
  - **Experimental** — present, but not production-hardened and not covered by a
    reproducible CI measurement.
  - **Design only** — described here as a direction; no verified implementation ships.
- **No performance number in this document is a guarantee.** Numbers in the
  "Performance" section are targets or single-run observations, labelled as such.

This project is **alpha / experimental**. It is not state of the art, and several
numbers published in earlier releases were re-scored lower. See README's
*Measurement status* warning before quoting anything.

---

## 🎯 Vision

Lethe-Akribeia (formerly Artificial Memory) is a long-term memory runtime that treats
memory as a lifecycle rather than a retrieval index. The design intent is human-like
memory: progressive compression instead of deletion, adaptive recall, temporal
interval reasoning, deterministic co-processors, and provenance back to verbatim
conversational turns.

The honest current headline (see README for caveats): **54.94% official LoCoMo F1**
with two non-default settings, and **53.0% vs 51.0% for Simple RAG** on one
200-question synthetic arena.

---

## 🏗️ Architecture Overview

The shipped runtime is the lower half of this diagram; the upper interfaces exist but
have different maturity levels.

```
┌─────────────────────────────────────────────────────────────────┐
│              Lethe-Akribeia (v0.3.3, experimental)             │
├─────────────────────────────────────────────────────────────────┤
│  CLI (am/lethe)   │  HTTP REST API   │  WebSocket  │  MCP       │
│  Implemented      │  Implemented     │ Implemented │ Implemented│
│                   │  (loopback-only) │ (no auth)   │ (priority) │
├─────────────────────────────────────────────────────────────────┤
│                    Runtime Facade (unified entry point)         │
│  Recall Runtime │ MSC Context Compiler │ Autonomous Committer    │
│  Implemented    │ Implemented          │ Implemented, opt-in      │
├─────────────────────────────────────────────────────────────────┤
│              Compiler / Memory Compilation Layer                │
│  Conversational  │  Session Fuser   │  Multi-Channel Slicer      │
│  IR Extraction   │  Experimental    │  Experimental              │
├─────────────────────────────────────────────────────────────────┤
│         Deterministic Co-processors (ingestion: zero LLM)       │
│  Counting &      │  Temporal        │  Relational / Evidence     │
│  Aggregation     │  Algebra         │  Binding & Refusal Gates   │
├─────────────────────────────────────────────────────────────────┤
│                    IR Layer (Intermediate Representation)       │
│  Memory IR       │  Context IR (MSC)                              │
├─────────────────────────────────────────────────────────────────┤
│  SQLite (default) │ PostgreSQL/pgvector (optional) │ FAISS (optional) │
└─────────────────────────────────────────────────────────────────┘
```

Not shown because it is **not implemented as a product surface**: a Web UI
(no `StaticFiles`/template app ships, and the former `/ui` route was removed;
the JSON API plus `/docs` is the surface), and a reconciled Kubernetes operator
controller (only CRD/Helm scaffolding exists; see *Distributed & Enterprise*).

The repository actually contains **two packages**:

- `src/artificial_memory/` — the product runtime described here.
- `src/artificial_memory_gen/` — research compiler and arena players (R6/R7/V4).
  It is **not merged** with the product package. `RuntimeFacade` carries 95 methods
  (89 public); the merge is planned, not done.

---

## 🧠 Core Memory System

### Memory Resolution Model (6 levels)

| Level | Name | Intended compression | Content |
|-------|------|----------------------|---------|
| 0 | **RAW** | 1.0x | Original conversation, verbatim |
| 1 | **LIGHT** | ~2–3x | Redundancy/filler removal, structure preserved |
| 2 | **EPISODE** | ~5–10x | "What happened" narrative summary |
| 3 | **SEMANTIC** | ~20–50x | Decisions, facts, outcomes |
| 4 | **LONG_TERM** | ~100x+ | Abstract durable patterns |
| 5 | **DEEP_LONG_TERM** | ~500x+ | Deep-archive summary for rarely used memories |

Compression ratios are **design targets**, not measured constants. The default
pipeline writes the lower levels and consolidates upward as memory ages and is reused.
Decay is triggered by turn age, access recency/frequency, and a Utility/Token budget
score.

### Key Principles

1. **Forget = Resolution Down** — not deletion; progressive compression.
2. **Progressive Recall** — expand resolution only when tokens provide utility.
3. **Conversation Preservation** — tone and fillers remain available at RAW.
4. **Context IR** — a dense intermediate representation for the LLM.
5. **Human-like Recall** — adaptive resolution based on age/importance/relevance.
6. **Provenance Tracking** — every memory traces to source conversation/message.
7. **Evidence ≠ Belief** — beliefs are mutable interpretations; evidence is immutable
   and versioned. Contradiction detection is explicit, not implicit.
8. **Memory Evolution** — memories change; history is preserved; recompilation/healing
   is possible.
9. **Deterministic ingestion** — write-time LLM calls are zero: regex, syntactic
   parsing, and a token inverted index.

---

## 🔍 Retrieval & Recall

### Recall levels

- **Level 0** (`CURRENT_ONLY`) — active, current-resolution memories only.
- **Level 1** (`CURRENT_AND_LIGHT`) — active + light compressed.
- **Level 2** (`STANDARD`) — current + light + episode.
- **Level 3** (`DEEP`) — all except deep long-term.
- **Level 4** (`EXHAUSTIVE`) — all resolutions including archived.

### Search capabilities and status

| Capability | Status | Notes |
|:---|:---|:---|
| Vector search (FAISS / pgvector) | Partial | Optional extras; faiss-specific tests skip when absent |
| Hybrid lexical + vector retrieval | Implemented | IDF-weighted lexical channel is **on by default** (`--no-lexical` disables) |
| Temporal queries (`valid_from`/`valid_until`) | Implemented | Time-travel helpers in `temporal/` |
| Associative memory / dependency graph | Implemented | Association + impact analysis |
| Provenance tracking | Implemented | Memory → source conversation/message |
| Counterfactual recall (influence scoring) | Partial | Implemented; not part of the default accuracy claim |
| Refusal / attribution string gates | Rejected | Measured −1.11 to −5.34pt; not enabled |
| Deterministic temporal anchor injection | Rejected | Paired A/B: 70.8% → 50.0%; off by default |

### Context runtime

- Priority-based budget allocation (HIGH 50% / MEDIUM 35% / LOW 15%).
- Utility/token scoring for context packing.
- System-prompt generation from topic context.
- Cross-resolution duplicate removal: same memory id, same body after whitespace
  normalization, and conservative lexical paraphrases of comparable length (token
  containment ≥ 0.9 or Jaccard ≥ 0.85). A materially longer body is retained so
  extra facts are not discarded.
- Optional embedding-based dedupe (`LETHE_SEMANTIC_DEDUPE=1`, requires the `[vector]`
  extra). Vectors are computed per context build, cached by body, and compared with
  cosine similarity at a 0.9 default threshold. When `sentence-transformers` is
  absent the builder logs a warning and falls back to lexical dedupe. It is off by
  default and is not a memory merger: the stored memories are not rewritten.

---

## 🤖 LLM Integration

| Provider | Status | Notes |
|:---|:---|:---|
| **Ollama** (local-first) | Implemented | Privacy/offline/custom models; used by benchmark scripts |
| **OpenAI** | Implemented | Optional `[llm]` extra |

Chat features: streaming responses, context-aware automatic recall, configurable recall
level per request, token-usage tracking. These require the `[web]` and `[llm]` extras.

Benchmark reproduction additionally needs local models (Ollama, a reader model,
optionally embeddings). CI runs unit tests only and does **not** reproduce the tables.

---

## 🔐 Multi-User & Security

### Implemented

- User registration/login with JWT.
- Session management and API keys with scopes/expiration.
- Role-based access control.
- Per-topic memory isolation.
- `LETHE_ENABLE_AUTH=1` actually enforces a session or API key on non-public routes.

### Limitations (current, documented)

- Authentication is **disabled by default** (`enable_auth=False`) for local development.
- API binds `127.0.0.1` by default and CORS defaults to localhost origins.
  The Docker image binds `0.0.0.0` only inside the container; both compose files
  publish on `127.0.0.1:8000`. The image runs a single uvicorn process; the
  application process is load-tested (see `docs/STATUS.md`), while the container
  image itself is unmeasured.
- **Per-user isolation is enforced for the SQLite auth path.** `projects` and
  `topics` carry an `owner_id` with owner-scoped uniqueness, and authenticated
  requests are scoped to the caller on topic-path routes, direct-id routes
  (`/conversations/{id}`, `/memory/{id}`, `/associations/...`, `/confidence/...`,
  `/style/reconstruct`) and vector retrieval, which filters by owner before
  `LIMIT` (the FAISS/pgvector index is still global, not per user). Global
  metrics, consolidation and vector-index endpoints require an admin, and
  topic-less recall/context/confidence is scoped to the caller's topics while
  auth is on.
  Authentication supports SQLite and PostgreSQL: `AuthService` selects the
  dialect's DDL and placeholders. The PostgreSQL path has scripted-connection
  unit tests and an opt-in live suite that ran against PostgreSQL 18.6 and runs
  in the Linux CI job. Other PostgreSQL versions and extensions remain
  unverified.
- Optional in-process rate limiting: `LETHE_RATE_LIMIT=<requests/minute>` (0 or unset
  disables). It is per worker, not distributed; behind N uvicorn workers each worker
  has its own budget.
- Optional TLS: `LETHE_SSL_CERTFILE` and `LETHE_SSL_KEYFILE` must be set together;
  uvicorn then serves HTTPS. Neither path is exercised against a real deployment in
  CI.
- WebSocket `/ws` enforces the same session/API-key check as the HTTP middleware
  when `enable_auth` is on. Browser clients may pass `?token=` or `?api_key=`
  because the WebSocket API cannot set custom headers; other clients can use the
  `Authorization` / `X-API-Key` headers.
- Data at rest (SQLite/PostgreSQL) is not encrypted by the runtime.
- Federation is experimental; do not rely on it in adversarial environments until
  cryptographic provenance is implemented.

---

## 📊 Observability & Research Platform

### Metrics

- Compression ratios per memory.
- Recall accuracy/latency (as recorded by benchmark harnesses).
- Token costs per conversation.
- Memory evolution events.

### Experiment framework

```python
config = ExperimentConfig(
    name="comparison",
    experiment_types=[
        ExperimentType.RAW_CONVERSATION,
        ExperimentType.TRADITIONAL_SUMMARY,
        ExperimentType.VECTOR_MEMORY,
        ExperimentType.TEMPORAL_MEMORY,
        ExperimentType.ARTIFICIAL_MEMORY,
    ],
    num_conversations=10,
    topics=["Architecture", "API Design", "Database"],
)

runner = ExperimentRunner(config)
results = await runner.run_all_experiments()
```

### Built-in research tooling

| Component | Status | Purpose |
|:---|:---|:---|
| Benchmark harness | Implemented | Reproducible quantitative evaluation |
| Registry verifier | Implemented | 21 canonical v0.3.0 metrics; `scripts/benchmarks/verify_registry.py` |
| Ablation framework | Partial | Exists in research scripts; no single CI gate |
| Red-team suite | Partial | Research code; not a product guarantee |
| Memory debugger | Implemented | Explain selection/rejection/expansion |
| AM-specific benchmarks | Implemented | Temporal, contradiction, false-memory, compression-loss probes |

---

## 🌐 Distributed & Enterprise (experimental)

> **Status: Experimental.** The YAML/Helm artifacts are scaffolding. There is no
> verified operator controller in `src/`, no kind/k3s integration test in CI, and no
> horizontal-scaling measurement. Treat this section as a design sketch.

### Kubernetes scaffolding

```yaml
apiVersion: memory.artificialmemory.dev/v1
kind: ArtificialMemoryCluster
spec:
  replicas: 3
  storage:
    backend: postgres
    vector: pgvector
  runtime:
    recallWorkers: 4
    consolidationWorkers: 2
    compilerWorkers: 2
  policy:
    compression: adaptive
    retention: policy-driven
    governance: enabled
```

### CRD manifests present

- `ArtificialMemoryCluster` — cluster orchestration (schema only).
- `MemoryStore` — storage backend (PostgreSQL + pgvector).
- `MemoryWorker` — compilation/consolidation workers.
- `RecallWorker` — query-processing workers.
- `VectorIndex` — distributed vector index shards.

Helm chart: `k8s/helm/artificial-memory-operator/` (templates for deployment, config,
ingress, network policy, PDB, Ollama). **Not verified against a live cluster.**

### Federation (multi-agent)

- Policy-driven memory exchange — **experimental**.
- Intended trust levels: UNTRUSTED → LOW → MEDIUM → HIGH → TRUSTED.
- Provenance-preserving transfer and expiration/revocation — design intent.

### Governance

- Classification labels (PUBLIC, INTERNAL, CONFIDENTIAL, RESTRICTED).
- Permission policies per domain (MEMORY, RECALL, ADMIN).
- Audit logging with tamper-evident records.
- Retention policies (time-based, size-based, event-driven).

These modules exist under `governance/`, but their production hardening is not
measured.

---

## 🛠️ Development & Operations

### Technology stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.11+ |
| Core | Pydantic v2, FastAPI, SQLite/PostgreSQL |
| Vector | FAISS (optional local), pgvector (optional) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, optional) |
| Async | asyncio, uvicorn |
| CLI | Click + Rich |
| Testing | pytest, pytest-asyncio, pytest-cov |
| Linting | Ruff (clean and blocking) |
| Type checking | mypy (strict config; **not clean**: 1,073 findings, baseline 1,079) |

### Commands

```bash
# Development
pip install -e ".[dev]"
pytest tests/unit/ -q
ruff check src/ tests/
python scripts/check_mypy_ratchet.py   # fail above 1,079 baseline + tolerance

# Optional interfaces
pip install -e ".[web,mcp,llm]"
python -m artificial_memory.mcp
python -m artificial_memory.api.server   # binds 127.0.0.1

# Docker
docker-compose up -d

# Kubernetes scaffolding (not production-verified)
helm install artificial-memory ./k8s/helm/artificial-memory-operator
```

---

## 📈 Performance

**These are targets or single-run observations, not guarantees.** The project has
not published a controlled latency/memory benchmark, and the LoCoMo/arena numbers are
the only accuracy measurements with committed artifacts.

| Metric | Value | Nature |
|:---|:---|:---|
| Recall latency | < 100 ms target | Design target; no committed latency benchmark |
| Compression ratio | 10–500x | Depends on resolution level; target range |
| Memory footprint | < 500 MB for 1M memories | Design target; not measured |
| Horizontal scaling | Linear claim | Not measured |
| Vector search | "150x faster" | **Withdrawn/unverified claim** — do not cite |
| Official LoCoMo F1 | 54.94% current best | Measured with two non-default settings; see README |
| 200-question arena | 53.0% vs 51.0% Simple RAG | Single run per player, synthetic arena |

The previously advertised "150x faster with HNSW vs flat FAISS" has no committed
artifact in this repository and should not be treated as a result.

---

## 🔬 Research Differentiators (status-qualified)

| Capability | Standard RAG | This project | Status |
|:---|:---:|:---:|:---|
| Progressive compression | ❌ | ✅ | Implemented (6 levels) |
| Temporal queries | ❌ | ✅ | Implemented |
| Belief vs evidence | ❌ | ✅ | Implemented |
| Contradiction detection | ❌ | ✅ | Implemented; product-path transfer partial |
| Memory healing | ❌ | ✅ | Implemented; not in default accuracy claim |
| Provenance chain | ❌ | ✅ | Implemented |
| Counterfactual recall | ❌ | ✅ | Implemented; not a default capability |
| Federated exchange | ❌ | ⚠️ | Experimental |
| Kubernetes-native | ❌ | ⚠️ | Manifests only; no verified controller |

"Standard RAG" is a comparison shorthand, not a measured baseline for every row. The
only controlled head-to-head in this repository is the 200-question synthetic arena in
README.

---

## 📦 Package Structure

```
src/
├── artificial_memory/          # product runtime
│   ├── cli/                    # lethe / am CLI
│   ├── api/                    # FastAPI REST + WebSocket
│   ├── mcp/                    # MCP server
│   ├── runtime/                # facade (unified entry point)
│   ├── core/                   # models, interfaces, IR, adapters
│   ├── compiler/               # deterministic pipeline + 10 stages
│   │   ├── stages/
│   │   └── eval/               # scoring/statistics (benchmark-only)
│   ├── memory/                 # compiler, consolidation, belief,
│   │                           # contradiction, evolution, dependency,
│   │                           # counterfactual, integrity, stale, healing,
│   │                           # federation, provenance, vector search
│   ├── recall/                 # engine, adaptive, human recall, lexical
│   ├── context/                # builder, allocator, IR compiler
│   ├── temporal/               # time travel, belief history,
│   │                           # context reconstruction, impact analysis,
│   │                           # anchor injection (off by default)
│   ├── storage/                # sqlite_store, postgres_store
│   ├── auth/                   # JWT, sessions, API keys
│   ├── llm/                    # provider abstraction
│   ├── observability/          # metrics
│   ├── metrics/                # collector
│   ├── governance/             # audit, retention, tenancy, trust
│   ├── ontology/               # versioned YAML knowledge tables
│   ├── research/               # research runners
│   ├── skills/                 # committer, evidence binding, gates
│   ├── topic/                  # classification
│   └── compression/            # rule-based compressor
└── artificial_memory_gen/      # frozen research compiler (one-way dependency, not merged)
```

---

## 📊 Current Status (measured)

Source: `pytest tests/unit/` on 2026-11-07, and README's measured-status section.

| Measure | Value |
|:---|:---|
| Version | 0.3.3 |
| Unit tests (pytest summary) | 946 passed, 4 skipped, 2 xfailed, 2 xpassed |
| Skipped reason | optional `[vector]` / faiss absent, live PostgreSQL without a DSN |
| xfail / xpass | 2 documented non-capabilities / 2 rejected experiments that already pass |
| Coverage | 56% (55.76% measured 2026-11-07; CI floor 53%) |
| Ruff | Clean and blocking |
| mypy | Not clean: 1,073 findings; baseline 1,079, ratcheted so it cannot grow |
| Registry verifier | 21/21 PASS |
| Official LoCoMo F1 | 54.94% (two non-default settings) |
| Arena | 53.0% vs 51.0% Simple RAG (n=200, single run) |

There is **no** "113/113 pass" or "720+ tests at 100% deterministic guarantee" claim.
Those figures were earlier snapshots or aspirational statements and are superseded by
the measured counts above.

---

## 🚀 Roadmap

Status here is about **delivery evidence**, not code presence.

### Phase 1 — Foundation — Implemented
- Memory IR & Context IR definitions; legacy ↔ IR adapter; runtime facade;
  deterministic compiler pipeline.

### Phase 2 — Advanced memory runtime — Implemented
- Adaptive recall; evolution (revision/merge/split); contradiction & belief state;
  dependency graph & impact analysis.

### Phase 3 — Memory integrity — Implemented, partial validation
- Integrity metrics; stale detection; healing; counterfactual recall. These are not
  all part of the default accuracy claim.

### Phase 4 — Temporal & debugging — Implemented
- Time travel (state/belief/context at timestamp); memory debugger; decision trace and
  impact analysis.

### Phase 5 — Research platform — Implemented
- Benchmark harness; ablation scripts; red-team suite; AM-specific probes; 21-metric
  registry with a verifier.

### Phase 6 — Multi-agent & enterprise — Experimental
- Federated exchange, trust policies, tenant isolation, audit, retention. Code exists;
  production hardening and adversarial validation are incomplete.

### Phase 7 — Distributed runtime — Design only / unverified
- PostgreSQL/pgvector store exists as an optional backend. Distributed vector indexing,
  queue-based worker architecture, and horizontal scaling have **not** been measured.

### Phase 8 — Kubernetes — Scaffolding only
- CRDs and Helm chart are present. No operator controller in `src/`, no kind/k3s
  integration test in CI, no production-hardening evidence.

### Phase 9 — Deterministic cognitive memory & autonomous committer (v0.3.0) — Implemented, measured
- Zero-LLM ingestion; session fuser and multi-channel slicing (experimental);
  deterministic co-processors; linguistic precision normalizer.
- Test count is **measured at 946 passing**, not "720+ at 100%".
- The autonomous committer was A/B'd and made **opt-in** because it cost points on
  LoCoMo; the reader scored +10.31pt higher on the same 312 claims.

### Phase 10+ — Future (design only)
- Distributed consistency proofs; cryptographic provenance chains; neurosymbolic
  reasoning; edge deployment optimization.

### Known work still queued
1. Consolidate `artificial_memory` and `artificial_memory_gen`. The dependency is
   one-way and enforced by `tests/unit/hygiene/test_package_boundary.py` (the
   product runtime never imports gen; gen is frozen for research reproducibility).
   A physical merge is deferred; shrink the 95-method facade in the meantime.
2. Per-user isolation across the stores. Projects/topics carry `owner_id`, the
   API scopes topic-path and direct-id routes to the caller, and the auth tables
   plus owner migration work on SQLite and PostgreSQL. A live test was run against
   PostgreSQL 18.6 and runs in the Linux CI job against PostgreSQL 16 + pgvector.
   Auth, TLS, and rate limiting remain process-level.
3. Live deployment verification: apply the Kubernetes manifests to a real cluster and
   load-test TLS/rate limiting. Static tests cover the CRD version layout, handler
   naming, and Helm value references, and a local test completes a TLS handshake,
   but no load or proxy-termination test exists.
4. Lower the mypy baseline toward zero and raise coverage beyond 53%; both are
   currently ratcheted rather than clean.
5. Verify the Kubernetes scaffolding against a live cluster, or remove the claim.

No accuracy promise is attached to any roadmap item. Each change is accepted or
rejected on the paired measurement protocol described in V4_PROGRAM, not on a demo.

---

## 📄 License

MIT License — see [LICENSE](LICENSE).

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, ground rules, testing, and the PR
process.

---

## 📚 Citation

```bibtex
@software{lethe-akribeia,
  title = {Lethe-Akribeia: An Experimental Cognitive Long-Term Memory Runtime},
  subtitle = {A Deterministic Memory System for Persistent AI},
  author = {Yato-Works and Contributors},
  year = {2026},
  version = {0.3.3},
  url = {https://github.com/Yato-Works/Lethe-Akribeia}
}
```

---

*Built for persistent, grounded AI cognition — with its limitations left visible.*
