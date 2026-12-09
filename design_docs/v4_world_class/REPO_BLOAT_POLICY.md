# Repository-size policy (release blocker #5)

**Status:** pre-registered before the dedupe cleanup (2026-12-04).
**Owner:** release blocker #5 — "Repository bloat".
**Enforcer:** `scripts/check_repo_bloat.py` + `tests/unit/test_repo_bloat.py`.
**Budget:** `benchmark_config/repo_budget.json`.

---

## 1. The debt

`docs/STATUS.md` records that benchmark result artifacts and one-off scripts are
tracked. The measured tree before this policy:

| Scope | Files | Size |
|---|---:|---:|
| Tracked tree | **1,809** | **80.96 MiB** |
| `benchmark_results/` | 777 | 67.38 MiB |
| `scripts/` | 432 | 3.37 MiB |
| `src/` | 292 | 3.10 MiB |
| `datasets/` | 1 | 2.68 MiB |

The repository is not a dataset host or an artifact store, but the artifacts are
**evidence**: several are the only record of a negative result, and the
`RESULTS_REGISTRY.json` contract already treats a missing artifact as a failure.
Deleting history to make a number smaller would trade a visible size problem for
an invisible evidence problem. This policy therefore **bounds future growth and
removes only byte-identical duplicates**, and it documents how to externalize
artifacts if the budget must grow.

## 2. What may be tracked

1. **Registry artifacts.** Every `artifact_path` in
   `benchmark_results/RESULTS_REGISTRY.json` must stay tracked. This is the
   anti-purge invariant, enforced by `tests/unit/test_results_registry.py` and by
   `scripts/check_repo_bloat.py --check`.
2. **Cited artifacts.** A run artifact may be tracked when a tracked doc, test,
   or script names it (path or basename) as evidence. Uncited raw run output
   belongs outside the tree (see §5).
3. **Reproducibility scripts.** A `scripts/` file may be tracked when it
   reproduces a cited artifact or is imported by a tracked test/script.
   One-off analysis scripts that reproduce nothing are candidates for removal,
   but are not removed by this change.
4. **Source, tests, docs, configs.** Unchanged by this policy.

## 3. Budget (fixed before the cleanup)

`benchmark_config/repo_budget.json` holds the limits. They are a **ceiling**, not
a target; a legitimate addition must fit or raise the limit in the same commit.

| Limit | Value |
|---|---:|
| Tracked files | **1,850** |
| Tracked bytes | **86,000,000** (82.0 MiB) |
| Largest single file | **3,145,728** (3.0 MiB) |

The baseline snapshot in the budget file is informational; `--update` refreshes
it. `--update` never raises a limit. Raising a limit is a manual edit reviewed in
the same commit as the artifact that needs it.

## 4. Exact-duplicate cleanup (this change)

Only byte-identical files are removed, and in every case a twin with the same
SHA-256 stays tracked. No cited or registry artifact is removed.

| Removed | Kept twin | Saved |
|---|---|---:|
| `pipeline_v4/lme_dev250_v4_R8.1_ckpt.json` | `lme_dev250_v4_R8.1.json` | 435.6 KiB |
| `pipeline_v4/lme_dev250_v4_R7.3_checkpoint.json` | `lme_dev250_v4_R7.3_ckpt.json` | 434.4 KiB |
| `official_score_directives_v4.json` | `official_locomo_directives_v4.json` | 241.9 KiB |
| `experiment_76pct_adaptive/locomo_diagnostic_report_76pct.json` | `locomo_diagnostic_report.json` | 39.9 KiB |
| `.../controlled_.../paired_report.json` | `am_current/relevance_first_reader.json` | 15.4 KiB |
| `experiment_72pct_diverse_prefill/locomo_full_20261011_155359.json` | `locomo_full_20261011_155359.json` | 13.9 KiB |
| `audit_74pct_baseline/locomo_full_20261011_103518.json` | `locomo_full_20261011_103518.json` | 13.8 KiB |
| `audit_74pct_baseline/locomo_full_20261011_152628.json` | `locomo_full_20261011_152628.json` | 13.8 KiB |
| `experiment_76pct_adaptive/locomo_full_20261011_162026.json` | `locomo_full_20261011_162026.json` | 13.8 KiB |
| `audit_74pct_baseline/locomo_full_20261011_014224.json` | `locomo_full_20261011_014224.json` | 13.6 KiB |
| `locomo_full_20261010_214017.json` | `locomo_full_20261010_213648.json` | 5.3 KiB |

Total removed: **11 files / 1.21 MiB**. Measured after cleanup, including this
policy's four files: **1,802 files / 79.76 MiB**, leaving **~2.3 MiB** of
headroom under the byte ceiling.

Duplicates where **both** copies are cited (for example
`lme_dev250_v4_R8_ckpt.json` and `lme_dev250_v4_R8.json`) are left in place: a
citation points at each path, so removing one would break a reference. Pairs that
encode distinct run provenance (identical output from two timestamps) are also
left in place; identical bytes are not the same as an identical experiment.

## 5. Externalization procedure (documented, not executed)

If a future artifact set does not fit the budget:

1. Store the artifact in the project's external artifact location (a release
   asset or an object store), not in git.
2. Record `path`, `sha256`, `bytes`, and `source_commit` in
   `benchmark_results/ARTIFACT_MANIFEST.json`.
3. Keep the registry entry and point it at the manifest entry; do not leave a
   dangling `artifact_path`.
4. Raise the budget only for what remains tracked.

The manifest is the audit trail that keeps "not in git" from becoming "silently
gone".

## 6. Decision rule

- The debt is resolved when the policy, the budget, the enforcer, and the
  duplicate cleanup are committed, `scripts/check_repo_bloat.py --check` passes,
  and the tracked size is at or below the budget.
- Removing a registry artifact, or raising a limit without a cited artifact in
  the same commit, is a failure of this policy.
- Historical artifacts that are not byte-identical duplicates are **not**
  deleted by this change. Their retention is deliberate.

## 7. File-count ceiling raise (2026-12-08)

The limit was raised from **1,815 to 1,850** tracked files, with the byte ceiling
unchanged. The current tree projects to **1,833 files / 83.94 MB**: 1,810
tracked plus 23 legitimate additions from the runtime split, the package
boundary work, and the write-path unification. Bytes stay well under the
86,000,000 ceiling, so only the file count needed headroom.

The additions that must be tracked with this raise:

- Runtime split (8): `runtime/composition.py`, `runtime/config.py`,
  `runtime/facade_{memory,beliefs,integrity,temporal,research}.py`,
  `runtime/facade_state.py`, `runtime/results.py`.
- Guards (10): `tests/unit/hygiene/test_package_boundary.py`,
  `test_cli_lazy_import.py`, `test_cue_unification.py`,
  `test_offline_quickstart.py`, `test_offline_tokenizer.py`,
  `test_runtime_composition.py`, `test_runtime_composition_phases.py`,
  `test_runtime_config.py`, `test_runtime_facade_split.py`,
  `test_runtime_lazy_import.py`.
- Docs/example (3): `design_docs/v4_world_class/COMPILER_OVERLAP_AUDIT.md`,
  `docs/QUICKSTART.md`, `examples/quickstart.py`.
- Package marker (1): `src/artificial_memory_gen/__init__.py`.
- Budget docs (1): this policy's limit table.

The enforcer still fails on any further growth beyond 1,850 files, and the byte
ceiling still requires externalization before a byte-level raise.

## 8. Out of scope

- Rewriting history or using Git LFS (no remote/LFS in this environment).
- Deleting one-off scripts that reproduce nothing (measured as candidates, not
  removed here).
- Dataset hosting; `datasets/external/locomo10.json` is tracked input, not an
  output.
