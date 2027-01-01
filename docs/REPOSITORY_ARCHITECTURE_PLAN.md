# DRB repository architecture and migration plan

**Status:** Stage A planning document, December 29, 2026. This records a proposed structure, not a claim that a migration has occurred or that a release has been qualified. Any later structural changes require maintainer approval, verified behavior preservation, and the release-engineering acceptance criteria. Correctness, safety and compatibility take precedence over repository aesthetics.

## Repository inventory

The starting public repository is [PushpKharat/DRB](https://github.com/PushpKharat/DRB). The inventory was taken against main `ccadc9b1876f3ba70981c79e1ce70c41a5983691` and the existing draft integration branch `f73de75c8af3168f57a885e4ee748c30c3be489d`. The latter is a candidate, not approved for merging. Reconfirm the actual qualified source before executing any migration.

- Rust source is already grouped under `src/core`, `src/data`, `src/models`, `src/runtime`, `src/training`, `src/kernels`, `src/metrics` and `src/bindings`. `src/lib.rs` is the crate entry point and exposes historical module names through explicit path declarations.
- At the historical inventory revision, the native extension and Rust crate retained the historical `pkboost` name and the sklearn wrappers resided in `pkboost_sklearn/`. For the restricted diagnostic the active Python namespace is now `drb_rs._native` and `drb_rs.sklearn`; the Rust crate remains `pkboost`. Maturin build configuration lives in `pyproject.toml`.
- Native tests are distributed across source modules. Python serialization tests live in `tests/`; the existing integration candidate includes separate CI verification assets and benchmark configurations. The native benchmark path differs between main and that candidate.
- Documentation is concentrated in `docs/`, the root README and contribution guide, and wrapper-specific documentation. Historical material should be clearly marked rather than silently treated as current documentation.
- GitHub workflows, dependency declarations and lockfile, package metadata, explicit Cargo targets, public module aliases, test names, relative documentation links and model formats are all migration dependencies.

The inventory is a planning reference. Historical branches and unresolved changes are not automatically integrated or removed.

## Target architecture

The target is a maintainable ownership structure, not an instruction to create empty folders or mechanically move files. Preserve cross-cutting core, runtime and metrics modules where they already provide a better boundary.

| Responsibility | Existing location | Proposed target or disposition |
| --- | --- | --- |
| Ensemble training and lifecycle | `src/models/model.rs`, `regression.rs`, `multiclass.rs`, `partitioned_classifier.rs`; `src/training/` | `src/booster/` and coherent training utilities |
| Tree construction and traversal | `src/models/tree.rs`, `tree_regression.rs` | `src/tree/` |
| Histogram representation, accumulation and workspace | `src/data/optimized_data.rs` | `src/histogram/`; move intact before considering a decomposition |
| Feature quantization and bin conventions | `src/data/histogram_builder.rs` | `src/binning/` |
| Objectives and curvature | `src/core/loss.rs`, `huber_loss.rs` | `src/objectives/`; mathematical corrections are separate from moves |
| ISA-specific kernels | `src/kernels/` | Retain |
| Drift monitoring and adaptation lifecycle | living models, adversarial code and runtime lifecycle utilities | `src/drift/`; enforce existing supported scope |
| Persistence and versioning | model, tree, binning and binding code | `src/persistence/` only when a justified extraction can preserve model formats |
| Python FFI | `src/bindings/` | Retain |
| Shared types, metrics and execution utilities | `src/core/`, `src/metrics/`, `src/runtime/` | Retain as cross-cutting boundaries |
| Python packaging and tests | `pkboost_sklearn/`, `tests/`, `pyproject.toml` | The restricted diagnostic uses `python/drb_rs/` and installed contract tests under `ci/`; the proposed broader architecture remains historical. |
| Unit/integration and mathematical verification | inline tests and `tests/`, verification runners | Retain white-box unit tests with source; organize external cases under `tests/{mathematical,regression,integration,safety,fixtures}/` where appropriate |
| Native benchmark and reproducible comparisons | `benches/`, benchmark assets | `benches/` for actual Cargo benchmark targets; `benchmarks/{configs,scripts}/` for controlled whole-library comparisons |
| Technical documentation | `docs/`, release notes, wrapper docs | `docs/{architecture,mathematics,engineering,api,guides,releases}/` |
| Build, verification and release tooling | Cargo, Maturin, `ci/`, GitHub Actions | Keep coherent entry points; `scripts/{build,verification,release}/` only where needed |
| Examples and fuzz targets | existing examples or future approved targets | `examples/`, `fuzz/fuzz_targets/` when substantive, tested assets exist |

Root metadata and governance files remain discoverable. Proposed `AGENTS.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md` and `CITATION.cff` are subject to separate maintainer approval; this document does not establish or amend those policies.

## Compatibility constraints

Preserve the current public Rust API using stable module aliases or re-exports. A source file relocation must not change learning arithmetic, split/tie behavior, quantization, accumulator order, safety invariants, configuration defaults, model serialization or numerical output.

The Python distribution name, Rust library name, PyO3 extension initializer, wrapper import paths, Maturin package inclusion, pickle/joblib class names and historical model formats are coupled. A package rename is a separate compatibility migration, not a directory move. Validate both old and intended installation paths in clean environments, compare model restoration, and explicitly document unsupported migration cases. Do not silently replace historical semantics.

Cargo manifests and lockfiles, CI workflow commands, benchmark paths, exact test inventories, documentation examples and relative links must remain coherent. Verify packaging from the built wheel, not just from the source tree. Keep intentional behavior changes and performance experiments separate from structural changes.

## Governance preparation

Contribution requirements should be enforced with actual evidence: formatting and lint checks; locked builds and regression inventories; mathematical and serialization fixtures; installed-wheel validation; dependency and license checks; reproducible benchmark configurations; and explicit failure and exclusion dispositions. Human review remains essential for mathematics, unsafe code, compatibility, scientific claims and architectural tradeoffs.

A future approved AI-contribution policy should be referenced by CONTRIBUTING and pull-request templates instead of copying the same rules into multiple places. Until then, no AI-specific policy is finalized here. Do not publish private research, confidential raw artifacts, credentials, or unqualified experimental claims.

Authoritative technical documentation should explain training orchestration, initial predictions, objective derivatives and curvature, gain/leaf calculations, weighting, histogram and bin semantics, unsafe invariants, determinism, model persistence and benchmark methodology. Distinguish implemented behavior, supported contracts, experimental functionality and proposals. No physical performance or broad platform claim follows solely from a build or shared-VM run.

## Migration sequence

1. **Stage A — before external alpha:** establish inventory, dependency map, governance gaps and proposed migration plan. No broad source or packaging relocation.
2. **Stage B — alpha to early beta:** once approved, organize documentation, contribution templates, benchmark and verification assets, and release tooling.
3. **Stage C — early beta to stable release candidate:** move justified internal modules one area at a time; resolve package namespace and legacy compatibility through a dedicated review.
4. **Stage D — stable qualification:** verify final structure, supported architecture, compatibility and reproducible delivery.

All stages depend on qualification and maintainer authorization, not fixed dates.

## Verification and rollback

For every approved move, record the original and new paths, dependency paths, parent and resulting revision, expected invariants, tests and artifact checksums. Keep changes in independently reviewable commits. Run applicable locked Rust builds, regression and numerical tests, Python installation and import tests, persistence verification and link checks. If an unexpected behavior difference appears, stop and revert the isolated structural commit rather than weakening a test. Preserve history; do not force-push. Require independent review before disruptive implementation.

**Stage A disposition:** planning only. No structural migration, new policy, experimental implementation, or release approval is conveyed by this document.
