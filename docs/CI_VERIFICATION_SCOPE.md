# Pre-beta CI verification scope

The locked compiler floor is Rust 1.85.0 and the engineering reference is Rust 1.101.0. CI verifies all configured Rust targets and an explicit ordinary-domain native suite on both compilers with CPython 3.12.16 on Linux x86-64. The same exact suite is available through the manual MSRV job. The normal pull-request run does not invoke any release/publish action and uploads no wheel, regardless of whether the pull request is a same-repository draft.

## Native test manifest

The checked-in `ci/native_test_manifest.json` records the 75 ordinary native cases and the 16 historically excluded cases. The runner first checks the complete discovered inventory, fails on drift, and executes **only** the approved exact names. No wildcard filters, blanket cargo test, skipping unexpected test failures, or substitution of smoke tests for these tests is allowed. The exclusions are preserved from the established engineering verification scope, not a claim that the excluded cases pass; independent review requirements remain open. All corresponding source remains intact. Update the manifest only after explicit review of the changed inventory.

## Installed wheel

Install a newly built wheel in a clean venv, verify its imports are inside that environment, smoke binary/regression/multiclass and sklearn classification, assert exact binary serialization round trip and no import-time updater access, then run the 12 ordinary serialization/sklearn cases and all five historic sklearn integration tests (17 total) by exact pytest node name. Their source is copied to a temporary isolated directory. Historical compatibility imports resolve from the **installed** wheel, not the repository checkout. Three historically excluded Python test cases are preserved in source but not executed: `test_unfitted_model_cannot_serialize`, `test_invalid_json_raises_error`, and `test_invalid_file_raises_error`. Skips, failures and errors fail the selected suite.

The legacy 3.8–3.12 installation compatibility matrix is retained as a probe, not a supported-platform or Python-version guarantee. The manylinux wheel smoke and broader installation probes are platform-specific evidence, not a replacement for independent hardware qualification. Dependency security workflow (RustSec and pip-audit) and Dependabot remain unchanged, including known findings; formatting output on the engineering reference compiler is diagnostic only and a non-blocking style check, never proof of correctness. No new dependency was added; the qualification wheel uses the previously established installed dependency versions.

Historical native obligations not represented in the approved ordinary manifest remain governed by their existing review and external qualification status. No autonomous adaptation, automatic promotion, or release authorization follows from a CI pass.

The additional `ci/run_engineering.py` runner executes public ordinary synthetic witnesses for estimator/API contracts, independent scalar/retained checkpoint interactions, monitor-only behavior and wrapper transaction/persistence. The complete frozen reference controls and authentic historical model records are compared separately in the engineering evidence package; their raw records are not public test fixtures. The public synthetic tests do not retire those obligations.
