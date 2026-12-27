# DRB Release Notes (Formerly PKBoost)

## Unreleased — pre-beta engineering candidate (under scrutiny)

**Expected invited beta: 14 January 2027. Target stable release: 20 February 2027.** Both dates remain conditional on release gates and explicit approval. This is not a published package or release announcement. The existing `pkboost` crate/distribution/import names remain in the reviewed source; `drb-rs` is the planned distribution name, not a completed publication.

### Correctness and compatibility

- Reconciled quantile-bin lookup for fresh fits and retained legacy bin lookup for compatible old model records.
- Corrected validation final-checkpoint handling, retained ensemble state, adaptive learning-rate/raw-margin consistency, and regression objective initialization and transformations. These are correctness changes, not a claim that all historical prediction behavior is unchanged.
- Corrected Huber scale estimation; regression loss handling includes MSE, Huber and Poisson in Rust. Conditional learning remedies are not activated by this integration.
- Explicit binary auto-classifier seeds are retained before initialization; candidate fit and wrapper metadata are published only after successful fitting. Validation arrays must be supplied together and must be nonempty.
- Improved binary sklearn label mapping, estimator methods and score behavior; unsupported fitting weights and regression seed requests are rejected rather than silently ignored.
- Binary model serialization round trips preserve supported finite historical model records. Historical records containing incompatible null numeric representations are not silently rewritten or reconstructed; keep original artifacts and document incompatibility.
- Explicit successful binary specialist refits reset generation-specific monitoring/calibration state. Manual specialist replacement and unqualified multiclass lifecycle behavior remain outside the accepted scope.
- Removed import-time legacy updater requests; use the channel that supplied the exact installed artifact.

### Monitoring and experimental lifecycle

Legacy classifier/regressor adaptation entry points retain incumbents and monitor only. The separate native prospective experiment tracks event and model identity, disjoint training and gate records, chronological label availability, bounded evidence/attempts and explicit trusted local checkpoint/restart. A favorable assessment can request review; it cannot automatically promote or publish a candidate. No production transaction, distributed recovery or statistical effectiveness claim is made.

### Verification and compatibility scope

The reviewed Phase 8.3 engineering reference passed 75 selected ordinary native cases on Rust 1.101.0 and 1.85.0, separately, on Linux x86_64 / CPython 3.12.16, and ordinary installed-wheel verification. Fifty-four frozen static records and three interaction records were exact. Sixteen historical native exclusions remained unexecuted; other unresolved historical and independent-review obligations were not declared passes. This evidence belongs to the reference, not automatically to a newly assembled integration branch. Integration-specific results must identify the exact build and test artifacts before admission.

No default Phase 9 optimization has been promoted in this candidate. No new benchmark speed or predictive superiority claim is made here. Physical scalar/AVX2/AVX-512 qualification, expanded OS/architecture/Python coverage, independent Rust/API review, statistical adaptation and lifecycle/concurrency review, realistic resource measurements, and release approval remain outstanding. Package metadata installation eligibility is not a supporting test matrix.
