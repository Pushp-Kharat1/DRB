# DRB architecture and engineering scope

DRB is Rust-native histogram gradient boosting with Python bindings. The project preserves established numerical, model and API contracts while changes are independently reviewed. The restricted Python diagnostic exposes unit-weight binary classification and explicit MSE regression with 32 bins. Legacy Rust and research modules below are retained history, not an assertion of supported Python functionality or release qualification.

## Static training and prediction

- `src/data/histogram_builder.rs` constructs quantile bin boundaries and transformations. Compact bins and explicitly versioned legacy/new lookup conventions preserve compatible historical persistence behavior. Bin settings are validated; the restricted profile requires 32 bins. Broader legacy settings are not part of this release contract.
- `src/data/optimized_data.rs` holds quantized transposed data and histogram statistics. Node-local gradient/Hessian/target gathering, histogram accumulation/subtraction, sampling and child row partitions supply tree construction. Native kernels use scalar and runtime-feature-aware paths; compile/emulation do not establish physical hardware support.
- `src/models/tree.rs` constructs histogram trees using objective-specific statistics and gain; the classifier uses Shannon/Newton-related split machinery. Candidate ordering and tie handling remain part of the numerical contract.
- `src/models/model.rs` owns binary ensembles, fitted bin conventions, seed configuration, validation checkpoints, learning-rate state and inference. `src/models/regression.rs` supplies MSE, Huber and Poisson regression, with objective-specific initialization and response-link behavior. `src/models/multiclass.rs` supplies one-vs-rest; `src/models/partitioned_classifier.rs` owns separate specialist models and monitor state.
- PyO3 bindings in `src/bindings/restricted.rs` convert or borrow NumPy inputs and expose native estimators. `python/drb_rs/sklearn/` provides label mapping, fit/predict/scoring wrappers and supported binary persistence. Native and wrapper input contracts differ; see [Python guide](PYTHON_BINDINGS.md).
- Prediction uses the retained fitted ensemble and the original fitted transform/weights. Validation scoring and pruning must remain consistent with those retained predictions. Repeat fitting, rejected refits, model loading and generation changes must preserve transaction boundaries and explicit state contracts.

## Historical drift monitoring and experimental lifecycle (deferred)

`src/models/living_booster.rs` and `src/models/living_regressor.rs` retain the incumbent in legacy batch monitoring. They do not automatically add trees or publish a new model.

The separate native `src/runtime/prospective_gate.rs` defines a bounded experimental session with stable owner/model generation, monotonically admitted event IDs in observed-arrival order, explicit delayed terminal labels, disjoint immutable fit/gate roles and prospective cutoff. Candidate and incumbent are evaluated on identical eligible gate records; gate features are not retained as fitting rows. Incomplete, corrected, stale or otherwise ineligible evidence can abstain; favorable evidence requires review. It never automatically promotes.

`src/runtime/prospective_gate_durable.rs` implements trusted single-writer local checkpoint/restart, bounded serialized data, no-overwrite creation, file/directory sync, caller-held receipt and audit/reconstruction of owned native models from admitted Fit rows. This is not a write-ahead log, untrusted input authenticator, distributed transaction or production crash-recovery guarantee. Independent statistical effectiveness, label provenance, concurrency/rollback and review remain open.

## Performance and qualification boundaries

No default Phase 9 optimization is promoted by this pre-beta integration. Prediction-invariant performance changes must be isolated, correctness-tested on exact references and measured reproducibly under controlled comparable conditions. Floating-point reordering, reduced precision and intentional learning changes need a separate disposition. Report unfavorable as well as favorable cases, distinguish AP from trapezoidal PR-AUC and fixed workload from matched-quality/time-to-quality comparisons.

The reviewed reference has ordinary Linux x86_64 native/installed artifact evidence at Rust 1.101.0 and the Rust 1.85.0 floor, CPython 3.12.16. Physical scalar/AVX2/AVX-512, OS/architecture and Python compatibility beyond this configuration, independent Rust/API/quality/statistical/lifecycle review and realistic resource qualification remain gates. No beta or production deployment is implied.
