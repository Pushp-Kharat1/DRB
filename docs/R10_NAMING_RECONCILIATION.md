# R10 isolated Python namespace retirement proposal

**Scope:** Main-based private corrective preparation, not a qualified wheel or merge approval. Starting commit `099bc084fdd15b2ed74a5b71c66b4fb532c62570`, tree `658d5bfaa8cebe2c729816d2d2ef534b81551218`. The separately frozen B1 candidate is not modified. Maintainer approved retirement of the top-level legacy adapter, retaining historical source, crate name, aliases and applicable supported contracts. The original files are recoverable from the full base commit and exact source archive; prior pass/fail evidence is not rewritten.

## Active gates and reference preservation

The active GitHub build workflow already runs `ci/run_drb_installed.py` and current `restricted_*.py` scripts, not the old ordinary or six-stage runner. The only active source-based legacy gate was `ci/check_named_adapter.py`, which compared duplicate adapter bytes after naming substitutions. At the anchored base that relation is checked in the external static verification log. The active implementation under `python/drb_rs/`, native source, Rust crate, Cargo.lock, Cargo.toml and pyproject.toml remain byte-identical to the base. Replace that obsolete duplicate-maintenance gate by installed artifact membership/byte comparison, explicit absence of legacy top-level import roots (including relocation under wheel .data directories), and alias/canonical namespace identity, clone/pipeline/predict/persistence/scope tests. No global redirects. Historical installations may coexist; this wheel must not itself install the old namespaces.

All retired original files are enumerated by SHA-256 in the private baseline evidence archive. Retired is not passed. No new claims for unavailable or previously failing historical evidence.

## Historical 17 ordinary Python cases

All below are already present in the active, unchanged-behavior DRB ports. The target column is a named function, not a newly asserted execution pass. The original pytest driver and test sources are retired from active source and preserved in the baseline. The three original exclusions remain unexecuted, not cleared.

| Historical function | Current target | Disposition |
| --- | --- | --- |
| test_to_bytes_from_bytes | restricted_serialization.py, same name | retained port: bytes/prediction correlation/tree count |
| test_to_json_from_json | same | retained port: string and correlation |
| test_save_load | same | retained port: valid file and correlation |
| test_feature_importance_preserved | same | retained port: exact feature importance |
| test_loaded_model_can_predict_new_data | same | retained port: size and probability bounds |
| test_joblib_dump_load | restricted_sklearn_serialization.py, same name | retained port: predictions, features, trees, class identity |
| test_pickle_dump_load | same | retained port: trusted local round trip and correlation |
| test_save_load_model | same | retained port: file, predictions and trees |
| test_sklearn_clone | same | retained port: parameters |
| test_sklearn_pipeline | same | retained port: length and label domain |
| test_sklearn_pipeline_joblib | same | retained port: trusted pipeline predictions |
| test_feature_importances_preserved | same | retained port: exact feature importance |
| test_basic_classifier | restricted_sklearn_compat.py, same name | retained port: shape, finite probabilities and score |
| test_pipeline | same | retained port: sklearn pipeline and score |
| test_cross_validation | same | retained port: five finite scoring metrics |
| test_grid_search | same | retained port: finite best score |
| test_regressor | same | retained supported-scope port: explicit MSE and finite R²/CV |

Historical exclusion register: `test_unfitted_model_cannot_serialize`, `test_invalid_json_raises_error`, `test_invalid_file_raises_error` remain outside the authorized original suite, with originals archived; new current approved safety tests remain separately identified and unmodified.

## Six-stage engineering reconciliation

All source and launchers in the old `ci/engineering` path are retired from active Python source. Applicable supported assertions continue in current scripts or new explicit downstream contracts. Neither retired old names nor replaced semantics are claimed as proven equivalent before installed execution.

| Historical stage / assertion | Disposition and current obligation |
| --- | --- |
| run_test_api_closure: installed artifact path, classifier tags, clone config equality, ROC-AUC finite and bounded, signed margin equals p−0.5, positive native/wrapper parity, row sum one, both sides of threshold, label domain and eval equivariance, class-preserving trusted pickle/file | Recovered by restricted_namespace and restricted_legacy_contracts, plus existing restricted_named/identity/files/installed. Actual matching installed execution pending. |
| run_test_api_closure: regressor tags, clone, finite prediction, R² equality and CV | Recovered with explicit MSE and seed. Automatic regression path retired. |
| run_test_api_closure: legacy submodule classifier/regressor import, auto_tune=False and argmax labels | Historical module paths and parameter retired. Recovered classifier/regressor tags, clone, predictions and score through supported canonical classes; argmax equivalence checked off ties; current >=.5 tie contract explicit rather than assuming legacy argmax tie behavior. |
| run_test_api_closure: multiclass export/encoding/class count and adaptive fit/monitor initial surface | RETIRED as deferred behavior; restricted_installed and restricted_namespace retain explicit rejection checks. |
| run_test_api_closure: no import-time updater network request | Recovered via fail-closed urlopen patch around installed import; native and wrapper import identity separately checked. |
| test_api_supplement: nonuniform fit weight failure diagnostic, unchanged predictions/classes/tree count; repeated classifier matches fresh clone | Recovered including exact failure message, preserved bytes, predictions, metadata and clone/refit parity. |
| test_api_supplement: real regression alias fit; regression seed historically rejected, unit sample_weight rejected | Explicit MSE valid seed now supported. Recovered finite predictions, seeded clone/CV and exact native parity; still rejects sample_weight even all ones and preserves predictions. Historical seed rejection RETIRED as obsolete API. |
| test_api_supplement: manual legacy check_for_updates no-op | RETIRED absent method; no automatic updater installed. Import no-network check remains. |
| test_interactions: independent scalar model inference, validation checkpoint selection/AP, bin boundaries, retained tree and round-trip state | Current restricted_interactions.py preserves the v3 applied-leaf oracle and current schema contracts; old original exact historical controls remain separate. |
| installed_checkpoint: homogeneous binary 99-tree collapse, planned/actual patience_counter, exact history count, auto initialization | RETIRED historical behavior: restricted binary requires both classes and new objective/validation format. Current restricted_history/interactions test legitimate completed prefixes, best score/iteration, exact restoration; new contract rejects homogeneous training and preserves previously valid state. No reinterpretation of old checkpoint count as pass. |
| installed_checkpoint: empty validation-pair rejection with failure diagnostic and unchanged prediction/serialization, repeat fit | Recovered direct native valid incumbent empty validation rejection and state preservation, supported repeated fit in current suites. Historical auto first fit RETIRED. |
| installed_checkpoint: finite mixed case fit and round-trip exact | Current restricted_interactions/smoke and serialization contracts preserve supported property, not the old checkpoint schema. |
| installed_monitor: adaptive observation and unchanged probabilities/metamorphosis count | RETIRED as deferred mechanism. No adaptation executed. |
| wrapper_contract: automatic seeded/unseeded initialization and model field parity | RETIRED as deferred automatic configuration; current supported explicit deterministic configuration and reject auto. |
| wrapper_contract: classifier and regressor score with evaluation weights compared to sklearn and ordinary score | Recovered in restricted_legacy_contracts. This is metric weighting, not training weight authorization. Nonunit/unit sample_weight fit rejects remain. |
| wrapper_contract: multiclass weighted scoring and label-list adaptation monitor | RETIRED as deferred. |
| wrapper_contract: trusted pickle/file prediction parity, supplied class pair and params | Recovered across string and numeric class domains with explicit valid class/param restore. |
| wrapper_contract: constant-target repeated regression native parity, reject fit weights and preserve result | Recovered through explicit MSE native and wrapper, full state and predictions preserved after rejection. |

The older 54 unavailable Phase 8.3 static obligations and three unavailable interaction controls are RETIRED as mandatory release gates under R10, never PASSED. The 16 native exclusions remain unchanged and unexecuted. Other current mathematical, resource, persistence, configuration and lifecycle gates remain intact. This source report cannot resolve an historical test that needs unavailable authentic records.

## Benchmarks and docs

The old Python benchmark drivers used historical import roots, automatic regression, and multiclass. The proposal changes active imports to installed `drb-rs`, requires restricted runtime and exact extension identity, uses explicit binary/MSE config and rejects multiclass, missing/nonfinite and unsupported native layouts. Explicit MSE now has a round cap, so new plan cells are not identical to historical unbudgeted regression. Unsupported cells are recorded; no old timing or quality result is transferred. Static drift diagnostic requires exact extension SHA as well. No benchmark training or performance evidence is produced by this migration. The separate tester runner's design is not changed.

The root docs explicitly distinguish historical research from supported restricted scope. Historical PKBoost name, Rust crate reference, DOI attribution, legacy guide source and immutable evidence remain. No license declaration or redistribution decision is changed.

## Independent acceptance gates

Source-level review verifies exact unchanged implementation/lockfiles and the preserved 17 named ordinary ports. Actual clean installed Linux/Win11 wheel tests, coexistence with legacy packages, removal, version/ABI compatibility, persistence interchange and final B1-reconciled candidate independent qualification are outstanding. The private proposal must not overwrite B1 (which includes allocation/persistence corrections absent on public main). Only merge reviewed source/test/docs deltas with that immutable candidate after independent reconciliation, and rerun all current gates on the final artifact. No public push, package publication, external distribution or release approval follows from this record.
