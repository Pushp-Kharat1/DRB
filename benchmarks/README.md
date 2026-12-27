# DRB benchmarks

Reproducible local **diagnostics**, not a leaderboard or production qualification. This directory includes scripts and preset configurations, not historical raw data, unpublished measurements or release claims. The code measures an installed wheel, never compiles or modifies DRB, and never downloads datasets or installs dependencies. Invoke from the repository root. Use a Python environment with the supported installed `pkboost` wheel, NumPy, SciPy and scikit-learn. LightGBM/XGBoost are optional; install them separately if comparing. No dependencies are auto-installed. For each run record actual dependency versions and artifact identity.

## Quick start (bounded)

    python benchmarks/configure.py --preset smoke --out benchmarks/local-config-smoke.json
    python benchmarks/run.py --config benchmarks/local-config-smoke.json --out benchmarks/results/smoke
    python benchmarks/run.py --config benchmarks/local-config-smoke.json --out benchmarks/results/smoke --execute --max-trials 1
    python benchmarks/summarize.py benchmarks/results/smoke --baseline drb

The first invocation of run.py creates the immutable plan only. Execution is strictly serial in fresh subprocesses and resumes by skipping completed or failed trials; errors and timeouts are explicit. Use a new destination for any intentional retry. `--max-trials` bounds work per invocation. Configuration generation computes the installed DRB native extension digest; verify it against the independently built wheel and record the wheel SHA-256. To compare optional installed frameworks, add `--competitors` (and optionally `--competitor-python /path/to/venv/bin/python`) to configure.py. `--wrapper` adds the sklearn-facing DRB interface, where supported. Absolute local paths are generated only in local config/output and are not committed. Use installed environments, not an unrelated development checkout; the runner records extension identity and refuses mismatches.

## Workloads and metrics

Presets: smoke (tiny binary), breadth (balanced/moderately and extremely imbalanced binary, narrow/wide, sparse-like zeros, missing inputs, multiclass, regression, larger rows, small bundled datasets), strong scaling (fixed rows at requested threads 1,2,4,8), weak scaling (rows scale with requested threads), layout (strided dense input), time-to-quality (multiple budgets). Other layouts C/F/f32 are explicit separate configuration choices; f32 conversion changes inputs and is not an exact parity check against f64. Choose feasible thread counts and sizes. Every preset is optional; broad combinations can be expensive. Use --max-trials and avoid concurrent builds or benchmark runs. Runner enforces bounded 300s process timeout, max dimensions for synthetic cases, and no parallel workers.

Synthetic datasets are generated deterministically with documented public seeds. Separate train/evaluation partitions and stratification for classifiers; no evaluation set supplied to fit, no tuning on evaluation data. Built-in sklearn datasets Breast Cancer Wisconsin Diagnostic, Wine (UCI), and Diabetes (Efron et al., *Least Angle Regression*, 2004) are small historical diagnostics, not independent held-out production data; no redistribution of raw records or medical application claim. Diabetes uses unscaled inputs. Real deployments require appropriate licensed, independently sourced datasets and frozen role assignments.

The synthetic sparse case uses a common dense-zero representation. CSR is optional competitor-only diagnostic with potential different zero/missing semantics; not a like-for-like representation. The native missing-value path is measured separately; the wrapper may reject NaNs (explicit unsupported outcome). Binary round/depth inputs held nominally fixed; actual trees reported where exposed. Regression and multiclass DRB constructors use automatic configuration and don't expose fixed tree budgets/depth/seed here, so results are not matched-round comparisons. Competitor-level histogram settings do not imply identical DRB bin boundaries or tree semantics. Early stopping/patience semantics are not used as an equality assumption. Requested threads are limits, not proof of physical utilization. No new unsafe kernels or adaptation features are enabled.

Metrics: measured fit/first prediction wall and CPU times, up to four warmed batch-size latency distributions, process-level peak RSS, before/after RSS snapshots, requested layout/dtype, exact input/output hashes, persistence and actual tree counts when exposed. Process HWM is lifetime high-water mark, not a fit-only peak; per-stage deltas are not allocation bytes. AP differs from trapezoidal PR-AUC; both reported for binary, along with ROC-AUC and log loss. Multiclass accuracy/log loss, regression RMSE/MAE/R². Frozen diagnostic quality thresholds: binary ROC-AUC ≥.75 with AP ≥min(.95,2×evaluation prevalence); multi accuracy ≥.70; regression RMSE ≤.8×training-mean baseline evaluated on same test data. These are illustrative gates, not universal deployment criteria. Time-to-quality is fastest sampled completed full fit meeting threshold, not interpolated or continuation-based. Pareto summaries compare median quality/time/RSS on matched observed cells. Reports include failed/unsupported/unrun trials. No PMU, allocator-count or ISA throughput measurements are fabricated.

## Drift and label-arrival diagnostic

    python benchmarks/drift_delayed_labels.py --rows 1000 --trees 10 --out benchmarks/results/drift.json

Static frozen predictor only. Train strictly before the stream, generate known synthetic change and explicit label availability times, evaluate labels available by cutoff separately from full-cohort hindsight after all labels arrive. The two metric views can differ because of label availability; neither establishes a general drift detector or adaptation effectiveness. No online retraining, promotion, autonomous adaptation, rollback authorization or production statistical claim. Real label-arrival/closure semantics, external data and independent analysis remain necessary.

## Hardware and repeatability

    python benchmarks/hardware.py --out benchmarks/results/hardware.json

Collects host metadata only; Linux hardware counters/ISA execution are not inferred from flags. See [Hardware qualification](docs/HARDWARE_QUALIFICATION.md) for independent physical qualification and [Conditional nonregression](docs/NONREGRESSION.md) for exactness and paired timing guidance. Use outputs to inspect hypotheses, not marketing speedup claims. Compare median and dispersion across paired repetitions at controlled environment and workload; no physical-platform certification or performance superiority claim from this repository directory alone.

The inherited native Rust executable is preserved at `native/benchmark.rs` (`cargo run --release --locked --bin benchmark`). Its workload presets are historical diagnostics, separate from the controlled installed-wheel schedule above. Read the source for resource budgets before running; the raw output is not a current performance claim.

[Prior shared-VM reference and timing limitation](docs/SHARED_VM_REFERENCE.md) explains why the local experiments did not promote any optimization.
