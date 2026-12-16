# DRB Release Notes (Formerly PKBoost)

## Unreleased engineering fixes

- Corrected two Python guides that incorrectly described the project as MIT-licensed. The repository currently contains Apache 2.0 and GPLv3 license texts, while Cargo metadata declares GPL-3.0. An MPL 2.0 transition has been requested, but the contribution audit found earlier code from other authors; their existing rights need to be preserved or cleared before the repository can be described as MPL-only.

- Rebranded the public project presentation as DRB (Drift-Resilient Booster), formerly PKBoost. The README keeps the legacy package badges and documents the 4 January 2027 beta benchmark release target. Package and API identifiers remain compatible for now. Removed the private handoff and local benchmark driver from version tracking and added explicit ignore rules for them and `codex-scripts/`.

- Simplified user-facing Rust and Python status output, benchmark headings, and profiler formatting by removing decorative separators and emoji. Kept training completion metrics and profiler stage timings. Replaced emoji in documentation tables and corrected misleading binner sampling comments. This is a presentation cleanup; training algorithms and public APIs are unchanged.

- Benchmarked a training-only row-wise f64 histogram builder on 200k and 1M rows across three seeds and three interleaved fit pairs per seed. Held-out ROC-AUC and PR-AUC matched production, and maximum prediction difference was 2.24e-14. Median peak working set increased by roughly 2-8 MiB per workload cell. The pooled paired fit-time ratio was 0.824, but five of six cells exceeded the registered 5% variation limit and two regressed by more than 2%; the candidate failed its timing gate and remains local benchmark code.

- Benchmarked stable row partitioning with a single conditional write. All 24 paired fits matched production on serialized trees, held-out predictions, ROC-AUC and PR-AUC. The pooled median paired fit time improved by 0.61%, with two workload regressions and four high-variance cells. The candidate failed the performance gate.

- Benchmarked building dense root histograms in groups of two and four features. All 24 three-way comparisons matched on serialized trees, held-out prediction bits, ROC-AUC and PR-AUC. Pooled median paired fit times improved by 1.97% and 1.32%, respectively. Both candidates failed the performance gate, and the profiled root times showed mixed results.

- Benchmarked whole-loop AVX and plain Rust in the dense histogram builder. Across 24 three-way comparisons, serialized trees, held-out prediction bits, ROC-AUC and PR-AUC matched production. The pooled median paired fit time was 2.34% lower for AVX and 0.09% lower for plain Rust. Both candidates failed the performance gate due to regressions and timing variance.

- A benchmark-only terminal-node optimization built just the first feature histogram for children at the depth limit. All 24 paired fits matched on serialized trees and prediction bits. The pooled median paired fit time improved by 6.76%, but the candidate failed the registered gate due to a 200k seed regression and timing variance.

- A fresh fit-plus-inference benchmark measured 18 fits across three seeds. Chunked inference reduced pooled fit-plus-one-prediction median time by 0.143s at 200k rows and 0.556s at 1M rows for 4,096-row chunks. Training was unchanged and the inference candidate remains benchmark-only.

- A 30-feature chunked-inference follow-up with 2 and 4 workers found lower median latency in every measured cell and bit-identical outputs. All candidate cells remained above the 5% timing-variation threshold, so production inference is unchanged pending controlled confirmation.

- Benchmark-only chunk-parallel inference (1,024 and 4,096 rows per chunk) produced bit-identical probabilities and lower median latency in all 12 workload/seed cells on the i3-2100. The registered variance gate failed in 21 of 24 candidate cells, so production inference remains unchanged pending a controlled rerun.

- Validation checkpoint evaluation now reuses one score ordering between ROC-AUC and PR-AUC, avoiding a duplicate score copy and sort at each checkpoint while preserving tied-score handling.

- Benchmark-only fused inference candidate parallelized over rows while looping through trees inside each row. It produced bit-identical probabilities but failed the speed gate: across seeds, median fused/current ratios were 1.030–1.038, with 10/36 cells still high variance after 15 repetitions. No production inference change was made.

- Inference baseline compared the real `predict_proba` API against existing chunked and 8,192-row batch APIs on 12/30-feature, 200k/1M-row models. Neither alternative cleared the speed gate: median latency ratios were 1.80–1.87× for chunked and 1.14–1.16× for batch, with high timing variance in 63/72 candidate cells after 15 repetitions. All outputs were bit-identical. This is a single-host benchmark; no inference code was changed.

- Benchmark-only SIMT-style tiled CPU histogram experiment (256/1,024/4,096-row tiles) failed the pre-registered speed gate against the production pair builder on the i3-2100: after 15 repetitions, every tile-size/seed median was more than 2% slower in all 12 cells, while all candidate cells remained high variance. No production kernel change was made; the ignored local report contains the per-seed measurements.

- Corrected the quantile-binner edge convention for new fits. The old implementation used a lower-bound search for up to eight edges, but a different boundary rule for larger edge arrays. New fits now use the same lower-bound convention for both paths.
- Added a serialized `bin_convention` field. Models saved before this field existed deserialize as `legacy`, preserving their historical prediction mapping. New fits use the corrected convention; an explicit legacy mode remains available for compatibility checks.
- Capped new binner configurations at 255 bins, clamped bin IDs before converting them to `u8`, and rejected `transform_batched(..., 0)` with a clear message.
- Added deterministic property and compatibility tests for the edge search, old-model deserialization, convention serialization, and zero batch size.
- Synthetic quality comparison across linear, nonlinear, and discrete 200k-row workloads found no PR-AUC or ROC-AUC decrease with corrected binning. Discrete data improved by about 0.00009 PR-AUC across all three seeds; linear and nonlinear metrics were unchanged. These results are synthetic and do not replace validation on application datasets.
- Per-node index-order instrumentation found every observed training node remained monotonic across the six 200k/1M seeded fits. The ordered partition preserves input order, so node-reordering and feature-prefetch experiments are deferred.
- The validation-scan ablation had a pooled median improvement of 2.58%, but timing variation exceeded the pre-registered 5% threshold in 11 of 12 variant cells. This is inconclusive; no validate-once production-path change has been made.

## Summary

This release resolves **GitHub Issue #13** and introduces a comprehensive suite of hardware-aligned Tier-1 performance optimizations that dramatically accelerate model training and inference. Across 20,000 to 1,000,000 sample datasets, PKBoost now achieves up to a **5.27× speedup**, saturating all CPU execution ports with zero heap churn and near-linear $O(N)$ cache scaling.

---

## Performance & Architecture Breakthroughs (Tier 1)

1. **Layer-Wise Breadth-First Tree Parallelism (`src/models/tree.rs`)**:
   - Converted the sequential node-by-node queue into layer-by-layer parallel dispatch (`current_level.into_par_iter()`).
   - Eliminates single-threaded execution on all deep nodes (depths 2–6), saturating all available Rayon worker threads throughout tree construction.

2. **Dual-Bank (2-Way Sub-Accumulator) Histograms (`src/data/optimized_data.rs`)**:
   - Deployed dual sub-accumulators (`bins_0` and `bins_1`) in the 8× unrolled histogram hot loop.
   - Alternating samples into dual banks completely eliminates CPU Read-After-Write (RAW) pipeline dependency stalls on identical bins while maintaining bit-for-bit mathematical identity.

3. **Compact `u8` Bin Representation in `TransposedData` (`src/data/optimized_data.rs`)**:
   - Replaced 2-byte `i16` storage with 1-byte `u8` features.
   - Halves feature matrix memory from 60 MB to **30 MB** on 1M rows, enabling the entire feature set to fit comfortably within modern CPU L3 caches (32 MB) and cutting DRAM memory bus traffic in half.

4. **Columnar Direct Transform in `HistogramBuilder` (`src/data/histogram_builder.rs`)**:
   - Implemented `transform_transposed_u8(...)` which transforms raw float inputs directly into transposed `(n_features, n_samples)` layout column-by-column.
   - Keeps feature bin edges permanently pinned inside each core's L1 cache during binning, eliminates temporary row-major matrices, and avoids the memory copy of array transposition.

5. **Contiguous Interleaved `[f64; 4]` Histograms & AVX Subtraction (`src/data/optimized_data.rs`)**:
   - Stored histogram bins contiguously as `Vec<[f64; 4]>` (32 bytes per bin).
   - Completely eliminated `split_interleaved` and replaced separate vector allocations with single-instruction 256-bit AVX subtraction (`vsubpd`), eliminating over **756,000 heap allocations per 100 trees**.

6. **Zero-Allocation Parallel Loss Computation (`src/core/loss.rs`, `src/models/model.rs`, `src/models/regression.rs`)**:
   - Pre-allocated gradient and hessian buffers outside the boosting loop and populated them via in-place Rayon iterators (`compute_gradient_hessian_into`).
   - Eliminates 32 MB of heap traffic per tree iteration (**3.2 GB per 100 trees**).

7. **Fast Monotonic Bernoulli Subsampling (`src/models/model.rs`, `src/models/regression.rs`)**:
   - Replaced 1M-element Fisher-Yates array shuffling and sorting with an $O(N)$ sorted Bernoulli sampler.
   - Reduces subsampling time from 15–20 ms/tree to <0.5 ms/tree.

8. **Precomputed Node Sums (`src/models/tree.rs`)**:
   - Sums (`g_total`, `h_total`, `y_total`, `n_total`, `parent_entropy`) are now computed once per node at dispatch time, eliminating 29 redundant passes per node across features.

9. **Static Compile-Time Shannon Entropy Table (`src/kernels/entropy_table.rs`, `src/metrics/metrics.rs`)**:
   - Replaced dynamic heap-allocated `LazyLock<Vec<f64>>` with an 8 KB static table in `.rodata`.
   - Eliminates atomic synchronization checks on lookup and fits entirely inside L1 data cache.

10. **Parallel Node-Stats Gather (`src/models/tree.rs`)**:
    - Dispatches node statistics gathering across threads for any node with $\ge 8,192$ samples.

---

## Native Rust Benchmark Results (`benches/benchmark.rs`)

*Hardware: 4 physical CPUs, 4 Rayon worker threads, Windows MSVC release mode*

| Benchmark Suite | Configuration | Original Baseline | Post-Optimization | Measured Speedup | Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Warmup Phase** | 20k rows × 30 feats, 20 trees | **0.754s** (37.7 ms/tree) | **0.143s** (7.17 ms/tree) | **5.27× faster** | 2,788,459 st/s |
| **Medium Dataset** | 200k rows × 30 feats, 100 trees | **18.383s** (183.8 ms/tree) | **5.683s** (56.8 ms/tree) | **3.23× faster** | 3,519,017 st/s |
| **Large Dataset** | 1,000,000 rows × 30 feats, 100 trees | **61.769s** (617.7 ms/tree) | **31.195s** (311.9 ms/tree) | **1.98× faster** | 3,205,641 st/s |
| **Inference (100k)**| `predict_proba` throughput | **0.538s** (185,873 rows/s) | **0.289s** (345,894 rows/s) | **1.86× faster** | 345,894 rows/s |

- **Scaling Verification**: 5.0× data increase (200k $\rightarrow$ 1M rows) results in a **5.49× runtime factor**, confirming near-linear $O(N)$ execution scaling and L3 cache containment.
- **Test Integrity**: All 33 Rust unit tests and 15 Python pytest/sklearn integration tests pass bit-for-bit.

---

## Bug Fixes & Usability (GitHub Issue #13)

- **Suppressed Unsolicited Auto-Tuner & Hardware Printouts**:
  - Removed unconditional `println!` statements in `auto_tune_principled()` (`src/training/auto_tuner.rs`) and `detect_hardware()` (`src/runtime/adaptive_parallel.rs`).
- **Clean & Consolidated Verbose Summary**:
  - Merged duplicate "Auto-Parameter Selection" and "Auto-Tuner" output blocks into a single structured summary shown only when `verbose = true`.
- **Always Show Final Training Results**:
  - `=== Training Complete ===` (best score, best iteration, total time, final tree count) is now always printed regardless of `verbose` setting.


## Public Release date 14/11/2026 at 11:47 IST for furture ref

## Source Layout

- Reorganized the Rust files under src/ into src/bindings/, src/core/, src/data/, src/kernels/, src/metrics/, src/models/, src/runtime/, and src/training/ according to responsibility.
- Updated Rust module file paths and documentation references while preserving the existing public module names and re-exports.
- Kept this as a structural change; training and prediction behavior was not intentionally changed.
- Split the histogram accumulation primitives into src/kernels/histogram_scalar.rs and src/kernels/histogram_avx.rs, keeping the AVX runtime dispatch and scalar fallback behavior explicit.







