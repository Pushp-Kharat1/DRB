# PKBoost / DRB — Engineering Handoff for a New Agent

**Prepared:** 2026-12-14 (Asia/Kolkata)  
**Repository:** `D:\Pushp - Do not open without permission\PkBoost`  
**Current local VCS:** Jujutsu (`jj`), bookmark `codex/histogram-investigation`  
**Purpose:** Transfer the project goals, user preferences, engineering rules, measured results, current repository state, and next action into a new ChatGPT account.

> The user explicitly provided and authorized work in the repository path above during the prior conversation. Follow the active environment’s filesystem permissions. Do not silently switch to another checkout if access is blocked.

---

## 1. Short orientation

PKBoost is a Rust-native gradient boosting framework. The user is considering rebranding it as **DRB — Drift-Resilient Booster**, formerly PKBoost. Shannon entropy is central to the project’s identity; do not suggest disabling it casually as a performance shortcut. The intended product combines gradient boosting with drift resilience, and the user wants to compete on both training and inference speed without losing the differentiating behavior.

The immediate engineering state is:

- A benchmark-only SIMT-style tiled histogram prototype was measured and did not pass its gate.
- A benchmark-only row-parallel fused inference prototype was measured and did not pass its gate, although it produced bit-identical probabilities.
- The next proposed experiment is a materially different **chunk-parallel inference** candidate intended to preserve contiguous per-tree row access while reducing per-tree temporary vectors and repeated Rayon dispatch.
- Production source and public APIs were not changed in the latest performance experiments.
- All benchmark harnesses, plans, raw CSVs, and reports are under the repository’s ignored `codex-scripts/` directory.
- `RELEASE_NOTES.md` has been updated with the experimental findings, including failed experiments, as requested by the user.
- No commit was made and nothing was pushed.

Read these first when resuming:

1. `codex-scripts/ENGINEERING_INVESTIGATION_STATUS_20261212.md` (updated through the latest fused inference result; the filename retains the earlier date)
2. `codex-scripts/FUSED_INFERENCE_PLAN.md`
3. `codex-scripts/results/inference_fused_20261213_133539/summary.md`
4. `codex-scripts/INFERENCE_BASELINE_PLAN.md`
5. `codex-scripts/results/inference_baseline_20261212_135247/summary.md`
6. `codex-scripts/HISTOGRAM_INVESTIGATION_DECISION_RULES.md`

---

## 2. How to work with the user

The user values a methodical, collaborative engineering partner who is candid, technically careful, and conversational. They like verbose, informative progress updates that explain what is being inspected, what is being measured, and why. They also like brainstorming unusual mathematical or systems ideas, but require measured evidence before production changes.

They explicitly asked that solutions be presented in this format:

1. **PROBLEM STATEMENT**
2. **WHY IT MATTERS**
3. **HOW IT AFFECTS THINGS POSITIVELY OR NEGATIVELY**
4. **DETAILED BREAKDOWN**
5. **POTENTIAL LOOPHOLES**
6. **CODE SNIPPET**
7. **CLOSURE**

Use this structure when proposing fixes or solutions. For a benchmark report, show the preregistered gate, workload, per-seed ratios, variance, numeric comparison, conclusion, and next action.

The user has said “be honest, don’t try to please me.” Do not oversell results or agree automatically. If the data are inconclusive, say so. Never invent benchmark numbers, extrapolate measurements, or call a candidate faster based on one good cell.

The user has a tendency to get distracted by adjacent possibilities and appreciates being guided back to the active engineering task. They are open to broad brainstorming—including ideas that sound absurd—but want proposals separated from validated results.

The user discussed a TUI/GUI, but then explicitly said **do not build it yet**. That was an opinion request only. Do not start UI implementation without a later request.

The user uses playful wording with the assistant (e.g. “buddy,” “bitch”) and appreciates a normal, friendly tone, while expecting serious technical work.

---

## 3. User’s engineering and repository rules

These rules come from prior explicit instructions and remain active:

- Preserve all pre-existing user modifications. Inspect `jj status` before editing and do not revert or overwrite unrelated work.
- Keep benchmark scripts, benchmark-only Rust binaries, raw results, analyzers, and reports under `codex-scripts/`. That directory is ignored; confirm with `git check-ignore` for new artifacts.
- Do not modify production implementation when doing a benchmark-only experiment.
- Do not silently change public APIs or algorithmic behavior.
- Do not commit without asking. Do not push anything to public GitHub without the user’s explicit approval. The user wants local work in `jj`, not unauthorized public publishing.
- Do not claim tests passed unless they were actually run. Recent benchmark builds/runs are not the same as running the project test suite.
- Benchmark decisions must use fixed workloads, fixed seeds, identical compiler settings, controlled thread counts, paired variants, interleaved order, multiple repetitions, and per-repetition raw records.
- Use medians, minima, maxima, coefficient of variation, and per-seed ratios. Ratio >1 means candidate slower than reference.
- Decision rules must be recorded before timing. If CV exceeds 5%, extend to 15 repetitions where practical; if variance remains high, mark the cell inconclusive.
- A performance candidate advances only if it clears the per-seed majority speed gate (at least 5% faster in a majority of relevant cells), has no cell more than 2% slower, meets numeric requirements, and is not high variance. Any candidate that passes a kernel/API gate needs a profiler-off end-to-end check; a gain below about 2–3% of full fit time is not worth shipping.
- Keep release notes current with major engineering findings, including failed experiments and debugging mistakes. Do not hide negative results.
- Stop before architectural rewrites and report evidence first.

The user earlier approved creating/using a local `jj` repo. Do not assume this authorizes a commit now; the more recent benchmark rules say no commits without asking.

---

## 4. Product direction and roadmap discussion

The user is considering the branding:

- **DRB — Drift-Resilient Booster**
- Formerly PKBoost
- Python package name considered: `drb-rs`
- Preserve the legacy `pkboost` package path/history because it has approximately 8,000 downloads.

Launch planning discussed:

- Beta launch target: **January 4, 2027**
- Stable, production-capable release target: **February 1, 2027**

These are the user’s planning targets, not validated delivery commitments.

The user’s product goal is not merely “make a generic booster as fast as LightGBM/XGBoost.” They want a mature boosting framework with entropy-based behavior and drift resilience, with competitive training **and inference** time. They believe reaching roughly ±5% of established libraries would be a major achievement for a solo developer with four contributors.

The user previously asked for an opinion about whether PKBoost sounds childish, considered DRB mature-sounding, and settled on “Drift-Resilient Booster.” Do not restart naming work unless asked.

---

## 5. Hardware and benchmark comparability

The currently available host was reported by the user as:

- Intel Core i3-2100 @ 3.10 GHz
- 1 socket, 2 physical cores, 4 logical processors
- 8 GB RAM; at the time only about 1.8 GB available
- Sandy Bridge: AVX present, **no AVX2, FMA, or AVX2 gather**
- This is the user’s only available PC and was described as a “potato PC.”

Recent measurements used four Rayon workers on Windows, release mode, rustc/cargo 1.95.0. No CPU pinning or controlled background load was used. This is a single-host result. No hardware performance counters have been collected.

The user clarified that an earlier training/inference benchmark in project documents ran on an octa-core Ryzen Zen 3 CPU. Do not compare its raw times directly to the i3-2100 as if the hardware were equivalent. If using historical Zen 3 figures, label the hardware and workload clearly.

The profiler accumulates timings from parallel work; counters can overlap and are not additive wall-time shares. Current data does **not** establish cache misses, memory-bandwidth saturation, actual instructions per sample, or the reason a stage is slow. Do not claim those have been profiled without actual hardware-counter evidence.

---

## 6. Earlier audit and correctness concerns

The user initially requested a full codebase audit (bugs, engineering issues, bottlenecks, loopholes) and shared audit findings from DeepSeek, Claude, and previous review work. These reports are inputs to verify, not automatic proof that every finding is correct or fixed.

### Metamorphosis / held-out validation leakage

An earlier annotation identified a likely leakage issue in `living_booster.rs` around the metamorphosis adaptation code (previously cited near line 418): the model retrains on the recent-data buffer, then evaluates improvement on the newest rows from that same buffer. This can make adaptation look better than it generalizes and can undermine rollback behavior. Proposed remedy: use a genuinely held-out validation set that was not used for retraining, then add regression coverage. This remained an important separate correctness task; the latest performance work did not address it.

### Quantile binner review items

Claude’s review raised these items:

- The `find_bin_fast` linear path for <=8 edges and binary path for >8 edges may use inconsistent conventions; the binary path may be off by one relative to the linear convention. The concern included saved-model compatibility because `bin_edges` are serialized.
- A fast approximate median is followed by a full sort, so sampling may not save work.
- Stable sort may be unnecessary; `sort_unstable_by(f64::total_cmp)` was suggested.
- An `edges.clone()` may be redundant if ownership can be moved after capturing length.
- `transform_transposed_u8` must clamp before converting to `u8`; `max_bins` should stay within its representable range.
- `transform_batched(..., 0)` needs a clear guard.
- Row-major input may cause strided reads during feature-wise transposed transformation; measure before optimizing because it runs once per fit/transform, not per tree node.
- Comments about “SIMD binary search,” “reservoir sampling,” “Floyd-Rivest,” dead radix-sort code, and second-person wording may not match the implementation.
- Absolute epsilon deduplication can behave oddly for different value scales; low `max_bins` edge cases deserve checks.

The current `RELEASE_NOTES.md` says prior work corrected the bin convention for new fits, added serialized `bin_convention` with legacy deserialization behavior, capped new fits at 255 bins, clamped before the u8 cast, rejected zero batch size, and added related tests/quality comparisons. Verify actual current code and test coverage before declaring all review concerns resolved. Some review suggestions (dead radix code/comment cleanup, sort/clone cleanups, transform layout) may still be open.

### Correctness regression goals previously requested

The broader correctness plan included validation of:

- Tied prediction scores in ROC-AUC and average precision
- Refit versus fresh training and repeated fit/model-state isolation
- Binary and multiclass classification, including calibration
- Log-loss numerical stability
- Missing values/NaNs and edge cases
- Empty datasets and invalid inputs
- Model state reset and repeated fitting

Do not assume this entire regression suite is done merely because binner-specific tests were added. Verify status before launch work. Do not say a test suite passes unless it was run.

---

## 7. Engineering investigation methodology

The standing investigation protocol is recorded mainly in:

- `codex-scripts/HISTOGRAM_INVESTIGATION_DECISION_RULES.md`
- Step reports and plans under `codex-scripts/`

Key protocol:

- Training workloads included 200k and 1M rows, 30 features, 100 trees, depth 6, learning rate 0.1, subsample/colsample 0.8, seeds 101/202/303.
- Inference experiments included 12 and 30 features, 200k/1M-row fitted models, and prediction input sizes from 10k to 1M depending on fit population.
- Use four Rayon workers where specified; release build; exclude compile time.
- Interleave and alternate variant order. Save every seed/repetition row.
- Show `candidate/reference` ratios (ratio >1 is slower), medians, ranges, CV, bit-identical flags, and error measures.
- If a candidate passes the kernel-level/API-level gate, run a profiler-off end-to-end check. Do not infer full training or inference improvement from a tiny kernel win.
- SIMD, banking, prefetch, and instruction-level observations on the i3-2100 are single-CPU until repeated on another host.

---

## 8. Prior measured training/performance findings

Detailed aggregate status: `codex-scripts/ENGINEERING_INVESTIGATION_STATUS_20261212.md`.

### Node ordering

- Step 0 observed **63,230 nodes**, all with monotonic fraction 1.0.
- Real trainer node index lists remain sorted; partitioning preserves order.
- Therefore node reordering and feature prefetch were deferred unless the real path yields contrary evidence.
- Report: `codex-scripts/STEP_0_NODE_ORDER_REPORT.md`.

### Index validation

- The ablation crossed a pooled 2% gate in one summary, but timing variance exceeded the registered limit (11 of 12 variant cells were high variance per the status report).
- Result: **inconclusive**. No unchecked or validate-once production path was justified.
- Report: `codex-scripts/STEP_1_INDEX_VALIDATION_REPORT.md` and `codex-scripts/results/index_validation_20261211_184625/summary.md`.

### Gather variants

- No tested candidate passed the paired per-seed replacement gate.
- No end-to-end fit comparison was warranted.
- Report: `codex-scripts/results/gather_sweep_20261211_194648/summary.md`.

### Pair histogram variants

- Only 11/24 cells met the 5% median speed gate; 12/72 seed-cells regressed by more than 2%.
- Bank-count exploration was stopped by the preregistered rule.
- Report: `codex-scripts/results/pair_hist_sweep_20261211_215910/summary.md`.

### Same-bin aggregation

- Only 6/24 cells met the 5% speed gate; 47/72 seed-cells regressed by more than 2%.
- No production change.
- Report: `codex-scripts/results/same_bin_sweep_20261211_220711/summary.md`.

### f32 precision and storage

- An f32 shadow experiment passed its numerical screen but did not measure f32 storage throughput.
- The corrected storage benchmark computes gradients once per population and times node gather plus all 30 feature histograms. The first harness was stopped after discovering it recomputed full-population gradients inside every node-timed iteration; that partial result is marked invalid and must not be used.
- Valid report: `codex-scripts/results/f32_storage_20261212_130952/summary.md`.
- Speed gate failed: per-seed fractions of cells at least 5% faster were 59.3%, 63.0%, 66.7%, but 13, 14, 13 seed-cells respectively were >2% slower; 120/162 cells were high variance.
- Max histogram absolute error `1.311924e-5`, max relative error `1.280525e-4`, zero of 810 paired outputs bit-identical.
- No integrated f32 tree path, no full-fit numerical comparison, no production recommendation.

### SIMT-style tiled CPU histogram

The user distinguished a CPU SIMT-style pipeline from a GPU backend and asked to test it. The benchmark-only prototype used Rayon-scheduled row tiles, four logical lane banks per tile, private partial histograms, and an ordered reduction against the actual production pair builder.

- Plan: `codex-scripts/SIMT_CPU_PIPELINE_PLAN.md`
- Report: `codex-scripts/results/simt_histogram_20261212_133233/summary.md`
- 200k population/node 64k and 1M population/node 320k; 32/256 bins; uniform, skewed_90, constant distributions; seeds 101/202/303; 15 reps.
- Median candidate/production ratios by seed:

| Tile rows | Seed 101 | Seed 202 | Seed 303 |
|---:|---:|---:|---:|
| 256 | 4.454 | 4.123 | 4.437 |
| 1,024 | 1.762 | 1.829 | 2.099 |
| 4,096 | 1.314 | 1.157 | 1.246 |

- All 108 candidate seed-cells remained >5% CV after 15 runs; medians were unfavorable. Numeric relative error passed <=1e-9, but outputs were not bit-identical. No tile size passed and no full-fit run was warranted.
- This rejects the tested per-tile allocation design, **not every possible CPU SIMT-style schedule**. A worker-scratch design would be materially different and needs a new plan and gate.

### Thread scaling

Report: `codex-scripts/results/thread_sweep_20261212_113126/summary.md`.

Approximate aggregate profiler-off median fit times on the i3-2100:

| Rows | 1 worker | 2 workers | 4 workers |
|---:|---:|---:|---:|
| 200k | 8.946 s | 5.653 s | 4.391 s |
| 1M | 48.440 s | 30.214 s | 26.597 s |

- 2 and 4 workers beat 1 worker for all measured seeds and row counts.
- At 200k, four workers beat two for all seeds.
- At 1M, 2-vs-4 remains **inconclusive**. A focused 15-run seed-303 extension had 4/2 paired median ratio 0.8482 (4 workers about 15.2% faster), but CV was 11.75% for 2 workers and 20.02% for 4, with large paired spread. Do not set a universal worker default from this host.

### Profiler interpretation

Report: `codex-scripts/results/profile_fit_20261212_000216/summary.md`.

Histogram construction was the largest **accumulated stage counter** in the measured training workload, followed by gather/partition. Parallel counters overlap; they are not additive wall-time shares. No hardware counters were measured. Do not claim this proves cache misses, bandwidth saturation, or instruction bottlenecks.

---

## 9. Inference baseline

Plan: `codex-scripts/INFERENCE_BASELINE_PLAN.md`  
Report: `codex-scripts/results/inference_baseline_20261212_135247/summary.md`

Workload: binary models trained on 200k/1M rows, 12/30 features; 100 trees; depth 6; learning rate 0.1; subsample/colsample 0.8; 32 bins; seeds 101/202/303; four Rayon workers; 15 paired repetitions. Inference input sizes were 10k/100k/200k for 200k fits and 10k/100k/1M for 1M fits. Compilation and training time excluded from inference latency.

Compared APIs:

- Current `predict_proba`
- Existing `predict_proba_chunked`
- Existing `predict_proba_batch` with batch size 8,192

Results:

- `predict_proba` at 1M input rows: median about **2.32s (12 features)** and **2.59s (30 features)**.
- Chunked/current median cell ratio: **1.80–1.87** (chunked slower).
- Batch-8192/current median cell ratio: **1.14–1.16** (batch slower).
- None passed. Outputs were bit-identical, but 63/72 candidate seed-cells remained high variance even after 15 reps.
- Diagnostic stage medians for 1M input rows: 12 features, binning ~0.105s, tree evaluation/update ~2.158s, sigmoid ~0.006s; 30 features, binning ~0.372s, tree evaluation/update ~2.188s, sigmoid ~0.006s.
- The diagnostic replay starts raw scores at zero because model `base_score` is private. Treat as approximate attribution, not an exact API decomposition or wall-time share.

---

## 10. Latest completed task: row-parallel fused inference

The user agreed to prototype a fused inference path in benchmark-only code. Candidate behavior:

1. Call the same fitted histogram builder transform as `predict_proba`.
2. Parallelize rows once with Rayon.
3. For each row, start from `loss_fn.init_score(training_labels)`, loop trees in the same order, accumulate `learning_rate * tree_prediction`, and apply the same sigmoid.
4. This removes one full tree prediction vector per tree and avoids scheduling the full row population once per tree, but changes access order across rows/trees.

Preregistered plan: `codex-scripts/FUSED_INFERENCE_PLAN.md`.

Harness:

- `codex-scripts/benchmark/src/bin/inference_fused.rs`
- `codex-scripts/run-inference-fused.ps1`
- `codex-scripts/analyze-inference-fused.ps1`

Results: `codex-scripts/results/inference_fused_20261213_133539/`.

- Full matrix completed: 1,080 raw records, 540 calls per variant, 36 workload/seed cells × 15 reps × 2 variants.
- All 540 fused candidate outputs were bit-identical to `predict_proba`; max absolute probability difference 0.
- Per-seed median ratios (fused/current) across each seed’s 12 workload cells: **1.033, 1.038, 1.030**.
- Cells >=5% faster: **0/12, 1/12, 2/12**.
- Cells >2% slower: **7/12, 7/12, 8/12**.
- High-variance cells after 15 reps: **3/12, 3/12, 4/12** (10/36 overall).
- Candidate is about 3–4% slower by its per-seed aggregate median and fails the preregistered gate. The noisy cells remain inconclusive; no production change is justified.
- The benchmark build succeeded with a harmless unused-variable warning in the ignored source. Raw CSV was verified complete. This does not affect the measured output.

Detailed per-cell times, ratios, and variance are in `summary.md`, `paired.csv`, `cells.csv`, and `high_variance.csv` inside that results directory.

---

## 11. Recommended next engineering step

The next planned performance experiment is **chunk-parallel inference with contiguous row traversal**. Do not simply keep tuning the failed per-row schedule.

Candidate hypothesis:

- Transform the full input once.
- Rayon-schedule contiguous output row chunks once.
- Each chunk creates/reuses a local raw-score buffer initialized to the exact model base score.
- Within the chunk, loop trees in original tree order and rows in contiguous order, updating the local raw scores, then sigmoid/write results.
- Goal: preserve per-tree contiguous row access while reducing repeated full-population Rayon scheduling and full-sized per-tree prediction allocations.

Before running:

1. Add a benchmark-only plan and decision rule in `codex-scripts/`.
2. Use the same datasets, models, seeds, fit/inference row sizes, four-worker setting, interleaved order and 15 reps.
3. Record every repetition, output bit identity, timing CV and per-seed ratio.
4. Compare against the actual `predict_proba` API, not a synthetic stand-in.
5. If it fails the gate, leave production untouched and report it.

This experiment targets inference only. Do not claim a training benefit. After inference work, training items still open include controlled reruns for noisy ablations, hardware-counter collection, and any genuinely different histogram approach that is preregistered before timing.

---

## 12. Other unresolved engineering risks

- **Metamorphosis validation leakage:** adaptation/rollback needs held-out validation data separate from retraining data.
- **Correctness regressions:** verify coverage for tied-score ROC-AUC/AP, refit vs fresh fit, binary/multiclass calibration, log-loss stability, NaNs/missing values, empty/invalid inputs, repeated fitting, and model-state isolation.
- **Binner audit leftovers:** verify if redundant median sampling/full sort, unnecessary clone, inaccurate comments, dead radix sort, scale-sensitive epsilon dedup, low-bin edge behavior, and strided transform access were actually addressed. Some may be cleanup/performance ideas rather than confirmed bugs.
- **Profiler interpretation:** instrumentation does not substitute for hardware counters.
- **Cross-host generality:** current performance findings are one i3-2100 host; reproduce on a newer machine before making CPU-general claims.
- **f32:** no production recommendation; any future real f32 training path requires split/prediction/log-loss/calibration/ROC-AUC/PR-AUC checks against f64.

---

## 13. Local working copy safety

Last observed `jj status` had the following modified tracked files:

- `Cargo.toml`
- `RELEASE_NOTES.md`
- `benches/benchmark.rs`
- `src/core/constants.rs`
- `src/data/histogram_builder.rs`
- `src/data/optimized_data.rs`
- `src/kernels/entropy_table.rs`
- `src/lib.rs`
- `src/metrics/metrics.rs`
- `src/models/model.rs`
- `src/models/multiclass.rs`
- `src/models/partitioned_classifier.rs`
- `src/models/regression.rs`
- `src/models/tree.rs`
- `src/runtime/profiler.rs`
- `src/training/auto_params.rs`

These changes predated the latest inference experiments; treat them as user-owned and preserve them. `RELEASE_NOTES.md` already had substantial earlier edits, and additional benchmark findings were appended per the user’s instruction. Do not reset the working copy.

The scripts and benchmark outputs under `codex-scripts/` are ignored by git (confirmed with `git check-ignore`). The latest observed parent was `loplxnuk 1561cb2d` on the local `codex/histogram-investigation` bookmark. No commit or push was made in the latest work. Always re-check `jj status` before new edits.

---

## 14. Historical conversation topics to retain

- The user requested a full audit after seeing a very long DeepSeek audit; they later pasted its report and Claude’s binner review. Be careful to verify findings, not accept AI audit text as authoritative.
- The user asked about LightGBM/XGBoost/CatBoost approaches and SIMD. Past discussion covered cache/access layout, scatter/gather, SIMD limits of the i3-2100, scalar vs AVX experiments, banked histograms, and the need for actual paired tests.
- They proposed an intentionally speculative ZIP-style idea of compressing repeated histogram updates before expanding; this was brainstorming only and was not implemented.
- They asked whether to use a stronger cloud VPS; hardware recommendations were discussed, but this handoff contains only the current host and prior Zen 3 benchmark context. Do not fabricate a chosen VPS platform/configuration.
- They asked about a blank-message scrollback UI problem; a browser/UI workaround helped. This is unrelated to current engineering.
- They thanked the assistant for a more natural tone and later emphasized they like verbose, orderly engineering updates.
- They asked to reorganize `src/` so files live in folders named by responsibility, then specifically corrected that scalar and future SIMD/AVX kernels belong in `src/kernels/`. A prior local commit description indicates the scalar/AVX histogram kernel split exists. Don’t repeat or undo that refactor without inspecting the current tree.

---

## 15. Suggested first message when resuming in the new account

> Continue PKBoost/DRB from this handoff. First inspect `jj status` and read the fused inference plan/report. Preserve all existing modifications. Then work on the benchmark-only chunk-parallel inference hypothesis: preregister the plan and gate in ignored `codex-scripts/`, compare against the real `predict_proba` API with the same models/seeds/inputs, and report measurements before proposing production changes. Keep me updated with clear, verbose progress. Do not commit or push.
