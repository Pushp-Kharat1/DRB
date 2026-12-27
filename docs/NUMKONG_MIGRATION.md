# NumKong Migration

DRB switched the partitioned classifier's squared Euclidean distance calculation to NumKong 7.8.7 in [PR #29](https://github.com/Pushp-Kharat1/DRB/pull/29). On the tested CPU, NumKong matched the scalar reference in every fixture. **Rows near partition boundaries or at extreme magnitudes can now reach a different specialist.**

## What changed

[Partition assignment](https://github.com/Pushp-Kharat1/DRB/blob/9effc33/src/models/partitioned_classifier.rs#L125-L155) still converts samples and centroids to `f32`, treats a missing distance as infinity and selects a centroid only when its distance is strictly smaller. The first centroid still wins an exact tie. NumKong returns an `f64` distance directly. Histogram construction, split gain and drift adaptation were unchanged by this migration.

## Numerical compatibility

The comparison used [2824bfb](https://github.com/Pushp-Kharat1/DRB/commit/2824bfb) with SimSIMD 6.5.5 and [9effc33](https://github.com/Pushp-Kharat1/DRB/commit/9effc33) with NumKong 7.8.7, each with its own lockfile. The same [fixtures](https://github.com/Pushp-Kharat1/DRB/blob/9effc33/src/models/partitioned_classifier_parity_tests.rs) ran on both revisions with the backend import and capability reporting adapted for SimSIMD.

The scalar reference promoted the same `f32` inputs to `f64` before subtraction and accumulation. Distance checks allowed a relative tolerance of `5e-6` plus an absolute tolerance of `1e-35` for ordinary inputs. Extreme cases used zero absolute tolerance. Assignment checks required exact agreement.

| Checks matching the scalar reference | SimSIMD | NumKong |
| --- | ---: | ---: |
| Squared distances | 128/156 | 156/156 |
| Partition assignments | 32/72 | 72/72 |

All ordinary assignment cases agreed. The 40 changes comprised 14 overflow cases, 14 underflow cases and 12 near-ties. These deliberately constructed cases do not estimate how frequently routing changes in production.

For example, in `near_tie_7`, SimSIMD returned distances of 7 and 7, so centroid 0 won. NumKong returned 7.000000238418593 and 7, so centroid 1 won, matching the scalar reference. The difference comes from rounding before the comparison.

## Training, prediction and adaptation

The fixture used disjoint training, validation, initial evaluation, drift observation, adaptation and final evaluation splits with seeds 1001 through 1006. Partition initialization used seed 20261222.

All 128 training assignments and both sets of 40 evaluation assignments matched across revisions. Separately trained specialist controls with seeds 54321 and 54322 produced identical probabilities across revisions. These controls trained fresh specialists and did not exercise the public adaptation method.

| Public model accuracy over six paired runs | SimSIMD | NumKong |
| --- | ---: | ---: |
| Before adaptation | 97.5% in every run | 97.5% in every run |
| After adaptation, in run order | 100%, 100%, 100%, 90%, 100%, 100% | 100%, 100%, 100%, 87.5%, 97.5%, 100% |

The partition seed did not make public specialist adaptation reproducible on either revision. With only 40 evaluation rows, one changed classification moves accuracy by 2.5 percentage points. These runs cannot establish a backend effect on adaptation quality.

## Hardware and timing

Windows x86-64 MSVC, Intel Core i3-2100 (Sandy Bridge), Rust 1.95.0, Python 3.12.10 and Maturin 1.16.0. The CPU supports AVX but lacks AVX2, FMA and AVX-512. NumKong reported dynamic dispatch with scalar-only capabilities. The SimSIMD dispatch path was not recorded. Ivy Bridge, AVX2 and AVX-512 remain unverified in this comparison.

Six pairs ran with two Rayon threads and alternating execution order. Times include debug test process startup, fixture creation, training, prediction and adaptation.

| Seconds | Minimum | Median | Maximum | Sample SD |
| --- | ---: | ---: | ---: | ---: |
| SimSIMD revision | 0.08053 | 0.09074 | 0.13705 | 0.02459 |
| NumKong revision | 0.08988 | 0.10001 | 0.12361 | 0.01377 |

The NumKong revision had a 10.2% higher median for this debug workload. Other dependencies also changed between revisions. Isolated release builds on additional CPUs are needed to attribute performance differences to the distance kernels.

## Validation and release status at 9effc33

- The locked Windows build and all 43 Rust library tests passed. The explicit scalar dispatch check passed.
- A clean CPython 3.12 environment passed the Windows debug wheel fit and prediction smoke test and 15 serialization tests.
- [Baseline CI](https://github.com/Pushp-Kharat1/DRB/actions/runs/50988021276) and [migration CI](https://github.com/Pushp-Kharat1/DRB/actions/runs/51023683132) passed. Migration CI included the Linux wheel and Python 3.8 through 3.12 compatibility checks.
- The separate [dependency security run](https://github.com/Pushp-Kharat1/DRB/actions/runs/51023683022) failed on PyO3 0.27.2 (RUSTSEC-2026-0176 and RUSTSEC-2026-0177). It also warned about rand 0.8.5 and orx-split-vec 3.22.0. All three package versions were already present in the reference lockfile. No independent local RustSec audit was run.

The security findings remain release blockers. PyO3 and the Rust numpy crate at 0.29.0 require Rust 1.83, above DRB's historical 1.70 declaration. The current locked Linux x86_64 candidate uses Rust 1.85.0 as its supported floor; this does not qualify a future dependency migration.
