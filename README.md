<div align="center">

# DRB

### Drift-Resilient Booster

**(Formerly PKBoost)**

A Rust-native gradient boosting library for tabular data, with classification, regression, and experimental drift monitoring.

[![Rust](https://img.shields.io/badge/Rust%20minimum-1.85.0-black?style=for-the-badge)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-tested%203.12.16-blue?style=for-the-badge)](https://pypi.org/project/pkboost/)
[![PyPI](https://img.shields.io/pypi/v/pkboost?style=for-the-badge)](https://pypi.org/project/pkboost/)
[![Downloads](https://img.shields.io/pepy/dt/pkboost?style=for-the-badge)](https://pepy.tech/project/pkboost)
[![License](https://img.shields.io/badge/License-GPLv3%20OR%20Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17568991.svg)](https://doi.org/10.5281/zenodo.17568991)

</div>

## What DRB is

DRB combines histogram-based gradient boosting with Shannon entropy guidance, class-imbalance tools, and experimental components for detecting and responding to changing data. The project includes binary classification, one-vs-rest multiclass classification, and regression.

The name has changed from **PKBoost** to **DRB (Drift-Resilient Booster)**. Existing Rust crate names, Python imports, and public class names still use `pkboost` or `PKBoost` so current users can continue using their code. The PyPI and download badges above refer to that legacy distribution.

## Launch and benchmarks

**Expected invited beta: 14 January 2027. Target stable release: 20 February 2027.** Both dates are conditional on verification and release approval; neither is a release announcement. The planned distribution name is `drb-rs`; package-name migration is not yet a completed publication.

The pre-beta branch is under scrutiny. Historical experiments are not current performance claims. Fresh comparisons must identify the exact candidate artifact, workload, hardware, seed and evaluation protocol.

## Capabilities

| Area | Current implementation |
| --- | --- |
| Binary classification | Histogram-based boosting, class weighting, and ROC-AUC/PR-AUC metrics |
| Multiclass classification | One-vs-rest models |
| Regression | Gradient boosting with multiple loss options |
| Numeric data | Dense arrays; wrapper validation rejects sparse and nonfinite inputs. See [Python guide](docs/PYTHON_BINDINGS.md). |
| Drift response | Legacy monitor-only; separate prospective evaluation experiment, no automatic candidate promotion |
| Parallel execution | Rayon-based training paths |

Autonomous drift adaptation is not enabled. Physical scalar/AVX2/AVX-512 qualification, expanded Python/OS/architecture compatibility, independent Rust/API review, and statistical/lifecycle review remain outstanding. See the [release notes](RELEASE_NOTES.md) for the current engineering status.

## Get started

The reviewed engineering reference uses Rust 1.85.0 as its supported compiler floor for the locked Linux x86_64 build. The exact locked dependency graph imposes Rust 1.85 or later. Rust 1.101.0 and 1.85.0 were separately tested for that reference. Integration-branch verification is separate; this is not whole-platform qualification. CPython 3.12.16 with NumPy 2.3.5 and scikit-learn 1.8.0 is the verified Python configuration. The package installation eligibility range is not a tested compatibility claim; other interpreters, platforms and architectures require independent qualification.

For the existing published package (not this unreleased branch), use:

```bash
python -m pip install "pkboost[sklearn]"
```

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from pkboost_sklearn import PKBoostClassifier

X, y = make_classification(
    n_samples=2_000,
    n_features=20,
    weights=[0.9, 0.1],
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = PKBoostClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
positive_class_probabilities = model.predict_proba(X_test)[:, 1]
```

For a source build of the reviewed branch, follow the [installation guide](docs/PYTHON_BINDINGS.md); do not assume the current PyPI wheel contains unreleased repairs.

The Rust crate is still named `pkboost`; see the [Rust API documentation](https://docs.rs/pkboost) and the [Python package guide](docs/PYTHON_BINDINGS.md). The example uses the existing class names intentionally.

## Documentation

- [Architecture and engineering scope](docs/ARCHITECTURE.md)
- [Python package guide and installation](docs/PYTHON_BINDINGS.md)
- [Multiclass guide](docs/MULTICLASS.md)
- [Rust API documentation](https://docs.rs/pkboost)
- [Release notes](RELEASE_NOTES.md)
- [Benchmark methodology and execution](benchmarks/README.md)

[Historical PKBoost material](docs/HISTORICAL.md) is preserved at the immutable public base revision, including prior unfavorable findings. It is not a performance or qualification statement about the pre-beta candidate.

## Contributing and license

Contributions are welcome through [issues and pull requests](https://github.com/Pushp-Kharat1/DRB). See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change.

The repository includes [Apache 2.0](LICENSE) and [GPLv3](LICENSE-GPL) license texts. Check the license terms applicable to the package you use.

## Citation

The existing [DOI record](https://doi.org/10.5281/zenodo.17568991) was published under the PKBoost name. Please use the citation provided by that record when referring to that version.
