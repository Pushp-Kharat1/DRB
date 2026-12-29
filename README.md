<div align="center">

# DRB

### Drift-Resilient Booster

**(Formerly PKBoost)**

A Rust-native gradient boosting project for imbalanced data and changing distributions.

[![Rust](https://img.shields.io/badge/Rust-1.70%2B-black?style=for-the-badge)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge)](https://pypi.org/project/pkboost/)
[![PyPI](https://img.shields.io/pypi/v/pkboost?style=for-the-badge)](https://pypi.org/project/pkboost/)
[![Downloads](https://img.shields.io/pepy/dt/pkboost?style=for-the-badge)](https://pepy.tech/project/pkboost)
[![License](https://img.shields.io/badge/License-GPLv3%20OR%20Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17568991.svg)](https://doi.org/10.5281/zenodo.17568991)

</div>

## What DRB is

DRB combines histogram-based gradient boosting with Shannon entropy guidance, class-imbalance tools, and experimental components for detecting and responding to changing data. The project includes binary classification, one-vs-rest multiclass classification, and regression.

The name has changed from **PKBoost** to **DRB (Drift-Resilient Booster)**. Existing Rust crate names, Python imports, and public class names still use `pkboost` or `PKBoost` so current users can continue using their code. The PyPI and download badges above refer to that legacy distribution.

## Launch and benchmarks

**Invited beta planned for January 2027.** The beta is planned under the `drb-rs` Python package name, with updated training, inference, memory, and model-quality benchmarks alongside it.

The stable release is subject to correctness and compatibility checks. Historical experiments remain in the repository documentation; they are not presented here as current DRB results.

## Capabilities

| Area | Current implementation |
| --- | --- |
| Binary classification | Histogram-based boosting, class weighting, and ROC-AUC/PR-AUC metrics |
| Multiclass classification | One-vs-rest models |
| Regression | Gradient boosting with multiple loss options |
| Missing numeric values | Median imputation during binning |
| Drift response | Experimental monitoring and adaptive retraining |
| Parallel execution | Rayon-based training paths |

DRB's drift adaptation is still under validation. See the [release notes](RELEASE_NOTES.md) for the current engineering status.

## Get started

The existing package remains available while the new name is prepared:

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

The Rust crate is still named `pkboost`; see the [Rust API documentation](https://docs.rs/pkboost) and the [Python package guide](docs/PYTHON_BINDINGS.md). The example uses the existing class names intentionally.

## Documentation

- [Python package guide](docs/PYTHON_BINDINGS.md)
- [Multiclass guide](docs/MULTICLASS.md)
- [Rust API documentation](https://docs.rs/pkboost)
- [Release notes](RELEASE_NOTES.md)

Historical PKBoost material: [feature catalog](docs/FEATURES.md), [benchmark reproduction guide](docs/BENCHMARK_REPRODUCTION.md), and [drift benchmark report](docs/DRIFT_BENCHMARK_REPORT.md). Current DRB comparisons will accompany the beta package.

## Contributing and license

Contributions are welcome through [issues and pull requests](https://github.com/Pushp-Kharat1/PkBoost). See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change.

If you are using AI agents to contribute to DRB, please use [AGENTS.md](AGENTS.md) as a mandatory verification layer throughout implementation, testing, and pre-submission review. Contributors remain responsible for the correctness and integrity of all AI-assisted changes.

The repository includes [Apache 2.0](LICENSE) and [GPLv3](LICENSE-GPL) license texts. Check the license terms applicable to the package you use.

## Citation

The existing [DOI record](https://doi.org/10.5281/zenodo.17568991) was published under the PKBoost name. Please use the citation provided by that record when referring to that version.
