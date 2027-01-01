<div align="center">

# DRB

### Drift-Resilient Booster

**(Formerly PKBoost)**

A Rust-native gradient boosting project for tabular data. The restricted diagnostic supports binary classification and explicit MSE regression; drift research remains experimental.

[![Rust](https://img.shields.io/badge/Rust%20minimum-1.85.0-black?style=for-the-badge)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0%20OR%20GPL--3.0--or--later-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17568991.svg)](https://doi.org/10.5281/zenodo.17568991)

</div>

## What DRB is

DRB combines histogram-based gradient boosting with Shannon entropy guidance. The current restricted Python wheels expose binary classification and explicit MSE regression with unit training weights and 32 bins. Historical multiclass, broader objective and adaptation implementations remain research or legacy source, not supported interfaces in this diagnostic.

The Python source and diagnostic distribution use `drb-rs`. Import `drb_rs` for native estimators or `drb_rs.sklearn` for scikit-learn adapters. The existing Rust crate identifier remains `pkboost` for downstream compatibility.

## Launch and benchmarks

**Expected invited beta: 14 January 2027. Target stable release: 20 February 2027.** Both dates are conditional on verification and release approval; neither is a release announcement. The planned distribution name is `drb-rs`; package-name migration is not yet a completed publication.

The development source on main is under scrutiny and is not a qualified release. Historical experiments are not current performance claims. Fresh comparisons must identify the exact candidate artifact, workload, hardware, seed and evaluation protocol.

## Restricted diagnostic

This build supports binary classification and explicit MSE regression with unit training weights and 32 bins. Multiclass, automatic configuration and adaptive training remain outside this profile. No external release or distribution of diagnostic wheels is approved.

## Get started

Use the [local build instructions](docs/PYTHON_BINDINGS.md) in an isolated environment. This example uses the sklearn extra.

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from drb_rs.sklearn import DRBClassifier

X, y = make_classification(
    n_samples=2_000,
    n_features=20,
    weights=[0.9, 0.1],
    random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = DRBClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
positive_class_probabilities = model.predict_proba(X_test)[:, 1]
```

For a source build of the reviewed branch, follow the [installation guide](docs/PYTHON_BINDINGS.md); do not assume the current PyPI wheel contains unreleased repairs.

The Rust crate is still named `pkboost`; see the [Rust API documentation](https://docs.rs/pkboost) and the [Python package guide](docs/PYTHON_BINDINGS.md).

## Documentation

- [Architecture and engineering scope](docs/ARCHITECTURE.md)
- [Python package guide and installation](docs/PYTHON_BINDINGS.md)
- [Historical multiclass design (deferred)](docs/MULTICLASS.md)
- [Rust API documentation](https://docs.rs/pkboost)
- [Release notes](RELEASE_NOTES.md)
- [Benchmark methodology and execution](benchmarks/README.md)

[Historical PKBoost material](docs/HISTORICAL.md) is preserved at the immutable public base revision, including prior unfavorable findings. It is not a performance or qualification statement about the pre-beta candidate.

## Contributing and license

Contributions are welcome through [issues and pull requests](https://github.com/PushpKharat/DRB). See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change.

If you are using AI agents to contribute to DRB, please use [AGENTS.md](AGENTS.md) as a mandatory verification layer throughout implementation, testing, and pre-submission review. Contributors remain responsible for the correctness and integrity of all AI-assisted changes.

The repository includes [Apache 2.0](LICENSE) and [GPLv3](LICENSE-GPL) license texts. The intended project expression is `Apache-2.0 OR GPL-3.0-or-later`. See [NOTICE](NOTICE) for provenance limits. Check the license terms applicable to the package you use.

## Citation

The existing [DOI record](https://doi.org/10.5281/zenodo.17568991) was published under the PKBoost name. Please use the citation provided by that record when referring to that version.
