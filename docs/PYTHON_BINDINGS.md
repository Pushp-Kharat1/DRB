# DRB Python bindings and installation (formerly PKBoost)

The reviewed branch retains native `pkboost` and wrapper `pkboost_sklearn` imports. Do not assume the existing PyPI package contains unreleased repairs. Invited beta expected **14 January 2027** and stable release targeted **20 February 2027**, both conditional; the planned new distribution name `drb-rs` is not yet an installation instruction.

## Installation

Current published package (legacy name):

```bash
python -m pip install "pkboost[sklearn]"
```

To evaluate this source snapshot, use a fresh Linux x86_64 CPython 3.12.16 environment. The reviewed reference used Rust 1.101.0 and verified the 1.85.0 dependency floor separately; NumPy 2.3.5 and scikit-learn 1.8.0. Other platform/ABI/interpreter combinations are not qualified by those checks.

From the source checkout, with the pinned Rust toolchain installed:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==2.3.5" "scipy==1.17.0" "scikit-learn==1.8.0" "maturin>=1.16.0,<2"
rustc --version
cargo --version
maturin build --release --locked --interpreter .venv/bin/python --out dist
# Substitute the exact generated wheel path; preserve its SHA-256 before installing.
python -m pip install --no-deps dist/pkboost-2.2.0-cp312-cp312-linux_x86_64.whl
python -m pip check
python -c "import pkboost, pkboost_sklearn; pkboost_sklearn.show_versions()"
```

The exact wheel basename can vary with build platform/tag settings; inspect the output rather than renaming a wheel. Verify the interpreter, wheel hash, import path and installed extension hash. This procedure is not proof of a manylinux or cross-platform release. Do not install historical artifacts over the candidate environment.

## Static binary classification

Use separate training, validation and held-out evaluation data; the evaluation set must not determine training/checkpoint selection.

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score
from pkboost_sklearn import PKBoostClassifier

X, y = make_classification(n_samples=2000, n_features=12,
                           weights=[0.9, 0.1], random_state=42)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=43)
model = PKBoostClassifier(n_estimators=30, random_state=42)
model.fit(X_train, y_train, eval_set=(X_val, y_val))
p = model.predict_proba(X_test)[:, 1]
print("AP", average_precision_score(y_test, p))
print("ROC-AUC", roc_auc_score(y_test, p))
```

Average precision is not generally identical to trapezoidal area under the precision-recall curve. Report the metric implementation explicitly.

### API surfaces

- `pkboost_sklearn.PKBoostClassifier` is the recommended sklearn-style ordinary binary API. It accepts two class labels and maps them to native 0/1. `predict_proba` returns columns in `classes_` order; `decision_function` uses positive probability minus 0.5, not raw unbounded logits. `score` is accuracy and supports scoring weights; `fit(sample_weight=...)` rejects non-None weights. `scale_pos_weight` is a distinct supported class weighting parameter. `random_state` is forwarded to native seed; auto configuration may change other parameters.
- `pkboost.PKBoostClassifier` is the native extension class. Fit uses native 0/1 numeric targets, accepts manual constructor parameters including `random_seed`, or `auto()` followed by `set_random_seed(seed)`. It returns a one-dimensional positive-class probability array. Native `fit(X,y,x_val=None,y_val=None,verbose=False)` requires both validation arrays together.
- `pkboost_sklearn.PKBoostRegressor` uses the native automatic regression configuration. It exposes R² scoring with optional scoring weights. Fitting weights and explicit non-None `random_state` are currently unsupported and rejected. Native Rust supports explicit loss selection; do not assume those options are exposed by the Python wrapper.
- `pkboost_sklearn.PKBoostMultiClass` maps labels to a native one-vs-rest classifier with probability normalization. Native multiclass and partitioned lifecycle are not broadly qualified; this is an experimental API surface, not a blanket multiclass compatibility claim.

Dense 2-D numeric inputs, matching 1-D targets, finite ordinary values and identical feature counts at prediction are the conservative supported use. Wrapper validation does not support sparse matrices or arbitrary nonfinite values. The native input bridge borrows suitable contiguous float64 arrays during a call; noncontiguous arrays and other dtypes may require conversion/copy. This is not an end-to-end zero-copy memory claim.

## Persistence

For ordinary binary classifiers, native JSON/bytes/file serialization and wrapper pickle are available. Use only trusted models; pickle is not a safe interchange format for untrusted input. The sklearn wrapper's `save_model(path)` writes a native model, not all wrapper metadata. When restoring with `PKBoostClassifier.load_model(path, classes=original_classes)`, provide the original labels if they were not 0 and 1 (and any needed constructor parameters). Retain original historical bytes and test restored predictions; incompatible historical null numeric records are explicitly unsupported. Do not assume arbitrary regression, multiclass or legacy formats can be restored by this binary API.

## Monitoring only

`pkboost.PKBoostAdaptive` and `pkboost_sklearn.PKBoostAdaptiveClassifier` allow initial fitting and labeled batch monitoring using their respective APIs. The wrapper exposes `get_status()`. The legacy monitor does not auto-retrain or publish a candidate; the incumbent remains unchanged when adaptation would otherwise trigger. Separate native prospective lifecycle experiments are non-promoting, not a production streaming Python API. Do not use monitored labels as independent evidence for automatic publication.
