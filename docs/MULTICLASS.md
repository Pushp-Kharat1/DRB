# Multiclass classification in DRB

The reviewed implementation exposes native `MultiClassPKBoost` (Rust), `pkboost.PKBoostMultiClass` (native Python), and `pkboost_sklearn.PKBoostMultiClass` (wrapper). This is a one-vs-rest surface; broader multiclass and specialist lifecycle correctness/qualification remain under scrutiny. Do not infer production support or a speedup from historical examples.

Rust takes ndarray views, with contiguous numeric class-index labels in the range 0 through n_classes−1. Each binary classifier is auto-configured, training with Rayon. At inference, the implementation collects each positive-class probability, divides by the positive finite row sum, and takes the argmax for the class index. This is probability normalization, **not softmax of logits**. The multiclass fit path owns a copy of the training matrix and validation copies may be created; do not assume zero-copy or constant memory.

```rust
use pkboost::MultiClassPKBoost;

// x_train, x_test: ndarray Array2<f64>; y_train: Array1<f64>
// Contiguous integer-valued labels 0.0, 1.0, 2.0.
let mut model = MultiClassPKBoost::new(3);
model.fit(x_train.view(), y_train.view(), None, false)?;
let probabilities = model.predict_proba(x_test.view())?; // Array2<f64>
let predictions = model.predict(x_test.view())?; // Array1<usize>
```

The sklearn wrapper maps observed distinct labels to native indices and returns predictions in the original label domain. Example (ordinary exploratory call, not a benchmark or qualification):

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from pkboost_sklearn import PKBoostMultiClass

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
model = PKBoostMultiClass(n_classes=3)
model.fit(X_train, y_train)
probs = model.predict_proba(X_test)
labels = model.predict(X_test)
```

The optional validation data must have consistent feature count and class labels and be distinct from held-out evaluation. Do not assume automatic specialist refitting, label-domain expansion, arbitrary multiclass persistence, weighted fitting or an independent qualification from the binary API. See the [Python guide](PYTHON_BINDINGS.md).
