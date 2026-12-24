# DRB Python Bindings (Formerly PKBoost)

The current Python interface retains the `pkboost` package and import names. DRB's drift adaptation remains experimental.

## Installation

```bash
# Current PyPI package
python -m pip install "pkboost[sklearn]"
```

Current DRB benchmark numbers are planned for the beta package launch on **4 January 2027**. Older PKBoost experiments are documented separately.

## Quick Start

### Basic Usage (Static Model)

```python
import numpy as np
from pkboost import PKBoostClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score, average_precision_score

# Generate imbalanced dataset
X, y = make_classification(
    n_samples=20000,
    n_features=20,
    weights=[0.98, 0.02],  # 2% minority class
    random_state=42
)

# Treat generator order as simulated arrival order. For real data, sort by
# event time first and use only labels available at each decision time.
X = np.ascontiguousarray(X, dtype=np.float64)
y = np.ascontiguousarray(y, dtype=np.float64)
X_train, y_train = X[:8000], y[:8000]
X_val, y_val = X[8000:10000], y[8000:10000]
X_stream, y_stream = X[10000:18000], y[10000:18000]
X_test, y_test = X[18000:], y[18000:]

# Auto-tuned model (recommended)
model = PKBoostClassifier.auto()
model.fit(X_train, y_train, x_val=X_val, y_val=y_val, verbose=True)

# Predict
y_pred_proba = model.predict_proba(X_test)
y_pred = model.predict(X_test, threshold=0.5)

# Evaluate
pr_auc = average_precision_score(y_test, y_pred_proba)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"PR-AUC: {pr_auc:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")

# Feature importance
importance = model.get_feature_importance()
print(f"Top features: {importance.argsort()[-5:][::-1]}")
```

### Adaptive Model with Drift Detection

```python
from pkboost import PKBoostAdaptive

# Reuse the four chronological partitions from Basic Usage.
model = PKBoostAdaptive()
model.fit_initial(X_train, y_train, x_val=X_val, y_val=y_val, verbose=True)

# Freeze predictions from the exact initial checkpoint for an offline,
# adaptation-off comparison. No stream or test labels enter this prediction.
frozen = model.predict_proba(X_stream).copy()
online = np.empty_like(frozen)
for start in range(0, len(X_stream), 500):
    batch = slice(start, start + 500)
    online[batch] = model.predict_proba(X_stream[batch])
    # This simulation releases labels immediately after each prediction batch.
    model.observe_batch(X_stream[batch], y_stream[batch])

print("Frozen stream AP", average_precision_score(y_stream, frozen))
print("Online stream AP", average_precision_score(y_stream, online))
print("Accepted updates", model.get_metamorphosis_count())

# Score the untouched final block once. Never pass it to observe_batch.
final_predictions = model.predict_proba(X_test)
print("Final test AP", average_precision_score(y_test, final_predictions))
```

The example simulates an ordered stream and does not guarantee a drift trigger.
After a trigger the incumbent keeps serving predictions until at least 2,000
new labelled observations have arrived and at least 1,000 older rows remain.
The newest 2,000 rows are reserved for paired scoring. Only the older prefix
can train the candidate. A single-class scoring window skips the update.

For delayed feedback, save each prediction with its event ID and release each
label to `observe_batch` only once it becomes available. The buffer follows
labelled arrival order. It cannot infer event times, identify replayed rows or
detect future labels supplied by the caller. Keep final test labels out of all
training, calibration and update decisions.

## API Reference

### PKBoostClassifier

Standard gradient boosting model for static datasets.

**Methods:**

- `PKBoostClassifier.auto()` - Create auto-tuned model
- `PKBoostClassifier(n_estimators=1000, learning_rate=0.05, ...)` - Manual configuration
- `fit(X, y, x_val=None, y_val=None, verbose=False)` - Train model
- `predict_proba(X)` - Predict probabilities
- `predict(X, threshold=0.5)` - Predict classes
- `get_feature_importance()` - Get feature importance scores
- `get_n_trees()` - Get number of trees in ensemble
- `is_fitted` - Check if model is trained

**Parameters:**

- `n_estimators` (int): Number of boosting rounds (default: 1000)
- `learning_rate` (float): Learning rate (default: 0.05)
- `max_depth` (int): Maximum tree depth (default: 6)
- `min_samples_split` (int): Minimum samples to split (default: 20)
- `min_child_weight` (float): Minimum sum of instance weight in child (default: 1.0)
- `reg_lambda` (float): L2 regularization (default: 1.0)
- `gamma` (float): Minimum loss reduction for split (default: 0.0)
- `subsample` (float): Row sampling ratio (default: 0.8)
- `colsample_bytree` (float): Column sampling ratio (default: 0.8)
- `scale_pos_weight` (float): Weight for positive class (default: 1.0)

### PKBoostAdaptive

Adaptive model with real-time drift detection and metamorphosis.

**Methods:**

- `PKBoostAdaptive()` - Create adaptive model
- `fit_initial(X, y, x_val=None, y_val=None, verbose=False)` - Initial training
- `observe_batch(X, y, verbose=False)` - Process streaming batch
- `predict_proba(X)` - Predict probabilities
- `predict(X, threshold=0.5)` - Predict classes
- `get_vulnerability_score()` - Get current vulnerability score
- `get_state()` - Get system state ("Normal", "Alert(n)", "Metamorphosis")
- `get_metamorphosis_count()` - Get number of adaptations triggered
- `is_fitted` - Check if model is trained

**States:**

- `Normal` - Model performing well
- `Alert(n)` - Performance degrading (n consecutive checks)
- `Metamorphosis` - Actively adapting to drift

**Drift Detection:**

The model automatically:
1. Monitors vulnerability scores on streaming data
2. Detects performance degradation
3. Triggers metamorphosis when thresholds exceeded
4. Prunes outdated trees and adds new ones
5. Validates adaptation quality (rollback if degraded)

## Data Requirements

- **Format**: NumPy arrays (2D for features, 1D for labels)
- **Type**: `float64` (use `np.ascontiguousarray(X, dtype=np.float64)`)
- **Labels**: Binary (0.0 or 1.0)
- **Missing values**: Supported (median imputation)
- **Categorical features**: Not supported (encode first)

## Performance Tips

1. **Use auto-tuning**: `PKBoostClassifier.auto()` optimizes for your data
2. **Provide validation set**: Enables early stopping and better tuning
3. **Contiguous arrays**: Always use `np.ascontiguousarray()` for speed
4. **Batch size**: For adaptive model, use batches of 500-2000 samples
5. **Verbose mode**: Set `verbose=True` to monitor training progress

## Examples

See:
- `example.py` - Basic usage with static model
- `example_drift.py` - Adaptive model with drift simulation

## Comparison with XGBoost/LightGBM

**When to use PKBoost:**
- Extreme class imbalance (<5% minority)
- Streaming data with concept drift
- Need automatic hyperparameter tuning
- Prioritize PR-AUC over speed

**When to use XGBoost/LightGBM:**
- Balanced datasets
- Static data (no drift)
- Need fastest training speed
- Multi-class or regression tasks

## Benchmarks

| Dataset | Imbalance | PKBoost PR-AUC | XGBoost PR-AUC | Improvement |
|---------|-----------|----------------|----------------|-------------|
| Credit Card | 0.2% | 87.8% | 74.5% | +17.9% |
| Pima Diabetes | 35% | 98.0% | 68.0% | +44.0% |
| Ionosphere | 36% | 98.0% | 97.2% | +0.8% |

**Drift Resilience (Credit Card):**
- PKBoost: 1.8% degradation under drift
- XGBoost: 31.8% degradation
- LightGBM: 42.5% degradation

## Troubleshooting

**"TypeError: 'ndarray' object cannot be converted"**
```python
# Fix: Use contiguous arrays
X = np.ascontiguousarray(X, dtype=np.float64)
y = np.ascontiguousarray(y, dtype=np.float64)
```

**"Model not fitted"**
```python
# Fix: Call fit() or fit_initial() first
model.fit(X_train, y_train)
```

**Slow training**
```python
# Use smaller validation set for faster early stopping
model.fit(X_train, y_train, x_val=X_val[:1000], y_val=y_val[:1000])
```

## License

The Python bindings follow the repository's current license terms. See [LICENSE](../LICENSE), [LICENSE-GPL](../LICENSE-GPL), and [Cargo.toml](../Cargo.toml); the repository does not declare an MIT license.

## Citation

```bibtex
@software{kharat2025pkboost,
  author = {Kharat, Pushp},
  title = {PKBoost: Shannon-Guided Gradient Boosting for Extreme Imbalance},
  year = {2025},
  url = {https://github.com/Pushp-Kharat1/pkboost}
}
```

## PkBoost has several meanings:
1) Performance-based Knowledge Boosting 
2) Pushp Kharat's booster
3) Pain-in-the-ass Kafkaesque Booster (for those moments when debugging feels like a bureaucratic fever dream, google the meaning, GitHub will ban me if i say it here).
