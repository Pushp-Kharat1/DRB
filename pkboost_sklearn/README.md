# DRB Scikit-learn Wrappers (Formerly PKBoost)

Scikit-learn compatible wrappers for DRB models. The current import path and class names retain `pkboost` for compatibility.

## Installation

```bash
python -m pip install "pkboost[sklearn]"
```

## Usage

### Binary Classification

```python
from pkboost_sklearn import PKBoostClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.datasets import make_classification

# Generate data
X, y = make_classification(n_samples=1000, weights=[0.95, 0.05], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Basic usage
model = PKBoostClassifier(auto=True)
model.fit(X_train, y_train, verbose=True)
y_pred = model.predict(X_test)
print(f"Accuracy: {model.score(X_test, y_test):.4f}")

# With GridSearchCV
param_grid = {
    'n_estimators': [500, 1000],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [4, 6, 8]
}
grid = GridSearchCV(PKBoostClassifier(auto=False), param_grid, cv=3, scoring='roc_auc')
grid.fit(X_train, y_train)
print(f"Best params: {grid.best_params_}")
```

### Regression

```python
from pkboost_sklearn import PKBoostRegressor
from sklearn.datasets import make_regression

X, y = make_regression(n_samples=1000, n_features=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = PKBoostRegressor(auto=True)
model.fit(X_train, y_train)
print(f"R² Score: {model.score(X_test, y_test):.4f}")
```

### Multi-Class Classification

```python
from pkboost_sklearn import PKBoostMultiClass
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = PKBoostMultiClass(n_classes=3)
model.fit(X_train, y_train)
print(f"Accuracy: {model.score(X_test, y_test):.4f}")
```

### Pipeline Integration

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from pkboost_sklearn import PKBoostClassifier

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', PKBoostClassifier(auto=True))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
```

## API Compatibility

Static wrappers provide these scikit-learn-style interfaces:

- `fit(X, y, eval_set=None)` - Train the model
- `predict(X)` - Make predictions
- `predict_proba(X)` - Get probability estimates (classifiers only)
- `score(X, y)` - Evaluate model performance
- `get_params()` / `set_params()` - Get/set hyperparameters

Compatible with:
- `GridSearchCV` / `RandomizedSearchCV`
- `cross_val_score` / `cross_validate`
- `Pipeline`
- Ordinary classification ROC-AUC and regression R² scoring

Compatibility is limited to the versions and estimator contracts actually tested. Per-row fit weights are not exposed by the native interfaces, and the regression seed is not exposed. Both native regression constructor forms auto-configure; the legacy auto/auto_tune flag does not select a manual implementation. Binary decision_function returns centered probability (predict_proba(X)[:, 1] - 0.5). Adaptive observation and autonomous promotion remain experimental and require independent review; ordinary initial fitting and static predictions do not qualify those paths.

## Differences from Direct API

**Direct API** (from `pkboost` package):
- More control over validation sets
- Access to internal methods like `get_feature_importance()`
- Adaptive models with drift detection

**Sklearn Wrappers** (from `pkboost_sklearn` package):
- Standard sklearn interface
- Works with sklearn tools out of the box
- Simpler for most use cases

## Serialization

The primary binary classifier supports native JSON save/load and standard Python pickling. Other wrappers do not yet have a qualified native persistence contract.

### Save and Load

```python
# Save model to JSON
model.save_model('model.json')

# Load model (specify original classes if not [0, 1])
from pkboost_sklearn import PKBoostClassifier
loaded = PKBoostClassifier.load_model('model.json', classes=['cat', 'dog'])
```

### Pickle Support

The primary binary classifier supports Python's `pickle` and `joblib` with its native byte serialization. Cross-version migration requires review and the exact originating artifact; native JSON contains the classifier model, not original wrapper label metadata.

```python
import pickle

# Pickle
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Unpickle
with open('model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)
```

## License

The wrapper follows the repository's current license terms. See [LICENSE](../LICENSE), [LICENSE-GPL](../LICENSE-GPL), and [Cargo.toml](../Cargo.toml); the repository does not declare an MIT license.


Importing this package does not make an online update check. Preserve the exact installed private or released artifact; no legacy package replacement is recommended automatically.
