# DRB Python diagnostic

Build privately from a clean checkout using the locked Rust dependencies, Python 3.12 and Maturin 1.17.3. Use a fresh virtual environment outside the checkout. Only Linux x86-64 has been exercised here.

```bash
maturin build --locked --release --out dist
wheel=$(find dist -name 'drb_rs-*.whl' -print -quit)
python -m pip install "${wheel}[sklearn]"
```

The distribution is `drb-rs`. The sole installed namespace is `drb_rs`. The native layer accepts contiguous float64 matrices. The sklearn layer maps binary class labels and provides two probability columns.

```python
import numpy as np
import drb_rs
from drb_rs.sklearn import DRBClassifier, DRBRegressor

x = np.arange(80., dtype=np.float64)[:, None]
y = (x[:, 0] >= 40).astype(float)
native = drb_rs.DRBClassifier(n_estimators=3, random_seed=7)
native.fit(x, y)
classifier = DRBClassifier(n_estimators=3, random_state=7).fit(x, y)
regressor = DRBRegressor(objective="mse", n_estimators=3).fit(x, y)
assert classifier.predict_proba(x).shape == (80, 2)
assert regressor.predict(x).shape == (80,)
```

## Compatibility

Change the import paths explicitly. For migration, both new public modules expose PKBoostClassifier and PKBoostRegressor as aliases. No package named drb, pkboost or pkboost_sklearn is installed. Keep historical environments for historical APIs.

Use native save/load or wrapper save_model/load_model with the corresponding estimator. Existing restricted native v3 and wrapper v1 validation remains in force. Wrapper JSON preserves values and may widen numeric types. Never unpickle untrusted inputs. Old trusted pickles still resolve their original modules. Export through the original compatible environment and verify the file and predictions before retiring that environment. No automatic pickle redirection or conversion of older schemas is supported.
