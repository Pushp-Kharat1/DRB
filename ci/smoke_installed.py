"""Small deterministic smoke run for the actual installed wheel (ordinary input)."""
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
import sysconfig
from unittest.mock import patch

import numpy as np
import pkboost

site = Path(sysconfig.get_paths()["purelib"]).resolve()
assert site in Path(pkboost.__file__).resolve().parents
seed = int.from_bytes(hashlib.sha256(b'DRB-P7-v6|BUILD-WHEEL-SMOKE|0').digest()[:8], 'big')
rng = np.random.default_rng(seed)
x = rng.normal(size=(240, 5))
probe = rng.normal(size=(80, 5))
y = (x[:, 0] - .5 * x[:, 1] > .1).astype(np.float64)
labels = np.where(y > 0, 1, -1)

def probs(arr, shape):
    p = np.asarray(arr)
    assert p.shape == shape and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    if p.ndim == 2:
        assert np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    return p

binary = pkboost.PKBoostClassifier(
    n_estimators=8, max_depth=3, min_samples_split=4, random_seed=seed % 2**32,
    scale_pos_weight=1.0, subsample=1.0, colsample_bytree=1.0,
)
binary.fit(x, y)
b = probs(binary.predict_proba(probe), (80,))
restore = pkboost.PKBoostClassifier.from_json(binary.to_json())
assert b.tobytes() == np.asarray(restore.predict_proba(probe)).tobytes()

reg = pkboost.PKBoostRegressor()
reg.fit(x, 2.0 * x[:, 0] + x[:, 1]**2 + .1)
r = np.asarray(reg.predict(probe))
assert r.shape == (80,) and np.isfinite(r).all()

multi = pkboost.PKBoostMultiClass(3)
multi.fit(x, np.digitize(x[:, 0], [-.4, .4]).astype(np.float64))
probs(multi.predict_proba(probe), (80, 3))

with patch("urllib.request.urlopen", side_effect=OSError("offline smoke")) as lookup:
    import pkboost_sklearn
    from pkboost_sklearn import PKBoostClassifier
    assert lookup.call_count == 0, "unexpected package import-time network attempt"
assert site in Path(pkboost_sklearn.__file__).resolve().parents
wrapper = PKBoostClassifier(n_estimators=8, max_depth=3, min_samples_split=4,
                             random_state=seed % 2**32)
wrapper.fit(x, labels)
w = probs(wrapper.predict_proba(probe), (80, 2))
assert set(wrapper.predict(probe).tolist()) <= {-1, 1}
assert wrapper.classes_.tolist() == [-1, 1]
print(json.dumps({
    "python": sys.version, "numpy": np.__version__,
    "sklearn": importlib.metadata.version("scikit-learn"),
    "binary_prediction_sha256": hashlib.sha256(b.tobytes()).hexdigest(),
    "regression_prediction_sha256": hashlib.sha256(r.tobytes()).hexdigest(),
    "wrapper_prediction_sha256": hashlib.sha256(w.tobytes()).hexdigest(),
    "binary_roundtrip_exact": True, "ordinary_smoke": "pass",
}, indent=2))
