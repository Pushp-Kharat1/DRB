"""Run on a clean installed restricted wheel, with trusted local fixtures."""
import json
import pickle
import tempfile
from pathlib import Path
import numpy as np
from pkboost_sklearn import PKBoostClassifier as C, PKBoostRegressor as R

x = np.arange(40.)[:, None]
y = (x[:, 0] >= 20).astype(float)
cfg = dict(max_depth=1, min_samples_split=2, min_child_weight=.001, gamma=0.,
           colsample_bytree=1., random_state=0, subsample=1., reg_lambda=0.)


def check(m, X, edits):
    a = m._model
    original = m.__getstate__()
    data = a.to_bytes()
    prediction = m.predict(X)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(X), prediction)
    assert type(a).from_bytes(data).to_bytes() == data
    for key, value in edits.items():
        b = json.dumps(dict(json.loads(data), **{key: value})).encode()
        state = (1, original[1], b, original[3])
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "native")
            Path(path).write_bytes(b)
            other = str(Path(folder) / "wrapper")
            m.save_model(other)
            document = json.loads(Path(other).read_bytes())
            document[2] = b.decode()
            Path(other).write_text(json.dumps(document))
            for f in (lambda: a.from_json(b.decode()), lambda: a.from_bytes(b),
                      lambda: a.load(path), lambda: a.restore(b),
                      lambda: m.__setstate__(state), lambda: type(m).load_model(other),
                      lambda: m.__setstate__(pickle.loads(pickle.dumps(state)))):
                try:
                    f()
                except ValueError:
                    pass
                else:
                    raise AssertionError(key)
                assert m._model.to_bytes() == data
                assert pickle.dumps(m.__getstate__()) == pickle.dumps(original)
                np.testing.assert_array_equal(m.predict(X), prediction)
        print(type(m).__name__, key, "seven atomic rejections")


m = C(**dict(cfg, n_estimators=12, learning_rate=.5, subsample=.06, reg_lambda=.1)).fit(x, y)
d = json.loads(m._model.to_json())
assert d["stop"] == "EmptySample" and d["completed"] == 2
check(m, x, {"stop": "InsufficientCurvature", "base": 100.})
rng = np.random.default_rng(14)
xx = rng.normal(size=(96, 3))
z = rng.normal(size=(48, 3))
m = C(**dict(cfg, n_estimators=260, max_depth=2, learning_rate=.001,
             reg_lambda=.1, random_state=42)).fit(
    xx, (xx[:, 0] + xx[:, 1] > 0).astype(float), eval_set=(z, rng.integers(0, 2, len(z))))
assert m.n_trees_ == 260
for bad in (0., 1e-7, 1e-5):
    check(m, xx, {"best_score": bad})

# Both labels present. A low AP at the first checkpoint is legitimate.
labels = np.zeros(110000)
labels[-1] = 1.
m = C(n_estimators=1, **cfg).fit(x, y, eval_set=(np.zeros((len(labels), 1)), labels))
score = json.loads(m._model.to_json())["best_score"]
assert 0. < score < 1e-5
print("valid first AP", score)
check(m, x, {"best_score": 0.})
m = R(n_estimators=1, objective="mse", learning_rate=1., **cfg).fit(x, y, eval_set=(x, y))
# For 40 ordered unique inputs, rank 19 is not a 32-bin edge.
# The chosen cut leaves 19 zeros and a group of 20 ones plus one zero.
d = json.loads(m._model.to_json())
assert 19. not in d["histogram"]["bin_edges"][0]
np.testing.assert_allclose(d["best_score"], np.sqrt(1. / 42.), rtol=1e-14, atol=0.)
np.testing.assert_allclose(m.predict(x), np.r_[np.zeros(19), np.full(21, 20./21.)], rtol=1e-14, atol=0.)
print("quantized reference RMSE", d["best_score"])
two_bins = y[:, None].copy()
m = R(n_estimators=1, objective="mse", learning_rate=1., **cfg).fit(
    two_bins, y, eval_set=(two_bins, y))
np.testing.assert_array_equal(m.predict(two_bins), y)
assert json.loads(m._model.to_json())["best_score"] == 0.
print("valid perfect RMSE")
check(m, two_bins, {"best_score": -1., "stop": "InsufficientCurvature"})

# A fitted constant binary intercept has no zero-gradient terminal state.
m = C(n_estimators=3, **cfg).fit(np.zeros_like(x), y)
assert m.n_trees_ == 0
check(m, x, {"stop": "Stationary"})
# Missing curvature requires actual saturation even when lambda is zero.
m = C(n_estimators=3, **cfg).fit(x, y)
d = json.loads(m._model.to_json())
d["config"]["n_estimators"] += 1
d["stop"] = "InsufficientCurvature"
try:
    m._model.from_json(json.dumps(d))
except ValueError:
    print("unsaturated terminal edit rejected")
else:
    raise AssertionError()
