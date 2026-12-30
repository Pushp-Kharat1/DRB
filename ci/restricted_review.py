"""Installed artifact replay of independent BRP-002 findings."""
import itertools, json, pickle, tempfile
from fractions import Fraction
from pathlib import Path
import numpy as np
import pkboost as p
from pkboost_sklearn import PKBoostClassifier as S
from sklearn.base import clone

def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")

x = np.arange(40.)[:, None]
y = (x[:, 0] > 19).astype(float)
cfg = dict(n_estimators=1, max_depth=1, min_samples_split=2,
           min_child_weight=.001, reg_lambda=0., gamma=0., learning_rate=1.,
           subsample=1., colsample_bytree=1., random_seed=42)
C = p.PKBoostClassifier
m = C(**cfg)
m.fit(x, y)
before = m.to_bytes()
a = S(n_estimators=3, random_state=3).fit(x, y)
pred = a.predict(x)
a.set_params(n_estimators=5)
b = pickle.loads(pickle.dumps(a))
assert clone(b).n_estimators == 5 and not hasattr(clone(b), "_model")
assert json.loads(b._model.to_json())["config"]["n_estimators"] == 3
np.testing.assert_array_equal(b.predict(x), pred)
state = a.__getstate__()
with tempfile.TemporaryDirectory() as d:
    path = str(Path(d)/"model")
    b.save_model(path)
    assert S.load_model(path).n_estimators == 5
    for key in ("stop", "cut"):
        v = json.loads(before)
        if key == "stop":
            v[key] = "Stationary"
        else:
            v["trees"][0]["split_thresholds"][0] = v["histogram"]["n_bins_per_feature"][0]-1
        data = json.dumps(v).encode()
        Path(path).write_bytes(data)
        for f in (lambda:C.from_json(data.decode()), lambda:C.from_bytes(data),
                  lambda:C.load(path), lambda:m.restore(data),
                  lambda:a.__setstate__((1, state[1], data, state[3]))):
            reject(f)
            assert before == m.to_bytes() and state[2] == a.__getstate__()[2]
            np.testing.assert_array_equal(pred, a.predict(x))
reject(lambda:C(**dict(cfg, subsample=1e-100)).fit(x, y))
print("restore, pending, empty passed")
for values in set(itertools.permutations([1e16, 1., -1e16])):
    r = p.PKBoostRegressor(objective="mse", **cfg)
    r.fit(np.zeros((3,1)), np.array(values))
    assert json.loads(r.to_json())["base"] == float(sum(map(Fraction, values))/3)
print("six exact means passed")
