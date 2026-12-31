"""Installed-wheel checks for necessary conditions on retained v3 costs."""
import json
import math
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pkboost_sklearn import PKBoostClassifier as C, PKBoostRegressor as R


def assert_rejected(model, x, tag, mutate):
    native = model._model
    original = native.to_bytes()
    original_state = pickle.dumps(model.__getstate__())
    pred = model.predict(x)
    d = json.loads(original)
    mutate(d)
    data = json.dumps(d).encode()
    state = (1, model.get_params(deep=False), data, getattr(model, "classes_", None))
    with TemporaryDirectory() as temp:
        path = Path(temp) / "native"
        path.write_bytes(data)
        wrapper = Path(temp) / "wrapper"
        model.save_model(wrapper)
        obj = json.loads(wrapper.read_bytes())
        obj[2] = data.decode()
        wrapper.write_text(json.dumps(obj))
        for f in (lambda: native.from_json(data.decode()), lambda: native.from_bytes(data),
                  lambda: native.load(str(path)), lambda: native.restore(data),
                  lambda: model.__setstate__(state), lambda: type(model).load_model(wrapper),
                  lambda: model.__setstate__(pickle.loads(pickle.dumps(state)))):
            try:
                f()
            except ValueError:
                pass
            else:
                raise AssertionError(tag)
            assert model._model.to_bytes() == original
            assert pickle.dumps(model.__getstate__()) == original_state
            np.testing.assert_array_equal(model.predict(x), pred)
    print(tag, "seven rejections with state preserved")


def controls(model, x):
    data = model._model.to_bytes()
    assert model._model.from_bytes(data).to_bytes() == data
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(x), model.predict(x))
    return json.loads(data)


x = np.arange(40.)[:, None]
y = (x[:, 0] >= 20).astype(float)
cfg = dict(n_estimators=12, learning_rate=.5, subsample=.06, random_state=0,
           max_depth=1, min_samples_split=2, min_child_weight=.001, reg_lambda=.1,
           gamma=0., colsample_bytree=1.)
m = C(**cfg).fit(x, y)
d = controls(m, x)
assert d["base"] == 0 and len(d["steps"]) == 2
for b in (-1e-9, 1e-9, math.log(2.)):
    assert_rejected(m, x, f"base {b}", lambda v: v.update(base=b))
assert_rejected(m, x, "change", lambda v: v["steps"][0].update(change=-1e12))
assert_rejected(m, x, "changed second scale", lambda v: v["steps"][1].update(tolerance=1.))


def excessive(v):
    # Satisfies a local tolerance ratio but exceeds the binary initial budget.
    v["steps"][0].update(change=-1e12, tolerance=64*np.finfo(float).eps*3e12)


assert_rejected(m, x, "coordinated scale and change", excessive)
constant = C(**cfg).fit(np.zeros_like(x), y)
assert not controls(constant, x)["steps"]
assert_rejected(constant, x, "zero-step prior", lambda v: v.update(base=1e-9))
for n, positives in ((101, 50), (4096, 1), (4096, 4095), (10001, 5001)):
    z = np.arange(n, dtype=float)[:, None]
    labels = (z[:, 0] < positives).astype(float)
    model = C(**dict(cfg, subsample=1., learning_rate=.05)).fit(z, labels)
    info = controls(model, z)
    assert abs(info["base"] - math.log(positives/(n-positives))) <= 1e-12
    print("binary", n, positives, len(info["steps"]))

for scale in (.001, 1., 1e40):
    v = R(objective="mse", **dict(cfg, subsample=1., gamma=0. if scale < 1 else .001))
    v.fit(x, scale*y)
    model = controls(v, x)
    assert model["steps"]
    if scale < 1:
        assert model["steps"][0]["tolerance"] == 64*np.finfo(float).eps
    print("MSE", scale, len(model["steps"]))
    assert_rejected(v, x, f"MSE inconsistent drop {scale}",
                    lambda w: w["steps"][0].update(change=-1e120))
