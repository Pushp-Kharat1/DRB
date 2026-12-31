"""Regression for exact class membership through the public estimator."""
import pickle
import tempfile
from pathlib import Path
import numpy as np
from sklearn.base import clone
import pkboost_sklearn as sk

print(sk.__file__)
C = sk.PKBoostClassifier
x = np.arange(80.)[:, None]
j = (x[:, 0] >= 40).astype(int)
kw = dict(n_estimators=2, subsample=1., random_state=1)
cases = [
    ([0, 2**53+1], 'i8', [0., float(2**53)]),
    ([0, 2**63+1], 'u8', [0., float(2**63)]),
    ([-2**53-1, 0], 'i8', [float(-2**53), 0.]),
    ([0, 2**53], 'f8', [0, 2**53+1]),
    ([0, 2**24], 'f4', [0, 2**24+1]),
    ([0, 2**63-1], 'i8', np.array([0, 2**63], dtype='u8')),
    ([0, 2**64-1], 'u8', [0., float(2**64)]),
    ([-2**63, 0], 'i8', [-2**63-1, 0]),
    ([0, 1], 'i8', [0., np.nextafter(1., 2.)]),
    ([0, 1], 'i8', [0., np.inf]),
    ([0, 1], 'i8', [0., np.nan]),
]
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "model"
    for values, dtype, invalid in cases:
        y = np.array(values, dtype=dtype)[j]
        m = C(**kw).fit(x, y, eval_set=(x, y))
        m.fit(x, y)
        m.save_model(p)
        saved = p.read_bytes()
        bad = invalid[j] if isinstance(invalid, np.ndarray) else [invalid[k] for k in j]
        for obj in (m, pickle.loads(pickle.dumps(m)), C.load_model(p)):
            state = pickle.dumps(obj.__getstate__())
            raw = obj._model.to_bytes()
            pred = obj.predict(x).tolist()
            proba = obj.predict_proba(x)
            try:
                obj.fit(x, y, eval_set=(x, bad))
            except ValueError:
                pass
            else:
                raise AssertionError((values, invalid))
            assert obj._model.to_bytes() == raw and pickle.dumps(obj.__getstate__()) == state
            assert obj.predict(x).tolist() == pred
            np.testing.assert_array_equal(obj.predict_proba(x), proba)
            obj.save_model(p)
            assert p.read_bytes() == saved
    print(len(cases), "invalid pairs x three prior states preserved")
    for high, a, b in [(2**53, 'i8', 'f8'), (2**63, 'u8', 'f8'),
                       (2**53, 'f8', 'i8'), (2**24, 'f4', 'i8'), (7, 'i8', 'u8')]:
        y = np.array([0, high], dtype=a)[j]
        m = C(**kw).fit(x, y, eval_set=(x, y))
        other = clone(m).fit(x, y, eval_set=(x, y.astype(b)))
        assert m._model.to_bytes() == other._model.to_bytes()
    print("five exact mixed pairs reproduce identical validation state")
    for training in (False, True):
        mixed = [0. if not k else 2**53+1 for k in j]
        m = C(**kw)
        try:
            m.fit(x, mixed if training else j * float(2**53), eval_set=(x, mixed))
        except ValueError:
            assert not hasattr(m, "_model")
        else:
            raise AssertionError("lossy input sequence accepted")
    print("mixed sequences rejected before initial publication")
