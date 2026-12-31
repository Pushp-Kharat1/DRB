"""Private v1 file and in-memory regression checks. Run against the installed wheel."""
import json
import pickle
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.base import clone
from pkboost_sklearn import PKBoostClassifier as C, PKBoostRegressor as R


def reject(call):
    try:
        call()
    except (OSError, TypeError, ValueError):
        return
    raise AssertionError("operation should fail")


x = np.arange(80.)[:, None]
idx = (x[:, 0] >= 40).astype(int)
params = dict(n_estimators=np.int64(3), random_state=np.uint64(7),
              learning_rate=np.float32(.1), subsample=np.float16(1.))
pairs = [
    np.array([1, 2**63 + 1], dtype=np.uint64),
    np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64),
    np.array([-(2**63), 2**63 - 1], dtype=np.int64),
    np.array([2**53, 2**53 + 1], dtype=np.int64),
    np.array([1, 255], dtype=np.uint8),
    np.array([-128, 127], dtype=np.int8),
    np.array([0, 1], dtype=np.float32),
    np.array([False, True]), np.array(["α", "β"]),
]
with tempfile.TemporaryDirectory() as root:
    path = Path(root) / "state"
    for pair in [None] + pairs:
        cls = R if pair is None else C
        kw = dict(objective="mse") if cls is R else dict(scale_pos_weight=np.float32(1))
        y = idx if cls is R else pair[idx]
        model = cls(**params, **kw).fit(x, y)
        model.save_model(path)
        model.set_params(n_estimators=np.int32(5))
        pending = model.get_params()
        assert clone(model).get_params() == pending
        before = model._model.to_bytes()
        pred = model.predict(x)
        model.save_model(path)
        assert isinstance(model.n_estimators, np.int32)
        saved = path.read_bytes()
        reject(lambda: cls.load_model(path, auto=0))
        if cls is C:
            reject(lambda: cls.load_model(path, scale_pos_weight=True))
        rec = json.loads(saved)
        assert rec[1]["n_estimators"] == 5
        assert json.loads(rec[2])["config"]["n_estimators"] == 3
        assert rec[3] == (None if pair is None else pair.tolist())
        for other in (cls.load_model(path, classes=pair, **pending),
                      pickle.loads(pickle.dumps(model))):
            assert other.get_params() == pending
            assert other._model.to_bytes() == before
            assert other.predict(x).tolist() == pred.tolist()
            if cls is C:
                assert other.classes_.tolist() == pair.tolist()
                if pair.dtype == np.uint64:
                    assert other.classes_.dtype == pair.dtype
                    reject(lambda: cls.load_model(path, classes=[int(pair[0]), int(pair[1])-1]))
            other.fit(x, y)
            assert json.loads(other._model.to_bytes())["config"]["n_estimators"] == 5
        for op in ("os.replace", "os.fsync"):
            with patch(op, side_effect=OSError("simulated publication failure")):
                reject(lambda: model.save_model(path))
            assert path.read_bytes() == saved and list(Path(root).iterdir()) == [path]
        with patch("pkboost_sklearn._restricted.json.dumps", return_value='[1,{}, "{}",null]'):
            reject(lambda: model.save_model(path))
        assert path.read_bytes() == saved
        assert cls.load_model(path)._model.to_bytes() == before
        for key in (["auto_tune", "n_bins"] + (["objective"] if cls is C else [])):
            setattr(model, key, "ignored?")
            reject(lambda: model.fit(x, y))
            reject(lambda: model.save_model(path))
            delattr(model, key)
        if np.finfo(np.longdouble).eps < np.finfo(float).eps:
            reject(lambda: model.set_params(learning_rate=np.longdouble(".1")))
        reject(lambda: model.set_params(scale_pos_weight=np.float32(2)))
        assert path.read_bytes() == saved and model._model.to_bytes() == before
        assert model.get_params() == pending and model.predict(x).tolist() == pred.tolist()
        model._model.save(str(path))
        assert model._model.load(str(path)).to_bytes() == before
        print("pass", cls.__name__, pair)
    old = pickle.dumps(model.__getstate__())
    for invalid in ([1, 2**64], [-1, 2**63], [1., 2**63], [1, "2"], [1, 1], [2, 1]):
        rec[3] = invalid
        path.write_text(json.dumps(rec))
        reject(lambda: C.load_model(path))
        reject(lambda: model.__setstate__((1, pending, before, invalid)))
        assert pickle.dumps(model.__getstate__()) == old
    print("invalid label metadata rejected atomically")
