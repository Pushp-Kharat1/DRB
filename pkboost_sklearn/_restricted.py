"""Private diagnostic adapters. Only trusted Python pickles may be loaded."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted
import pkboost

if not getattr(pkboost, "RESTRICTED_V1", False):
    raise ImportError("restricted native module required")


def _array(a, rank):
    a = np.asarray(a)
    if (a.ndim != rank or not 0 < a.size <= 16_000_000 or
            a.dtype.kind not in "biuf" or (rank == 2 and a.shape[1] > 4096)):
        raise ValueError("expected bounded dense numeric input")
    return a


def _dense(a, rank, *, width=None):
    a = _array(a, rank)
    if width is not None and a.shape[1] != width:
        raise ValueError("expected bounded, nonempty C-order finite matrix with fitted width")
    return np.require(a, dtype=np.float64, requirements=["C", "A"])


def _labels(y, classes, rows):
    # Preserve the original scalars. Even asarray([0., 2**53+1]) loses a bit.
    if np.shape(y) != (rows,):
        raise ValueError("expected one target per row")
    if type(y) is np.ndarray and y.dtype == classes.dtype and y.dtype.kind in "biufU":
        positive = y == classes[1]
        if not (positive | (y == classes[0])).all():
            raise ValueError("unknown class")
        return np.ascontiguousarray(positive, dtype=np.float64)

    # Python int/float equality compares the represented values exactly, even
    # outside binary64's consecutive integer range. Never cast a candidate
    # to the class dtype before deciding membership or encoding its position.
    negative, positive = map(_primitive, classes)
    encoded = np.empty(rows, dtype=np.float64)
    count = 0
    for i, raw in enumerate(y):
        if i >= rows:
            raise ValueError("too many targets")
        count += 1
        value = _primitive(raw)
        if value == negative:
            encoded[i] = 0.
        elif value == positive:
            encoded[i] = 1.
        else:
            raise ValueError("unknown class")
    if count != rows:
        raise ValueError("too few targets")
    return encoded


def _primitive(value):
    """Return a JSON scalar without changing the estimator's constructor state."""
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        result = float(value)
        if not np.isfinite(result) or type(value)(result) != value:
            raise ValueError("lossy floating-point conversion")
        return result
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError("expected a numeric, string or boolean scalar")


def _class_pair(values):
    # A mixed small/large unsigned pair can infer float64 from a Python list.
    # Keep v1 JSON numbers and choose an integer dtype before NumPy sees them.
    if isinstance(values, np.ndarray):
        if values.shape != (2,):
            raise ValueError("expected a class pair")
        values = values.tolist()
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("expected a class pair")
    a, b = map(_primitive, values)
    if type(a) is not type(b):
        raise ValueError("mixed class types")
    if type(a) is int:
        if -(1 << 63) <= min(a, b) and max(a, b) < (1 << 63):
            return np.array([a, b], dtype=np.int64)
        if 0 <= min(a, b) and max(a, b) < (1 << 64):
            return np.array([a, b], dtype=np.uint64)
        raise ValueError("class pair exceeds integer range")
    if type(a) not in (str, float, bool) or np.asarray([a, b]).tolist() != [a, b]:
        raise ValueError("invalid class pair")
    return np.asarray([a, b])


class _Restricted(BaseEstimator):
    def _requested(self):
        prohibited = {"class_weight", "sample_weight", "auto_weight", "histogram_bins", "n_bins", "auto_tune"}
        if not self._binary:
            prohibited.add("scale_pos_weight")
        else:
            prohibited.add("objective")
        if prohibited.intersection(self.__dict__):
            raise ValueError("unsupported direct configuration")
        params = self.get_params(deep=False)
        if params.pop("auto") is not False:
            raise ValueError("automatic configuration is unavailable")
        weight = params.get("scale_pos_weight", 1.0)
        if (isinstance(weight, (bool, np.bool_)) or
                not isinstance(weight, (int, float, np.integer, np.floating)) or weight != 1):
            raise ValueError("scale_pos_weight must be exactly one")
        if self._binary:
            params["scale_pos_weight"] = float(weight)
        elif params.get("objective") != "mse":
            raise ValueError("explicit MSE required")
        for value in params.values():
            _primitive(value)
        params["random_seed"] = params.pop("random_state")
        return params

    def set_params(self, **params):
        updated = self.get_params(deep=False)
        if not params.keys() <= updated.keys():
            raise ValueError("unsupported parameter")
        updated.update(params)
        type(self)(**updated)
        self.__dict__.update(params)
        return self

    def fit(self, X, y, sample_weight=None, eval_set=None, verbose=False):
        if sample_weight is not None:
            raise ValueError("sample_weight is unavailable")
        staged = self._native(**self._requested())
        X = _array(X, 2)
        if np.shape(y) != (len(X),):
            raise ValueError("expected one target per row")
        X = np.require(X, dtype=np.float64, requirements=["C", "A"])
        meta = {}
        if self._binary:
            classes = unique_labels(y)
            if len(classes) != 2:
                raise ValueError("binary targets required")
            _class_pair(classes)
            meta["classes_"] = classes
            y = _labels(y, classes, len(X))
        else:
            y = _dense(y, 1)
        xv = yv = None
        if eval_set is not None:
            if not isinstance(eval_set, tuple) or len(eval_set) != 2:
                raise ValueError("expected a validation pair")
            xv = _dense(eval_set[0], 2)
            yv = _labels(eval_set[1], classes, len(xv)) if self._binary else _dense(eval_set[1], 1)
        staged.fit(X, y, xv, yv, verbose)
        meta.update(_model=staged, n_features_in_=X.shape[1],
                    n_trees_=staged.get_n_trees(),
                    feature_importances_=staged.get_feature_importance())
        self.__dict__.update(meta)
        return self

    def _checked(self):
        check_is_fitted(self, "n_features_in_")
        self._native(**self._requested())
        if type(self._model) is not self._native:
            raise ValueError("invalid nested model")
        return self._model

    def __getstate__(self):
        params = self.get_params(deep=False)
        self._native(**self._requested())
        data = self._checked().to_bytes() if hasattr(self, "_model") else None
        classes = getattr(self, "classes_", None)
        state = (1, params, data, classes)
        if data is not None:
            type(self).__new__(type(self)).__setstate__(state)
        return state

    def save_model(self, path):
        version, params, data, classes = self.__getstate__()
        if data is None:
            raise ValueError("not fitted")
        saved = {k: _primitive(v) for k, v in params.items()}
        labels = None if classes is None else _class_pair(classes).tolist()
        payload = json.dumps([version, saved, data.decode(), labels],
                             allow_nan=False).encode()
        if len(payload) > 40 * 1024**2:
            raise ValueError("wrapper exceeds size limit")
        # Use the public reader's decoder on the exact document before publication.
        checked = type(self)._decode(payload, classes, params)
        if checked._model.to_bytes() != data:
            raise ValueError("native state changed in file round-trip")
        with tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as f:
            name = f.name
            try:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(name, path)
            finally:
                Path(name).unlink(missing_ok=True)

    @classmethod
    def load_model(cls, path, classes=None, **params):
        with open(path, "rb") as f:
            payload = f.read(40 * 1024**2 + 1)
        return cls._decode(payload, classes, params)

    @classmethod
    def _decode(cls, payload, expected, params):
        def unique(pairs):
            out = dict(pairs)
            if len(out) != len(pairs):
                raise ValueError("duplicate field")
            return out
        if len(payload) > 40 * 1024**2:
            raise ValueError("wrapper exceeds size limit")
        record = json.loads(payload, object_pairs_hook=unique)
        if not isinstance(record, list) or len(record) != 4 or not isinstance(record[2], str):
            raise ValueError("invalid wrapper")
        version, saved, data, classes = record
        if classes is not None:
            if not isinstance(classes, list):
                raise ValueError("invalid JSON classes")
            classes = _class_pair(classes)
        if expected is not None and (classes is None or
                                     _class_pair(expected).tolist() != classes.tolist()):
            raise ValueError("label mapping differs from saved classes")
        if not isinstance(saved, dict) or any(
                k not in saved or saved[k] != _primitive(v) for k, v in params.items()):
            raise ValueError("requested overrides differ from saved parameters")
        if params:
            # Equality alone cannot distinguish True from unit weight or 0 from False.
            cls(**{**saved, **params})
        model = cls.__new__(cls)
        model.__setstate__((version, saved, data.encode(), classes))
        return model

    def __setstate__(self, state):
        if not isinstance(state, tuple) or len(state) != 4 or type(state[0]) is not int or state[0] != 1:
            raise ValueError("unsupported wrapper format")
        _, params, data, classes = state
        if not isinstance(params, dict) or (data is not None and not isinstance(data, bytes)):
            raise ValueError("invalid wrapper state")
        staged = type(self)(**params)
        if params.keys() != staged.get_params(deep=False).keys():
            raise ValueError("incomplete wrapper configuration")
        if data is not None:
            model = staged._native.from_bytes(data)
            # Pending constructor parameters govern the next fit. Native bytes
            # carry the independently validated effective configuration.
            staged._native(**staged._requested())
            staged.feature_importances_ = model.get_feature_importance()
            staged._model = model
            staged.n_features_in_ = len(staged.feature_importances_)
            staged.n_trees_ = model.get_n_trees()
            if staged._binary:
                if not isinstance(classes, np.ndarray):
                    classes = _class_pair(classes)
                _class_pair(classes)
                labels = unique_labels(classes)
                if len(labels) != 2 or not np.array_equal(labels, classes):
                    raise ValueError("invalid class ordering")
                staged.classes_ = labels
        if classes is not None and (data is None or not staged._binary):
            raise ValueError("unexpected class metadata")
        self.__dict__ = staged.__dict__


class PKBoostClassifier(ClassifierMixin, _Restricted):
    _native = pkboost.PKBoostClassifier
    _binary = True

    def __init__(self, n_estimators=1000, learning_rate=0.05, max_depth=6,
                 min_samples_split=20, min_child_weight=1.0, reg_lambda=1.0,
                 gamma=0.0, subsample=0.8, colsample_bytree=0.8,
                 scale_pos_weight=1.0, auto=False, random_state=None):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self._native(**self._requested())

    def predict_proba(self, X):
        p = self._checked().predict_proba(_dense(X, 2, width=self.n_features_in_))
        return np.column_stack((1 - p, p))

    def decision_function(self, X):
        return self.predict_proba(X)[:, 1] - 0.5

    def predict_log_proba(self, X):
        return np.log(np.clip(self.predict_proba(X), 1e-15, 1.0))

    def predict(self, X, threshold=0.5):
        labels = self._checked().predict(_dense(X, 2, width=self.n_features_in_), threshold)
        return self.classes_[labels]


class PKBoostRegressor(RegressorMixin, _Restricted):
    _native = pkboost.PKBoostRegressor
    _binary = False

    def __init__(self, auto=False, random_state=None, *, objective, n_estimators=1000,
                 learning_rate=0.05, max_depth=6, min_samples_split=100,
                 min_child_weight=1.0, reg_lambda=1.0, gamma=0.0,
                 subsample=0.8, colsample_bytree=0.8):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self._native(**self._requested())

    def predict(self, X):
        return self._checked().predict(_dense(X, 2, width=self.n_features_in_))
