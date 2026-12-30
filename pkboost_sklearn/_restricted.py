"""Private diagnostic adapters. Only trusted Python pickles may be loaded."""
import json
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted
import pkboost

if not getattr(pkboost, "RESTRICTED_V1", False):
    raise ImportError("restricted native module required")


def _dense(a, rank):
    a = np.asarray(a)
    if (a.ndim != rank or not 0 < a.size <= 16_000_000 or
            a.dtype.kind not in "biuf" or (rank == 2 and a.shape[1] > 4096)):
        raise ValueError("expected bounded dense numeric input")
    return np.require(a, dtype=np.float64, requirements=["C", "A"])


def _labels(y, classes):
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, classes).all():
        raise ValueError("unknown class or incorrect label rank")
    return np.ascontiguousarray(y == classes[1], dtype=np.float64)


class _Restricted(BaseEstimator):
    def _requested(self):
        params = self.get_params(deep=False)
        if params.pop("auto") is not False:
            raise ValueError("automatic configuration is unavailable")
        weight = params.get("scale_pos_weight", 1.0)
        if (isinstance(weight, (bool, np.bool_)) or
                not isinstance(weight, (int, float, np.integer, np.floating)) or weight != 1):
            raise ValueError("scale_pos_weight must be exactly one")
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
        X = _dense(X, 2)
        if np.shape(y) != (len(X),):
            raise ValueError("expected one target per row")
        meta = {}
        if self._binary:
            classes = unique_labels(y)
            if len(classes) != 2:
                raise ValueError("binary targets required")
            meta["classes_"] = classes
            y = _labels(y, classes)
        else:
            y = _dense(y, 1)
        xv = yv = None
        if eval_set is not None:
            if not isinstance(eval_set, tuple) or len(eval_set) != 2:
                raise ValueError("expected a validation pair")
            xv = _dense(eval_set[0], 2)
            yv = _labels(eval_set[1], classes) if self._binary else _dense(eval_set[1], 1)
        staged.fit(X, y, xv, yv, verbose)
        decoded = json.loads(staged.to_json())
        meta.update(_model=staged, n_features_in_=X.shape[1], n_trees_=len(decoded["trees"]))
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
        return (1, params, data, classes)

    def __setstate__(self, state):
        if not isinstance(state, tuple) or len(state) != 4 or state[0] != 1:
            raise ValueError("unsupported wrapper format")
        _, params, data, classes = state
        staged = type(self)(**params)
        if params.keys() != staged.get_params(deep=False).keys():
            raise ValueError("incomplete wrapper configuration")
        if data is not None:
            model = staged._native.from_bytes(data)
            doc = json.loads(model.to_json())
            if any(doc["config"][k] != v for k, v in staged._requested().items()):
                raise ValueError("requested and fitted parameters disagree")
            staged._model = model
            staged.n_features_in_ = doc["width"]
            staged.n_trees_ = len(doc["trees"])
            if staged._binary:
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
        p = self._checked().predict_proba(_dense(X, 2))
        return np.column_stack((1 - p, p))

    def predict(self, X, threshold=0.5):
        labels = self._checked().predict(_dense(X, 2), threshold)
        return self.classes_[labels]


class PKBoostRegressor(RegressorMixin, _Restricted):
    _native = pkboost.PKBoostRegressor
    _binary = False

    def __init__(self, auto=False, random_state=None, *, n_estimators=1000,
                 learning_rate=0.05, max_depth=6, min_samples_split=100,
                 min_child_weight=1.0, reg_lambda=1.0, gamma=0.0,
                 subsample=0.8, colsample_bytree=0.8):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        self._native(**self._requested())

    def predict(self, X):
        return self._checked().predict(_dense(X, 2))
