"""Recover supported historical downstream assertions, not legacy API qualification."""
import pickle
import tempfile
from pathlib import Path
import numpy as np
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, roc_auc_score, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import drb_rs
from drb_rs.sklearn import DRBClassifier as C, DRBRegressor as R


def reject(call, message=None):
    try:
        call()
    except (TypeError, ValueError) as exc:
        if message is not None:
            assert message in str(exc), str(exc)
        return
    raise AssertionError("unsupported operation accepted")


def cls():
    return C(n_estimators=12, max_depth=3, subsample=1., colsample_bytree=1.,
             random_state=55)


X, y = make_classification(n_samples=120, n_features=6, n_redundant=0,
                           n_informative=4, random_state=814)
assert is_classifier(cls())
assert clone(cls()).get_params() == cls().get_params()
pipe = Pipeline([("norm", StandardScaler()), ("clf", cls())])
scores = cross_val_score(pipe, X, y, cv=3, scoring="roc_auc", error_score="raise")
assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()

m = cls().fit(X, y)
params = m.get_params()
params.pop("auto")
params["random_seed"] = params.pop("random_state")
native = drb_rs.DRBClassifier(**params)
native.fit(np.ascontiguousarray(X), y.astype(float))
p = m.predict_proba(X)
np.testing.assert_array_equal(p[:, 1], native.predict_proba(np.ascontiguousarray(X)))
np.testing.assert_array_equal(p.sum(axis=1), np.ones(len(X)))
d = m.decision_function(X)
assert np.any(p[:, 1] < .5) and np.any(p[:, 1] > .5)
np.testing.assert_array_equal(d, p[:, 1] - .5)
np.testing.assert_array_equal(m.predict(X), m.classes_[(d >= 0).astype(int)])
assert roc_auc_score(y, d) == roc_auc_score(y, p[:, 1])

for labels in (("negative", "positive"), (-1, 0), (2, 4)):
    labels = np.asarray(labels)
    encoded = cls().fit(X[:90], y[:90], eval_set=(X[90:], y[90:]))
    relabel = cls().fit(X[:90], labels[y[:90]], eval_set=(X[90:], list(labels[y[90:]])))
    np.testing.assert_array_equal(relabel.classes_, labels)
    np.testing.assert_array_equal(encoded.predict_proba(X), relabel.predict_proba(X))
    np.testing.assert_array_equal(relabel.predict(X), labels[encoded.predict(X)])
    assert is_classifier(relabel)
    assert clone(relabel).get_params() == relabel.get_params()
    pr = relabel.predict_proba(X)
    # Legacy argmax is equivalent only away from a 0.5 tie; the restricted
    # threshold explicitly chooses the positive class on ties.
    non_ties = pr[:, 1] != .5
    np.testing.assert_array_equal(relabel.predict(X)[non_ties], labels[np.argmax(pr[non_ties], axis=1)])
    np.testing.assert_array_equal(relabel.predict(X), labels[(pr[:, 1] >= .5).astype(int)])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fit.json"
        relabel.save_model(path)
        loaded = C.load_model(path, classes=labels, **relabel.get_params())
        np.testing.assert_array_equal(loaded.predict_proba(X), relabel.predict_proba(X))
        np.testing.assert_array_equal(loaded.predict(X), relabel.predict(X))
    restored = pickle.loads(pickle.dumps(relabel))
    np.testing.assert_array_equal(restored.predict_proba(X), relabel.predict_proba(X))
    np.testing.assert_array_equal(restored.predict(X), relabel.predict(X))
    np.testing.assert_array_equal(restored.classes_, labels)

# Preserve historical rejected fit and repeated-fit invariants with supported flags.
X, y = make_classification(n_samples=128, n_features=6, n_informative=4,
                           n_redundant=0, random_state=99)
m = cls().fit(X, y)
before = m.predict_proba(X).copy()
before_classes = m.classes_.copy()
before_count = m.n_trees_
before_state = m._model.to_bytes()
reject(lambda: m.fit(X, y, sample_weight=np.linspace(1., 8., len(X))), "sample_weight")
np.testing.assert_array_equal(m.predict_proba(X), before)
np.testing.assert_array_equal(m.classes_, before_classes)
assert m.n_trees_ == before_count and m._model.to_bytes() == before_state
reject(lambda: m._model.fit(np.ascontiguousarray(X), y.astype(float),
                            np.empty((0, X.shape[1])), np.empty(0)), "nonempty")
reject(lambda: m._model.fit(np.ascontiguousarray(X), np.zeros(len(y))), "both classes")
assert m._model.to_bytes() == before_state
np.testing.assert_array_equal(m.predict_proba(X), before)
fresh = clone(m).fit(X, y)
m.fit(X, y)
np.testing.assert_array_equal(m.predict_proba(X), fresh.predict_proba(X))
np.testing.assert_array_equal(m.classes_, fresh.classes_)
assert m.n_trees_ == fresh.n_trees_

# Evaluation weights are sklearn score inputs, not fit weights.
alternate = m.predict(X).copy()
alternate[::3] = 1 - alternate[::3]
weights = np.linspace(1., 2., len(X))
assert m.score(X, alternate, sample_weight=weights) == accuracy_score(
    alternate, m.predict(X), sample_weight=weights)
assert m.score(X, alternate) == accuracy_score(alternate, m.predict(X))

# Historical automatic regression and seed-rejection behavior is no longer the
# contract: explicit MSE supports deterministic seeds; automatic is rejected.
X, y = make_regression(n_samples=90, n_features=4, noise=1., random_state=881)
kw = dict(objective="mse", n_estimators=12, min_samples_split=4, max_depth=3,
          subsample=1., colsample_bytree=1., random_state=55)
assert is_regressor(R(**kw))
assert clone(R(**kw)).get_params() == R(**kw).get_params()
r = R(**kw).fit(X[:70], y[:70], eval_set=(X[70:].copy(), y[70:].tolist()))
assert np.isfinite(r.predict(X)).all()
assert r.score(X, y) == r2_score(y, r.predict(X))
assert r.score(X, y, sample_weight=weights[:len(X)]) == r2_score(
    y, r.predict(X), sample_weight=weights[:len(X)])
assert np.isfinite(cross_val_score(R(**kw), X, y, cv=2, scoring="r2",
                                   error_score="raise")).all()
reject(lambda: R(**dict(kw, auto=True)))
target = np.full(len(X), 3.)
r = R(**kw).fit(X, target)
params = r.get_params()
params.pop("auto")
params["random_seed"] = params.pop("random_state")
native = drb_rs.DRBRegressor(**params)
native.fit(np.ascontiguousarray(X), target)
expected = r.predict(X)
np.testing.assert_array_equal(expected, native.predict(np.ascontiguousarray(X)))
r.fit(X, target)
native.fit(np.ascontiguousarray(X), target)
np.testing.assert_array_equal(expected, r.predict(X))
np.testing.assert_array_equal(expected, native.predict(np.ascontiguousarray(X)))
before = r._model.to_bytes()
reject(lambda: r.fit(X, target, sample_weight=np.ones(len(X))), "sample_weight")
assert r._model.to_bytes() == before
np.testing.assert_array_equal(expected, r.predict(X))
print("Supported legacy semantic assertions passed; retired behaviors not executed")
