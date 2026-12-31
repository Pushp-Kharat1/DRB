"""Additional active-profile coverage. Original historical gates remain separate."""
from importlib.metadata import distribution
from pathlib import Path
import pickle
import sys
import tempfile
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import drb_rs
from drb_rs.sklearn import DRBClassifier, DRBRegressor

assert distribution("drb-rs").metadata["Name"] == "drb-rs"
assert Path(sys.prefix) in Path(drb_rs._native.__file__).resolve().parents
x = np.random.default_rng(923).normal(size=(160, 4))
for model, y in [(DRBClassifier, (x[:, 0] > 0).astype(float)), (DRBRegressor, x[:, 0])]:
    options = {} if model is DRBClassifier else {"objective": "mse"}
    estimator = model(**options, random_state=42, n_estimators=3,
                      min_samples_split=4, subsample=1., colsample_bytree=1.)
    pipeline = make_pipeline(StandardScaler(), clone(estimator))
    assert np.isfinite(cross_val_score(pipeline, x, y, cv=3)).all()
    search = GridSearchCV(estimator, {"max_depth": [1, 2]}, cv=2, error_score="raise")
    search.fit(x, y)
    assert np.isfinite(search.best_score_)
    pipeline.fit(x, y)
    expected = pipeline.predict(x)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "pipeline"
        joblib.dump(pipeline, path)
        for restored in (joblib.load(path), pickle.loads(pickle.dumps(pipeline))):
            np.testing.assert_array_equal(restored.predict(x), expected)
    print(model.__name__, "CV, grid, clone and trusted pipeline persistence passed")
