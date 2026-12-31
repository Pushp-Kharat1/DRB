"""Invalid dimensions must fail before float64 conversion."""
from unittest.mock import patch
import pickle

import numpy as np
from drb_rs.sklearn import DRBClassifier, DRBRegressor

x = np.arange(128, dtype=np.float32).reshape(64, 2)
y = np.arange(64) % 2
for cls, opts in [(DRBClassifier, {}), (DRBRegressor, {"objective": "mse"})]:
    model = cls(n_estimators=2, subsample=1., colsample_bytree=1., random_state=42, **opts)
    model.fit(x, y)
    saved = pickle.dumps(model)
    predict = model.predict_proba if cls is DRBClassifier else model.predict
    expected = predict(x)
    for call in (lambda: model.fit(x, y[:-1]), lambda: predict(x[:, :1]),
                 lambda: model.predict(x[:, :1])):
        with patch.object(np, "require", side_effect=AssertionError("premature conversion")):
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError("invalid shape accepted")
        assert pickle.dumps(model) == saved
        np.testing.assert_array_equal(predict(x.tolist()), expected)
    print(cls.__name__, "preflight and valid list predictions passed")
