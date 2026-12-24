"""Run with python -m unittest discover -s tests -p test_python_bindings_examples.py."""
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

import numpy as np


class TestExampleChronology(unittest.TestCase):
    def test_fit_validation_and_prediction_order(self):
        doc = Path(__file__).resolve().parents[1] / "docs" / "PYTHON_BINDINGS.md"
        examples = re.findall(r"```python\n(.*?)```", doc.read_text(encoding="utf8"), re.S)
        namespace = {}
        calls = []
        test = self

        def span(x, y=None):
            # Confirm membership and order using the actual generated feature rows.
            data = namespace["X"]
            start = np.flatnonzero((data == x[0]).all(axis=1)).item()
            stop = start + len(x)
            np.testing.assert_array_equal(x, data[start:stop])
            if y is not None:
                np.testing.assert_array_equal(y, namespace["y"][start:stop])
            return start, stop

        class Recorder:
            @classmethod
            def auto(cls):
                return cls()

            def fit(self, x, y, x_val, y_val, **kwargs):
                test.assertEqual(span(x, y), (0, 8000))
                test.assertEqual(span(x_val, y_val), (8000, 10000))
                calls.append("fit")

            fit_initial = fit

            def predict_proba(self, x):
                calls.append(("predict", span(x)))
                return np.full(len(x), 0.5)

            def predict(self, x, **kwargs):
                return np.zeros(len(x))

            def get_feature_importance(self):
                return np.zeros(20)

            def observe_batch(self, x, y):
                calls.append(("observe", span(x, y)))

            def get_metamorphosis_count(self):
                return 0

        class Bindings:
            PKBoostClassifier = Recorder
            PKBoostAdaptive = Recorder

        with patch.dict(sys.modules, {"pkboost": Bindings}), patch("builtins.print"):
            exec(examples[0], namespace)
            self.assertEqual(calls, ["fit", ("predict", (18000, 20000))])
            calls.clear()
            exec(examples[1], namespace)
        expected = ["fit", ("predict", (10000, 18000))]
        for i in range(10000, 18000, 500):
            expected.extend([("predict", (i, i + 500)), ("observe", (i, i + 500))])
        expected.append(("predict", (18000, 20000)))
        self.assertEqual(calls, expected)
