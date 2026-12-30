"""
DRB (Drift-Resilient Booster), formerly PKBoost.

DRB is a Rust-backed gradient boosting library with:
- Shannon entropy-guided splitting for better minority class detection
- Adaptive learning with automatic drift detection and model evolution
- Full scikit-learn compatibility for easy integration
- Optimized for imbalanced datasets and streaming data

Classes
-------
PKBoostClassifier
    Binary classification with auto-tuning
PKBoostRegressor
    Regression with outlier robustness
PKBoostAdaptiveClassifier
    Adaptive classifier with drift detection

Examples
--------
Basic Classification:
    >>> from pkboost_sklearn import PKBoostClassifier
    >>> clf = PKBoostClassifier(auto=True)
    >>> clf.fit(X_train, y_train, eval_set=(X_val, y_val))
    >>> y_pred = clf.predict(X_test)

With sklearn Pipeline:
    >>> from sklearn.pipeline import Pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> pipe = Pipeline([
    ...     ('scaler', StandardScaler()),
    ...     ('clf', PKBoostClassifier())
    ... ])
    >>> pipe.fit(X_train, y_train)

Adaptive Learning (streaming):
    >>> clf = PKBoostAdaptiveClassifier()
    >>> clf.fit(X_train, y_train, eval_set=(X_val, y_val))
    >>> for X_batch, y_batch in stream:
    ...     clf.observe_batch(X_batch, y_batch)
    ...     preds = clf.predict(X_batch)
"""

__version__ = "2.2.0"
__author__ = "Pushp Kharat"

import pkboost as _native
if getattr(_native, "RESTRICTED_V1", False):
    import sys as _sys
    from . import _restricted as sklearn_interface
    from ._restricted import PKBoostClassifier, PKBoostRegressor
    _sys.modules[__name__ + ".sklearn_interface"] = sklearn_interface
    __all__ = ["PKBoostClassifier", "PKBoostRegressor"]
else:
    from .sklearn_interface import (
        PKBoostClassifier,
        PKBoostRegressor,
        PKBoostAdaptiveClassifier
    )
    from .multiclass import PKBoostMultiClass

    __all__ = [
        'PKBoostClassifier',
        'PKBoostRegressor',
        'PKBoostAdaptiveClassifier',
        'PKBoostMultiClass',
        '__version__',
    ]


def get_config():
    """Get DRB configuration and build information."""
    import platform
    return {
        'version': __version__,
        'python_version': platform.python_version(),
        'platform': platform.platform(),
    }


def show_versions():
    """Print version information for debugging."""
    import sys
    try:
        import numpy as np
        import sklearn
        
        config = get_config()
        
        print("DRB configuration")
        print(f"DRB version:          {config['version']}")
        print(f"Python version:       {config['python_version']}")
        print(f"NumPy version:        {np.__version__}")
        print(f"Scikit-learn version: {sklearn.__version__}")
        print(f"Platform:             {config['platform']}")
    except ImportError as e:
        print(f"Error importing dependencies: {e}")


def check_for_updates():
    """Legacy compatibility hook. Version checks are intentionally disabled.

    No network request or installation recommendation is made. Check the
    release channel that supplied the exact installed artifact.
    """
    return None
