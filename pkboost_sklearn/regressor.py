"""Scikit-learn compatible regressor wrapper for PKBoost."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from .sklearn_interface import _validation_data, _prediction_data

try:
    from pkboost import PKBoostRegressor as _PKBoostRegressor
except ImportError:
    raise ImportError("Native PKBoost extension is unavailable; verify the installed DRB artifact.")


class PKBoostRegressor(RegressorMixin, BaseEstimator):
    """Scikit-learn compatible PKBoost regressor.
    
    Parameters
    ----------
    auto_tune : bool, default=True
        Legacy flag; both exposed native constructors currently auto-configure.
    verbose : bool, default=False
        Enable verbose output during training.
    
    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during fit.
    """
    
    def __init__(self, auto_tune=True, verbose=False):
        self.auto_tune = auto_tune
        self.verbose = verbose
        
    def fit(self, X, y, eval_set=None):
        """Fit the PKBoost regressor.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values.
        eval_set : tuple of (X_val, y_val), optional
            Validation set for early stopping.
            
        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = check_X_y(X, y, dtype=np.float64, order='C', y_numeric=True)
        n_features = X.shape[1]
        x_val, y_val = _validation_data(eval_set, n_features)
        
        # Create model
        if self.auto_tune:
            model = _PKBoostRegressor.auto()
        else:
            model = _PKBoostRegressor()
        
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        model.fit(X, y, x_val=x_val, y_val=y_val, verbose=self.verbose)
        self._model = model
        self.n_features_in_ = n_features
        return self

    def predict(self, X):
        """Predict target values.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.
            
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted values.
        """
        X = _prediction_data(self, X)
        return self._model.predict(X)
    
    def score(self, X, y, sample_weight=None):
        """Return the R² score.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True values.
            
        Returns
        -------
        score : float
            R² score.
        """
        from sklearn.metrics import r2_score
        return r2_score(y, self.predict(X), sample_weight=sample_weight)
