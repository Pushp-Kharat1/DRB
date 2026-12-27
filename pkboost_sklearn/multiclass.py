"""Scikit-learn compatible multi-class classifier wrapper for PKBoost."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from .sklearn_interface import _encode_labels, _validation_data, _prediction_data

try:
    from pkboost import PKBoostMultiClass as _PKBoostMultiClass
except ImportError:
    raise ImportError("Native PKBoost extension is unavailable; verify the installed DRB artifact.")


class PKBoostMultiClass(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible PKBoost multi-class classifier.
    
    Parameters
    ----------
    n_classes : int, optional
        Number of classes. If None, inferred from y during fit.
    verbose : bool, default=False
        Enable verbose output during training.
    
    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        The classes labels.
    n_features_in_ : int
        Number of features seen during fit.
    """
    
    def __init__(self, n_classes=None, verbose=False):
        self.n_classes = n_classes
        self.verbose = verbose
        
    def fit(self, X, y, eval_set=None):
        """Fit the PKBoost multi-class model.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Target values (class labels).
        eval_set : tuple of (X_val, y_val), optional
            Validation set for early stopping.
            
        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = check_X_y(X, y, dtype=np.float64, order='C')
        
        classes = unique_labels(y)
        n_classes = len(classes)
        if self.n_classes is not None and self.n_classes != n_classes:
            raise ValueError(f"n_classes={self.n_classes} but y has {n_classes} classes")
        n_features = X.shape[1]
        x_val, y_val = _validation_data(eval_set, n_features, classes)
        y_encoded = _encode_labels(y, classes)
        model = _PKBoostMultiClass(n_classes=n_classes)
        X = np.ascontiguousarray(X, dtype=np.float64)
        model.fit(X, y_encoded, x_val=x_val, y_val=y_val, verbose=self.verbose)
        self._model = model
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.n_classes_ = n_classes
        return self

    def predict(self, X):
        """Predict class labels.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.
            
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        X = _prediction_data(self, X)
        
        class_indices = self._model.predict(X)
        return self.classes_[np.asarray(class_indices, dtype=np.intp)]
    
    def predict_proba(self, X):
        """Predict class probabilities.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples.
            
        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Class probabilities.
        """
        X = _prediction_data(self, X)
        return self._model.predict_proba(X)
    
    def score(self, X, y, sample_weight=None):
        """Return the mean accuracy.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.
            
        Returns
        -------
        score : float
            Mean accuracy.
        """
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X), sample_weight=sample_weight)
