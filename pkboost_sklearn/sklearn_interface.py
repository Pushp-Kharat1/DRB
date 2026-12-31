"""
Scikit-learn compatible interface for PKBoost

This module provides full sklearn compatibility including:
- BaseEstimator and ClassifierMixin/RegressorMixin inheritance
- fit(), predict(), predict_proba() methods
- get_params() and set_params() for hyperparameter tuning
- Feature importance via feature_importances_ property
- Support for sklearn's Pipeline, GridSearchCV, cross_val_score, etc.

Usage:
    from pkboost_sklearn.sklearn_interface import PKBoostClassifier, PKBoostRegressor
    
    # Classification
    clf = PKBoostClassifier(n_estimators=500, learning_rate=0.05)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    
    # With GridSearchCV
    from sklearn.model_selection import GridSearchCV
    params = {'n_estimators': [100, 500], 'max_depth': [4, 6, 8]}
    grid = GridSearchCV(PKBoostClassifier(), params, cv=5)
    grid.fit(X_train, y_train)
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from typing import Optional, Union

try:
    import pkboost
except ImportError:
    raise ImportError("Native PKBoost extension is unavailable; verify the installed DRB artifact.")


if getattr(pkboost, "RESTRICTED_V1", False):
    # The historical standalone import is also used with the installed package
    # directory on PYTHONPATH. Both imports must see the identical adapters.
    from pkboost_sklearn._restricted import PKBoostClassifier, PKBoostRegressor

    class PKBoostAdaptiveClassifier:
        def __new__(cls, *args, **kwargs):
            raise ValueError("adaptive fitting is outside the restricted diagnostic")
else:
    def _encode_labels(y, classes):
        """Encode actual training labels to native contiguous class indices."""
        if not np.isin(y, classes).all():
            raise ValueError("eval_set labels must all appear in the training labels")
        return np.ascontiguousarray(np.searchsorted(classes, y), dtype=np.float64)


    def _validation_data(eval_set, n_features, classes=None):
        if eval_set is None:
            return None, None
        x_val, y_val = eval_set
        x_val, y_val = check_X_y(
            x_val, y_val, accept_sparse=False, dtype=np.float64,
            y_numeric=classes is None,
        )
        if x_val.shape[1] != n_features:
            raise ValueError("eval_set and training data must have the same number of features")
        if classes is not None:
            y_val = _encode_labels(y_val, classes)
        return np.ascontiguousarray(x_val, dtype=np.float64), np.ascontiguousarray(y_val, dtype=np.float64)


    def _prediction_data(estimator, X):
        check_is_fitted(estimator, ["_model", "n_features_in_"])
        X = check_array(X, accept_sparse=False, dtype=np.float64)
        if X.shape[1] != estimator.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {type(estimator).__name__} "
                f"was fitted with {estimator.n_features_in_} features."
            )
        return np.ascontiguousarray(X, dtype=np.float64)


    class PKBoostClassifier(ClassifierMixin, BaseEstimator):
        """
        Scikit-learn compatible PKBoost binary classifier.
    
        Parameters
        ----------
        n_estimators : int, default=1000
            Number of boosting iterations (trees).
    
        learning_rate : float, default=0.05
            Step size shrinkage to prevent overfitting.
    
        max_depth : int, default=6
            Maximum depth of each tree.
    
        min_samples_split : int, default=20
            Minimum samples required to split a node.
    
        min_child_weight : float, default=1.0
            Minimum sum of instance weight (hessian) in a child.
    
        reg_lambda : float, default=1.0
            L2 regularization term on weights.
    
        gamma : float, default=0.0
            Minimum loss reduction required to make a split.
    
        subsample : float, default=0.8
            Fraction of samples to use for each tree.
    
        colsample_bytree : float, default=0.8
            Fraction of features to use for each tree.
    
        scale_pos_weight : float, default=1.0
            Balancing weight for positive class (useful for imbalanced data).
    
        auto : bool, default=False
            If True, automatically tune hyperparameters based on data characteristics.
    
        random_state : int, optional
            Random seed for reproducibility; passed to the native classifier.
    
        Attributes
        ----------
        classes_ : ndarray of shape (n_classes,)
            The classes labels.
    
        n_features_in_ : int
            Number of features seen during fit.
    
        feature_importances_ : ndarray of shape (n_features,)
            Feature importance scores based on usage in trees.
    
        n_trees_ : int
            Actual number of trees after early stopping.
    
        Examples
        --------
        >>> from pkboost_sklearn.sklearn_interface import PKBoostClassifier
        >>> from sklearn.datasets import make_classification
        >>> from sklearn.model_selection import train_test_split
        >>> 
        >>> X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
        >>> X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        >>> 
        >>> clf = PKBoostClassifier(n_estimators=500, learning_rate=0.05)
        >>> clf.fit(X_train, y_train)
        >>> y_pred = clf.predict(X_test)
        >>> print(f"Accuracy: {clf.score(X_test, y_test):.3f}")
        """
    
        def __init__(
            self,
            n_estimators: int = 1000,
            learning_rate: float = 0.05,
            max_depth: int = 6,
            min_samples_split: int = 20,
            min_child_weight: float = 1.0,
            reg_lambda: float = 1.0,
            gamma: float = 0.0,
            subsample: float = 0.8,
            colsample_bytree: float = 0.8,
            scale_pos_weight: float = 1.0,
            auto: bool = False,
            random_state: Optional[int] = None,
        ):
            self.n_estimators = n_estimators
            self.learning_rate = learning_rate
            self.max_depth = max_depth
            self.min_samples_split = min_samples_split
            self.min_child_weight = min_child_weight
            self.reg_lambda = reg_lambda
            self.gamma = gamma
            self.subsample = subsample
            self.colsample_bytree = colsample_bytree
            self.scale_pos_weight = scale_pos_weight
            self.auto = auto
            self.random_state = random_state
    
        def fit(
            self,
            X,
            y,
            sample_weight=None,
            eval_set: Optional[tuple] = None,
            verbose: bool = False,
        ):
            """
            Fit the PKBoost classifier.
        
            Parameters
            ----------
            X : array-like of shape (n_samples, n_features)
                Training data.
        
            y : array-like of shape (n_samples,)
                Target values (0 or 1 for binary classification).
        
            sample_weight : array-like of shape (n_samples,), optional
                Sample weights are unsupported; a non-None value raises ValueError.
        
            eval_set : tuple (X_val, y_val), optional
                Validation set for early stopping.
        
            verbose : bool, default=False
                Whether to print training progress.
        
            Returns
            -------
            self : object
                Fitted estimator.
            """
            if sample_weight is not None:
                raise ValueError("sample_weight is not supported by the native classifier fit")
            X, y = check_X_y(X, y, accept_sparse=False, dtype=np.float64)
            classes = unique_labels(y)
            n_features = X.shape[1]
            if len(classes) != 2:
                raise ValueError(
                    "PKBoostClassifier only supports binary classification. "
                    f"Got {len(classes)} classes. Use PKBoostMultiClass for multi-class problems."
                )
            y = _encode_labels(y, classes)
            X_val, y_val = _validation_data(eval_set, n_features, classes)
            if self.auto:
                model = pkboost.PKBoostClassifier.auto()
                if self.random_state is not None:
                    model.set_random_seed(self.random_state)
            else:
                model = pkboost.PKBoostClassifier(
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_child_weight=self.min_child_weight,
                    reg_lambda=self.reg_lambda,
                    gamma=self.gamma,
                    subsample=self.subsample,
                    colsample_bytree=self.colsample_bytree,
                    scale_pos_weight=self.scale_pos_weight,
                    random_seed=self.random_state,
                )
            X = np.ascontiguousarray(X, dtype=np.float64)
            model.fit(X, y, x_val=X_val, y_val=y_val, verbose=verbose)
            # Publish wrapper metadata only after a successful native fit.
            feature_importances = model.get_feature_importance()
            n_trees = model.get_n_trees()
            self._model = model
            self.classes_ = classes
            self.n_features_in_ = n_features
            self.feature_importances_ = feature_importances
            self.n_trees_ = n_trees
            return self

        def predict_proba(self, X):
            """Predict class probabilities."""
            X = _prediction_data(self, X)
            proba_class_1 = self._model.predict_proba(X)
            proba_class_0 = 1.0 - proba_class_1
        
            return np.column_stack([proba_class_0, proba_class_1])
    
        def predict(self, X, threshold: float = 0.5):
            """Predict class labels."""
            proba = self.predict_proba(X)[:, 1]
            predictions = (proba >= threshold).astype(int)
            return self.classes_[predictions]
    
        def predict_log_proba(self, X):
            """Predict class log-probabilities."""
            proba = self.predict_proba(X)
            return np.log(np.clip(proba, 1e-15, 1.0))
    
        def decision_function(self, X):
            """Return signed probability margin, positive for classes_[1].

            This is centered probability rather than the underlying raw logit.
            Use predict_proba(X)[:, 1] for the uncentered probability.
            """
            return self.predict_proba(X)[:, 1] - 0.5

        def score(self, X, y, sample_weight=None):
            """Return the mean accuracy."""
            from sklearn.metrics import accuracy_score
            y_pred = self.predict(X)
            return accuracy_score(y, y_pred, sample_weight=sample_weight)

        def __getstate__(self):
            """Get state for pickling.

            The Rust model cannot be pickled directly, so we serialize it to bytes
            using the model's built-in JSON serialization.
            """
            state = self.__dict__.copy()

            # Serialize the Rust model to bytes if it exists
            if '_model' in state and state['_model'] is not None:
                try:
                    state['_model_bytes'] = state['_model'].to_bytes()
                    del state['_model']
                except Exception as exc:
                    raise RuntimeError("Failed to serialize underlying PKBoost model") from exc

            return state

        def __setstate__(self, state):
            """Set state for unpickling.

            Reconstructs the Rust model from serialized bytes.
            """
            # Restore the Rust model from bytes if available
            if '_model_bytes' in state and state['_model_bytes'] is not None:
                model_bytes = state.pop('_model_bytes')
                self.__dict__.update(state)
                self._model = pkboost.PKBoostClassifier.from_bytes(model_bytes)
            else:
                state.pop('_model_bytes', None)
                self.__dict__.update(state)
                self._model = None

        def save_model(self, path: str):
            """Save the trained model to a file.

            Parameters
            ----------
            path : str
                File path to save the model (JSON format).
            """
            check_is_fitted(self)
            self._model.save(path)

        @classmethod
        def load_model(cls, path: str, classes=None, **params):
            """Load a trained model from a file.

            Parameters
            ----------
            path : str
                File path to load the model from.
            classes : array-like, optional
                Original class labels. Defaults to [0, 1].
            **params
                Additional parameters to set on the estimator.

            Returns
            -------
            estimator : PKBoostClassifier
                The loaded estimator.
            """
            instance = cls(**params)
            instance._model = pkboost.PKBoostClassifier.load(path)

            # Set fitted attributes
            instance.n_trees_ = instance._model.get_n_trees()
            instance.feature_importances_ = instance._model.get_feature_importance()

            # We don't know these from the saved model, set reasonable defaults
            instance.n_features_in_ = len(instance.feature_importances_)
            instance.classes_ = np.array(classes) if classes is not None else np.array([0, 1])

            return instance


    class PKBoostRegressor(RegressorMixin, BaseEstimator):
        """Scikit-learn compatible PKBoost regressor.

        Both native constructor forms currently use automatic configuration.
        The legacy auto flag is retained for API compatibility. Native regression
        does not expose a seed or per-row sample weights.
        """
    
        def __init__(self, auto: bool = True, random_state: Optional[int] = None):
            self.auto = auto
            self.random_state = random_state
    
        def fit(self, X, y, sample_weight=None, eval_set: Optional[tuple] = None, verbose: bool = False):
            """Fit the regressor."""
            if sample_weight is not None:
                raise ValueError("sample_weight is not supported by the native regressor fit")
            if self.random_state is not None:
                raise ValueError("random_state is not supported by the native regressor")
            X, y = check_X_y(X, y, accept_sparse=False, dtype=np.float64, y_numeric=True)
            n_features = X.shape[1]
            X_val, y_val = _validation_data(eval_set, n_features)
            model = pkboost.PKBoostRegressor.auto() if self.auto else pkboost.PKBoostRegressor()
            X = np.ascontiguousarray(X, dtype=np.float64)
            y = np.ascontiguousarray(y, dtype=np.float64)
            model.fit(X, y, x_val=X_val, y_val=y_val, verbose=verbose)
            self._model = model
            self.n_features_in_ = n_features
            return self

        def predict(self, X):
            """Predict regression targets."""
            X = _prediction_data(self, X)
            return self._model.predict(X)
    
        def score(self, X, y, sample_weight=None):
            """Return R² score."""
            from sklearn.metrics import r2_score
            y_pred = self.predict(X)
            return r2_score(y, y_pred, sample_weight=sample_weight)


    class PKBoostAdaptiveClassifier(ClassifierMixin, BaseEstimator):
        """Scikit-learn compatible adaptive PKBoost classifier with drift detection."""
    
        def __init__(self, auto: bool = True):
            self.auto = auto
    
        def fit(self, X, y, eval_set: Optional[tuple] = None, verbose: bool = False):
            """Fit the adaptive classifier."""
            X, y = check_X_y(X, y, accept_sparse=False, dtype=np.float64)
            classes = unique_labels(y)
            if len(classes) != 2:
                raise ValueError("PKBoostAdaptiveClassifier only supports binary classification.")
            n_features = X.shape[1]
            X_val, y_val = _validation_data(eval_set, n_features, classes)
            y = _encode_labels(y, classes)
            X = np.ascontiguousarray(X, dtype=np.float64)
            model = pkboost.PKBoostAdaptive()
            model.fit_initial(X, y, x_val=X_val, y_val=y_val, verbose=verbose)
            state = model.get_state()
            vulnerability = model.get_vulnerability_score()
            count = model.get_metamorphosis_count()
            self._model = model
            self.classes_ = classes
            self.n_features_in_ = n_features
            self.state_ = state
            self.vulnerability_score_ = vulnerability
            self.metamorphosis_count_ = count
            return self

        def observe_batch(self, X, y, verbose: bool = False):
            """Monitor a new labeled batch; the incumbent is retained pending independent evidence."""
            check_is_fitted(self)
            X = check_array(X, accept_sparse=False, dtype=np.float64)
            y = (np.asarray(y) == self.classes_[1]).astype(np.float64)
        
            X = np.ascontiguousarray(X, dtype=np.float64)
            y = np.ascontiguousarray(y, dtype=np.float64)
        
            self._model.observe_batch(X, y, verbose=verbose)
        
            self.vulnerability_score_ = self._model.get_vulnerability_score()
            self.metamorphosis_count_ = self._model.get_metamorphosis_count()
            self.state_ = self._model.get_state()
    
        def predict_proba(self, X):
            """Predict class probabilities."""
            X = _prediction_data(self, X)
            proba_class_1 = self._model.predict_proba(X)
            proba_class_0 = 1.0 - proba_class_1
        
            return np.column_stack([proba_class_0, proba_class_1])
    
        def predict(self, X, threshold: float = 0.5):
            """Predict class labels."""
            proba = self.predict_proba(X)[:, 1]
            predictions = (proba >= threshold).astype(int)
            return self.classes_[predictions]
    
        def get_status(self):
            """Get current adaptation status."""
            check_is_fitted(self)
            return {
                'state': self.state_,
                'vulnerability_score': self.vulnerability_score_,
                'metamorphosis_count': self.metamorphosis_count_,
            }


    __all__ = ['PKBoostClassifier', 'PKBoostRegressor', 'PKBoostAdaptiveClassifier']
