"""DRB estimators for scikit-learn."""
from ._restricted import DRBClassifier, DRBRegressor
from . import sklearn_interface

PKBoostClassifier = DRBClassifier
PKBoostRegressor = DRBRegressor
__all__ = ["DRBClassifier", "DRBRegressor"]
