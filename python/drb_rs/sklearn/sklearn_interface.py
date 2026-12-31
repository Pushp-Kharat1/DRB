from ._restricted import DRBClassifier, DRBRegressor

PKBoostClassifier = DRBClassifier
PKBoostRegressor = DRBRegressor


class DRBAdaptiveClassifier:
    def __init__(self, *args, **kwargs):
        raise ValueError("adaptive fitting is outside the restricted diagnostic")


PKBoostAdaptiveClassifier = DRBAdaptiveClassifier
