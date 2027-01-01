"""Installed DRB namespace, alias and no-network contracts after legacy source retirement."""
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch
import sys

with patch("urllib.request.urlopen", side_effect=OSError("offline import")) as lookup:
    import drb_rs as native
    import drb_rs.sklearn as sk
    from drb_rs.sklearn import sklearn_interface as aliases
    assert lookup.call_count == 0

dist = distribution("drb-rs")
assert dist.metadata["Name"] == "drb-rs"
assert native.RESTRICTED_V1
installed = {Path(dist.locate_file(f)).resolve() for f in dist.files}
for module in (native, native._native, sk, aliases):
    path = Path(module.__file__).resolve()
    assert path in installed and Path(sys.prefix).resolve() in path.parents
assert native.PKBoostClassifier is native.DRBClassifier
assert native.PKBoostRegressor is native.DRBRegressor
assert sk.PKBoostClassifier is aliases.PKBoostClassifier is sk.DRBClassifier
assert sk.PKBoostRegressor is aliases.PKBoostRegressor is sk.DRBRegressor
assert aliases.DRBClassifier is sk.DRBClassifier
assert aliases.DRBRegressor is sk.DRBRegressor
assert aliases.PKBoostAdaptiveClassifier is aliases.DRBAdaptiveClassifier
try:
    aliases.PKBoostAdaptiveClassifier()
except ValueError:
    pass
else:
    raise AssertionError("deferred adaptive alias must reject")
print("Installed restricted namespace and compatibility alias identity passed")
