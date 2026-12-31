"""Run the frozen ordinary Python cases from an isolated copy against an installed wheel."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
repo_ordinary = {
    "test_serialization.py": [
        "test_to_bytes_from_bytes", "test_to_json_from_json", "test_save_load",
        "test_feature_importance_preserved", "test_loaded_model_can_predict_new_data",
    ],
    "test_sklearn_serialization.py": [
        "test_joblib_dump_load", "test_pickle_dump_load", "test_save_load_model",
        "test_sklearn_clone", "test_sklearn_pipeline", "test_sklearn_pipeline_joblib",
        "test_feature_importances_preserved",
    ],
    "test_sklearn_compat.py": [
        "test_basic_classifier", "test_pipeline", "test_cross_validation",
        "test_grid_search", "test_regressor",
    ],
}
env = os.environ.copy()
env.pop("PYTHONPATH", None)
env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
for variable in ["RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    env[variable] = "1"
site = Path(sysconfig.get_paths()["purelib"]).resolve()
with tempfile.TemporaryDirectory(prefix="drb-installed-ordinary-") as d:
    folder = Path(d)
    subprocess.run([sys.executable, "-c", """
from pathlib import Path
import sysconfig
import pkboost, pkboost_sklearn
site = Path(sysconfig.get_paths()["purelib"]).resolve()
for module in [pkboost, pkboost_sklearn]:
    path = Path(module.__file__).resolve()
    assert site in path.parents, path
    print(module.__name__, path)
"""], cwd=folder, env=env, check=True)
    shutil.copy2(root / "ci/smoke_installed.py", folder / "smoke_installed.py")
    subprocess.run([sys.executable, str(folder / "smoke_installed.py")], cwd=folder, env=env, check=True)
    for file in repo_ordinary:
        source = (root / "pkboost_sklearn" if file == "test_sklearn_compat.py"
                  else root / "tests") / file
        shutil.copy2(source, folder / file)
    # The historic compatibility module imports sklearn_interface without a
    # package prefix. Permit that import ONLY from the installed wheel.
    env["PYTHONPATH"] = str(site / "pkboost_sklearn")
    nodes = [f"{file}::{name}" for file, names in repo_ordinary.items() for name in names]
    assert len(nodes) == 17
    junit = folder / "results.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-vv", "--import-mode=importlib",
                    f"--junitxml={junit}", *nodes], cwd=folder, env=env, check=True)
    cases = ET.parse(junit).findall(".//testcase")
    assert len(cases) == 17, f"Unexpected ordinary test count: {len(cases)}"
    assert all(not list(case) or all(child.tag not in {"failure", "error", "skipped"}
                                    for child in case) for case in cases)
print("17/17 ordinary Python cases passed; three historical Python exclusions not executed.")
