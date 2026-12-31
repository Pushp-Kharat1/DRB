"""Run every active contract against one specified installed wheel."""
from importlib.metadata import distribution
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
import zipfile

if not __debug__ or not sys.flags.isolated or len(sys.argv) != 2:
    raise SystemExit("Use python -I ci/run_drb_installed.py path/to/wheel.whl")
wheel = Path(sys.argv[1])
dist = distribution("drb-rs")
print(wheel.name, hashlib.sha256(wheel.read_bytes()).hexdigest(), flush=True)
with zipfile.ZipFile(wheel) as z:
    payload = {n for n in z.namelist() if n.startswith("drb_rs/") and not n.endswith("/")}
    assert "drb_rs/__init__.py" in payload
    for name in payload:
        path = Path(dist.locate_file(name)).resolve()
        assert Path(sys.prefix).resolve() in path.parents and path.read_bytes() == z.read(name), name
    assert dist.read_text("METADATA").splitlines() == z.read(next(
        n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode().splitlines()
    import drb_rs
    for mod in (drb_rs, drb_rs._native):
        assert Path(mod.__file__).resolve() in {Path(dist.locate_file(n)).resolve() for n in payload}
root = Path(__file__).resolve().parent
active = sorted(root.glob("restricted_*.py"))
required = "costs files history identity installed interactions limits math named review smoke serialization sklearn_serialization sklearn_compat"
assert {f"restricted_{n}.py" for n in required.split()} <= {p.name for p in active}
failed = []
with tempfile.TemporaryDirectory() as tmp:
    for script in active:
        result = subprocess.run([sys.executable, "-I", str(script)], cwd=tmp)
        print(script.name, result.returncode, flush=True)
        if result.returncode:
            failed.append(script.name)
if failed:
    raise SystemExit(f"Failed installed contracts {failed}")
