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
def legacy_namespace(member):
    parts = member.split("/")
    # Wheels may put importable files directly at root or under .data/purelib
    # and .data/platlib, which are relocated on installation.
    if len(parts) >= 3 and parts[0].endswith(".data") and parts[1] in {"purelib", "platlib"}:
        parts = parts[2:]
    # Binary extension names contain ABI/platform suffixes before the extension.
    return parts[0].split(".")[0] in {"pkboost", "pkboost_sklearn", "drb"}


wheel = Path(sys.argv[1])
dist = distribution("drb-rs")
print(wheel.name, hashlib.sha256(wheel.read_bytes()).hexdigest(), flush=True)
with zipfile.ZipFile(wheel) as z:
    members = {n for n in z.namelist() if not n.endswith("/")}
    # Historical installations may coexist, but this wheel must never supply them.
    assert not any(legacy_namespace(n) for n in members), "unexpected legacy import namespace in DRB wheel"
    payload = {n for n in members if n.startswith("drb_rs/")}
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
required = "costs files history identity installed interactions limits math named namespace legacy_contracts review smoke serialization sklearn_serialization sklearn_compat"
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
