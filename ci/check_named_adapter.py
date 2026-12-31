"""Block silent drift while both private packaging profiles remain in the tree."""
from pathlib import Path
root = Path(__file__).resolve().parents[1]
legacy = (root / "pkboost_sklearn/_restricted.py").read_text(encoding="utf-8")
active = (root / "python/drb_rs/sklearn/_restricted.py").read_text(encoding="utf-8")
expected = (legacy.replace("import pkboost", "from .. import _native")
            .replace("pkboost.", "_native.").replace("getattr(pkboost,", "getattr(_native,")
            .replace("PKBoost", "DRB"))
if active != expected:
    raise SystemExit("DRB and reference adapter differ beyond approved naming substitutions")
