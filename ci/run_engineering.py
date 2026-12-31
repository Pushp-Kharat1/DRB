"""Run deterministic ordinary installed-wheel engineering witnesses in isolation."""
from pathlib import Path
import os, sys, shutil, subprocess, tempfile
root = Path(__file__).resolve().parent
scripts = ['run_test_api_closure.py','test_api_supplement.py','test_interactions.py', 'installed_checkpoint.py','installed_monitor.py','wrapper_contract.py']
env = os.environ.copy(); env.pop('PYTHONPATH', None)
for v in ('RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): env[v] = '1'
with tempfile.TemporaryDirectory(prefix='drb-engineering-') as tmp:
    folder = Path(tmp) / 'tests'; shutil.copytree(root / 'engineering', folder)
    for name in scripts:
        print('RUN', name, flush=True)
        subprocess.run([sys.executable,str(folder / name)], cwd=tmp, env=env, timeout=180,check=True)
print('All six ordinary installed engineering witness stages passed.')
