#!/usr/bin/env python3
"""Create local benchmark configs; never installs or downloads packages."""
import argparse, hashlib, json, pathlib, sys, importlib.metadata as md
P=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--preset',choices=['smoke','breadth','strong','weak','time-to-quality','layout'],default='smoke')
p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--competitor-python',default=sys.executable)
p.add_argument('--competitors',action='store_true');p.add_argument('--wrapper',action='store_true')
a=p.parse_args()
import drb_rs
d=md.distribution('drb-rs');ext=[pathlib.Path(d.locate_file(f)) for f in d.files if str(f).startswith('drb_rs/') and str(f).endswith(('.so','.pyd','.dylib'))]
if len(ext)!=1 or ext[0].resolve()!=pathlib.Path(drb_rs._native.__file__).resolve() or not drb_rs.RESTRICTED_V1:
    raise SystemExit('Expected installed restricted native module in drb-rs distribution')
if pathlib.Path(drb_rs.__file__).resolve() not in {pathlib.Path(d.locate_file(f)).resolve() for f in d.files}:
    raise SystemExit('DRB import is not from the installed distribution')
sha=hashlib.sha256(ext[0].read_bytes()).hexdigest()
c=json.loads((P/'configs'/(a.preset+'.json')).read_text())
c['engines']={'drb':{'engine':'drb','python':sys.executable,'expected_extension_sha':sha}}
if a.wrapper:c['engines']['drb-wrapper']={'engine':'drb-wrapper','python':sys.executable,'expected_extension_sha':sha}
if a.competitors:
    c['engines'].update(lightgbm={'engine':'lightgbm','python':a.competitor_python},xgboost={'engine':'xgboost','python':a.competitor_python})
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('x') as f:json.dump(c,f,indent=2)
print('Configured',a.out,'drb-rs version',d.version,'native extension SHA256',sha)
