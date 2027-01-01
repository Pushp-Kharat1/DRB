#!/usr/bin/env python3
"""Synthetic chronological static-model diagnostic; never performs autonomous adaptation."""
import argparse,hashlib,json,os,pathlib,time,sys,resource
p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True)
p.add_argument('--seed',type=int,default=17301);p.add_argument('--rows',type=int,default=2000)
p.add_argument('--threads',type=int,default=1);p.add_argument('--trees',type=int,default=30)
p.add_argument('--expected-extension-sha',required=True)
a=p.parse_args()
if not 200<=a.rows<=20000 or not 1<=a.threads<=8 or not 1<=a.trees<=100:raise SystemExit('bounded rows 200..20000, threads 1..8, trees 1..100')
os.environ.update(RAYON_NUM_THREADS=str(a.threads),OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from importlib.metadata import distribution
import drb_rs
d=distribution('drb-rs');files=[pathlib.Path(d.locate_file(f)) for f in d.files if str(f).startswith('drb_rs/') and str(f).endswith(('.so','.pyd','.dylib'))]
if (len(files)!=1 or files[0].resolve()!=pathlib.Path(drb_rs._native.__file__).resolve()
        or not drb_rs.RESTRICTED_V1
        or pathlib.Path(drb_rs.__file__).resolve() not in {pathlib.Path(d.locate_file(f)).resolve() for f in d.files}):
    raise RuntimeError('Expected installed restricted drb-rs native module')
if hashlib.sha256(files[0].read_bytes()).hexdigest()!=a.expected_extension_sha:
    raise RuntimeError('Native extension hash mismatch')
rng=np.random.default_rng(a.seed)
n=a.rows
train=rng.normal(size=(n,8)); train_y=(train[:,0]+.7*train[:,1]+rng.normal(size=n)>.9).astype(np.float64)
stream=rng.normal(size=(2*n,8)); logits=stream[:,0]+.7*stream[:,1]+rng.normal(size=2*n)
# Known synthetic boundary change halfway through stream; independent training interval.
logits[n:]=-stream[n:,0]+.7*stream[n:,1]+rng.normal(size=n)
y=(logits>.9).astype(np.float64)
arrival=np.arange(2*n)+rng.integers(0,max(2,n//4),size=2*n)
def stage(fn):
    t=time.perf_counter_ns();c=time.process_time_ns();v=fn();return v,dict(wall_ns=time.perf_counter_ns()-t,cpu_ns=time.process_time_ns()-c)
m=drb_rs.DRBClassifier(n_estimators=a.trees,max_depth=4,random_seed=a.seed,subsample=1.,colsample_bytree=1.,scale_pos_weight=1.)
_,fit=stage(lambda:m.fit(train,train_y,verbose=False))
pred,predict=stage(lambda:np.asarray(m.predict_proba(stream)))
if not np.isfinite(pred).all():raise RuntimeError('nonfinite predictions')
def scores(ix):
    yy=y[ix]
    if len(np.unique(yy))<2:return dict(rows=int(len(ix)),prevalence=float(yy.mean()) if len(ix) else None,average_precision=None,roc_auc=None,status='insufficient_classes')
    return dict(rows=len(ix),prevalence=float(yy.mean()),average_precision=float(average_precision_score(yy,pred[ix])),roc_auc=float(roc_auc_score(yy,pred[ix])),status='ok')
def cohort(start,end):
    event=np.arange(start,end);cutoff=end-1
    matured=event[arrival[event]<=cutoff]
    if not np.all(arrival[matured]<=cutoff):raise AssertionError('label role leakage')
    return dict(event_interval=[start,end],cutoff_inclusive=cutoff,available=scores(matured),full_cohort_after_all_labels=scores(event),pending_rows=int(len(event)-len(matured)))
records,scoring=stage(lambda:[cohort(0,n),cohort(n,2*n)])
sha=lambda b:hashlib.sha256(b).hexdigest()
report=dict(protocol='synthetic static frozen predictor, delayed label scoring only; not a drift detector or adaptation qualification',seed=a.seed,rows_per_cohort=n,threads=a.threads,artifact_version=d.version,artifact_sha256=sha(files[0].read_bytes()),prediction_sha256=sha(pred.tobytes()),model_sha256=sha(m.to_json().encode()),fitted_trees=m.get_n_trees(),fit=fit,predict=predict,scoring=scoring,cohorts=records,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
print(a.out)
