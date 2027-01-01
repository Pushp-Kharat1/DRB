#!/usr/bin/env python3
"""Single-process installed-artifact trial. Set thread controls before imports."""
import argparse, os, sys, json, hashlib, pathlib, statistics, time, platform, resource, importlib.metadata as md
HERE=pathlib.Path(__file__).resolve().parent
M=json.loads((HERE/'matrix.json').read_text())
p=argparse.ArgumentParser()
p.add_argument('--engine',choices=['drb','drb-wrapper','lightgbm','xgboost'],required=True)
p.add_argument('--case',required=True);p.add_argument('--role',choices=['diagnostic','smoke'],default='diagnostic')
p.add_argument('--seed',type=int,required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--budget',type=int,default=30)
p.add_argument('--repeat',type=int,default=0);p.add_argument('--weak',action='store_true')
p.add_argument('--layout',choices=['C','F','strided','f32'],default='C')
p.add_argument('--sparse-csr',action='store_true');p.add_argument('--expected-extension-sha')
p.add_argument('--out',type=pathlib.Path,required=True)
a=p.parse_args()
assert a.seed in M['seed_roles'][a.role]
assert 1<=a.threads<=8 and a.budget in M['budgets']
os.environ.update(RAYON_NUM_THREADS=str(a.threads),OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import_started=time.perf_counter_ns(); import_cpu_started=time.process_time_ns()
import numpy as np
from sklearn import datasets,metrics
from sklearn.model_selection import train_test_split
import scipy.sparse as sp

def sha(b):return hashlib.sha256(b).hexdigest()
def digest(v):return sha(np.ascontiguousarray(v).tobytes())
def sample_rss():
    rec={k:None for k in ['rss_bytes','peak_rss_bytes','threads','voluntary_context_switches','nonvoluntary_context_switches']}
    try:
        for line in pathlib.Path('/proc/self/status').read_text().splitlines():
            k,v=line.split(':',1)
            if k in ['VmRSS','VmHWM']:rec['rss_bytes' if k=='VmRSS' else 'peak_rss_bytes']=int(v.split()[0])*1024
            elif k=='Threads':rec['threads']=int(v)
            elif k in ['voluntary_ctxt_switches','nonvoluntary_ctxt_switches']:rec['voluntary_context_switches' if k=='voluntary_ctxt_switches' else 'nonvoluntary_context_switches']=int(v)
    except (OSError,ValueError):pass
    return rec
def stage(fn):
    before=sample_rss(); t=time.perf_counter_ns(); c=time.process_time_ns()
    obj=fn(); wall=time.perf_counter_ns()-t; cpu=time.process_time_ns()-c
    return obj,dict(wall_ns=wall,cpu_ns=cpu,before=before,after=sample_rss())
def load_case(w):
    rng=np.random.default_rng(a.seed)
    if 'dataset' in w:
        x,y=getattr(datasets,'load_'+w['dataset'])(return_X_y=True, **({'scaled':False} if w['dataset']=='diabetes' else {}))
    else:
        n=w['rows']*(a.threads if a.weak else 1);d=w['features']
        assert n<=M['limits']['rows'] and n*d<=M['limits']['feature_values']
        x=rng.normal(size=(n,d))
        if 'zero_fraction' in w:x[rng.random(x.shape)<w['zero_fraction']]=0
        z=x[:,0]+.6*x[:,1]-.8*x[:,2]+.7*x[:,3]*x[:,4]+.4*rng.normal(size=n)
        if w['kind']=='binary':
            y=np.zeros(n); y[np.argsort(z)[-max(1,round(n*w['prevalence'])):]]=1
        elif w['kind']=='regression':y=3*z+2*np.sin(x[:,5])+.3*rng.normal(size=n)
        else:
            q=np.column_stack([z,-z,.8*x[:,5]-.6*x[:,6]+.3*rng.normal(size=n)])
            y=np.argmax(q,axis=1)
        if 'missing_fraction' in w:x[rng.random(x.shape)<w['missing_fraction']]=np.nan
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    ix,evalix=train_test_split(np.arange(len(y)),test_size=.25,random_state=a.seed,stratify=y if w['kind']!='regression' else None)
    # freeze same rows across engines and budgets, no eval_set so no outcome-based learning/selection.
    return x[ix],y[ix],x[evalix],y[evalix],digest(ix),digest(evalix)
def layout(v):
    if a.sparse_csr:return sp.csr_matrix(v)
    if a.layout=='F':return np.asfortranarray(v)
    if a.layout=='f32':return np.ascontiguousarray(v,dtype=np.float32)
    if a.layout=='strided':
        z=np.zeros((len(v),v.shape[1]*2));z[:,::2]=v;return z[:,::2]
    return np.ascontiguousarray(v)
w=next(x for x in M['cases'] if x['id']==a.case)
kind=w['kind']; is_drb=a.engine.startswith('drb')
report={'status':'trial_started','args':vars(a)|{'out':str(a.out)},'case':w,'matrix_sha256':sha((HERE/'matrix.json').read_bytes()),'python':sys.version,'platform':platform.platform(),'affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,'numpy':np.__version__,'packages':{},'stages':{'scientific_import':{'wall_ns':time.perf_counter_ns()-import_started,'cpu_ns':time.process_time_ns()-import_cpu_started}},'pmu':None,'allocation_counts':None}
a.out.parent.mkdir(parents=True,exist_ok=True)
try:
    if a.sparse_csr and (a.case!='sparse' or is_drb):raise NotImplementedError('CSR is a distinct competitor-only representation; DRB API requires dense arrays')
    if is_drb and kind not in ('binary', 'regression'):
        raise NotImplementedError('multiclass deferred in restricted DRB profile')
    if is_drb and 'missing_fraction' in w:
        raise NotImplementedError('restricted DRB requires finite inputs')
    if a.engine=='drb' and a.layout != 'C':
        raise NotImplementedError('restricted native DRB requires aligned C-order float64 input')
    pkg='drb-rs' if is_drb else a.engine
    if a.engine=='xgboost':
        try: md.version('xgboost-cpu'); pkg='xgboost-cpu'
        except md.PackageNotFoundError: pass
    pkg_start=time.perf_counter_ns();pkg_cpu=time.process_time_ns()
    report['packages'][pkg]=md.version(pkg)
    if is_drb:
        import drb_rs
        d=md.distribution(pkg);ext=[pathlib.Path(d.locate_file(f)) for f in d.files if str(f).startswith('drb_rs/') and str(f).endswith(('.so','.pyd','.dylib'))]
        assert len(ext)==1 and ext[0].resolve()==pathlib.Path(drb_rs._native.__file__).resolve()
        assert drb_rs.RESTRICTED_V1
        installed={pathlib.Path(d.locate_file(f)).resolve() for f in d.files}
        assert pathlib.Path(drb_rs.__file__).resolve() in installed
        report['extension_sha256']=sha(ext[0].read_bytes()); report['extension_path']=str(ext[0])
        if not a.expected_extension_sha:raise ValueError('expected wheel extension hash required')
        assert report['extension_sha256']==a.expected_extension_sha
        if a.engine=='drb-wrapper':
            import drb_rs.sklearn as api
            assert pathlib.Path(api.__file__).resolve() in installed
        else:api=drb_rs
    elif a.engine=='lightgbm':import lightgbm as api
    else:import xgboost as api
    report['stages']['engine_import']={'wall_ns':time.perf_counter_ns()-pkg_start,'cpu_ns':time.process_time_ns()-pkg_cpu}
    (x,y,q,t,tr,ev),report['stages']['dataset']=stage(lambda:load_case(w))
    report['hashes']={'x':digest(x),'y':digest(y),'q':digest(q),'t':digest(t),'train_indices':tr,'eval_indices':ev}
    report['prevalence_train']=float(y.mean()) if kind=='binary' else None
    report['input_payload_bytes']=x.nbytes+y.nbytes+q.nbytes+t.nbytes
    (x,q),report['stages']['layout']=stage(lambda:(layout(x),layout(q)))
    report['actual_input_hashes']={'train_values':sha(x.data.tobytes()+x.indices.tobytes()+x.indptr.tobytes()) if sp.issparse(x) else digest(x),'eval_values':sha(q.data.tobytes()+q.indices.tobytes()+q.indptr.tobytes()) if sp.issparse(q) else digest(q),'dtype':str(x.dtype),'format':'csr' if sp.issparse(x) else a.layout}
    cfg=M['fixed_params']
    if is_drb:
        if kind=='binary':
            par=dict(n_estimators=a.budget,max_depth=w['depth'],scale_pos_weight=1.,gamma=0.,**cfg)
            par['random_state' if a.engine=='drb-wrapper' else 'random_seed']=a.seed
            model=api.DRBClassifier(**par); report['budget_control']='explicit upper bound; actual tree count recorded'
        elif kind=='regression':
            par=dict(n_estimators=a.budget,max_depth=w['depth'],objective='mse',gamma=0.,**cfg)
            par['random_state' if a.engine=='drb-wrapper' else 'random_seed']=a.seed
            model=api.DRBRegressor(**par); report['budget_control']='explicit MSE round cap; actual tree count recorded'
        else:
            raise NotImplementedError('unsupported restricted DRB objective')
    else:
        par=dict(n_estimators=a.budget,max_depth=w['depth'],learning_rate=cfg['learning_rate'],subsample=1.,colsample_bytree=1.,reg_lambda=1.,n_jobs=a.threads,random_state=a.seed)
        if a.engine=='lightgbm':
            par.update(num_leaves=2**w['depth'],max_bin=32,min_child_samples=20,min_child_weight=1.,verbosity=-1,deterministic=True,force_col_wise=True)
            model=(api.LGBMRegressor if kind=='regression' else api.LGBMClassifier)(**par)
        else:
            par.update(tree_method='hist',max_bin=32,min_child_weight=1.,gamma=0.,verbosity=0)
            model=(api.XGBRegressor if kind=='regression' else api.XGBClassifier)(**par)
        report['budget_control']='explicit round cap; tree/depth/bin semantics differ'
    _,report['stages']['fit']=stage(lambda:model.fit(x,y,verbose=False) if is_drb else model.fit(x,y))
    def predict(v):return np.asarray(model.predict(v) if kind=='regression' else model.predict_proba(v))
    pred,report['stages']['first_batch_predict']=stage(lambda:predict(q))
    assert np.isfinite(pred).all()
    def summarize(data):
        p=np.asarray(data)
        return {'min_ns':int(p.min()),'median_ns':float(np.median(p)),'p95_ns':float(np.quantile(p,.95)),'raw_ns':data}
    report['latency']={}
    for bs in (1,16,256,4096):
        batch=q[:min(bs,len(t))]
        ns=[]
        for rep in range(25 if bs==1 else 9):
            st=time.perf_counter_ns();predict(batch);ns.append(time.perf_counter_ns()-st)
        report['latency'][str(len(batch))]=summarize(ns)
    report['prediction_sha256']=digest(pred)
    if kind=='binary':
        pos=pred if pred.ndim==1 else pred[:,1]
        ap=float(metrics.average_precision_score(t,pos));auc=float(metrics.roc_auc_score(t,pos))
        report['metrics']={'average_precision':ap,'roc_auc':auc,'trapezoidal_pr_auc':float(metrics.auc(*metrics.precision_recall_curve(t,pos)[:2][::-1])),'log_loss':float(metrics.log_loss(t,np.column_stack([1-pos,pos]))),'prevalence':float(t.mean())}
        th=M['quality_thresholds']['binary'];report['quality_pass']=auc>=th['roc_auc_min'] and ap>=min(th['ap_threshold_cap'],th['ap_over_prevalence_min']*t.mean())
    elif kind=='regression':
        rmse=float(np.sqrt(np.mean((pred-t)**2)));zero=float(np.sqrt(np.mean((y.mean()-t)**2)))
        report['metrics']={'rmse':rmse,'mae':float(np.mean(abs(t-pred))),'r2':float(metrics.r2_score(t,pred)),'train_mean_baseline_rmse':zero};report['quality_pass']=rmse<=M['quality_thresholds']['regression']['rmse_over_train_mean_baseline_max']*zero
    else:
        ac=float(metrics.accuracy_score(t,np.argmax(pred,axis=1)));report['metrics']={'accuracy':ac,'log_loss':float(metrics.log_loss(t,pred))};report['quality_pass']=ac>=M['quality_thresholds']['multiclass']['accuracy_min']
    if is_drb:
        m=model._model if a.engine=='drb-wrapper' else model
        report['tree_count']=m.get_n_trees();txt,report['stages']['serialize']=stage(m.to_json)
        restored,report['stages']['restore']=stage(lambda:type(m).from_json(txt))
        model_bytes=txt.encode();report['model_sha256']=sha(model_bytes);report['model_bytes']=len(model_bytes)
        # The wrapper may have converted a non-native layout; verify persistence on
        # the documented native input representation, not the wrapper transport.
        native_q=np.require(q,dtype=np.float64,requirements=['C','A'])
        native_predict=lambda target:target.predict(native_q) if kind=='regression' else target.predict_proba(native_q)
        original=np.asarray(native_predict(m));replay=np.asarray(native_predict(restored))
        report['roundtrip_exact']=digest(original)==digest(replay)
        if not report['roundtrip_exact']:raise ValueError('prediction round-trip mismatch')
    elif not is_drb:
        if a.engine=='lightgbm':report['tree_count']=model.booster_.num_trees()
        else:report['tree_count']=len(model.get_booster().get_dump())
    report['status']='ok'
except NotImplementedError as e:
    report['status']='unsupported';report['error']=str(e)
except Exception as e:
    report['status']='failed';report['error']=f'{type(e).__name__}: {e}'
finally:
    report['final_resources']=sample_rss();report['ru_maxrss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1024 if sys.platform!='darwin' else 1)
    with a.out.open('x') as f:json.dump(report,f,indent=2,default=str,allow_nan=False)
print(report['status'],a.out)
if report['status']=='failed':sys.exit(1)
