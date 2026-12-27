"""Ordinary installed-wheel witness, before/after with same fixed data.
Pass --before only for original Phase 8.1 artifact. Empty-pair test on corrected
candidate only; no excluded historical tests or untrusted data.
"""
import argparse, hashlib, json, time
import numpy as np
import pkboost

parser=argparse.ArgumentParser()
parser.add_argument("--before",action="store_true")
args=parser.parse_args()
sha=lambda a:hashlib.sha256(np.asarray(a,dtype="<f8").tobytes()).hexdigest()
def model(n,patience=100):
    return pkboost.PKBoostClassifier(n_estimators=n,learning_rate=.25,max_depth=1,
      min_samples_split=4,min_child_weight=1e-5,reg_lambda=1e-5,gamma=0.,
      subsample=1.,colsample_bytree=1.,scale_pos_weight=1.,random_seed=1831)
def run(case,x,y,v,z,n,ev=True,patience=100,verbose=False):
    m=model(n,patience);t=time.perf_counter()
    if ev:m.fit(x,y,v,z,verbose=verbose)
    else:m.fit(x,y,verbose=False)
    wall=time.perf_counter()-t
    d=json.loads(m.to_json());p=m.predict_proba(v)
    restored=pkboost.PKBoostClassifier.from_json(m.to_json())
    assert np.array_equal(p,restored.predict_proba(v))
    result=dict(case=case,requested=n,eval=ev,patience=d["early_stopping_rounds"],retained=m.get_n_trees(),
       best_iteration=d["best_iteration"],metric_history=d["metric_history"],
       patience_counter=d["patience_counter"],prediction_sha256=sha(p),wall_seconds=wall)
    print("RESULT",json.dumps(result),flush=True)
    return m,result

x=np.arange(32,dtype=float).reshape(-1,1);y=np.zeros(32);v=x+.25;z=(v[:,0]>=16).astype(float)
for n in [99,100,120]:
    _,r=run("homogeneous-no-validation",x,y,v,z,n,False)
    assert r["retained"]==99
_,requested=run("planned99",x,y,v,z,99,True,verbose=True)
assert requested["patience_counter"]==5
m,actual=run("collapsed99",x,y,v,z,120,True,verbose=True)
assert actual["patience_counter"]==(4 if args.before else 5)
assert actual["retained"]==requested["retained"]==1
assert actual["prediction_sha256"]==requested["prediction_sha256"]
# Repeat fit does not carry validation checkpoint history.
m.fit(x,y,v,z,verbose=False)
assert json.loads(m.to_json())["patience_counter"]==(4 if args.before else 5)
if not args.before:
    state=m.to_json();p=m.predict_proba(v)
    try:m.fit(x,y,np.empty((0,1)),np.empty(0))
    except ValueError as e:assert "nonempty" in str(e),e
    else:raise AssertionError("N008 expected rejection")
    assert m.to_json()==state and np.array_equal(m.predict_proba(v),p)
    # First attempt in auto path must not initialize state.
    auto=pkboost.PKBoostClassifier.auto()
    try:auto.fit(x,y,np.empty((0,1)),np.empty(0))
    except ValueError as e:assert "nonempty" in str(e),e
    else:raise AssertionError("N008 auto expected rejection")
    auto.fit(x,y)
    assert np.isfinite(auto.predict_proba(v)).all()
    print("N008 corrected native-bound Python repeated/auto contracts PASS")

x=np.array([[(i*(j+3)*17+j*31)%97/97. for j in range(2)] for i in range(96)])
y=(x.sum(axis=1)>1.).astype(float)
v=np.array([[((i+144)*(j+2)*37+j*11)%101/101. for j in range(2)] for i in range(45)])
z=(v.sum(axis=1)>1.).astype(float)
for n in [1,5,20,21,40]:
    run("mixed",x,y,v,z,n)
print("PASS",pkboost.__file__)
