"""Run on the installed restricted wheel. No source imports, no network."""
import hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import pkboost as p
assert Path(sys.prefix) in Path(p.__file__).resolve().parents
assert p.RESTRICTED_V1
cfg=dict(n_estimators=1,max_depth=1,min_samples_split=2,min_child_weight=.001,
         reg_lambda=0.,gamma=0.,subsample=1.,colsample_bytree=1.,random_seed=42)
def close(a,b,scale=1):
    np.testing.assert_allclose(a,b,rtol=2e-12,atol=256*np.finfo(float).eps*max(1.,scale))
def fit(x,y,reg=False,**kw):
    args={**cfg,**kw}
    m=p.PKBoostRegressor(objective='mse',**args) if reg else p.PKBoostClassifier(**args)
    m.fit(x,y)
    return m
def replay(model,x,y):
    d=json.loads(model.to_json())
    binary=d['objective']=='binary'
    edges=d['histogram']['bin_edges']
    bins=[np.minimum(np.searchsorted(e,x[:,i]),len(e)-1) for i,e in enumerate(edges)]
    f=np.full(len(y),float(d['base']))
    loss=lambda f:np.logaddexp(0,(1-2*y)*f) if binary else .5*(f-y)**2
    for step,t in zip(d['steps'],d['trees'],strict=True):
        nodes=np.zeros(len(y),dtype=int)
        for _ in range(t['max_depth']):
            for i in np.unique(nodes):
                if t['node_types'][i]==2:
                    rows=np.where(nodes==i)[0]
                    left=bins[t['split_features'][i]][rows]<=t['split_thresholds'][i]
                    nodes[rows]=np.where(left,t['left_children'][i],t['right_children'][i])
        assert np.all(np.take(t['node_types'],nodes)==1)
        u=np.take(t['leaf_values'],nodes)
        nxt=f+u
        l2=.5*d['config']['reg_lambda']*math.fsum(v*v for v in t['leaf_values'])
        complexity=d['config']['gamma']*t['node_types'].count(2)
        delta=math.fsum(loss(nxt)-loss(f))+l2+complexity
        close(step['change'],delta,math.fsum(loss(f)))
        assert delta<0 and step['change'] < -step['tolerance']
        if binary:
            z=(1-2*y)*f
            grad=(1-2*y)*np.exp(-np.logaddexp(0,-z))
            assert delta <= .0001*math.fsum(grad*u)+step['tolerance']
        else:
            close(step['alpha'],d['config']['learning_rate'])
            close(delta,math.fsum(u*(f-y+u*.5))+l2+complexity,math.fsum(loss(f)))
        f=nxt
    restored=type(model).from_bytes(model.to_bytes())
    predict=lambda a:a.predict_proba(x) if binary else a.predict(x)
    np.testing.assert_array_equal(predict(restored),predict(model))
    close(predict(model),np.exp(-np.logaddexp(0,-f)) if binary else f)
    return d, f

for a,b,n,lam,eta in [(1,1,20,0.,1.),(100,100,2000,1.,1.),(1,1,1000,0.,.05)]:
    x=np.repeat([0.,1.],[a+b,n-a-b]).reshape(-1,1)
    y=np.repeat([1.,0.],[a,n-a])
    m=fit(x,y,reg_lambda=lam,learning_rate=eta)
    d,f=replay(m,x,y)
    print('M1 mixed',n,'alpha',d['steps'][0]['alpha'],'loss',np.logaddexp(0,(1-2*y)*f).sum(),'delta',d['steps'][0]['change'])
    if n==20:assert d['steps'][0]['alpha']==.5
for eta in [.05,.25,.5,1.]:
    x=np.arange(10000.).reshape(-1,1)
    y=(x[:,0]==0).astype(float)
    start=time.perf_counter()
    m=fit(x,y,n_estimators=6,min_samples_split=4,reg_lambda=1.,learning_rate=eta)
    elapsed=time.perf_counter()-start
    d,f=replay(m,x,y)
    assert len(d['trees'])==6
    print('M1 imbalance',eta,'range',f.min(),f.max(),'diagnostic seconds',elapsed)
x=np.array([[-1.],[1.]])
y=x[:,0].copy()
m=fit(x,np.full(2,3.),True,gamma=.5,learning_rate=.1)
old=m.to_bytes()
try:m.fit(x,y)
except ValueError as e:assert 'no progress' in str(e)
else:raise AssertionError('M2 accepted +.31')
assert m.to_bytes()==old
print('M2 complexity rejection preserved bytes')
for eta in [.05,.25,.5,1.]:
    d,f=replay(fit(x,y,True,learning_rate=eta),x,y)
    close(f,eta*y)
    print('M2 full',eta,d['steps'][0]['change'])
for reg in [False,True]:
    x=np.repeat(np.arange(32.),8).reshape(-1,1)
    y=np.sin(x[:,0]) if reg else (x[:,0]<16).astype(float)
    replay(fit(x,y,reg,n_estimators=5,subsample=.65,reg_lambda=1.,learning_rate=.5),x,y)
print('duplicate bins and subsampling pass')
x=np.arange(256.).reshape(-1,1)
y=((37*x[:,0])%101)/128.+.125
for shift in [0.,1.,2.,1024.]:
    m=p.PKBoostRegressor(objective='mse')
    m.fit(x,y+shift)
    d,f=replay(m,x,y+shift)
    v=m.predict(x+.5)-shift
    f-=shift
    if shift==0:base=f.copy(); held=v.copy()
    gap=max(abs(f-base).max(),abs(v-held).max())
    print('translation',shift,gap,'trees',len(d['trees']))
    assert gap <= 64*np.finfo(float).eps*max(1,shift)*max(1,len(d['trees']))
x=np.arange(48.).reshape(-1,1)
y=np.sin(x[:,0]/5)+x[:,0]/20
o=y.copy();o[::6]+=100
for first,second in [(y,o),(o,y)]:
    m=p.PKBoostRegressor(objective='mse')
    m.fit(x,first)
    m.fit(x,second)
    fresh=p.PKBoostRegressor(objective='mse')
    fresh.fit(x,second)
    assert fresh.to_bytes()==m.to_bytes()
print('PASS MSE refit both orders')
x=np.zeros((8,1))
m=fit(x,np.tile([0.,1.],4))
assert np.all(m.predict_proba(x)==.5) and np.all(m.predict(x)==1)
print('PASS tie and unsplittable')
