"""Fresh ordinary-domain test: direct extension against independent scalar model interpreter.
Only genuine trained JSON, no edits or malformed fixtures. Separate fit/evaluation coordinates.
Additional v3 fixture. The original Phase 8 test stays unchanged.
The stored leaves are applied coefficients. Multiplying by eta again would shrink twice.
"""
import hashlib
import json
import math
import tempfile
from pathlib import Path
import numpy as np
import pkboost

def digest(a):
    return hashlib.sha256(np.asarray(a,dtype='<f8').tobytes()).hexdigest()

def equal(a,b,what):
    assert np.array_equal(a,b), (what, np.max(np.abs(a-b)))
def dataset(seed,n):
    r=np.random.default_rng(seed)
    x=r.normal(size=(n,4))
    x[:,2]=r.integers(-6,7,n)*2**-54  # finite ordinary representable tiny-spaced values.
    y=(x[:,0] + 0.6*x[:,1] + .08*(x[:,2]*2**54) + r.normal(0,.25,n)>.6).astype(float)
    assert 0 < y.sum() < n
    return x,y

def classifier(n,seed):
    return pkboost.PKBoostClassifier(n_estimators=n,learning_rate=.11,max_depth=2,
      min_samples_split=6,min_child_weight=.1,reg_lambda=.7,gamma=0.,
      subsample=.83,colsample_bytree=.8,scale_pos_weight=1.0,random_seed=seed)

def average_precision(y,p):
    # Direct threshold-count AP; no dependency on implementation sorting.
    total=float(sum(y));score=0.;previous=0.
    for cutoff in sorted(set(p),reverse=True):
        pos=sum(float(v) for v in y[p>=cutoff]); count=int(np.count_nonzero(p>=cutoff))
        recall=pos/total
        score+=(recall-previous)*(pos/count)
        previous=recall
    return score

def predict_from_saved(saved,x):
    hb=saved["histogram"]
    assert hb["bin_convention"]=="consistent_lower_bound"
    out=[]
    for row in x:
        # Definition of lower_bound; linear reference independent from binary-search implementation.
        binned=[next((i for i,e in enumerate(edges) if e>=float(v)),len(edges)-1)
                for edges,v in zip(hb["bin_edges"],row)]
        margin=saved["base"]
        for t in saved["trees"]:
            node=0
            while t["node_types"][node]==2:
                j=t["split_features"][node]
                node=(t["left_children"] if binned[j]<=t["split_thresholds"][node] else
                      t["right_children"])[node]
            assert t["node_types"][node]==1
            margin+=t["leaf_values"][node]
        out.append(1.0/(1.0+math.exp(-margin)))
    return np.array(out)

def close_oracle(p,q):
    # math.exp and Rust exp may differ by last bit, accumulation checked through saved exact state.
    assert np.max(np.abs(p-q))<=2e-15

def main():
    records=[]
    for seed in [8321,8353,8363]:
        x,y=dataset(seed,320); v,z=dataset(seed+10000,97)
        candidates={}
        aps=[]
        best=-math.inf
        chosen=None
        for n in [1,20,40,43]:
            m=classifier(n,seed);m.fit(x,y,verbose=False)
            p=m.predict_proba(v);ap=average_precision(z,p)
            candidates[n]=(m,p,ap)
            aps.append(ap)
            smooth=sum(aps[-3:])/len(aps[-3:])
            if smooth>best+1e-5:
                best=smooth;chosen=n
        val=classifier(43,seed);val.fit(x,y,v,z,verbose=False)
        snapshot=val.to_json(); saved=json.loads(snapshot)
        assert val.get_n_trees()==chosen
        assert saved["version"]==3
        assert saved["best_iteration"]+1==chosen
        assert abs(saved["best_score"]-best)<=2e-14
        selected_state=json.loads(candidates[chosen][0].to_json())
        assert saved["trees"]==selected_state["trees"]
        assert saved["histogram"]==selected_state["histogram"]
        equal(val.predict_proba(v),candidates[chosen][1],"validation-selected prefix")
        # Include every exact observed edge and immediate adjacent representable query.
        queries=[v]
        for j,edges in enumerate(saved["histogram"]["bin_edges"]):
            e=np.asarray(edges)
            assert np.all(e[1:]>e[:-1])
            for ep in (e,np.nextafter(e,-np.inf),np.nextafter(e,np.inf)):
                rows=np.repeat(v[:1],len(ep),axis=0);rows[:,j]=ep;queries.append(rows)
        q=np.concatenate(queries)
        p=val.predict_proba(q)
        close_oracle(p,predict_from_saved(saved,q))
        clones=[pkboost.PKBoostClassifier.from_json(snapshot),
                pkboost.PKBoostClassifier.from_bytes(val.to_bytes())]
        with tempfile.TemporaryDirectory() as d:
            fn=str(Path(d)/"model.json");val.save(fn)
            clones.append(pkboost.PKBoostClassifier.load(fn))
            for clone in clones:
                assert clone.to_json()==snapshot
                equal(clone.predict_proba(q),p,"persistence threshold query")
        # New valid fit on disjoint coordinates with different schema (3 vs 4 features) and scale.
        xx,yy=dataset(seed+20000,287);xx=xx[:,:3].copy();xx[:,0]+=31
        vv,zz=dataset(seed+30000,111);vv=vv[:,:3].copy();vv[:,0]+=31
        fresh=classifier(43,seed);fresh.fit(xx,yy,vv,zz,verbose=False)
        expected=fresh.to_json();fp=fresh.predict_proba(vv)
        for obj in [val,*clones]:
            obj.fit(xx,yy,vv,zz,verbose=False)
            assert obj.to_json()==expected
            equal(obj.predict_proba(vv),fp,"successful refit must replace trained state")
        records.append({"seed":seed,"checkpoints":[1,20,40,43],"checkpoint_AP":aps,
            "selected":chosen,"selected_smoothed_AP":best,"boundary_queries":len(q),
            "persistence_forms":3,"ordinary_refits":4,"old_predictions_sha256":digest(p),"refit_predictions_sha256":digest(fp)})
    print("RESULT "+json.dumps(records,sort_keys=True))
if __name__=="__main__":
    main()
