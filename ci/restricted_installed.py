"""Permanent release-boundary cases. Run with python -I against installed wheel."""
from pathlib import Path
import importlib, json, pickle, sys, tempfile
import numpy as np
import pkboost as n
import pkboost_sklearn as sk
from sklearn.base import clone
from sklearn.pipeline import Pipeline

for mod in n, sk:
    assert Path(sys.prefix) in Path(mod.__file__).resolve().parents
x = np.arange(192.,dtype=float).reshape(96,2)
y = (np.arange(96)%3==0).astype(float)
kw = dict(n_estimators=3, max_depth=3, min_samples_split=4, subsample=1., colsample_bytree=1.)
C=sk.PKBoostClassifier
errors=[]

def reject(name, f):
    try:
        f()
    except (TypeError, ValueError, AttributeError, ImportError) as e:
        print("REJECT", name, type(e).__name__)
    else:
        errors.append(name)
        print("OPEN", name)

for cls in C,n.PKBoostClassifier:
    for p in [dict(scale_pos_weight=3.),dict(auto=True),dict(class_weight="balanced")]:
        reject(str(cls)+str(p),lambda:cls(**p))
for alias in "classifier","regressor","multiclass":
    reject(alias,lambda:importlib.import_module("pkboost_sklearn."+alias))
for name in "PKBoostAdaptive","PKBoostMultiClass":
    reject(name,lambda:getattr(n,name))
for cls in sk.PKBoostRegressor,n.PKBoostRegressor:
    reject("implicit regression",lambda:cls())
    reject("Huber",lambda:cls(objective="huber"))
reject("native auto",lambda:n.PKBoostClassifier.auto())
m=C(random_state=42,**kw).fit(x,y)
reject("set_params",lambda:m.set_params(scale_pos_weight=3.))
reject("pipeline",lambda:Pipeline([("a",m)]).set_params(a__scale_pos_weight=3.))
m.scale_pos_weight=3.
reject("clone",lambda:clone(m))
reject("pickle",lambda:pickle.loads(pickle.dumps(m)))
reject("field refit",lambda:m.fit(x,y))
if "--observe" in sys.argv:
    print("HISTORICAL", errors)
    sys.exit(0)
assert n.RESTRICTED_V1
for v in [True, np.array(1.), [1.]]:
    reject("native scalar enforcement", lambda:n.PKBoostClassifier(scale_pos_weight=v))
reject("explicit native Huber",lambda:n.PKBoostRegressor(objective="huber"))
reject("explicit native auto",lambda:n.PKBoostRegressor(objective="auto"))
reject("alias weight",lambda:sk.sklearn_interface.PKBoostClassifier(scale_pos_weight=3.))
from pkboost_sklearn.sklearn_interface import PKBoostClassifier
assert PKBoostClassifier is C
reject("adaptive placeholder",lambda:sk.sklearn_interface.PKBoostAdaptiveClassifier())
for cls,opts in [(C,{}),(sk.PKBoostRegressor,dict(objective="mse"))]:
    m=cls(random_state=42,**opts,**kw)
    target=y if cls is C else x[:,0]-5
    reject("failed first",lambda:m.fit(x,target[:-1]))
    assert not hasattr(m,"_model")
    m.fit(x,target)
    before=m._model.to_bytes()
    pred=m.predict(x)
    def unchanged():
        assert before==m._model.to_bytes()
        np.testing.assert_array_equal(pred,m.predict(x))
    reject("nested mixed update",lambda:m.set_params(n_estimators=6,auto=True))
    assert m.n_estimators==3
    for field in ("class_weight", "sample_weight", "histogram_bins"):
        setattr(m,field,3)
        reject(field,lambda:m.fit(x,target))
        delattr(m,field)
        unchanged()
    reject("sample",lambda:m.fit(x,target,sample_weight=y))
    reject("validation",lambda:m.fit(x,target,eval_set=(x[:,:1],target)))
    reject("nonfinite",lambda:m.fit(x+np.inf,target))
    reject("width",lambda:m.predict(x[:,:1]))
    reject("native target",lambda:m._model.fit(x,target[:-1]))
    reject("unpaired",lambda:m._model.fit(x,target,x))
    reject("native sample",lambda:m._model.fit(x,target,sample_weight=y))
    reject("unversioned",lambda:m._model.restore(b'{}'))
    for key,value in [("version",1),("version",2),("version",4),("best_iteration",100000),("best_score",42.),("width",3),("fitted",False),("extra",1),("objective","auto")]:
        doc=json.loads(before)
        doc[key]=value
        reject(key,lambda:m._model.restore(json.dumps(doc).encode()))
    doc=json.loads(before)
    doc["config"]["scale_pos_weight"]=3
    reject("nested weight",lambda:m._model.restore(json.dumps(doc).encode()))
    reject("wrapper legacy",lambda:m.__setstate__({}))
    unchanged()
    assert pickle.loads(pickle.dumps(m._model)).to_bytes()==before
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict(x),pred)
    with tempfile.TemporaryDirectory() as d:
        path=str(Path(d)/"state")
        m.save_model(path)
        np.testing.assert_array_equal(cls.load_model(path).predict(x),pred)
        reject("restore override",lambda:cls.load_model(path, scale_pos_weight=3.))
        reject("restore class mismatch",lambda:cls.load_model(path,classes=[1,2]))
        m._model.save(path)
        assert type(m._model).load(path).to_bytes()==before
    m.fit(x,target)
    unchanged()
    np.testing.assert_array_equal(clone(m).fit(x,target).predict(x),pred)
    if cls is C:
        assert m.predict_proba(x).shape==(96,2)
        np.testing.assert_array_equal(m.predict(x),m._model.predict(x))
        np.testing.assert_array_equal(m.predict(x),m.predict(x[::-1])[::-1])
assert not errors,errors
print("PASS restricted lifecycle")
