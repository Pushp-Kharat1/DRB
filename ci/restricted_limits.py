"""Exercise restricted JSON limits on ordinary fitted models."""
import json, tempfile, pickle
from pathlib import Path
import numpy as np
import pkboost as p
from pkboost_sklearn import PKBoostClassifier, PKBoostRegressor
x=np.column_stack([np.arange(40.), np.arange(40.)[::-1]])
y=(x[:,0]>=20).astype(float)
for cls,opts in [(PKBoostClassifier,{}),(PKBoostRegressor,dict(objective="mse"))]:
    m=cls(n_estimators=1, max_depth=1, min_samples_split=2, random_state=42,
          subsample=1.,colsample_bytree=1.,**opts).fit(x,y,eval_set=(x,y))
    state=m.__getstate__()
    native=m._model
    old=native.to_bytes()
    pred=m.predict(x)
    assert json.loads(old)["stop"]=="Limit"
    with tempfile.TemporaryDirectory() as base:
        path=Path(base)/"model"
        for key in ("Validation","columns","order","histogram","indices","nodes"):
            d=json.loads(old)
            tree=d["trees"][0]
            if key=="Validation":d["stop"]=key
            if key=="columns":tree["feature_indices"]=[tree["split_features"][0]]
            if key=="order":tree["feature_indices"].reverse()
            if key=="histogram":d["histogram"]["bin_edges"][0]=list(range(34))
            if key=="indices":tree["feature_indices"]=list(range(4097))
            if key=="nodes":tree["node_types"]=[0]*131073
            data=json.dumps(d).encode()
            path.write_bytes(data)
            for f in (lambda:native.from_json(data.decode()), lambda:native.from_bytes(data),
                      lambda:native.load(str(path)), lambda:native.restore(data),
                      lambda:m.__setstate__((1,state[1],data,state[3]))):
                try:f()
                except ValueError:pass
                else:raise AssertionError(key)
                assert old==m._model.to_bytes()
                np.testing.assert_array_equal(m.predict(x),pred)
            m.save_model(str(path))
            payload=json.loads(path.read_bytes())
            payload[2]=data.decode()
            path.write_text(json.dumps(payload))
            try:cls.load_model(str(path))
            except ValueError:pass
            else:raise AssertionError(key)
            print(cls.__name__,key,"6 routes rejected, state preserved")
    assert pickle.loads(pickle.dumps(m))._model.to_bytes()==old
