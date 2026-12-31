"""Reconstructed ordinary-domain installed artifact witness; no excluded cases."""
import json
import pickle
import tempfile
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score,r2_score
import pkboost
from pkboost_sklearn import PKBoostClassifier, PKBoostRegressor, PKBoostAdaptiveClassifier
from pkboost_sklearn.classifier import PKBoostClassifier as LegacyClassifier
from pkboost_sklearn.regressor import PKBoostRegressor as LegacyRegressor
from pkboost_sklearn.multiclass import PKBoostMultiClass

rng=np.random.default_rng(4819)
X=np.ascontiguousarray(rng.normal(size=(96,3)))
y=(X[:,0]+0.2*X[:,1]>0).astype(float)
yr=3+2*X[:,0]-.5*X[:,1]
ym=np.digitize(X[:,0],[-.4,.4])
weights=np.linspace(.5,3,len(y))
def exact(a,b): np.testing.assert_array_equal(a,b)
def auto_seed():
    clf=PKBoostClassifier(auto=True,random_state=4823)
    clf.fit(X,y)
    assert json.loads(clf._model.to_json())['random_seed']==4823
    native=pkboost.PKBoostClassifier.auto()
    native.set_random_seed(4823)
    native.fit(X,y)
    exact(clf.predict_proba(X)[:,1],native.predict_proba(X))
    duplicate=clone(clf).fit(X,y)
    exact(clf.predict_proba(X),duplicate.predict_proba(X))
    before=clf.predict_proba(X)
    clf.fit(X,y)
    exact(before,clf.predict_proba(X))
def auto_unseeded_contract():
    clf=PKBoostClassifier(auto=True).fit(X,y)
    native=pkboost.PKBoostClassifier.auto()
    native.fit(X,y)
    a=json.loads(clf._model.to_json()); b=json.loads(native.to_json())
    for key in ('n_estimators','learning_rate','max_depth','min_samples_split','min_child_weight','reg_lambda','gamma','subsample','colsample_bytree','scale_pos_weight','random_seed'):
        assert a[key]==b[key],key
    assert a['random_seed'] is None
    p=clf.predict_proba(X)[:,1]
    assert np.all(np.isfinite(p))
    restored=pkboost.PKBoostClassifier.from_json(clf._model.to_json())
    exact(p,restored.predict_proba(X))
    assert restored.to_json()==clf._model.to_json()
def weighted_cls():
    clf=LegacyClassifier(auto_tune=False,n_estimators=5).fit(X,y)
    pred=clf.predict(X)
    alternate=pred.copy(); alternate[::3]=1-pred[::3]
    ref=accuracy_score(alternate,pred,sample_weight=weights)
    assert clf.score(X,alternate,sample_weight=weights)==ref
    assert clf.score(X,alternate)==accuracy_score(alternate,pred)
def weighted_reg():
    model=LegacyRegressor().fit(X,yr)
    assert model.score(X,yr,sample_weight=weights)==r2_score(yr,model.predict(X),sample_weight=weights)
    assert model.score(X,yr)==r2_score(yr,model.predict(X))
def weighted_multi():
    model=PKBoostMultiClass().fit(X,ym)
    assert model.score(X,ym,sample_weight=weights)==accuracy_score(ym,model.predict(X),sample_weight=weights)
    assert model.score(X,ym)==accuracy_score(ym,model.predict(X))
def list_monitor():
    labels=np.where(y==1,"yes","no")
    model=PKBoostAdaptiveClassifier().fit(X,labels)
    before=model.predict_proba(X)
    model.observe_batch(X,labels.tolist())
    exact(before,model.predict_proba(X))
    assert model.get_status()['metamorphosis_count']==0
def persistence():
    labels=np.where(y==1,'yes','no')
    model=PKBoostClassifier(auto=False,n_estimators=5,random_state=4823).fit(X,labels)
    restored=pickle.loads(pickle.dumps(model))
    exact(model.predict(X),restored.predict(X))
    exact(model.predict_proba(X),restored.predict_proba(X))
    with tempfile.TemporaryDirectory() as d:
        path=str(Path(d)/'model.json')
        model.save_model(path)
        loaded=PKBoostClassifier.load_model(path,classes=model.classes_,**model.get_params())
        exact(model.predict(X),loaded.predict(X))
        exact(model.predict_proba(X),loaded.predict_proba(X))
def repeated_regression():
    # Constant ordinary target removes nondeterministic fit effects.
    target=np.full(len(X),3.)
    model=PKBoostRegressor().fit(X,target)
    native=pkboost.PKBoostRegressor.auto()
    native.fit(X,target)
    expected=model.predict(X)
    exact(expected,native.predict(X))
    model.fit(X,target)
    native.fit(X,target)
    exact(expected,model.predict(X)); exact(expected,native.predict(X))
    try: model.fit(X,target,sample_weight=weights)
    except ValueError as e: assert 'sample_weight' in str(e)
    else: raise AssertionError('documented unsupported fit weights accepted')
    exact(expected,model.predict(X))
# Authentic historical model archives are exercised independently;
# raw fixture records are not included in the public source tree.
if __name__=='__main__':
    import traceback
    failures=0
    for fn in (auto_seed,weighted_cls,weighted_reg,weighted_multi,list_monitor,auto_unseeded_contract,persistence,repeated_regression):
        try: fn();print('PASS',fn.__name__,flush=True)
        except Exception: failures+=1;print('FAIL',fn.__name__,flush=True);traceback.print_exc()
    raise SystemExit(bool(failures))
