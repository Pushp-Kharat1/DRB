"""Fresh ordinary-domain Phase8.1 checks. No network and no adaptive observation."""
import pickle
import numpy as np
from unittest.mock import patch
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def binary():
    X,y = make_classification(n_samples=120,n_features=6,n_redundant=0,n_informative=4,random_state=814)
    return X,np.asarray(y)

def regression_data():
    X,y=make_regression(n_samples=90,n_features=4,noise=1.0,random_state=881)
    return X,y

def primary():
    from pkboost_sklearn import PKBoostClassifier
    return PKBoostClassifier(n_estimators=12, max_depth=3, subsample=1.0, colsample_bytree=1.0, random_state=55)

def test_classifier_tags():
    clf=primary()
    assert is_classifier(clf)
    assert clone(clf).get_params()==clf.get_params()

def test_classifier_finite_scorers(binary):
    X,y=binary
    pipe=Pipeline([("norm", StandardScaler()),("clf",primary())])
    scores=cross_val_score(pipe,X,y,cv=3,scoring="roc_auc",error_score="raise")
    assert np.isfinite(scores).all()
    assert ((scores>=0)&(scores<=1)).all()

def test_classifier_signed_margin_and_native_parity(binary):
    import pkboost
    X,y=binary
    clf=primary().fit(X,y)
    params=clf.get_params()
    params.pop("auto")
    params["random_seed"]=params.pop("random_state")
    native=pkboost.PKBoostClassifier(**params)
    native.fit(X,y.astype(float))
    p=clf.predict_proba(X)
    np.testing.assert_array_equal(p[:,1],native.predict_proba(X))
    np.testing.assert_array_equal(p.sum(axis=1),np.ones(len(X)))
    d=clf.decision_function(X)
    assert np.any(p[:,1]<0.5) and np.any(p[:,1]>0.5)
    np.testing.assert_array_equal(d,p[:,1]-.5)
    np.testing.assert_array_equal(clf.predict(X),clf.classes_[(d>=0).astype(int)])
    assert roc_auc_score(y,d)==roc_auc_score(y,p[:,1])

def test_binary_label_equivariance_and_eval(binary,labels):
    X,y=binary
    labels=np.asarray(labels)
    encoded=primary().fit(X[:90],y[:90],eval_set=(X[90:],y[90:]))
    relabel=primary().fit(X[:90],labels[y[:90]],eval_set=(X[90:],list(labels[y[90:]])))
    np.testing.assert_array_equal(relabel.classes_,labels)
    np.testing.assert_array_equal(encoded.predict_proba(X),relabel.predict_proba(X))
    np.testing.assert_array_equal(relabel.predict(X),labels[encoded.predict(X)])
    # Existing native JSON persistence carries thresholds but original labels need an explicit argument.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path=str(Path(tmp)/"fit.json")
        relabel.save_model(path)
        loaded=type(relabel).load_model(path,classes=labels)
        np.testing.assert_array_equal(loaded.predict_proba(X),relabel.predict_proba(X))
        np.testing.assert_array_equal(loaded.predict(X),relabel.predict(X))
    restored=pickle.loads(pickle.dumps(relabel))
    np.testing.assert_array_equal(restored.predict_proba(X),relabel.predict_proba(X))
    np.testing.assert_array_equal(restored.classes_,labels)

def test_primary_regressor_alias_and_r2(regression_data):
    import pkboost
    from pkboost_sklearn import PKBoostRegressor
    X,y=regression_data
    assert is_regressor(PKBoostRegressor())
    for auto in (True,False):
        est=PKBoostRegressor(auto=auto)
        assert clone(est).get_params()==est.get_params()
        est.fit(X[:70],y[:70],eval_set=(X[70:].copy(),y[70:].tolist()))
        pred=est.predict(X)
        assert np.isfinite(pred).all()
        assert est.score(X,y)==r2_score(y,pred)
    scores=cross_val_score(PKBoostRegressor(),X,y,cv=2,scoring="r2",error_score="raise")
    assert np.isfinite(scores).all()

def test_legacy_classifier_submodule(binary):
    from pkboost_sklearn.classifier import PKBoostClassifier
    X,y=binary
    labels=np.asarray(["bad","good"])
    est=PKBoostClassifier(n_estimators=12, max_depth=3, auto_tune=False).fit(X,labels[y])
    assert is_classifier(est)
    assert clone(est).get_params()==est.get_params()
    np.testing.assert_array_equal(est.predict(X),est.classes_[np.argmax(est.predict_proba(X),axis=1)])

def test_legacy_regressor_submodule(regression_data):
    from pkboost_sklearn.regressor import PKBoostRegressor
    X,y=regression_data
    est=PKBoostRegressor(auto_tune=False)
    assert is_regressor(est)
    assert clone(est).get_params()==est.get_params()
    est.fit(X,y)
    assert np.isfinite(est.predict(X)).all()
    assert est.score(X,y)==r2_score(y,est.predict(X))

def test_multiclass_export_encoding_nonmutating_fit():
    from pkboost_sklearn import PKBoostMultiClass
    from pkboost_sklearn.multiclass import PKBoostMultiClass as Direct
    assert PKBoostMultiClass is Direct
    X,indices=make_classification(n_samples=120,n_features=6,n_classes=3,n_clusters_per_class=1,n_informative=4,n_redundant=0,random_state=912)
    labels=np.asarray(["aa","bb","cc"])
    est=Direct()
    assert is_classifier(est)
    est.fit(X,labels[indices])
    assert est.n_classes is None
    assert clone(est).n_classes is None
    proba=est.predict_proba(X)
    assert proba.shape==(len(X),3) and np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1),1.0)
    np.testing.assert_array_equal(est.predict(X),labels[np.argmax(proba,axis=1)])

def test_adaptive_fitted_surface_no_activation(binary):
    from pkboost_sklearn import PKBoostAdaptiveClassifier
    X,y=binary
    est=PKBoostAdaptiveClassifier()
    assert is_classifier(est)
    est.fit(X,y)
    state=est.get_status()
    assert state["metamorphosis_count"]==0
    assert isinstance(state["state"],str)
    p=est.predict_proba(X)
    assert p.shape==(len(X),2) and np.isfinite(p).all()
    # No observe_batch call, no promotion/rollback functionality tested.

def test_no_import_update_network():
    # Suite executed via pytest launcher that records a fail-closed urlopen mock before imports.
    import sys
    assert hasattr(sys,"_drb_import_urlopen_mock")
    assert sys._drb_import_urlopen_mock.call_count==0


def cases():
    b=binary()
    r=regression_data()
    yield "classifier_tags",test_classifier_tags,()
    yield "classifier_finite_scorers",test_classifier_finite_scorers,(b,)
    yield "classifier_signed_margin_and_native_parity",test_classifier_signed_margin_and_native_parity,(b,)
    for labels in [("negative","positive"),(-1,0),(2,4)]:
        yield f"label_equivariance_eval_{labels}",test_binary_label_equivariance_and_eval,(b,labels)
    yield "primary_regressor",test_primary_regressor_alias_and_r2,(r,)
    yield "legacy_classifier",test_legacy_classifier_submodule,(b,)
    yield "legacy_regressor",test_legacy_regressor_submodule,(r,)
    yield "multiclass_export",test_multiclass_export_encoding_nonmutating_fit,()
    yield "adaptive_initial_only",test_adaptive_fitted_surface_no_activation,(b,)
    yield "no_import_network",test_no_import_update_network,()
