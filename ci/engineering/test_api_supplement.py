"""Independent, ordinary-domain follow-up cases; no security/unsafe-path tests."""
import numpy as np
import json,traceback,sys
from unittest.mock import patch
from sklearn.datasets import make_classification, make_regression
from sklearn.base import clone
from test_api_closure import primary

def test_weight_contract_transaction():
    X,y=make_classification(n_samples=128,n_features=6,n_informative=4,n_redundant=0,random_state=99)
    clf=primary().fit(X,y)
    before=clf.predict_proba(X).copy()
    before_classes=clf.classes_.copy()
    before_n_trees=clf.n_trees_
    weight=np.linspace(1.0,8.0,len(X))
    try:
        clf.fit(X,y,sample_weight=weight)
    except ValueError as e:
        assert "sample_weight" in str(e)
    else:
        # Preserve direct evidence of baseline ignored fit weights.
        np.testing.assert_array_equal(clf.predict_proba(X),before)
        raise AssertionError("Valid nonuniform sample_weight accepted with bit-identical seeded predictions")
    np.testing.assert_array_equal(clf.predict_proba(X),before)
    np.testing.assert_array_equal(clf.classes_,before_classes)
    assert clf.n_trees_==before_n_trees

def test_regressor_real_alias_fit():
    from pkboost_sklearn import PKBoostRegressor
    X,y=make_regression(n_samples=72,n_features=4,random_state=231)
    reg=PKBoostRegressor().fit(X,y)
    assert np.isfinite(reg.predict(X)).all()

def test_native_wrapper_repeated_fit_matches_fresh():
    X,y=make_classification(n_samples=120,n_features=6,n_informative=4,n_redundant=0,random_state=8104)
    incumbent=primary().fit(X,y)
    fresh=clone(incumbent).fit(X,y)
    incumbent.fit(X,y)
    np.testing.assert_array_equal(incumbent.predict_proba(X),fresh.predict_proba(X))
    np.testing.assert_array_equal(incumbent.classes_,fresh.classes_)
    assert incumbent.n_trees_==fresh.n_trees_

def test_regressor_weight_and_seed_disclosure():
    from pkboost_sklearn import PKBoostRegressor
    X,y=make_regression(n_samples=72,n_features=4,random_state=232)
    for est,fit_kwargs,expected in [
        (PKBoostRegressor(random_state=7),{},"random_state"),
        (PKBoostRegressor(),{"sample_weight":np.ones(len(X))},"sample_weight")]:
        try:
            est.fit(X,y,**fit_kwargs)
        except ValueError as e:
            assert expected in str(e)
        else:
            raise AssertionError(f"{expected} silently accepted by wrapper without native support")

def test_manual_updater_no_network():
    import pkboost_sklearn as p
    n=sys._network.call_count
    assert p.check_for_updates() is None
    assert sys._network.call_count==n

if __name__=="__main__":
    with patch("urllib.request.urlopen",side_effect=RuntimeError("network blocked")) as network:
        sys._network=network
        import pkboost_sklearn,pkboost
        print("native:",pkboost.__file__,"wrapper:",pkboost_sklearn.__file__,flush=True)
        result={}
        for fn in [test_weight_contract_transaction,test_regressor_real_alias_fit,test_native_wrapper_repeated_fit_matches_fresh,test_regressor_weight_and_seed_disclosure,test_manual_updater_no_network]:
            try:
                fn()
            except Exception as exc:
                traceback.print_exc()
                result[fn.__name__]={"passed":False,"error":repr(exc)}
                print("FAIL",fn.__name__,flush=True)
            else:
                result[fn.__name__]={"passed":True}
                print("PASS",fn.__name__,flush=True)
        print(json.dumps(result),flush=True)
        if not all(r["passed"] for r in result.values()): raise SystemExit(1)
