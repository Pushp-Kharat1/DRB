"""Run ordinary cases independently so baseline failures do not mask others."""
from unittest.mock import patch
import sys,traceback,json
with patch("urllib.request.urlopen",side_effect=RuntimeError("network blocked for verification")) as network:
    sys._drb_import_urlopen_mock=network
    import pkboost_sklearn,pkboost
    import test_api_closure
    print("native:",pkboost.__file__,flush=True)
    print("wrapper:",pkboost_sklearn.__file__,flush=True)
    results={}
    for name,fn,args in test_api_closure.cases():
        try:
            fn(*args)
        except Exception as exc:
            print("FAIL",name,repr(exc),flush=True)
            traceback.print_exc()
            results[name]={"passed":False,"error":repr(exc)}
        else:
            print("PASS",name,flush=True)
            results[name]={"passed":True}
    print(json.dumps(results),flush=True)
    if not all(r["passed"] for r in results.values()):
        raise SystemExit(1)
