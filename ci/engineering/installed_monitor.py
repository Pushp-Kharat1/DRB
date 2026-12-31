"""Installed wheel smoke: public timestamp-free observation retains the incumbent.
Forced trigger and actual prospective candidate evaluation tested separately in Rust."""
import numpy as np
import pkboost
x = np.column_stack([np.arange(128,dtype=np.float64),np.arange(128,dtype=np.float64)%2])
y=x[:,1].copy()
m=pkboost.PKBoostAdaptive()
m.fit_initial(x,y,verbose=False)
before=np.asarray(m.predict_proba(x)).copy()
for _ in range(3):
    m.observe_batch(x, 1-y, verbose=False)
assert np.array_equal(m.predict_proba(x),before)
assert m.get_metamorphosis_count()==0
print("M005 installed legacy monitor: static incumbent exact")
