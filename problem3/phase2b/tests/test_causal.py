import numpy as np
from problem3.continuous.src.data import causal_process
from problem3.phase2.src.features import history_features

def test_process_uses_no_future_counter_or_final_total():
    t=np.arange(120)*.5;o=t*5;other=o.copy();other[61:]+=1e8
    a=causal_process(t,o);b=causal_process(t,other)
    for k in a:np.testing.assert_array_equal(a[k][:61],b[k][:61])
    np.testing.assert_allclose(a['process'][20:,-2],.5)

def test_history_current_prefix_and_heat_boundary():
    a=np.arange(200).reshape(100,2);b=a.copy();b[70:]=999999
    np.testing.assert_allclose(history_features(a,20)[:70],history_features(b,20)[:70],equal_nan=True)
    assert np.isnan(history_features(a,60)[:59]).all()
