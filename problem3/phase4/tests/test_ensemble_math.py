import numpy as np
from problem3.phase4.src.ensembles import simplex,grouping

def test_simplex_stacking_is_nonnegative_unit_sum_and_oof_solver():
    rng=np.random.default_rng(31);p=rng.normal(size=(240,3));y=.3*p[:,0]+.7*p[:,1];w=np.full(240,1/240);a=simplex(p,y,w)
    assert (a>=0).all();np.testing.assert_allclose(a.sum(),1,atol=1e-10);np.testing.assert_allclose(p@a,y,atol=1e-5)

def test_tiny_groups_merge_or_fallback():
    x=np.r_[np.zeros((5,3)),np.ones((2,3))*3,np.ones((1,3))*12];labels=grouping(x,3)
    assert all((labels==k).sum()>=2 for k in set(labels))
