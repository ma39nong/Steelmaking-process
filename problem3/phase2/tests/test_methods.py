import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from problem3.phase2.src.features import causal_clean,regrid,history_features,source_indices
from problem3.phase2.src.probes import simpls,equal_heat_moments,SmallRidge

def test_simpls_single_matches_independent_nipals():
    rng=np.random.default_rng(41);x=rng.normal(size=(240,13));y=x[:,:3]@np.array([3.,2.,1.])+rng.normal(size=240)
    x=(x-x.mean(0))/x.std(0);y=y-y.mean();C=x.T@x/len(x);D=x.T@y/len(x);R=simpls(C,D,5);b=R@np.linalg.solve(R.T@C@R,R.T@D)
    ref=PLSRegression(n_components=5,scale=False,tol=1e-12,max_iter=1000).fit(x,y)
    np.testing.assert_allclose(x@b,ref.predict(x).ravel(),atol=1e-7)

def test_simpls_joint_scores_orthogonal_and_full_ols():
    rng=np.random.default_rng(3);x=rng.normal(size=(300,8));y=rng.normal(size=(300,2));x-=x.mean(0);y-=y.mean(0);C=x.T@x/300;D=x.T@y/300
    R=simpls(C,D,8);np.testing.assert_allclose(R.T@C@R,np.eye(8),atol=1e-8)
    b=R@np.linalg.solve(R.T@C@R,R.T@D);np.testing.assert_allclose(x@b,x@np.linalg.lstsq(x,y,rcond=None)[0],atol=1e-8)

def test_heat_equal_ridge_matches_direct_weighted_system():
    rng=np.random.default_rng(8);xs={'a':rng.normal(size=(25,7)),'b':rng.normal(size=(60,7))};ys={h:rng.normal(size=(len(x),2)) for h,x in xs.items()};m=SmallRidge(xs,ys,['a','b']);alpha=.1
    X=np.concatenate([((x-m.mu)/m.sd)/np.sqrt(2*len(x)) for x in xs.values()]);Y=np.concatenate([(ys[h]-m.mean)/np.sqrt(2*len(xs[h])) for h in xs]);B=np.linalg.solve(X.T@X+alpha*np.eye(7),X.T@Y)
    np.testing.assert_allclose(m.coefficient(alpha),B,atol=1e-10)

def test_history_rates_and_no_future_dependence():
    t=np.arange(100)*.5;z=np.column_stack([3*t+4,2*t-1]);h=history_features(z,10)
    np.testing.assert_allclose(h[9:,-2:],np.tile([3,2],(91,1)),atol=1e-12)
    other=z.copy();other[51:]=1e8;np.testing.assert_allclose(history_features(other,40)[:51],history_features(z,40)[:51],equal_nan=True)

def test_causal_clean_future_poison_and_saturation():
    rng=np.random.default_rng(2);w=np.linspace(340,1020,61);x=500+rng.normal(size=(100,61));x[30,25]=65535;x[50,20]=30000
    clean,mask=causal_clean(x,w);assert clean[30,25]==65535;assert mask[50,20]
    for cut in [5,30,70]:
        other=x.copy();other[cut+1:]=rng.normal(size=other[cut+1:].shape)*1e7
        a,m=causal_clean(other,w);np.testing.assert_array_equal(a[:cut+1],clean[:cut+1]);np.testing.assert_array_equal(m[:cut+1],mask[:cut+1])

def test_regrid_is_same_frame_linear_and_no_extrapolation():
    w=np.array([0.,.2,1,2]);x=np.array([2*w+4,3*w+5]);g=np.linspace(.1,1.9,13);np.testing.assert_allclose(regrid(x,w,g),np.array([2*g+4,3*g+5]))
    with pytest.raises(ValueError):regrid(x,w,[-1,0])

def test_shared_source_support_for_every_lead_and_history():
    n=775;idx=source_indices(n);assert idx[0]==59 and idx[-1]+120==n-1
    for L in [1,5,10,20,40,60]:assert (idx-L+1>=0).all()

class FakeData:
    def __init__(self,poison=False):
        rng=np.random.default_rng(101);self.heats=[f'synthetic{i}' for i in range(10)];self.targets={};self.arrays={}
        for i,h in enumerate(self.heats):
            x=rng.normal(size=(80,12));y=np.empty((80,9,2))
            for k in range(9):y[:,k,:]=x[:,:2]+rng.normal(size=(80,2))*.2
            if poison and i==9:x=x*1e8;y=y*1e8
            self.arrays[h]=x;self.targets[h]=dict(idx=np.arange(80),y_raw=y,y_clean=y.copy(),time=np.arange(80)*.5)
    def x(self,h,kind='spectrum',mode='raw'):return self.arrays[h]
    def y(self,h,k,label='raw'):return self.targets[h]['y_'+label][:,k,:]

@pytest.mark.parametrize('family,dim',[('F0',0),('F1_equal',0),('F2',4),('F3_single',4),('F3_joint',4)])
def test_test_heat_poison_cannot_change_fitted_transform_or_coefficients(family,dim):
    from problem3.phase2.src.probes import Moments,fit_probe
    a,b=FakeData(),FakeData(True);train=a.heats[:8]
    m=fit_probe(Moments(a),train,family,dim,.1,2,0);n=fit_probe(Moments(b),train,family,dim,.1,2,0)
    np.testing.assert_allclose(m.space.mu,n.space.mu,atol=0);np.testing.assert_allclose(m.coef,n.coef,atol=0)
    assert m.space.train==tuple(sorted(train))

def test_prefix_history_equals_direct_windows():
    rng=np.random.default_rng(7);z=rng.normal(size=(140,9))
    for L in [5,10,20,40,60]:
        actual=history_features(z,L);w=np.lib.stride_tricks.sliding_window_view(z,L,axis=0);t=(np.arange(L)-(L-1)/2)*.5
        expected=np.column_stack([z[L-1:],w.mean(-1),w.std(-1),np.einsum('npl,l->np',w,t)/(t@t)])
        np.testing.assert_allclose(actual[L-1:],expected,atol=2e-12)
