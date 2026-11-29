import json
import numpy as np
import pytest
from problem3.phase6.src.spectral import GRID,W,BW,decompose,representations
from problem3.phase6.src.relations import condition_features,select_stable
from problem3.phase6.src.common import Archive,heat_moments
from problem3.continuous.src.data import spectral_features

def test_band_weights_match_actual_trapezoid_and_primitive_shape():
    rng=np.random.default_rng(6);x=rng.uniform(100,2000,(8,2047));f=spectral_features(x,GRID)
    np.testing.assert_allclose(W.sum(1),1,atol=1e-12)
    np.testing.assert_allclose(x@BW,f['brightness'][:,0],rtol=1e-12)
    np.testing.assert_allclose((x@W.T)/(x@BW)[:,None],f['shape'],rtol=1e-12)

def test_spatial_decomposition_reconstructs_nonnegative_spectrum():
    x=np.random.default_rng(4).uniform(100,2000,(5,2047));b,p=decompose(x)
    np.testing.assert_allclose(b+p,x,atol=1e-12);assert (p>=0).all() and (b>=0).all()

def test_no_future_frame_in_decomposition():
    x=np.random.default_rng(2).uniform(100,1000,(20,2047));y=x.copy();y[12:]*=100
    for a,b in zip(decompose(x),decompose(y)):np.testing.assert_array_equal(a[:12],b[:12])

def test_relative_peak_and_shape_invariant_to_intensity_multiplier():
    x=np.random.default_rng(2).uniform(100,1000,(7,2047));a=representations(x);b=representations(x*3)
    for k in ['shape64','background_shape64','peak_share64','peak_background_ratio64']:np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10)

def test_training_only_sign_selector_deterministic():
    r=np.full((9,8),.2);r[:3,0]=-.9;r[:,1]=.1
    med,agree,eligible,chosen=select_stable(r);assert not eligible[0] and not eligible[1];assert chosen==[2,3,4,5,6]

def test_reference_feature_statistics_do_not_read_query_future():
    ref=np.arange(40.)[:,None];f=np.c_[ref,ref**2];q=np.arange(10.)[:,None];x=np.zeros((10,2));mu,sd=heat_moments([ref]);a,_=condition_features(q,x,ref,f,mu,sd,k=3);xx=x.copy();xx[7:]=1e9;qq=q.copy();qq[7:]=1e9;b,_=condition_features(qq,xx,ref,f,mu,sd,k=3);np.testing.assert_array_equal(a[:7],b[:7])

def test_missing_existing_fit_raises_instead_of_training():
    a=Archive()
    with pytest.raises(FileNotFoundError):a.folder(['missing-heat'],dict(algorithm='ridge',feature='time',alpha=.1))

def test_original_native_channels_compose_regrid_and_band_integrals():
    from problem3.phase6.src.spectral import native_weights
    from problem3.phase2.src.features import regrid
    for w in [np.linspace(340.535,1027.963,2047),np.linspace(339.390,1023.303,2047)]:
        x=np.random.default_rng(8).uniform(500,2000,(5,2047));m=native_weights(w);expected=regrid(x,w,GRID)@np.vstack([W,BW]).T
        np.testing.assert_allclose(x@m.T,expected,rtol=1e-12,atol=1e-10)
