import json
import numpy as np
import pytest
from problem3.src.association import lag_corr,band_features,peak_diagnostics
from problem3.src.protocol import loho_folds,history_at,causal_window_indices,assert_train_only
from problem3.src.io import ROOT,CONFIG,load_heat,source_rows,sha256,validate_axes,metadata_compare

@pytest.mark.parametrize('k',[-20,-3,0,7,21])
def test_fft_matches_independent_pearson(k):
    rng=np.random.default_rng(31);x=10000+rng.normal(size=(400,5));y=20+rng.normal(size=400)
    a=max(0,-k);b=min(len(y),len(y)-k)
    expected=[np.corrcoef(x[a:b,j],y[a+k:b+k])[0,1] for j in range(5)]
    np.testing.assert_allclose(lag_corr(x,y,[k])[0],expected,atol=1e-11)

def test_positive_lag_means_future_target():
    rng=np.random.default_rng(4);x=rng.normal(size=500);y=np.r_[rng.normal(size=14),x[:-14]];lags=np.arange(-30,31)
    r=lag_corr(x,y,lags)[:,0];assert lags[np.argmax(r)]==14

def test_constant_and_no_overlap_remain_nan():
    assert np.isnan(lag_corr(np.ones(100),np.arange(100),[0,99],20)).all()

def test_band_integral_nonuniform_endpoints():
    w=np.array([0.,.1,2,3,5]);x=np.tile(2*w+3,(7,1))
    np.testing.assert_allclose(band_features(x,w,[[.5,4.5]]),8.)

def test_band_outside_grid_rejected():
    with pytest.raises(ValueError):band_features(np.ones((5,4)),np.arange(4),[[-1,2]])

def test_prefix_is_invariant_to_future_perturbation():
    rng=np.random.default_rng(1);x=rng.normal(size=(100,9));t=np.arange(100)*.5;other=x.copy();other[31:]=1e9
    np.testing.assert_array_equal(history_at(x,t,15),history_at(other,t,15))
    np.testing.assert_allclose(band_features(history_at(x,t,15),np.arange(9),[[0,8]]),band_features(history_at(other,t,15),np.arange(9),[[0,8]]))

def test_windows_have_no_future_features_or_padding():
    x,y=causal_window_indices(100,11,20);assert x.min()==0 and y.max()==99
    assert np.all(y-x[:,-1]==20) and np.all(x<=x[:,-1,None])

def test_nested_group_isolation_and_test_coverage():
    heats=[r['heat_id'] for r in source_rows()];folds=loho_folds(heats)
    assert [f['test'][0] for f in folds]==heats
    for f in folds:
        assert len(f['train'])==9 and not set(f['train'])&set(f['test'])
        for inner in f['inner']:
            assert len(inner['train'])==8 and not set(inner['train'])&set(inner['validation']+f['test'])
            assert_train_only(inner['train'],f['train'],f['test'])
    with pytest.raises(ValueError):assert_train_only(heats,folds[0]['train'],folds[0]['test'])

def test_peak_boundary_and_weak_are_not_reliable_labels():
    p=peak_diagnostics(np.linspace(0,.3,241),np.arange(-120,121),CONFIG)
    assert 'weak' in p['status'] and 'boundary' in p['status']

def test_metadata_structure_and_numeric_contract():
    assert metadata_compare({'a':24.771890671},{'a':24.771890655})
    with pytest.raises(ValueError):metadata_compare({'a':25.},{'a':24.})
    with pytest.raises(ValueError):metadata_compare({'a':True},{'a':False})

@pytest.mark.parametrize('heat',[r['heat_id'] for r in source_rows()])
def test_real_interfaces_and_source_fingerprints(heat):
    audit=json.loads((ROOT/'problem3/audit/source_audit.json').read_text());r=next(x for x in audit['records'] if x['heat_id']==heat)
    assert sha256(ROOT/r['raw_path'])==r['raw_sha256']
    assert sha256(ROOT/f'problem1/final/data/{heat}_interface.npz')==r['q1_sha256']
    assert sha256(ROOT/f'problem2/final/data/{heat}_q2_processed.npz')==r['q2_sha256']
    a,b=load_heat(heat);assert validate_axes(a,b)
    assert np.isfinite(a['raw']).all() and np.isfinite(b['co_raw']).all()
    # Future leak risks must be propagated, never relabeled causal.
    assert bool(a['offline'])
    b['time']=b['time']+.5
    with pytest.raises(ValueError):validate_axes(a,b)

def test_q1_continuous_model_node_identity_and_domain():
    import importlib.util
    from problem3.src.io import frozen_path
    p=frozen_path('q1','problem1/v3/src/interface.py');spec=importlib.util.spec_from_file_location('frozen_q1_interface',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    a,_=load_heat('6B03205');s=m.Spectrum(a['time'],a['wavelength'],a['reconstructed'],a['raw'])
    i=np.array([0,50,1478]);j=np.array([0,1000,2046])
    np.testing.assert_allclose(s.evaluate(a['time'][i],a['wavelength'][j]),a['reconstructed'][np.ix_(i,j)])
    with pytest.raises(ValueError):s.evaluate([-1],a['wavelength'][0])
    assert s.raw_until(20)['offline_reconstruction_included'] is False

def test_q1_manifest_difference_is_only_verified_filename_alias():
    r=json.loads((ROOT/'problem3/audit/q1_manifest_comparison.json').read_text())
    assert len(r['changes'])==1 and r['changes'][0]['heat_id']=='6B03205'
    assert r['changes'][0]['field']=='source_file'
    assert r['changes'][0]['same_raw_sha256']=='8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c'
