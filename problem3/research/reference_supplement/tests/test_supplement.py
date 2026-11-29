import json
import numpy as np
import pytest
from problem3.research.reference_supplement.src.vip import vip_from_moments
from problem3.research.reference_supplement.src.history import history_input,available
from problem3.research.reference_supplement.src.common import P,CACHE
from problem3.phase2.src.features import history_features
from problem3.continuous.src.data import causal_process

def test_vip_known_orthogonal_case():
    v,ss=vip_from_moments(np.eye(3)[:,:2],np.eye(2),np.array([2.,1.]))
    assert np.allclose(v,np.sqrt([2.4,.6,0])) and np.allclose(ss,[4,1])

def test_vip_projection_scale_invariance():
    R=np.array([[1.,2],[3,1],[2,3]]);G=np.eye(2);c=np.array([2.,4.]);s=np.array([2.,-.7])
    v,_=vip_from_moments(R,G,c);u,_=vip_from_moments(R*s,G*np.outer(s,s),c*s)
    assert np.allclose(v,u)

def test_nonorthogonal_scores_rejected():
    with pytest.raises(ValueError):vip_from_moments(np.eye(2),np.array([[1,.2],[.2,1]]),np.ones(2))

@pytest.mark.parametrize('gas',['co','co2'])
@pytest.mark.parametrize('heat',['6B03205','6B03206','6B03270','6B03271','6C02057','6C02058','6C02059','6C02060','6C02107','6C02108'])
def test_saved_vip_training_boundary(heat,gas):
    m=np.load(CACHE/f'{heat}_{gas}_vip_moments.npz');assert heat not in m['training_heats'] and len(m['training_heats'])==9
    assert abs(np.mean(m['VIP']**2)-1)<1e-12

@pytest.mark.parametrize('cutoff',[59,100,150])
def test_history_future_perturbation(cutoff):
    x=np.arange(200.)**2;t=np.arange(200)*.5;i=np.array([cutoff]);a=history_input(x,i,t,t[i]);x[cutoff:]=-1e10
    assert np.array_equal(a,history_input(x,i,t,t[i]));assert a[0,0]==(cutoff-1)**2

def test_late_historical_record_rejected():
    x=np.arange(100.);t=x*.5;arrival=t.copy();arrival[58]=40
    with pytest.raises(ValueError):history_input(x,np.array([59]),arrival,np.array([29.5]))

def test_no_history_across_heat_start():
    with pytest.raises(ValueError):history_input(np.arange(30.),np.array([5]),np.arange(30.)*.5,np.array([2.5]))

def test_unconfirmed_realtime_gate_closed():
    with pytest.raises(ValueError):available({'raw_history_available':True,'source':'archive only'})

def test_explicit_retrospective_authorization_distinct_from_realtime():
    a=json.loads((P/'configs/history_authorization.json').read_text());assert available(a)
    assert not a['raw_history_available'] and not a['observation_timestamp_is_availability_time']

@pytest.mark.parametrize('length',[5,20,60])
def test_inherited_optical_history_future_perturbation(length):
    rng=np.random.default_rng(20);x=rng.normal(size=(150,66));a=history_features(x,length)[80].copy();x[81:]+=1e8
    assert np.array_equal(a,history_features(x,length)[80])

def test_inherited_process_future_perturbation():
    t=np.arange(150)*.5;v=np.arange(150)*2.;a=causal_process(t,v)['process'][80].copy();v[81:]=1e8
    assert np.array_equal(a,causal_process(t,v)['process'][80])

def test_markdown_display_equations_untouched():
    from problem3.research.reference_supplement.src.markdown_math import normalize
    b=chr(92);s=b+'['+'\n'+b+'exp(-E/theta)\n'+b+']\n'
    assert normalize(s)==s

def test_markdown_inline_normalization_preserves_links():
    from problem3.research.reference_supplement.src.markdown_math import normalize
    b=chr(92);s='Input (a_g(t)'+b+') and [source](source.md)\n'
    assert normalize(s)=='Input $a_g(t)$ and [source](source.md)\n'
