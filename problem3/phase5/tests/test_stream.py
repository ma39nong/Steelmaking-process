import inspect,json
import numpy as np
import pytest
from problem3.phase5.src.runtime import FrameFeatures,Forecaster,GRID
from problem3.continuous.src.data import spectral_features,causal_process

def packet(f,i,h='a',oxygen=None):return f.update(h,i*.5,GRID,np.full(2047,1000.+i),float(i*2 if oxygen is None else oxygen))

def test_warmup_and_heat_isolation():
    f=FrameFeatures()
    for i in range(59):assert packet(f,i) is None
    assert packet(f,59) is not None
    assert packet(f,0,'b') is None and f.count==1

def test_clock_and_shape_reject():
    f=FrameFeatures();packet(f,0)
    with pytest.raises(ValueError):packet(f,2)
    with pytest.raises(ValueError):f.update('new',0,GRID,np.ones(5),0)

def test_missing_frame_only_uses_past():
    f=FrameFeatures()
    for i in range(60):packet(f,i)
    before=f.previous.copy();a=f.update('a',30.,GRID,np.full(2047,np.nan),np.nan)
    assert np.array_equal(a['full'],before.astype('float32')) and f.oxygen[-1]==118
    with pytest.raises(ValueError):FrameFeatures().update('a',0,GRID,np.full(2047,np.nan),0)

def test_partial_channel_interpolation_current_only():
    f=FrameFeatures();s=2*GRID+1;s[700:710]=np.nan
    f.update('a',0,GRID,s,0);assert np.allclose(f.previous,2*GRID+1)

def test_future_input_poison_does_not_change_prefix():
    rng=np.random.default_rng(8);x=rng.uniform(800,1200,(100,2047));o=np.arange(100.)*2;xp=x.copy();op=o.copy();xp[80:]*=100;op[80:]=1e8
    a=spectral_features(x,GRID);b=spectral_features(xp,GRID)
    for k in a:assert np.array_equal(a[k][:80],b[k][:80],equal_nan=True)
    for k,v in causal_process(np.arange(100)*.5,o).items():assert np.array_equal(v[:80],causal_process(np.arange(100)*.5,op)[k][:80])

def test_forecast_api_excludes_labels_and_end_time():
    args=inspect.signature(Forecaster.update).parameters
    assert set(args)=={'self','heat','time_s','w','spectrum','oxygen'}
    source=inspect.getsource(Forecaster)
    assert 'Data(' not in source and 'load_heat' not in source and '.y(' not in source

def test_real_checkpoint_inference_is_label_free_and_pure_counter_independent(monkeypatch):
    from problem3.continuous.src.common import BASE
    from problem3.continuous.src.data import Data
    from problem3.src.io import load_heat
    h='6B03205';a,b=load_heat(h)
    monkeypatch.setattr(Data,'y',lambda *args,**kwargs: (_ for _ in ()).throw(AssertionError('labels forbidden in inference')))
    left=Forecaster(BASE/'final/models'/f'{h}_loho_plan.json',tasks=['pure']);right=Forecaster(BASE/'final/models'/f'{h}_loho_plan.json',tasks=['pure'])
    for i in range(61):
        x=left.update(h,a['time'][i],a['wavelength'],a['raw'][i]);y=right.update(h,a['time'][i],a['wavelength'],a['raw'][i],1e8+i)
    np.testing.assert_array_equal(x['predictions']['pure'],y['predictions']['pure'])

def test_full10_deployment_checkpoint_plan_runs():
    from problem3.continuous.src.common import BASE
    from problem3.src.io import load_heat
    a,b=load_heat('6C02108');f=Forecaster(BASE/'final/models/full10_plan.json')
    for i in range(60):r=f.update('new-unseen-id',a['time'][i],a['wavelength'],a['raw'][i],b['oxygen_cumulative_raw'][i])
    assert r['warm'] and set(r['predictions'])=={'pure','final','time','process'}
    assert all(np.isfinite(v).all() and len(v)==6 for v in r['predictions'].values())
