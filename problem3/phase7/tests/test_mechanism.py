import json
import numpy as np
import pytest
import joblib
from problem3.phase7.src.experiment_a import domain_groups,choose
from problem3.phase7.src.experiment_b import stable_selection
from problem3.phase7.src.correction import Correction
from problem3.phase7.src.data import Inputs,P
from problem3.phase7.src.inference import predict_A,predict_B

def test_domain_groups_only_training_wavelength_hashes():
    grids={'a':'grid1','b':'grid1','c':'grid2','test':'grid2'}
    assert domain_groups(['a','b','c'],grids)=={'grid1':['a','b'],'grid2':['c']}
    grids['test']='unseen';assert domain_groups(['a','b','c'],grids)=={'grid1':['a','b'],'grid2':['c']}

def test_residual_ridge_heat_weights_and_importable_checkpoint(tmp_path):
    x=[np.array([[0.],[1.],[2.]]),np.array([[3.],[4.]])];y=[np.array([1.,2.,3.]),np.array([3.,4.])];m=Correction(x,y);same=Correction([np.repeat(x[0],3,axis=0),x[1]],[np.repeat(y[0],3),y[1]]);np.testing.assert_allclose(m.predict(x[0]),same.predict(x[0]),atol=1e-12);p=tmp_path/'m.joblib';joblib.dump(m,p);np.testing.assert_array_equal(m.predict(x[0]),joblib.load(p).predict(x[0]));assert m.__class__.__module__=='problem3.phase7.src.correction'

def test_stability_signal_gate_has_no_heldout_argument():
    r=np.full((8,9),.3);r[:3,0]=-.7;r[:,1]=.1;chosen,median,same,eligible=stable_selection(r);assert not eligible[0] and not eligible[1];assert chosen==[2,3,4,5,6]

def test_unknown_grid_and_gamma_zero_are_global_fallbacks(monkeypatch):
    data=Inputs();outer=data.heats[0];meta=next(m for m in json.loads((P/'audit/A_context_manifest.json').read_text()) if m['feature']=='hist5' and len(m['train'])==9 and outer not in m['train']);data.grid_hash[outer]='new-unseen-grid';data.y=lambda *args: (_ for _ in ()).throw(AssertionError('inference cannot use labels'));p=predict_A(data,meta,outer)
    for alpha in [.001,.1,10.]:
        np.testing.assert_array_equal(p[f'A0|{alpha}'],p[f'A3|{alpha}|0'])
        np.testing.assert_array_equal(p[f'A0|{alpha}'],p[f'A2|{alpha}'])
        np.testing.assert_array_equal(p[f'A0|{alpha}'],p[f'A3|{alpha}|1.0'])

def test_actual_A_checkpoint_inference_matches_saved_predictions():
    data=Inputs();h=data.heats[0];meta=next(m for m in json.loads((P/'audit/A_context_manifest.json').read_text()) if m['feature']=='hist5' and len(m['train'])==9 and h not in m['train']);p=predict_A(data,meta,h);a=np.load(P/'results'/f'{h}_hist5_A_predictions.npz')
    for name,q in p.items():np.testing.assert_allclose(q,a[name],rtol=0,atol=1e-8)

def test_actual_B_checkpoint_load_and_label_free_prefix_inference():
    data=Inputs();h=data.heats[0];meta=next(m for m in json.loads((P/'audit/B_context_manifest.json').read_text()) if m['role']=='outer' and h not in m['train']);data.y=lambda *args: (_ for _ in ()).throw(AssertionError('labels forbidden'));before=predict_B(data,meta,h);archive=np.load(P/'results'/f'{h}_B_predictions.npz')
    for name,q in before.items():np.testing.assert_allclose(q,archive[name],rtol=0,atol=1e-8)
    data.z[h]['oxygen_raw']=data.z[h]['oxygen_raw'].copy();data.z[h]['oxygen_raw'][int(data.z[h]['idx'][80]):]+=1e8;data.spectral[h]=data.spectral[h].copy();data.spectral[h][80:]*=100;data.z[h]['hist5']=data.z[h]['hist5'].copy();data.z[h]['hist5'][data.z[h]['idx'][80:]]*=100
    after=predict_B(data,meta,h)
    for name in before:np.testing.assert_allclose(before[name][:80],after[name][:80],rtol=0,atol=1e-8)
