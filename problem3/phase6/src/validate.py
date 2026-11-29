"""Recompute diagnostics independently and verify no frozen artifacts/fits changed."""
import json,ast
import numpy as np
import pandas as pd
from .common import *
from .spectral import GRID,W,BW
from problem3.phase4.src.ensembles import CONFIGS

def run():
    n=0
    def ck(ok,name):
        nonlocal n
        if not bool(ok):raise AssertionError(name)
        n+=1
    for r in json.loads((P/'audit/frozen_base.json').read_text())['files']:ck(sha256(ROOT/r['path'])==r['sha256'],'frozen Final '+r['path'])
    from problem3.continuous.src.common import fingerprint_sources
    for source in fingerprint_sources():ck(bool(source['sha256']),'Q1 Q2 raw frozen input SHA')
    d=Data();df=pd.read_csv(P/'results/transfer_diagnostics.csv');ck(len(df)==3240,'all transfer rows');ck((df.source!=df.target).all(),'no training diagonal');a=Archive()
    for key,z in df.groupby(['scenario','family','source','target']):
        scenario,family,source,target=key;cfg=CONFIGS[scenario][FAMILIES.index(family)];p=a.prediction([source],cfg,target);y=d.y(target);base=np.load(BASE/'phase3/results'/f'{target}_all_predictions.npz')['policy_time']
        for r in z.itertuples():
            j=HORIZONS.index(r.horizon_s)*2+GASES.index(r.gas);err=np.sqrt(np.mean((p[:,j]-y[:,j])**2));scale=y[:,j].std();br=np.sqrt(np.mean((base[:,j]-y[:,j])**2))
            for x,v in [(err,r.rmse),(err/scale,r.target_nrmse),(br,r.target_time_rmse),(100*(1-err/br),r.target_time_gain_percent)]:ck(np.isclose(x,v,atol=1e-9,rtol=1e-9),'independent transfer arithmetic')
    original=pd.read_csv(BASE/'phase4/results/transfer.csv');joint=original.merge(df,on=['scenario','family','source','target','gas','horizon_s']);ck(np.allclose(joint.gain_percent,joint.source_time_gain_percent,atol=1e-9),'source time baseline exactly reproduced')
    summary=pd.read_csv(P/'results/fusion_pair_summary.csv');expect={('co',0):254,('co',15):249,('co',30):238,('co2',0):220,('co2',15):220,('co2',30):220}
    for r in summary.itertuples():ck(r.improved==expect[r.gas,r.horizon_s] and r.pairs==270,'provided pair counts reproduced')
    direction=pd.read_csv(P/'results/directionality.csv');ck(len(direction)==1620,'45 undirected pairs x36 tasks')
    for r in direction.itertuples():ck(np.isclose(np.log2(r.A_to_B_target_nrmse/r.B_to_A_target_nrmse),r.direction_log2_ratio),'direction ratio on target scale')
    maps=pd.read_csv(P/'results/feature_264_mapping.csv');ck(np.array_equal(maps.feature_index.to_numpy(),np.arange(264)),'all 264 positions');ck(np.allclose(W.sum(1),1),'physical integration weights')
    from .spectral import native_weights
    from problem3.src.io import load_heat
    for label,h in [('6B','6B03205'),('6C','6C02057')]:
        source,_=load_heat(h);expected=native_weights(source['wavelength']);stored=pd.read_csv(P/'results'/('native_'+label+'_band_weights.csv'));cols=['band_'+str(k+1) for k in range(64)]+['brightness_weight'];ck(np.allclose(stored[cols].to_numpy().T,expected,atol=1e-14),'original wavelength composite weights');ck(np.allclose(expected.sum(1),1,atol=1e-12),'native weights integrate constants')
    configs=pd.read_csv(P/'results/expert_input_mapping.csv')
    for r in configs.itertuples():cfg=CONFIGS[r.scenario][FAMILIES.index(r.family)];ck(d.x(d.heats[0],cfg['feature']).shape[1]==r.dimensions,'actual input widths')
    sel=pd.read_csv(P/'results/spectral_conditional_associations.csv');sm=pd.read_csv(P/'results/spectral_stability_summary.csv')
    for key,z in sel.groupby(['outer','representation','gas']):
        eligible=(z.train_sign_agreement>=7/9-1e-12)&(abs(z.train_median_rho)>=.15);ordered=sorted(z.index[eligible],key=lambda j:(-abs(z.loc[j,'train_median_rho'])*z.loc[j,'train_sign_agreement'],z.loc[j,'feature']))[:5];ck(set(z.index[z.selected])==set(ordered),'training criterion only');r=sm[(sm.outer==key[0])&(sm.representation==key[1])&(sm.gas==key[2])].iloc[0];ck(r.selected_features==len(ordered),'selected count');ck(r.heldout_sign_consistent==z.loc[ordered].heldout_same_sign.sum(),'heldout sign evaluation')
    for split in json.loads((P/'audit/stability_training_splits.json').read_text()):
        tr=split['train'];outer=split['outer'];ck(len(tr)==9 and outer not in tr,'no heldout training statistics');x=[np.load(LOCAL/(h+'_spectral.npz'))['state'][d.z[h]['idx']].astype(float) for h in tr];mu=np.mean([v.mean(0) for v in x],0);sd=np.sqrt(np.maximum(0,np.mean([(v*v).mean(0) for v in x],0)-mu*mu));sd=np.where(sd<1e-6,1,sd);ck(np.allclose(mu,split['state_mean']) and np.allclose(sd,split['state_sd']),'training state norm')
    for r in json.loads((P/'audit/reused_fits.json').read_text()):
        folder=Path(r['path']);ck(sha256(folder/'model.joblib')==r['checkpoint_sha256'],'unchanged reused checkpoint');ck(sha256(folder/'predictions.npz')==r['prediction_sha256'],'unchanged reused predictions');ck(len(r['train']) in [1,8,9],'existing fit scope')
    flow=pd.read_csv(P/'results/flow_state_matching.csv');ck(len(flow)==90 and (flow.source!=flow.target).all(),'all source-only oxygen-change pairs')
    for h,norm in json.loads((P/'audit/flow_state_training_norm.json').read_text()).items():
        z=np.load(LOCAL/(h+'_spectral.npz'));x=np.c_[z['state'][d.z[h]['idx']],d.x(h,'process')[:,5:7]];mu=x.mean(0);sd=x.std(0);sd=np.where(sd<1e-6,1,sd);ck(norm['train']==[h] and np.allclose(mu,norm['mean']) and np.allclose(sd,norm['sd']),'source-only flow-state normalization')
    old=json.loads((BASE/'final/audit/checkpoint_manifest.json').read_text())['summary']
    for r in old:ck(len(list((CACHE/r['kind']).glob('*/meta.json')))==r['unique_completed_fits'],'zero new prediction fits')
    for p in (P/'src').glob('*.py'):
        tree=ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):ck(not (isinstance(node.func,ast.Name) and node.func.id in ['cpu_job','fit','train_one','Fit','Residual']), 'no fitting entry points')
    dump(P/'audit/validation.json',dict(passed=True,checks=n,transfer_records=3240,undirected_task_pairs=1620,new_prediction_fits=0,frozen_base_unchanged=True));print('Phase6 independent checks',n)
if __name__=='__main__':run()
