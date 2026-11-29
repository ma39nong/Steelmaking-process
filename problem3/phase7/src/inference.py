"""Fresh label-free inference from saved A/B context checkpoints for audit/reuse."""
import json
from pathlib import Path
import numpy as np
import joblib
from scipy.special import softmax
from .data import Inputs
from .experiment_a import ALPHAS,GAMMAS
from .experiment_b import ALPHAS as B_ALPHAS,BANKS,conditional_bank

def load_linear(folder):return joblib.load(json.loads((Path(folder)/'meta.json').read_text())['checkpoint'])

def predict_A(data,meta,target):
    paths=[(p,json.loads((Path(p)/'meta.json').read_text())) for p in meta['model_folders']];train=meta['train'];feature=meta['feature'];old=next(c for c in json.loads((Path(__file__).resolve().parents[2]/'phase4/audit/context_manifest.json').read_text()) if c['scenario']=='spectral' and sorted(c['train'])==sorted(train));out={}
    def find(heats,cfg,role):
        entries=[p for p,r in paths if sorted(r['train'])==sorted(heats) and r['config']==cfg and r['role']==role];assert len(entries)==1,(heats,cfg,role,entries);return load_linear(entries[0])
    for alpha in ALPHAS:
        cfg=dict(algorithm='ridge',feature=feature,alpha=alpha);base=np.maximum(0,find(train,cfg,'ordinary').predict(data,target));z=(data.x(target,'shape_bright')-old['mu'])/old['sd'];dist=np.mean((z[:,None,:]-np.asarray(old['group_centers']['2'])[None,:,:])**2,-1);w=softmax(-dist,axis=1);group=np.stack([np.maximum(0,find(g,cfg,'ordinary').predict(data,target)) for g in meta['groups']],axis=1);out[f'A0|{alpha}']=base;out[f'A1_soft|{alpha}']=np.sum(w[:,:,None]*group,1);out[f'A1_hard|{alpha}']=group[np.arange(len(z)),dist.argmin(1)];members=meta['domain_members'].get(data.grid_hash[target],[])
        if len(members)>=2:out[f'A2|{alpha}']=np.maximum(0,find(members,cfg,'ordinary').predict(data,target));delta=find(members,cfg,'domain_oof_residual').predict(data,target)
        else:out[f'A2|{alpha}']=base;delta=np.zeros_like(base)
        for gamma in GAMMAS:out[f'A3|{alpha}|{gamma}']=np.maximum(0,base+gamma*delta)
    return out

def predict_B(data,meta,target):
    base=np.maximum(0,load_linear(meta['process_full']).predict(data,target))[:,:2];models=joblib.load(meta['checkpoint']);q,_=conditional_bank(data,meta['train'],target,np.array(meta['state_mean']),np.array(meta['state_sd']));out={'process':base};state=np.column_stack([m.predict(data.state(target)) for m in models['state_models']])
    for a in B_ALPHAS:out[f'state|{a}']=np.maximum(0,base+a*state)
    for name in BANKS:
        delta=np.column_stack([m.predict(q[:,meta['selection'][name][j]['feature_indices']]) if m is not None else np.zeros(len(base)) for j,m in enumerate(models['models'][name])])
        for a in B_ALPHAS:out[f'{name}|{a}']=np.maximum(0,base+a*delta)
    return out
