"""Locked, synthetic input stresses. No refit, no test-label adaptation."""
import json,time,copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch,joblib
from problem3.continuous.src.common import BASE,dump
from problem3.continuous.src.data import Data,spectral_features,causal_process
from problem3.continuous.src.cpu import cpu_job
from problem3.continuous.src.evaluate import evaluate,aggregate
from problem3.phase3.src.train_nn import Corpus,predict
from problem3.phase3.src.networks import Forecast
from problem3.phase4.src.ensembles import Context
from problem3.phase2b.src.time_joint import TimeData
P=BASE/'phase5';F=BASE/'final'
CASES=['control','channel_dropout_0.05pct','band_gap_10channels','noise_0.5pct','brightness_drift_5pct','frame_dropout_1pct']

class Stressed(Data):
    def __init__(self,d,h,case):
        self.__dict__=d.__dict__.copy();self.z=d.z.copy();self.z[h]=d.z[h].copy();z=self.z[h];x=z['full'].astype(float).copy();w=np.linspace(340.535,1023.303,2047);rng=np.random.default_rng(2026+d.heats.index(h));n=len(x)
        if case=='channel_dropout_0.05pct':mask=rng.random(x.shape)<.0005
        elif case=='band_gap_10channels':mask=np.zeros(x.shape,bool);mask[:,1018:1028]=True
        else:mask=None
        if mask is not None:
            for i in range(n):good=~mask[i];x[i]=np.interp(w,w[good],x[i,good])
        if case=='noise_0.5pct':x=np.maximum(0,x+rng.normal(size=x.shape)*x.mean(1,keepdims=True)*.005)
        if case=='brightness_drift_5pct':x*=np.linspace(.95,1.05,n)[:,None]
        if case=='frame_dropout_1pct':
            missing=rng.random(n)<.01;missing[0]=False
            for i in range(1,n):
                if missing[i]:x[i]=x[i-1]
        # Stored float32 frame grid is also the baseline feature source; use exact
        # original derived arrays for control to avoid a second rounding transform.
        if case!='control':
            z.update({k:v.astype('float32') for k,v in spectral_features(x,w).items()});z['full']=x.astype('float32');z['fusion']=np.column_stack([z['process'],z['shape_bright']]).astype('float32');z['fusion_hist']=np.column_stack([z['process'],z['hist20']]).astype('float32')
    def x(self,h,feature,full=False):
        if feature=='time_joint_v1':a=np.column_stack([super().x(h,'time',True),super().x(h,'shape_bright',True)])
        elif feature=='time_hist5_v1':a=np.column_stack([super().x(h,'time',True),super().x(h,'hist5',True)])
        else:return super().x(h,feature,full)
        return a if full else a[self.z[h]['idx']]

class Predictor:
    def __init__(self,original):self.original=original;self.models={};self.values={}
    def clear(self):self.values={}
    def spec(self,s,d,h):
        if isinstance(s,list):return np.mean([self.spec(a,d,h) for a in s],0)
        ident=s['kind']+'|'+s['path']
        if ident in self.values:return self.values[ident]
        if ident not in self.models:
            if s['kind']=='cpu':self.models[ident]=joblib.load(Path(s['path'])/'model.joblib')
            elif s['kind']=='nn':
                a=torch.load(s['path'],map_location='cuda',weights_only=True);m=Forecast(a['config'],a['input_dim']).cuda();m.load_state_dict(a['state_dict']);self.models[ident]=(m,a['config'])
            else:raise ValueError('A legacy model requires its own fresh feature adapter; no selected Phase5 model is legacy')
        m=self.models[ident]
        if s['kind']=='cpu':v=np.maximum(0,m.predict(d,h))
        else:
            model,cfg=m;c=Corpus(d,cfg);v=predict(model,c,c.indices([h]));del c
        self.values[ident]=v;return v
    def callback(self,d,tr,cfg,h):
        path=cpu_job(self.original,tr,cfg);return self.spec(dict(kind='cpu',path=str(path)),d,h)

def run():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;d=Data();rows=[];checks=[];started=time.perf_counter()
    for h in d.heats:
        plan=json.loads((F/'models'/f'{h}_loho_plan.json').read_text());tr=plan['train'];predictor=Predictor(d);context=Context(d,tr,'fusion');original=np.load(F/'predictions'/f'{h}_loho_predictions.npz');base=original['time']
        for case in CASES:
            aug=Stressed(d,h,case);predictor.clear();context.data=aug;ens=context.predict(h,predictor=predictor.callback);values={'compatible_global':ens['global'],'equal_experts':ens['equal']}
            for task in ['pure','final','process']:
                q=np.empty_like(base)
                for j,s in enumerate(plan['outputs'][task]):
                    q[:,j]=ens[plan['ensembles'][s['ensemble']]['methods'][j]][:,j] if 'ensemble' in s else predictor.spec(s['model'],aug,h)[:,j]
                values[task]=q
            for name,p in values.items():
                rows+= [dict(r,stress=case) for r in evaluate(d,h,name,p,base,'5_robust')]
                if case=='control' and name in ['pure','final','process']:
                    error=float(np.max(abs(p-original[name])));checks.append(dict(heat=h,name=name,error=error,passed=error<3e-4));assert error<3e-4
            np.savez_compressed(P/'results'/f'{h}_stress_{case}.npz',**values);print('Stress',h,case,flush=True)
        del predictor;torch.cuda.empty_cache()
    df=pd.DataFrame(rows);df.to_csv(F/'tables/robustness_per_heat.csv',index=False);pd.concat([aggregate(z).assign(stress=s) for s,z in df.groupby('stress')]).to_csv(F/'tables/robustness_macro.csv',index=False);dump(P/'audit/robustness_checks.json',checks);dump(P/'audit/robustness_completion.json',dict(complete=True,heats=10,cases=CASES,seconds=time.perf_counter()-started,seed=2026,input_only=True,refits=0,scope='synthetic bounded stresses, not measured industrial fault probabilities',control_input='unmodified float32 cached frame grid',model_selection_changed=False))
if __name__=='__main__':run()
