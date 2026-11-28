"""Finite, matched-budget input and history ablations; no changes to final selector."""
import json,concurrent.futures
import numpy as np
import pandas as pd
import torch
from problem3.continuous.src.common import BASE,dump,HORIZONS,GASES
from problem3.continuous.src.data import Data
from problem3.continuous.src.cpu import cpu_job,all_train_sets
from problem3.continuous.src.evaluate import evaluate,aggregate
from problem3.phase3.src.train_nn import Corpus
from problem3.phase3.src.run_gpu import safe_fit
P=BASE/'phase5';F=BASE/'final'
class NoFlowData(Data):
    def __init__(self):super().__init__();self.tag+='-noflow-v1'
    def x(self,h,feature,full=False):
        x=super().x(h,feature,full).copy()
        if feature in ['process','fusion','fusion_hist']:x[:,5:7]=0
        return x

CPU_CFG={**{f'R_TO_{a}':dict(algorithm='ridge',feature='time_oxygen',alpha=a) for a in [.001,.1,10.]},'L_TO':dict(algorithm='lgbm',feature='time_oxygen')}
D=None
def init_worker():
    global D
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);D=Data()
def worker(args):return str(cpu_job(D,*args))

def refit(data,cfg,outer):
    corpus=Corpus(data,cfg);tr=[h for h in data.heats if h!=outer];best=[];meta=[]
    for val in tr:
        folder=safe_fit(data,corpus,[h for h in tr if h!=val],cfg,42,val);r=json.loads((folder/'meta.json').read_text());best.append(r['best_epoch']);meta.append(r)
    folder=safe_fit(data,corpus,tr,cfg,42,epochs=max(1,int(np.median(best))));meta.append(json.loads((folder/'meta.json').read_text()));pred=np.load(folder/'predictions.npz')[outer];del corpus;torch.cuda.empty_cache();return pred,meta

def run():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;data=Data();noFlow=NoFlowData();choice=pd.read_csv(BASE/'phase3/results/choices.csv');metadata=[];rows=[];inner=[]
    jobs=[(tr,cfg) for tr in all_train_sets(data.heats) for cfg in CPU_CFG.values()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init_worker) as pool:paths=list(pool.map(worker,jobs))
    for outer in data.heats:
        a=np.load(BASE/'phase3/results'/f'{outer}_all_predictions.npz');base=a['policy_time'];pure42=np.empty_like(data.y(outer));nohist=np.empty_like(pure42);relevant=choice[(choice.outer==outer)&(choice.group=='spectral')].sort_values('column');preds={}
        for name in relevant.chosen.unique():
            cfg=json.loads((BASE/'phase3/audit'/f'{name}_completion.json').read_text())['config'];new=dict(cfg)
            if new['feature'].startswith('hist'):new['feature']='shape_bright'
            new['history']=1
            if new==cfg:preds[name]=a[name]
            else:preds[name],m=refit(data,new,outer);metadata+=m
        for _,r in relevant.iterrows():j=int(r.column);pure42[:,j]=a[r.chosen][:,j];nohist[:,j]=preds[r.chosen][:,j]
        cfg=json.loads((BASE/'phase3/audit/Process_MLP_completion.json').read_text())['config'];nf,m=refit(noFlow,cfg,outer);metadata+=m
        tr=[h for h in data.heats if h!=outer];cv=[]
        for val in tr:
            fit=[h for h in tr if h!=val];_,scale=data.train_moments(fit)
            for name,c in CPU_CFG.items():
                p=np.load(cpu_job(data,fit,c)/'predictions.npz')[val];rmse=np.sqrt(np.mean((p-data.y(val))**2,0))
                for j in range(6):cv.append(dict(outer=outer,validation=val,candidate=name,column=j,nrmse=float(rmse[j]/scale[j]),rmse=float(rmse[j])))
        inner+=cv;R_TO=np.empty_like(pure42)
        for j in range(6):
            names=[n for n in CPU_CFG if n.startswith('R_TO')];n=min(names,key=lambda n:np.mean([r['nrmse'] for r in cv if r['candidate']==n and r['column']==j]));R_TO[:,j]=np.load(cpu_job(data,tr,CPU_CFG[n])/'predictions.npz')[outer][:,j]
        L_TO=np.load(cpu_job(data,tr,CPU_CFG['L_TO'])/'predictions.npz')[outer];R_P=np.empty_like(pure42);oldcv=pd.read_csv(BASE/'phase2b/results/inner_metrics.csv');old=np.load(BASE/'phase2b/results'/f'{outer}_predictions.npz')
        for j in range(6):
            z=oldcv[(oldcv.outer==outer)&(oldcv.column==j)&oldcv.candidate.isin(['P_a001','P_a1','P_a10'])].groupby('candidate').nrmse.mean();n=z.idxmin();R_P[:,j]=old[n][:,j]
        values=dict(pure_history_full42=pure42,pure_history_removed42=nohist,process_mlp_full42=a['Process_MLP'],process_mlp_no_flow42=nf,process_lgbm_full=old['L_P'],process_lgbm_no_flow=L_TO,process_ridge_full=R_P,process_ridge_no_flow=R_TO)
        for name,p in values.items():rows+=evaluate(data,outer,name,p,base,'5_ablation')
        np.savez_compressed(P/'results'/f'{outer}_ablation_predictions.npz',**values);print('Ablations',outer,flush=True)
    df=pd.DataFrame(rows);df.to_csv(F/'tables/ablation_per_heat.csv',index=False);aggregate(df).to_csv(F/'tables/ablation_macro.csv',index=False);pd.DataFrame(inner).to_csv(P/'results/ablation_cpu_inner.csv',index=False);dump(P/'audit/ablation_nn_jobs.json',metadata);dump(P/'audit/ablation_cpu_jobs.json',[json.loads((__import__('pathlib').Path(p)/'meta.json').read_text()) for p in paths]);dump(P/'audit/ablation_completion.json',dict(complete=True,heats=10,history_family_choice='original training-selected pure family; full42 vs independently early-stopped no-history42; FFT/other nonhistory inputs unchanged',flow='paired fixed MLP and LightGBM; Ridge alpha independently tuned for both sides',final_selector_changed=False))
if __name__=='__main__':run()
