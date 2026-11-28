"""Fully nested context construction, finite ensemble comparison and transfer audit."""
import json,time,concurrent.futures,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,dump,key,HORIZONS,GASES,state
from problem3.continuous.src.data import Data
from problem3.continuous.src.cpu import all_train_sets
from problem3.continuous.src.evaluate import evaluate,aggregate
from .ensembles import Context,STRATEGIES,CONFIGS,predict_fixed,TIME
P=BASE/'phase4';_DATA=None

def init():
    global _DATA
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);_DATA=Data()
def context_job(args):
    tr,scenario=args;ident=key(dict(phase4=True,train=tr,scenario=scenario));state(ident,'running',kind='ensemble',train=tr,scenario=scenario)
    try:
        c=Context(_DATA,tr,scenario);state(ident,'completed',kind='ensemble',train=tr,scenario=scenario,checkpoint=str(c.folder/'context.json'));return str(c.folder)
    except Exception as exc:state(ident,'failed',train=tr,scenario=scenario,error=repr(exc));raise

def run():
    start=time.perf_counter();data=Data();tasks=[(tr,scenario) for tr in all_train_sets(data.heats) for scenario in ['spectral','fusion']];contexts=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for i,p in enumerate(pool.map(context_job,tasks,chunksize=1),1):
            contexts.append(p)
            if i%5==0:print('Phase4 contexts',i,'/',len(tasks),flush=True)
    cv=[];outerrows=[];choices=[];selected_by_group={}
    for outer in data.heats:
        tr=[h for h in data.heats if h!=outer]
        for scenario in ['spectral','fusion']:
            errors={name:[] for name in STRATEGIES};ratios={name:[] for name in STRATEGIES};innerpred={}
            for val in tr:
                fit=[h for h in tr if h!=val];context=Context(data,fit,scenario);pred=context.predict(val);_,scale=data.train_moments(fit)
                for name in STRATEGIES:
                    rmse=np.sqrt(np.mean((pred[name]-data.y(val))**2,0));br=np.sqrt(np.mean((pred['time_baseline']-data.y(val))**2,0));errors[name].append(rmse/scale);ratios[name].append(rmse/br)
                    for j in range(6):cv.append(dict(outer=outer,validation=val,scenario=scenario,candidate=name,column=j,gas=GASES[j%2],horizon_s=HORIZONS[j//2],rmse=float(rmse[j]),nrmse=float(rmse[j]/scale[j]),ratio=float(rmse[j]/br[j]),context=context.signature))
            context=Context(data,tr,scenario);pred,extra=context.predict(outer,True);base=pred['time_baseline'];selected=np.empty_like(base);selectedWeights=np.zeros((len(base),len(tr),6));cols=[]
            for j in range(6):
                name=min(STRATEGIES,key=lambda n:(np.mean(errors[n],0)[j],STRATEGIES.index(n)));selected[:,j]=pred[name][:,j];cols.append(name);choices.append(dict(outer=outer,scenario=scenario,column=j,gas=GASES[j%2],horizon_s=HORIZONS[j//2],chosen=name,inner_score=float(np.mean(errors[name],0)[j]),inner_relative_time=float(np.mean(ratios[name],0)[j]),context=context.signature))
                if name in extra['weights']:selectedWeights[:,:,j]=extra['weights'][name][:,:,j]
                elif name.startswith('blend_'):
                    alpha=float(name.split('_')[1]);selectedWeights[:,:,j]=extra['weights']['hybrid_1.0'][:,:,j]*alpha*(~extra['ood'])[:,None]
            pred['selected']=selected;selected_by_group[outer,scenario]=selected
            for name,p in pred.items():
                outerrows.extend(evaluate(data,outer,scenario+'__'+name,p,base,'4'))
                if name=='selected':outerrows.extend(evaluate(data,outer,scenario+'__'+name,p,base,'4','clean'))
            np.savez_compressed(P/'results'/f'{outer}_{scenario}_predictions.npz',source_idx=data.z[outer]['idx'],source_time=data.z[outer]['time_axis'][data.z[outer]['idx']],**pred)
            np.savez_compressed(P/'results'/f'{outer}_{scenario}_routing.npz',source_family_predictions=extra['source_family'].astype('float32'),global_family_predictions=extra['global_family'].astype('float32'),distance=extra['distance'].astype('float32'),ood=extra['ood'],selected_local_weights=selectedWeights.astype('float32'),**{n:w.astype('float32') for n,w in extra['weights'].items()},**{'groups'+k+'_'+name:w.astype('float32') for k,g in extra['groups'].items() for name,w in g.items()});dump(P/'results'/f'{outer}_{scenario}_context.json',context.serialize());print('Phase4 evaluated',outer,scenario,cols,flush=True)
    # Fixed-family descriptive transfer matrices. Diagonal is deliberately N/A.
    transfer=[]
    for scenario in ['spectral','fusion']:
        for f,cfg in enumerate(CONFIGS[scenario]):
            for source in data.heats:
                _,scale=data.train_moments([source])
                for target in data.heats:
                    if source==target:continue
                    p=predict_fixed(data,[source],cfg,target);b=predict_fixed(data,[source],TIME[1],target);err=np.sqrt(np.mean((p-data.y(target))**2,0));base=np.sqrt(np.mean((b-data.y(target))**2,0))
                    for j in range(6):transfer.append(dict(scenario=scenario,family=['Ridge','ExtraTrees','LightGBM'][f],source=source,target=target,gas=GASES[j%2],horizon_s=HORIZONS[j//2],rmse=float(err[j]),nrmse=float(err[j]/scale[j]),gain_percent=float(100*(1-err[j]/base[j]))))
    df=pd.DataFrame(outerrows);df.to_csv(P/'results/outer_metrics.csv',index=False);aggregate(df).to_csv(P/'results/macro_metrics.csv',index=False);pd.DataFrame(cv).to_csv(P/'results/inner_metrics.csv',index=False);pd.DataFrame(choices).to_csv(P/'results/choices.csv',index=False);pd.DataFrame(transfer).to_csv(P/'results/transfer.csv',index=False);dump(P/'audit/context_manifest.json',[json.loads((Path(p)/'context.json').read_text()) for p in contexts]);dump(P/'audit/completion.json',dict(complete=True,contexts=len(contexts),strategies=STRATEGIES,outer_heats=data.heats,seconds=time.perf_counter()-start,transfer_diagonal='N/A; never a training-fit score'))
if __name__=='__main__':run()
