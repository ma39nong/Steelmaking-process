"""Finite Phase 2B E1-E4, with resumable per-training-set CPU jobs."""
import json,os,concurrent.futures,time
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,HORIZONS,GASES,dump
from problem3.continuous.src.data import prepare,Data
from problem3.continuous.src.cpu import all_train_sets,init_worker,worker_task
from problem3.continuous.src.evaluate import inner_rows,choose,prediction,evaluate,aggregate
P=BASE/'phase2b'

def run():
    start=time.perf_counter();prepare();data=Data();candidates=json.loads((P/'configs/candidates.json').read_text());protocol=json.loads((P/'configs/protocol.json').read_text());jobs=[(train,cfg) for train in all_train_sets(data.heats) for cfg in candidates.values()]
    print('Phase2B CPU jobs',len(jobs),flush=True)
    paths=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init_worker) as pool:
        for n,result in enumerate(pool.map(worker_task,jobs,chunksize=1),1):
            paths.append(result)
            if n%64==0:print('CPU tasks',n,'/',len(jobs),flush=True)
    rows=[];inners=[];choices=[]
    for outer in data.heats:
        train=[h for h in data.heats if h!=outer];cv=inner_rows(data,outer,candidates);inners.extend(cv);fixed={name:prediction(data,train,cfg,outer) for name,cfg in candidates.items()};base=np.empty_like(data.y(outer));policies={group:np.empty_like(base) for group in protocol['policy_groups']}
        for j in range(6):
            name,_=choose(cv,protocol['policy_groups']['time'],j);base[:,j]=fixed[name][:,j]
            for group,names in protocol['policy_groups'].items():
                name,scores=choose(cv,names,j);policies[group][:,j]=fixed[name][:,j];choices.append(dict(outer=outer,gas=GASES[j%2],horizon_s=HORIZONS[j//2],column=j,group=group,chosen=name,inner_score=float(scores[name])))
        for name,pred in {**fixed,**{'policy_'+n:v for n,v in policies.items()}}.items():
            rows.extend(evaluate(data,outer,name,pred,base,'2B'))
            if name.startswith('policy_'):rows.extend(evaluate(data,outer,name,pred,base,'2B','clean'))
        np.savez_compressed(P/'results'/f'{outer}_predictions.npz',source_idx=data.z[outer]['idx'],source_time=data.z[outer]['time_axis'][data.z[outer]['idx']],**fixed,**{'policy_'+n:v for n,v in policies.items()})
        print('Phase2B evaluated',outer,flush=True)
    df=pd.DataFrame(rows);df.to_csv(P/'results/outer_metrics.csv',index=False);pd.DataFrame(inners).to_csv(P/'results/inner_metrics.csv',index=False);pd.DataFrame(choices).to_csv(P/'results/choices.csv',index=False);aggregate(df).to_csv(P/'results/macro_metrics.csv',index=False)
    dump(P/'audit/job_manifest.json',[json.loads((__import__('pathlib').Path(p)/'meta.json').read_text()) for p in paths]);dump(P/'audit/completion.json',dict(complete=True,cpu_jobs=len(jobs),unique_completed_paths=len(set(paths)),outer_heats=data.heats,seconds=time.perf_counter()-start,data_tag=data.tag))

if __name__=='__main__':run()
