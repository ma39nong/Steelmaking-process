"""Required E2 control completion: independently tuned time+spectral Ridge."""
import json,time,concurrent.futures
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,dump,HORIZONS,GASES
from problem3.continuous.src.data import Data
from problem3.continuous.src.cpu import cpu_job,all_train_sets
from problem3.continuous.src.evaluate import inner_rows,choose,prediction,evaluate,aggregate
P=BASE/'phase2b'
CANDIDATES={f'TJ_{mode}_{a}':dict(algorithm='ridge',feature='time_'+mode+'_v1',alpha=a) for mode in ['joint','hist5'] for a in [.001,.1,10.]}
class TimeData(Data):
    def __init__(self):super().__init__();self.tag=self.tag+'-time-joint-v1'
    def x(self,h,feature,full=False):
        if feature in ['time_joint_v1','time_hist5_v1']:return np.column_stack([super().x(h,'time',full),super().x(h,'shape_bright' if feature=='time_joint_v1' else 'hist5',full)])
        return super().x(h,feature,full)
D=None
def init():
    global D
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);D=TimeData()
def work(arg):return str(cpu_job(D,*arg))
def run():
    start=time.perf_counter();d=TimeData();jobs=[(tr,cfg) for tr in all_train_sets(d.heats) for cfg in CANDIDATES.values()];paths=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        paths=list(pool.map(work,jobs))
    cvall=[];rows=[];choice=[]
    for outer in d.heats:
        tr=[h for h in d.heats if h!=outer];cv=inner_rows(d,outer,CANDIDATES);cvall+=cv;pred={n:prediction(d,tr,cfg,outer) for n,cfg in CANDIDATES.items()};base=np.load(P/'results'/f'{outer}_predictions.npz')['policy_time'];policy=np.empty_like(base)
        for j in range(6):
            name,scores=choose(cv,list(CANDIDATES),j);policy[:,j]=pred[name][:,j];choice.append(dict(outer=outer,column=j,gas=GASES[j%2],horizon_s=HORIZONS[j//2],chosen=name,inner_score=float(scores[name])))
        for name,p in {**pred,'policy_time_joint':policy}.items():rows+=evaluate(d,outer,name,p,base,'2B_E2')
        np.savez_compressed(P/'results'/f'{outer}_time_joint_predictions.npz',**pred,policy_time_joint=policy)
    df=pd.DataFrame(rows);df.to_csv(P/'results/time_joint_outer_metrics.csv',index=False);pd.DataFrame(cvall).to_csv(P/'results/time_joint_inner_metrics.csv',index=False);pd.DataFrame(choice).to_csv(P/'results/time_joint_choices.csv',index=False);aggregate(df).to_csv(P/'results/time_joint_macro_metrics.csv',index=False);dump(P/'audit/time_joint_jobs.json',[json.loads((Path(p)/'meta.json').read_text()) for p in paths]);dump(P/'audit/time_joint_completion.json',dict(complete=True,configurations=6,jobs=len(paths),seconds=time.perf_counter()-start,reason='Complete missing mandatory E2 independently tuned time+spectral contrast; no prior numerical artifacts overwritten'))
if __name__=='__main__':run()
