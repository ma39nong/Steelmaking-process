"""Freeze fixed-family comparisons and training-selected policies, never outer winners."""
import json
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,dump,HORIZONS,GASES
from problem3.continuous.src.data import Data
from problem3.continuous.src.cpu import cpu_job
from problem3.continuous.src.evaluate import inner_rows,choose,prediction,evaluate,aggregate
from .legacy import controls,NAMES as LEGACY
from problem3.phase2b.src.time_joint import CANDIDATES as TIME_JOINT
P=BASE/'phase3'

def pool():
    b=json.loads((BASE/'phase2b/configs/candidates.json').read_text());c=json.loads((P/'configs/cpu_candidates.json').read_text());nn=json.loads((P/'configs/neural_candidates.json').read_text());nn={n:v for n,v in nn.items() if (P/'audit'/f'{n}_completion.json').exists()}
    pure=[n for n,cfg in {**b,**c}.items() if cfg['feature'] not in ['time','oxygen','time_oxygen','process','fusion','fusion_hist'] and cfg['algorithm']!='residual']+[n for n,v in nn.items() if not v.get('fusion') and v['feature']!='process']
    process=[n for n,cfg in {**b,**c}.items() if cfg['feature'] in ['time','oxygen','time_oxygen','process'] and cfg['algorithm']!='residual']+[n for n,v in nn.items() if v['feature']=='process']
    fusion=[n for n,cfg in {**b,**c}.items() if cfg['feature'] in ['fusion','fusion_hist']]+[n for n,v in nn.items() if v.get('fusion')]
    residual=[n for n,v in b.items() if v['algorithm']=='residual'];traditional=[n for n in pure if n not in nn and {**b,**c}[n]['algorithm'] in ['ridge','pls']];temporal=[n for n,v in nn.items() if not v.get('fusion') and (v['kind'] in ['tcn','gru','cnn_tcn'] or n=='History_MLP')];temporal_fusion=[n for n,v in nn.items() if v.get('fusion') and v['kind'] in ['tcn','gru','cnn_tcn']];nonlinear=[n for n in pure if n not in traditional]
    pure+=LEGACY;traditional+=LEGACY;fusion+=list(TIME_JOINT)
    return b,c,nn,dict(time=['T_a001','T_a1','T_a10'],process=process,spectral=pure,traditional=traditional,nonlinear=nonlinear,temporal=temporal,temporal_fusion=temporal_fusion,fusion=fusion,residual=residual,best=process+pure+fusion+residual)

def run():
    data=Data();b,c,nn,groups=pool();oldcv=pd.read_csv(BASE/'phase2b/results/inner_metrics.csv');allcv=[];rows=[];choices=[];seedmetrics=[];extras=np.load(P/'results/extra_seed_predictions.npz') if (P/'results/extra_seed_predictions.npz').exists() else {};fixedcandidates={**b,**c}
    for outer in data.heats:
        tr=[h for h in data.heats if h!=outer];cv=oldcv[oldcv.outer==outer].to_dict('records')+inner_rows(data,outer,c);fixed={n:prediction(data,tr,cfg,outer) for n,cfg in fixedcandidates.items()}
        lp,lc,lm=controls(outer);fixed.update(lp);cv+=lc
        tj=np.load(BASE/'phase2b/results'/f'{outer}_time_joint_predictions.npz');fixed.update({n:tj[n] for n in TIME_JOINT});cv+=pd.read_csv(BASE/'phase2b/results/time_joint_inner_metrics.csv').query('outer==@outer').to_dict('records');dump(P/'results'/f'{outer}_legacy_configs.json',lm)
        for name in nn:
            cv+=pd.read_csv(P/'results'/f'{name}_inner.csv').query('outer==@outer').to_dict('records');fixed[name]=np.load(P/'results'/f'{name}_predictions.npz')[outer]
        allcv+=cv;base=np.empty_like(data.y(outer));policies={g:np.empty_like(base) for g in groups};averaged={}
        for name in nn:
            keys=[name+'__'+outer+'__'+str(seed) for seed in [123,2026]]
            if all(k in extras for k in keys):averaged[name]=np.mean([fixed[name],extras[keys[0]],extras[keys[1]]],0)
        for j in range(6):
            name,_=choose(cv,groups['time'],j);base[:,j]=fixed[name][:,j]
            for group,names in groups.items():
                if not names:continue
                name,scores=choose(cv,names,j);policies[group][:,j]=averaged.get(name,fixed[name])[:,j];choices.append(dict(outer=outer,column=j,gas=GASES[j%2],horizon_s=HORIZONS[j//2],group=group,chosen=name,inner_score=float(scores[name]),seeds_averaged=3 if name in averaged else 1))
        for name,p in {**fixed,**{'policy_'+n:v for n,v in policies.items()}}.items():
            rows.extend(evaluate(data,outer,name,p,base,'3'))
            if name.startswith('policy_'):rows.extend(evaluate(data,outer,name,p,base,'3','clean'))
        for name in averaged:
            for seed in [42,123,2026]:
                p=fixed[name] if seed==42 else extras[name+'__'+outer+'__'+str(seed)];seedmetrics.extend(dict(r,seed=seed) for r in evaluate(data,outer,name,p,base,'3_seed'))
        np.savez_compressed(P/'results'/f'{outer}_all_predictions.npz',source_idx=data.z[outer]['idx'],source_time=data.z[outer]['time_axis'][data.z[outer]['idx']],**fixed,**{'policy_'+n:v for n,v in policies.items()},**{'seed_mean_'+n:v for n,v in averaged.items()})
    df=pd.DataFrame(rows);df.to_csv(P/'results/outer_metrics.csv',index=False);pd.DataFrame(allcv).to_csv(P/'results/inner_metrics.csv',index=False);pd.DataFrame(choices).to_csv(P/'results/choices.csv',index=False);aggregate(df).to_csv(P/'results/macro_metrics.csv',index=False);pd.DataFrame(seedmetrics).to_csv(P/'results/seed_metrics.csv',index=False);dump(P/'configs/policy_groups.json',groups);dump(P/'audit/completion.json',dict(complete=True,outer_heats=data.heats,fixed_cpu_candidates=len(fixedcandidates),inherited_legacy_controls=len(LEGACY),inherited_time_joint_controls=len(TIME_JOINT),neural_candidates=list(nn),selection='inner NRMSE only; seeded means when training-eligible',metric_rows=len(df)))
if __name__=='__main__':run()
