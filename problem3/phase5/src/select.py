"""Training-only choice between global and ensemble pipelines on each held-out heat."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,dump,HORIZONS,GASES
from problem3.continuous.src.data import Data
from problem3.continuous.src.cpu import cpu_job
from problem3.continuous.src.evaluate import evaluate,aggregate
from problem3.phase2b.src.time_joint import TimeData,CANDIDATES as TJ
from problem3.src.io import sha256
P=BASE/'phase5';F=BASE/'final'

class Models:
    def __init__(self,data):
        self.data=data;self.cpu={**json.loads((BASE/'phase2b/configs/candidates.json').read_text()),**json.loads((BASE/'phase3/configs/cpu_candidates.json').read_text())};self.legacy=json.loads((BASE/'phase3/audit/compiled_legacy.json').read_text());self.nn={n:json.loads((BASE/'phase3/audit'/f'{n}_jobs.json').read_text()) for n in json.loads((BASE/'phase3/audit/gpu_run_status.json').read_text())['complete_families']};self.extra=json.loads((BASE/'phase3/audit/extra_seed_jobs.json').read_text());self.timedata=TimeData();self.manifest={}
    def spec(self,name,outer,seed_mean=False):
        tr=[h for h in self.data.heats if h!=outer]
        if name in self.cpu:path=cpu_job(self.data,tr,self.cpu[name]);kind='cpu';check=path/'model.joblib'
        elif name in TJ:path=cpu_job(self.timedata,tr,TJ[name]);kind='cpu';check=path/'model.joblib'
        elif name.startswith('Phase2_'):
            r=next(r for r in self.legacy if r['outer']==outer and r['name']==name);path=Path(r['path']);kind='legacy';check=path
        else:
            records=[r for r in self.nn[name] if r['validation'] is None and set(r['train'])==set(tr)];assert len(records)==1;record=records[0];path=Path(record['checkpoint']);kind='nn';check=path
            if seed_mean:
                result=[self._record(kind,path,check,name,outer)]
                cfg=record['config']
                for seed in [123,2026]:
                    a=[r for r in self.extra if r['seed']==seed and set(r['train'])==set(tr) and all(r['config'].get(k)==cfg.get(k) for k in ['kind','feature','history','hidden','blocks','fusion'])];assert len(a)==1;cp=Path(a[0]['checkpoint']);result.append(self._record('nn',cp,cp,name,outer))
                return result
        return self._record(kind,path,check,name,outer)
    def _record(self,kind,path,check,name,outer):
        r=dict(kind=kind,path=str(path),sha256=sha256(check));self.manifest[kind+'|'+str(path)]=dict(r,candidate=name,outer=outer);return r

def run():
    d=Data();models=Models(d);p3=pd.read_csv(BASE/'phase3/results/choices.csv');p4=pd.read_csv(BASE/'phase4/results/choices.csv');e4=pd.read_csv(BASE/'phase4/results/inner_metrics.csv');choices=[];metrics=[];comparative=[]
    subgroup={'equal':['equal'],'reliability':['reliability_0.3','reliability_1.0','reliability_3.0'],'group':['group_hard_2','group_hard_3','group_soft_2','group_soft_3'],'adaptive':['distance_0.3','distance_1.0','distance_3.0','hybrid_0.3','hybrid_1.0','hybrid_3.0','hybrid_ema'],'collaboration':['global','blend_0.25','blend_0.5','blend_1.0']}
    for outer in d.heats:
        a3=np.load(BASE/'phase3/results'/f'{outer}_all_predictions.npz');a4={s:np.load(BASE/'phase4/results'/f'{outer}_{s}_predictions.npz') for s in ['spectral','fusion']};outputs={};plan=dict(outer=outer,train=[h for h in d.heats if h!=outer],horizons_s=HORIZONS,outputs={},ensembles={},input_contract='one current spectrum2047/time/raw oxygen;60-frame warmup; no labels or future data')
        for task,scenario,group in [('pure','spectral','spectral'),('final','fusion','best')]:
            pred=np.empty_like(d.y(outer));columns=[];methodrows=p4[(p4.outer==outer)&(p4.scenario==scenario)].sort_values('column');methods=methodrows.chosen.tolist();context=BASE/'phase4/results'/f'{outer}_{scenario}_context.json';plan['ensembles'][scenario]=dict(context=str(context),methods=methods)
            for j in range(6):
                g=p3[(p3.outer==outer)&(p3.group==group)&(p3.column==j)].iloc[0];e=methodrows[methodrows.column==j].iloc[0];use_ensemble=e.inner_score<g.inner_score
                if use_ensemble:pred[:,j]=a4[scenario]['selected'][:,j];columns.append(dict(ensemble=scenario));name='ensemble:'+e.chosen
                else:pred[:,j]=a3['policy_'+group][:,j];columns.append(dict(model=models.spec(g.chosen,outer,int(g.seeds_averaged)==3)));name='global:'+g.chosen
                choices.append(dict(outer=outer,task=task,column=j,gas=GASES[j%2],horizon_s=HORIZONS[j//2],chosen=name,global_inner=float(g.inner_score),ensemble_inner=float(e.inner_score),inner_score=float(min(g.inner_score,e.inner_score)),uses_ensemble=bool(use_ensemble)))
            outputs[task]=pred;plan['outputs'][task]=columns
        for task in ['time','process']:
            plan['outputs'][task]=[dict(model=models.spec(r.chosen,outer,int(r.seeds_averaged)==3)) for _,r in p3[(p3.outer==outer)&(p3.group==task)].sort_values('column').iterrows()]
        dump(F/'models'/f'{outer}_loho_plan.json',plan);base=a3['policy_time'];metrics.extend(evaluate(d,outer,'pure',outputs['pure'],base,'5'));metrics.extend(evaluate(d,outer,'final',outputs['final'],base,'5'));metrics.extend(evaluate(d,outer,'final',outputs['final'],base,'5','clean'))
        comparisons={name:a3['policy_'+group] for name,group in [('time','time'),('process','process'),('best_pure_global','spectral'),('best_nonlinear','nonlinear'),('best_temporal','temporal'),('global_fusion','fusion'),('global_best','best')]}
        for scenario in ['spectral','fusion']:
            comparisons[scenario+'_ensemble_selected']=a4[scenario]['selected'];comparisons[scenario+'_global_compatible']=a4[scenario]['global']
            for category,names in subgroup.items():
                q=np.empty_like(base)
                for j in range(6):
                    z=e4[(e4.outer==outer)&(e4.scenario==scenario)&(e4.column==j)&e4.candidate.isin(names)].groupby('candidate').nrmse.mean();name=min(names,key=lambda n:(z[n],names.index(n)));q[:,j]=a4[scenario][name][:,j]
                comparisons[scenario+'_'+category]=q
        comparisons.update(outputs)
        for name,p in comparisons.items():comparative.extend(evaluate(d,outer,name,p,base,'5_compare'))
        np.savez_compressed(F/'predictions'/f'{outer}_loho_predictions.npz',source_idx=d.z[outer]['idx'],source_time=d.z[outer]['time_axis'][d.z[outer]['idx']],**comparisons)
    df=pd.DataFrame(metrics);df.to_csv(P/'results/outer_metrics.csv',index=False);aggregate(df).to_csv(P/'results/macro_metrics.csv',index=False);pd.DataFrame(choices).to_csv(P/'results/choices.csv',index=False);cf=pd.DataFrame(comparative);cf.to_csv(F/'results/comparison_per_heat.csv',index=False);aggregate(cf).to_csv(F/'tables/comparison_macro.csv',index=False);dump(F/'audit/global_model_manifest.json',list(models.manifest.values()))
if __name__=='__main__':run()
