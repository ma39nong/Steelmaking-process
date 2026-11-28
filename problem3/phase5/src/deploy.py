"""Full-ten fit for future use. Training CV choice is not an independent test score."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from problem3.continuous.src.common import BASE,dump
from problem3.continuous.src.data import Data
from problem3.continuous.src.cpu import cpu_job
from problem3.phase2b.src.time_joint import TimeData,CANDIDATES as TJ
from problem3.phase3.src.train_nn import Corpus,fit
from problem3.phase4.src.ensembles import Context,STRATEGIES
from problem3.src.io import sha256
P=BASE/'phase5';F=BASE/'final'

def run():
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;d=Data();p3=pd.read_csv(BASE/'phase3/results/outer_metrics.csv');p3=p3[p3.evaluation_label=='y'];p4=pd.read_csv(BASE/'phase4/results/outer_metrics.csv');p4=p4[p4.evaluation_label=='y'];cpu={**json.loads((BASE/'phase2b/configs/candidates.json').read_text()),**json.loads((BASE/'phase3/configs/cpu_candidates.json').read_text()),**TJ};nn=json.loads((BASE/'phase3/audit/gpu_run_status.json').read_text())['complete_families'];eligible=list(cpu)+nn;cache={};jobs=[];choices=[];contexts={};started=time.perf_counter();plan=dict(role='future_heat_deployment_full_ten_training',train=d.heats,horizons_s=[0,15,30],outputs={},ensembles={},independent_generalization_results='final/tables/comparison_macro.csv; never replace with full-ten CV selection scores',input_contract='2047 current spectrum/native wavelength, elapsed time, raw oxygen counter, 0.5s source clock;60-frame warmup')
    def spec(name):
        if name in cache:return cache[name]
        if name in cpu:
            data=TimeData() if name in TJ else d;folder=cpu_job(data,d.heats,cpu[name]);cp=folder/'model.joblib';s=dict(kind='cpu',path=str(folder),sha256=sha256(cp));jobs.append(json.loads((folder/'meta.json').read_text()))
        else:
            info=json.loads((BASE/'phase3/audit'/f'{name}_completion.json').read_text());cfg=info['config'];epochs=max(1,int(np.median(list(info['outer_epochs'].values()))));corpus=Corpus(d,cfg);folder=fit(d,corpus,d.heats,cfg,42,epochs=epochs);cp=folder/'model.pt';s=dict(kind='nn',path=str(cp),sha256=sha256(cp));jobs.append(json.loads((folder/'meta.json').read_text()));del corpus;torch.cuda.empty_cache()
        cache[name]=s;return s
    def names(task):
        if task=='time':return [n for n in eligible if n in cpu and cpu[n]['feature']=='time']
        if task=='process':return [n for n in eligible if (n in cpu and cpu[n]['feature']=='process') or n=='Process_MLP']
        if task=='pure':return [n for n in eligible if (n in cpu and cpu[n]['algorithm']!='residual' and cpu[n]['feature'] not in ['time','oxygen','time_oxygen','process','fusion','fusion_hist','time_joint_v1','time_hist5_v1']) or (n in nn and n not in ['Process_MLP','Fusion_TCN20'])]
        return eligible
    for task in ['pure','final','time','process']:
        columns=[];scenario='spectral' if task=='pure' else 'fusion';methods=['global']*6;needed=False
        for j in range(6):
            gas=['co','co2'][j%2];horizon=[0,15,30][j//2];z=p3[(p3.gas==gas)&(p3.horizon_s==horizon)&p3.candidate.isin(names(task))].groupby('candidate').nrmse.mean();name=z.idxmin();score=float(z[name]);isens=False
            if task in ['pure','final']:
                e=p4[(p4.gas==gas)&(p4.horizon_s==horizon)&p4.candidate.str.startswith(scenario+'__')&p4.candidate.isin([scenario+'__'+s for s in STRATEGIES])].groupby('candidate').nrmse.mean();en=e.idxmin()
                if e[en]<score:name=en.split('__')[1];score=float(e[en]);isens=True
            if isens:columns.append(dict(ensemble=scenario));methods[j]=name;needed=True
            else:columns.append(dict(model=spec(name)))
            choices.append(dict(task=task,column=j,gas=gas,horizon_s=horizon,chosen=name,ensemble=isens,training_cv_nrmse=score))
        if needed:
            context=Context(d,d.heats,scenario);cp=F/'models'/f'full10_{scenario}_context.json';dump(cp,context.serialize());plan['ensembles'][scenario]=dict(context=str(cp),methods=methods);contexts[scenario]=context.serialize()
        plan['outputs'][task]=columns
    # Save BOTH ten-source expert collections even when a global model wins.
    for scenario in ['spectral','fusion']:
        if scenario not in contexts:
            context=Context(d,d.heats,scenario);contexts[scenario]=context.serialize();dump(F/'models'/f'full10_{scenario}_context.json',context.serialize())
    dump(F/'models/full10_plan.json',plan);pd.DataFrame(choices).to_csv(F/'tables/deployment_training_selection.csv',index=False);dump(P/'audit/deployment_jobs.json',jobs);dump(P/'audit/deployment_completion.json',dict(complete=True,training_heats=d.heats,global_candidates_fitted=list(cache),expert_scenarios=list(contexts),selection='heat-equal ten-fold training OOF NRMSE; fixed candidates, no new search',seed=42,neural_epochs='median of registered prior ten outer fixed-epoch choices',scope='future-heat deployment fit; its training CV selection is NOT independent performance',seconds=time.perf_counter()-started))
if __name__=='__main__':run()
