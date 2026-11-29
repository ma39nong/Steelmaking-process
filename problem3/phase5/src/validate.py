"""Independent archive arithmetic, fold decisions, source identity and runtime audit."""
import json,inspect
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,ROOT,dump,HORIZONS,GASES
from problem3.continuous.src.data import Data
from problem3.src.io import sha256,load_heat
P=BASE/'phase5';F=BASE/'final'
def run():
    count=0
    def ck(ok,name):
        nonlocal count
        if not bool(ok):raise AssertionError(name)
        count+=1
    for ledger in ['frozen_initial.json','phase2b_frozen.json','phase3_frozen.json','phase4_frozen.json']:
        for r in json.loads((F/'audit'/ledger).read_text())['files']:ck(sha256(ROOT/r['path'])==r['sha256'],'frozen '+r['path'])
    for r in json.loads((P/'audit/registration.json').read_text())['files']:ck(sha256(ROOT/r['path'])==r['sha256'],'registered primary code')
    data=Data();choices=pd.read_csv(P/'results/choices.csv');p3=pd.read_csv(BASE/'phase3/results/choices.csv');p4=pd.read_csv(BASE/'phase4/results/choices.csv');metrics=pd.read_csv(P/'results/outer_metrics.csv');comparison=pd.read_csv(F/'results/comparison_per_heat.csv')
    def verify_metrics(df,h,archive):
        tr=[v for v in data.heats if v!=h]
        for r in df[df.outer==h].itertuples():
            j=2*HORIZONS.index(r.horizon_s)+GASES.index(r.gas);y=data.y(h,r.evaluation_label)[:,j];p=archive[r.candidate][:,j];e=p-y;b=archive['time'][:,j];ys=[data.y(v,r.evaluation_label)[:,j] for v in tr];scale=np.sqrt(np.mean([np.mean(v*v) for v in ys])-np.mean([np.mean(v) for v in ys])**2);rmse=np.sqrt(np.mean(e*e));r2=1-np.sum(e*e)/np.sum((y-y.mean())**2)
            for a,v in [(np.mean(abs(e)),r.mae),(rmse,r.rmse),(r2,r.r2),(rmse/scale,r.nrmse),(100*(1-rmse/np.sqrt(np.mean((b-y)**2))),r.gain_percent),(np.trapezoid(e,dx=.5),r.integral_error_m3)]:ck(np.isclose(a,v,atol=1e-8,rtol=1e-8),'independent metrics')
    for h in data.heats:
        a=np.load(F/'predictions'/f'{h}_loho_predictions.npz');replay=np.load(F/'predictions'/f'{h}_replay.npz');source,target=load_heat(h);idx=data.z[h]['idx'];ck(np.array_equal(a['source_idx'],idx),'common indices');ck(np.array_equal(source['time'],target['time']),'frozen source clock')
        for j in range(6):ck(np.array_equal(data.y(h)[:,j],target[GASES[j%2]+'_raw'][idx+2*HORIZONS[j//2]]),'unshifted target mapping')
        for task,group,scenario in [('pure','spectral','spectral'),('final','best','fusion')]:
            for r in choices[(choices.outer==h)&(choices.task==task)].itertuples():
                g=p3[(p3.outer==h)&(p3.group==group)&(p3.column==r.column)].iloc[0];e=p4[(p4.outer==h)&(p4.scenario==scenario)&(p4.column==r.column)].iloc[0];expected='ensemble:'+e.chosen if e.inner_score<g.inner_score else 'global:'+g.chosen;ck(expected==r.chosen,'inner only final decision')
        for task in ['pure','final','time','process']:ck(np.allclose(replay[task][idx-59],a[task],rtol=0,atol=3e-4),'batch/stream all ten');ck(np.isfinite(replay[task]).all(),'finite replay')
        verify_metrics(metrics,h,a);verify_metrics(comparison,h,a)
        plan=json.loads((F/'models'/f'{h}_loho_plan.json').read_text());ck(h not in plan['train'] and len(plan['train'])==9,'plan heldout scope')
        for task,columns in plan['outputs'].items():
            for s in columns:
                if 'model' not in s:continue
                for m in s['model'] if isinstance(s['model'],list) else [s['model']]:
                    cp=Path(m['path']);ck(sha256(cp/'model.joblib' if m['kind']=='cpu' else cp)==m['sha256'],'runtime checkpoint SHA')
    macro=pd.read_csv(F/'tables/comparison_macro.csv')
    for r in macro.itertuples():
        z=comparison[(comparison.candidate==r.candidate)&(comparison.gas==r.gas)&(comparison.horizon_s==r.horizon_s)&(comparison.evaluation_label==r.evaluation_label)];ck(len(z)==10,'ten independent heats per cell');ck(np.isclose(z.rmse.mean(),r.macro_rmse),'heat equal mean')
    for name in ['replay','ablation','robustness','deployment']:ck(json.loads((P/'audit'/f'{name}_completion.json').read_text())['complete'],name+' complete')
    jobs=json.loads((P/'audit/ablation_nn_jobs.json').read_text())
    for r in jobs:
        ck(r['status']=='completed','ablation done');ck(len(r['train']) in [8,9],'ablation scope');ck(r['validation'] not in r['train'],'validation isolated')
    deploy=json.loads((F/'models/full10_plan.json').read_text())
    from problem3.phase4.src.ensembles import STRATEGIES
    for scenario,e in deploy['ensembles'].items():ck(set(e['methods'])<=set(STRATEGIES),'deploy supported strategies only')
    for item in deploy['outputs']['pure']:
        if 'model' in item:
            spec=item['model'];cp=Path(spec['path']);meta=json.loads((cp.parent/'meta.json' if spec['kind']=='nn' else cp/'meta.json').read_text());cfg=meta['config'];ck(cfg.get('feature') not in ['process','fusion','fusion_hist','time_joint_v1','time_hist5_v1'] and cfg.get('algorithm')!='residual','pure deploy no process inputs')
    for r in json.loads((P/'audit/deployment_jobs.json').read_text()):ck(set(r['train'])==set(data.heats),'full ten deployment scope')
    for r in json.loads((P/'audit/robustness_checks.json').read_text()):ck(r['passed'],'fresh inference stress control')
    ck(sum(len(data.z[h]['time_axis']) for h in data.heats)==13589,'packet count');ck(sum(len(data.z[h]['idx']) for h in data.heats)==11799,'common source count')
    dump(P/'audit/validation.json',dict(passed=True,checks=count,heats=10,common_n=11799,primary_metric_rows=len(metrics),comparison_metric_rows=len(comparison)));print('Phase5 independent checks:',count)
if __name__=='__main__':run()
