"""Independent metrics/selection/epoch/scope audit for Phase3."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,ROOT,HORIZONS,GASES,dump
from problem3.continuous.src.data import Data
from problem3.continuous.src.evaluate import choose
from problem3.src.io import sha256
P=BASE/'phase3'
def run():
    checks=0
    def check(x,label):
        nonlocal checks
        if not bool(x):raise AssertionError(label)
        checks+=1
    for ledger in ['frozen_initial.json','phase2b_frozen.json']:
        for r in json.loads((BASE/'final/audit'/ledger).read_text())['files']:check(sha256(ROOT/r['path'])==r['sha256'],'frozen '+r['path'])
    for r in json.loads((P/'audit/registration.json').read_text())['files']:check(sha256(ROOT/r['path'])==r['sha256'],'registered '+r['path'])
    data=Data();cv=pd.read_csv(P/'results/inner_metrics.csv');df=pd.read_csv(P/'results/outer_metrics.csv');choices=pd.read_csv(P/'results/choices.csv');groups=json.loads((P/'configs/policy_groups.json').read_text());check((cv.outer!=cv.validation).all(),'outer absent from validation');check(cv.groupby(['outer','candidate','column']).validation.nunique().eq(9).all(),'nine inner heats')
    for outer in data.heats:
        tr=[h for h in data.heats if h!=outer];a=np.load(P/'results'/f'{outer}_all_predictions.npz');check(np.array_equal(a['source_idx'],data.z[outer]['idx']),'common support')
        rows=cv[cv.outer==outer].to_dict('records')
        for _,r in choices[choices.outer==outer].iterrows():
            name,scores=choose(rows,groups[r.group],int(r.column));check(name==r.chosen,'training-only candidate choice');key='seed_mean_'+name if r.seeds_averaged==3 else name;check(np.array_equal(a['policy_'+r.group][:,int(r.column)],a[key][:,int(r.column)]),'policy prediction binding')
        for _,r in df[df.outer==outer].iterrows():
            j=2*HORIZONS.index(int(r.horizon_s))+GASES.index(r.gas);y=data.y(outer,r.evaluation_label)[:,j];pred=a[r.candidate][:,j];e=pred-y;rmse=np.sqrt(np.mean(e*e));scale=np.sqrt(np.mean([np.mean(data.y(h,r.evaluation_label)[:,j]**2) for h in tr])-np.mean([np.mean(data.y(h,r.evaluation_label)[:,j]) for h in tr])**2);baseline=a['policy_time'][:,j];gain=100*(1-rmse/np.sqrt(np.mean((baseline-y)**2)))
            for x,value in [(rmse,r.rmse),(np.mean(abs(e)),r.mae),(rmse/scale,r.nrmse),(scale,r.training_scale),(gain,r.gain_percent)]:check(np.isclose(x,value,rtol=2e-9,atol=2e-9),'independent '+r.candidate)
    total_nn=0
    for file in (P/'audit').glob('*_jobs.json'):
        if file.name=='extra_seed_jobs.json':continue
        name=file.name[:-10];records=json.loads(file.read_text());total_nn+=len(records);check(len(records)==100,'ninety inner and ten outer fits '+name)
        for r in records:
            check(r['status']=='completed','job completed');check(r['data_tag']==data.tag,'dataset identity');check(Path(r['checkpoint']).exists(),'checkpoint exists')
            if r['validation'] is not None:check(len(r['train'])==8 and r['validation'] not in r['train'] and r['prediction_heats']==[r['validation']],'inner scope')
            else:
                outer=next(h for h in data.heats if h not in r['train']);z=cv[(cv.outer==outer)&(cv.candidate==name)].drop_duplicates('validation');epoch=max(1,int(np.median(z.best_epoch)));check(len(r['train'])==9 and r['best_epoch']==epoch and r['trained_epochs']==epoch,'refit epoch selected inside training')
            check(r['peak_allocated_bytes']<28*1024**3,'GPU headroom')
    for r in json.loads((P/'audit/extra_seed_jobs.json').read_text()):check(len(r['train'])==9 and r['validation'] is None and r['seed'] in [123,2026],'extra-seed scope')
    for r in json.loads((P/'audit/compiled_legacy.json').read_text()):check(sha256(r['path'])==r['sha256'] and r['max_archive_abs_difference']<=3e-5,'legacy reconstruction')
    dump(P/'audit/validation.json',dict(passed=True,checks=checks,metric_rows=len(df),inner_rows=len(cv),gpu_fit_units_seed42=total_nn,extra_seed_fit_units=len(json.loads((P/'audit/extra_seed_jobs.json').read_text())),heats=10));print('Phase3 validation',checks,'checks passed')
if __name__=='__main__':run()
