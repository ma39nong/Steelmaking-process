import json
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,ROOT,CACHE,HORIZONS,GASES,dump
from problem3.continuous.src.data import Data
from problem3.continuous.src.evaluate import choose
from problem3.src.io import load_heat,sha256
P=BASE/'phase2b'
def run():
    d=Data();checks=0;df=pd.read_csv(P/'results/outer_metrics.csv');cv=pd.read_csv(P/'results/inner_metrics.csv');choice=pd.read_csv(P/'results/choices.csv');protocol=json.loads((P/'configs/protocol.json').read_text())
    def check(x):
        nonlocal checks
        assert bool(x);checks+=1
    for r in json.loads((BASE/'final/audit/frozen_initial.json').read_text())['files']:check(sha256(ROOT/r['path'])==r['sha256'])
    for r in json.loads((P/'audit/registration.json').read_text())['files']:check(sha256(ROOT/r['path'])==r['sha256'])
    check(not (cv.outer==cv.validation).any());check(cv.groupby(['outer','candidate','column']).validation.nunique().eq(9).all());check(sum(len(d.z[h]['idx']) for h in d.heats)==11799)
    for h in d.heats:
        a=np.load(P/'results'/f'{h}_predictions.npz');_,q=load_heat(h);idx=a['source_idx'];check(np.array_equal(idx,np.arange(59,len(q['time'])-120)))
        for j in range(6):
            target=q[GASES[j%2]+'_raw'][idx+int(HORIZONS[j//2]/.5)];check(np.array_equal(d.y(h)[:,j],target))
        for _,r in choice[choice.outer==h].iterrows():
            names=protocol['policy_groups'][r.group];selected,_=choose(cv[cv.outer==h].to_dict('records'),names,int(r.column));check(selected==r.chosen);check(np.array_equal(a['policy_'+r.group][:,int(r.column)],a[selected][:,int(r.column)]))
        train=[x for x in d.heats if x!=h]
        for _,r in df[df.outer==h].iterrows():
            j=2*HORIZONS.index(int(r.horizon_s))+GASES.index(r.gas);y=d.y(h,r.evaluation_label)[:,j];p=a[r.candidate][:,j];e=p-y;scale=np.sqrt(np.mean([np.mean(d.y(t,r.evaluation_label)[:,j]**2) for t in train])-np.mean([np.mean(d.y(t,r.evaluation_label)[:,j]) for t in train])**2);b=a['policy_time'][:,j]
            for x,v in [(np.sqrt(np.mean(e*e)),r.rmse),(np.mean(abs(e)),r.mae),(scale,r.training_scale),(100*(1-np.sqrt(np.mean(e*e))/np.sqrt(np.mean((b-y)**2))),r.gain_percent)]:check(np.isclose(x,v,rtol=1e-10,atol=1e-10))
    for r in json.loads((P/'audit/job_manifest.json').read_text()):check(r['status']=='completed' and len(r['train']) in [8,9] and not set(r['train'])&set(r['prediction_heats']))
    dump(P/'audit/validation.json',dict(passed=True,checks=checks,metric_rows=len(df),inner_rows=len(cv),outer_heats=10,frozen_files=169));print('Phase2B validation',checks,'checks passed')
if __name__=='__main__':run()
