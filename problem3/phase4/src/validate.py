"""Recompute formal reliability from training-only transfer submatrices and raw metrics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,ROOT,HORIZONS,GASES,dump
from problem3.continuous.src.data import Data
from problem3.src.io import sha256
from .ensembles import STRATEGIES,CONFIGS
P=BASE/'phase4'
def run():
    checks=0
    def check(x,name):
        nonlocal checks
        if not bool(x):raise AssertionError(name)
        checks+=1
    for ledger in ['frozen_initial.json','phase2b_frozen.json','phase3_frozen.json']:
        for r in json.loads((BASE/'final/audit'/ledger).read_text())['files']:check(sha256(ROOT/r['path'])==r['sha256'],'frozen '+r['path'])
    for r in json.loads((P/'audit/registration.json').read_text())['files']:check(sha256(ROOT/r['path'])==r['sha256'],'registered '+r['path'])
    data=Data();cv=pd.read_csv(P/'results/inner_metrics.csv');metrics=pd.read_csv(P/'results/outer_metrics.csv');choice=pd.read_csv(P/'results/choices.csv');transfer=pd.read_csv(P/'results/transfer.csv');check((cv.outer!=cv.validation).all(),'outer labels isolated');check(cv.groupby(['outer','scenario','candidate','column']).validation.nunique().eq(9).all(),'nine whole inner heats');check((transfer.source!=transfer.target).all(),'no fitted diagonal generalized score')
    look={(r.scenario,r.family,r.source,r.target,2*HORIZONS.index(int(r.horizon_s))+GASES.index(r.gas)):r.rmse for r in transfer.itertuples()}
    contexts=json.loads((P/'audit/context_manifest.json').read_text());groupcounts=[]
    for ctx in contexts:
        tr=ctx['train'];K=len(tr);scenario=ctx['scenario'];_,scale=data.train_moments(tr);E=np.empty((3,K,6))
        for f,family in enumerate(['Ridge','ExtraTrees','LightGBM']):
            for i,source in enumerate(tr):E[f,i]=np.mean([[look[scenario,family,source,target,j]/scale[j] for j in range(6)] for target in tr if target!=source],0)
        ec=np.argmin(E.mean(1),0);err=np.column_stack([E[ec[j],:,j] for j in range(6)]);check(np.array_equal(ec,ctx['expert_choice']),'expert choice uses only training transfer cells');check(np.allclose(err,ctx['errors'],rtol=1e-10,atol=1e-10),'training-only reliability errors')
        x=[data.x(h,'shape_bright' if scenario=='spectral' else 'fusion') for h in tr];mu=np.mean([v.mean(0) for v in x],0);sd=np.sqrt(np.maximum(np.mean([(v*v).mean(0) for v in x],0)-mu*mu,1e-10));sd[sd<1e-5]=1;check(np.allclose(mu,ctx['mu'],atol=1e-10),'train-only routing mean');check(np.allclose(sd,ctx['sd'],atol=1e-10),'train-only routing scale')
        for k,groups in ctx['groups'].items():
            check(sorted(sum(groups,[]))==sorted(tr) and len(set(sum(groups,[])))==K,'groups partition training heats');check(all(len(g)>=2 for g in groups),'min group size');groupcounts.append(dict(train_heats=K,scenario=scenario,requested=int(k),actual=len(groups)))
        for j in range(6):
            check(np.isclose(sum(row[j] for row in ctx['stack_global']),1,atol=1e-8),'global stack simplex');check(np.isclose(sum(row[j] for row in ctx['stack_dual']),1,atol=1e-8),'dual stack simplex')
        for fit in ctx['inner_fit_sets']:check(len(fit)==K-1 and set(fit)<set(tr),'global family inner fit scope')
        def paths(o):
            if isinstance(o,str):yield o
            elif isinstance(o,list):
                for v in o:yield from paths(v)
            elif isinstance(o,dict):
                for v in o.values():yield from paths(v)
        for path in paths(ctx['checkpoints']):
            m=json.loads((Path(path)/'meta.json').read_text());check(set(m['train'])<=set(tr),'checkpoint does not include query heat');check(m['status']=='completed','checkpoint complete')
    for outer in data.heats:
        tr=[h for h in data.heats if h!=outer]
        for scenario in ['spectral','fusion']:
            a=np.load(P/'results'/f'{outer}_{scenario}_predictions.npz');w=np.load(P/'results'/f'{outer}_{scenario}_routing.npz');check(np.array_equal(a['source_idx'],data.z[outer]['idx']),'common source times')
            for name in w.files:
                if name in ['distance','ood','source_family_predictions','global_family_predictions','selected_local_weights']:continue
                q=w[name];axis=1;check((q>=0).all() and np.allclose(q.sum(axis),1,atol=5e-7),'normalized nonnegative routing '+name)
            for _,r in choice[(choice.outer==outer)&(choice.scenario==scenario)].iterrows():
                z=cv[(cv.outer==outer)&(cv.scenario==scenario)&(cv.column==r.column)].groupby('candidate').nrmse.mean();name=min(STRATEGIES,key=lambda n:(z[n],STRATEGIES.index(n)));check(name==r.chosen,'training-only strategy selection');check(np.array_equal(a['selected'][:,int(r.column)],a[name][:,int(r.column)]),'strategy binding')
            for _,r in metrics[(metrics.outer==outer)&metrics.candidate.str.startswith(scenario+'__')].iterrows():
                name=r.candidate.split('__',1)[1];j=2*HORIZONS.index(int(r.horizon_s))+GASES.index(r.gas);y=data.y(outer,r.evaluation_label)[:,j];p=a[name][:,j];e=p-y;rmse=np.sqrt(np.mean(e*e));scale=np.sqrt(np.mean([np.mean(data.y(h,r.evaluation_label)[:,j]**2) for h in tr])-np.mean([np.mean(data.y(h,r.evaluation_label)[:,j]) for h in tr])**2);base=a['time_baseline'][:,j]
                for x,v in [(rmse,r.rmse),(np.mean(abs(e)),r.mae),(rmse/scale,r.nrmse),(100*(1-rmse/np.sqrt(np.mean((base-y)**2))),r.gain_percent)]:check(np.isclose(x,v,rtol=1e-9,atol=1e-9),'independent ensemble metrics')
    pd.DataFrame(groupcounts).to_csv(P/'audit/actual_group_counts.csv',index=False);dump(P/'audit/validation.json',dict(passed=True,checks=checks,metric_rows=len(metrics),inner_rows=len(cv),contexts=len(contexts),transfer_rows=len(transfer),heats=10));print('Phase4 audit',checks,'checks passed')
if __name__=='__main__':run()
