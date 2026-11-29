"""Independent numerical, temporal, provenance, and frozen-file acceptance."""
import json,re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from .common import ROOT,P,CACHE,sha,dump,verify_frozen

def run():
    dump(P/'audit/validation.json',dict(passed=False,status='running'))
    checks={};checks['frozen_tracked_files']=verify_frozen()
    audit=json.loads((P/'audit/vip_result.json').read_text())
    for path,digest in audit['inputs'].items():assert sha(ROOT/path)==digest
    checks['vip_input_fingerprints']=len(audit['inputs'])
    src=json.loads((ROOT/'problem3/audit/source_audit.json').read_text())['records']
    for r in src:
        for p,k in [(ROOT/r['raw_path'],'raw_sha256'),(ROOT/f"problem1/final/data/{r['heat_id']}_interface.npz",'q1_sha256'),(ROOT/f"problem2/final/data/{r['heat_id']}_q2_processed.npz",'q2_sha256')]:assert sha(p)==r[k]
    checks['original_and_interface_fingerprints']=len(src)*3
    frame=pd.read_csv(P/'tables/vip_per_fold.csv');original=np.load(ROOT/'problem3/phase2/results/pls_contributions.npz');folds=0
    for (h,gas),z in frame.groupby(['outer','gas'],sort=False):
        m=np.load(CACHE/f'{h}_{gas}_vip_moments.npz');assert h not in set(m['training_heats']);R=m['R'];G=m['G'];c=m['c']
        v=np.sqrt(R.shape[0]*np.sum((R/np.linalg.norm(R,axis=0))**2*(c*c/np.diag(G))[None,:],axis=1)/np.sum(c*c/np.diag(G)))
        assert np.allclose(z.vip,v,rtol=1e-12,atol=1e-12)
        assert np.allclose(R,original[h+'_'+gas+'_F3_single_projection'],atol=0,rtol=0)
        assert abs(np.mean(v*v)-1)<1e-12;folds+=1
    checks['vip_models_independently_recomputed']=folds
    ha=json.loads((P/'audit/history_result.json').read_text());sig=ha['signature'];assert sig['protocol_sha']==sha(P/'configs/protocol.json');assert sig['engine_sha']==sha(P/'src/history.py')
    assert sig['evidence']['diagnostic_mode']=='retrospective_sampling_clock' and not sig['evidence']['observation_timestamp_is_availability_time']
    for s,digest in sig['inputs'].items():assert sha(Path(s) if s.startswith('/') else ROOT/s)==digest
    checks['history_input_fingerprints']=len(sig['inputs'])
    meta=json.loads((ROOT/'problem3/research/cache/continuous/data_current.json').read_text());heats=[r['heat'] for r in meta['heats']];data={h:dict(np.load(Path(meta['folder'])/(h+'.npz'))) for h in heats}
    cache=Path(ha['predictions_cache']);fits=pd.read_csv(P/'audit/history_fit_manifest.csv');mapping={}
    for r in fits.itertuples():
        tr=tuple(r.train.split('|'));assert len(tr) in [8,9] and set(tr)<=set(heats);assert sha(r.checkpoint)==r.checkpoint_sha256
        m=json.loads(Path(r.checkpoint).with_suffix('.json').read_text());assert m['status']=='completed' and m['train']==list(tr)
        mapping[tr,r.gas,r.model]=Path(r.checkpoint)
    assert len(mapping)==440;checks['history_fit_scope_and_checkpoints']=len(mapping)
    choices=pd.read_csv(P/'tables/history_choices.csv');cv=pd.read_csv(P/'tables/history_inner_validation.csv');metrics=pd.read_csv(P/'tables/history_per_heat.csv');task=[];max_prediction_error=0.;max_metric_error=0.
    def features(h,g,name):
        z=data[h];idx=z['idx'];q=np.load(ROOT/f'problem2/final/data/{h}_q2_processed.npz');gas=['co','co2'][g]
        # Independent fixed-lag indexing, not the feature-builder under test.
        x=q[gas+'_raw'][idx[:,None]-np.array([1,2,4,10,20])[None,:]]
        if name in ['H2','H3']:x=np.column_stack([x,z['time_oxygen'][idx]])
        if name in ['H1','H3']:x=np.column_stack([x,z['hist5'][idx]])
        return x.astype(float)
    for held in heats:
        tr=[h for h in heats if h!=held];arch=np.load(cache/(held+'_predictions.npz'));assert np.array_equal(arch['source_idx'],data[held]['idx'])
        for g,gas in enumerate(['co','co2']):
            ys=[data[h]['y'][:,g::2] for h in tr];ym=np.mean([y.mean(0) for y in ys],0);scale=np.sqrt(np.mean([(y*y).mean(0) for y in ys],0)-ym*ym)
            for name in ['H0','H1','H2','H3']:
                xs=[features(h,g,name) for h in tr];mu=np.mean([x.mean(0) for x in xs],0);sd=np.sqrt(np.maximum(0,np.mean([(x*x).mean(0) for x in xs],0)-mu*mu));sd[sd<1e-8]=1
                Z=[(x-mu)/sd for x in xs];C=np.mean([z.T@z/len(z) for z in Z],0);D=np.mean([z.T@(y-ym)/len(z) for z,y in zip(Z,ys)],0)
                path=mapping[tuple(sorted(tr)),g,name]
                for j,horizon in enumerate([0,15,30]):
                    c=choices[(choices.outer==held)&(choices.gas==gas)&(choices.model==name)&(choices.horizon_s==horizon)].iloc[0]
                    assert c.training_heats.split('|')==tr
                    inner=cv[(cv.outer==held)&(cv.gas==gas)&(cv.model==name)&(cv.horizon_s==horizon)];assert set(inner.validation)==set(tr)
                    s=inner.groupby('alpha').nrmse.mean();best=min([.001,.1,10.],key=lambda a:(s[a],[.001,.1,10.].index(a)));assert best==c.alpha and abs(s[best]-c.inner_score)<1e-12
                    coef=solve(C+float(c.alpha)*np.eye(len(mu)),D[:,j],assume_a='pos');pred=np.maximum(0,ym[j]+((features(held,g,name)-mu)/sd)@coef)
                    archived=arch[gas+'_'+name][:,j];delta=float(np.max(abs(pred-archived)));max_prediction_error=max(max_prediction_error,delta);assert delta<2e-6,(held,gas,name,horizon,delta)
                    y=data[held]['y'][:,g+2*j];err=archived-y;r=metrics[(metrics.outer==held)&(metrics.gas==gas)&(metrics.model==name)&(metrics.horizon_s==horizon)].iloc[0]
                    expected=dict(mae=np.mean(abs(err)),rmse=np.sqrt(np.mean(err*err)),r2=1-np.mean(err*err)/np.var(y),nrmse=np.sqrt(np.mean(err*err))/scale[j])
                    for k,v in expected.items():d=abs(v-r[k]);max_metric_error=max(max_metric_error,float(d));assert d<1e-10
                    task.append(dict(outer=held,gas=gas,horizon_s=horizon,model=name,status='completed',alpha=float(c.alpha),checkpoint=str(path),prediction_file=str(cache/(held+'_predictions.npz')),config_sha256=sig['protocol_sha'],code_sha256=sig['engine_sha'],training_heats='|'.join(tr),validation_heats='|'.join(tr),test_heat=held))
    pd.DataFrame(task).to_csv(P/'audit/history_task_manifest.csv',index=False)
    checks['history_outer_predictions_independent_normal_equations']=len(task);checks['history_inner_validation_rows']=len(cv);checks['history_max_prediction_difference']=max_prediction_error;checks['history_max_metric_difference']=max_metric_error
    macro=pd.read_csv(P/'tables/history_macro.csv')
    for r in macro.itertuples():
        z=metrics[(metrics.gas==r.gas)&(metrics.horizon_s==r.horizon_s)&(metrics.model==r.model)]
        assert len(z)==10
        for k in ['mae','rmse','r2','nrmse']:assert abs(z[k].mean()-getattr(r,k))<1e-12
    checks['history_macro_rows']=len(macro)
    paired=pd.read_csv(P/'tables/history_paired_gains.csv');deletion=pd.read_csv(P/'tables/history_deletion_sensitivity.csv')
    for r in paired.itertuples():
        new,base=r.comparison.split('/');z=metrics[(metrics.gas==r.gas)&(metrics.horizon_s==r.horizon_s)].pivot(index='outer',columns='model',values='rmse').loc[heats];gain=100*(1-z[new]/z[base]).to_numpy();rng=np.random.default_rng(20261129);draw=rng.integers(0,10,(2000,10));lo,hi=np.quantile(gain[draw].mean(1),[.025,.975])
        assert abs(lo-r.ci_low)<1e-10 and abs(hi-r.ci_high)<1e-10 and abs(gain.mean()-r.paired_mean_gain_percent)<1e-10
        for i,h in enumerate(heats):
            row=deletion[(deletion.gas==r.gas)&(deletion.horizon_s==r.horizon_s)&(deletion.comparison==r.comparison)&(deletion.deleted_heat==h)].iloc[0]
            assert abs(np.delete(gain,i).mean()-row.remaining_mean_gain_percent)<1e-10
    checks['whole_heat_paired_bootstrap_contrasts']=len(paired);checks['all_heat_deletion_cases']=len(deletion)
    legacy=pd.read_csv(ROOT/'problem3/phase5/results/choices.csv');assert np.array_equal(legacy.uses_ensemble.to_numpy(),(legacy.ensemble_inner<legacy.global_inner).to_numpy());checks['inherited_Final_and_pure_selection_rows']=len(legacy)
    contexts=0
    for h in heats:
        c=json.loads((ROOT/f'problem3/phase4/results/{h}_fusion_context.json').read_text());assert h not in c['train']
        for k in ['stack_global','stack_dual']:
            w=np.array(c[k]);assert np.all(w>=0) and np.allclose(w.sum(0),1,atol=1e-9)
        w=np.load(ROOT/f'problem3/phase4/results/{h}_fusion_routing.npz')['hybrid_1.0'];assert np.all(w>=0) and np.allclose(w.sum(1),1,atol=1e-6);contexts+=1
    checks['inherited_convex_weight_contexts']=contexts
    for item in json.loads((P/'audit/figure_manifest.json').read_text()):
        for ext,digest in item['exports'].items():assert sha(P/'figures'/(item['name']+'.'+ext))==digest
        assert 'TimesNewRoman' in item['pdf_fonts']
    checks['verified_figure_export_sets']=len(json.loads((P/'audit/figure_manifest.json').read_text()))
    links=0
    for md in P.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',md.read_text()):
            if '://' in target or target.startswith('#'):continue
            path=target.split('#')[0]
            if path:assert (md.parent/path).exists(),(str(md),target)
            links+=1
    checks['local_markdown_links']=links
    checks['frozen_tracked_files_after_validation']=verify_frozen();dump(P/'audit/validation.json',dict(passed=True,checks=checks));print(json.dumps(checks,indent=2));return checks
if __name__=='__main__':run()
