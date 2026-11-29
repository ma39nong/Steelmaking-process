"""Independent fold, residual provenance, gain-gate and numerical verification."""
import json,hashlib,re
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from .data import Inputs,P,LOCAL
from .inference import predict_A,predict_B
from .experiment_a import ALPHAS,GAMMAS,candidate_names
from .experiment_b import BANKS,ALPHAS as B_ALPHAS
from problem3.continuous.src.common import dump,fingerprint_sources,BASE
from problem3.src.io import ROOT,sha256

def run():
    count=0
    def ck(x,name):
        nonlocal count
        if not bool(x):raise AssertionError(name)
        count+=1
    for r in json.loads((P/'audit/frozen_base.json').read_text())['files']:ck(sha256(ROOT/r['path'])==r['sha256'],'previous artifact unchanged '+r['path'])
    ck(sha256(P/'configs/protocol.json')==json.loads((P/'audit/registration.json').read_text())['protocol_sha256'],'protocol unchanged')
    for r in fingerprint_sources():ck(bool(r['sha256']),'frozen Q1 Q2 and original data')
    d=Inputs();a_context=json.loads((P/'audit/A_context_manifest.json').read_text());b_context=json.loads((P/'audit/B_context_manifest.json').read_text());a_cv=pd.read_csv(P/'results/A_inner_metrics.csv');b_cv=pd.read_csv(P/'results/B_inner_metrics.csv');a_choices=pd.read_csv(P/'results/A_choices.csv');b_choices=pd.read_csv(P/'results/B_choices.csv');gates=pd.read_csv(P/'results/B_gate_decisions.csv')
    ck(len(a_context)==110,'all A contexts');ck(len(b_context)==55,'all B contexts');ck((a_cv.outer!=a_cv.validation).all() and (b_cv.outer!=b_cv.validation).all(),'heldout labels isolated');ck(a_cv.groupby(['outer','feature','candidate','column']).validation.nunique().eq(9).all(),'nine A inner heats');ck(b_cv.groupby(['outer','candidate','column']).validation.nunique().eq(9).all(),'nine B inner heats')
    for m in a_context:
        tr=m['train'];ck(len(tr) in [8,9],'A scope');ck(set(sum(m['domain_members'].values(),[]))==set(tr),'native domains partition training only');ck(set(sum(m['groups'],[]))==set(tr),'KMeans groups training only')
        for signature,members in m['domain_members'].items():ck(all(d.grid_hash[h]==signature for h in members),'grid domain from wavelengths')
        for r in m['residual_provenance']:ck(set(r['global_fit'])==set(tr)-{r['label_heat']},'A OOF residual excludes its heat');modelmeta=json.loads((Path(r['base_model'])/'meta.json').read_text());ck(set(modelmeta['train'])==set(r['global_fit']),'A residual checkpoint scope')
        for folder in m['model_folders']:
            meta=json.loads((Path(folder)/'meta.json').read_text());ck(set(meta['train'])<=set(tr),'A model stays inside context')
    for m in b_context:
        tr=m['train'];K=len(tr);ck(K in [8,9],'B scope');ck(m['role']=='probe' if K==8 else m['role']=='outer','B context role')
        for r in m['process_oof_provenance']:ck(set(r['process_train'])==set(tr)-{r['label_heat']},'B OOF excludes label heat')
        for h,refs in m['reference_heats'].items():ck(set(refs)==set(tr)-{h},'B reference excludes query and outer labels')
        state=[d.state(h) for h in tr];mu=np.mean([x.mean(0) for x in state],0);sd=np.sqrt(np.mean([(x*x).mean(0) for x in state],0)-mu*mu);sd=np.where(sd<1e-6,1,sd);ck(np.allclose(mu,m['state_mean']) and np.allclose(sd,m['state_sd']),'B train-only state scaling');models=joblib.load(m['checkpoint'])
        for name,columns in m['selection'].items():
            for j,r in enumerate(columns):
                ck(len(r['feature_indices'])<=5 and set(r['feature_indices'])<=set(BANKS[name]),'B feature budget');ck(all(abs(v)>=.15 for v in r['median_rho']) and all(n>=np.ceil(.75*K) for n in r['same_sign_heats']),'B training sign gate');ck((models['models'][name][j] is not None)==r['correction_fitted'],'B checkpoint gate');ck(r['correction_fitted']==(bool(r['feature_indices']) and r['permitted_by_inner_gain']),'no untriggered correction fitted')
    groups={'A0':[n for n in candidate_names() if n.startswith('A0|')],'A1':[n for n in candidate_names() if n.startswith('A1_soft|')],'A1_hard_sensitivity':[n for n in candidate_names() if n.startswith('A1_hard|')],'A2':[n for n in candidate_names() if n.startswith('A2|')],'A3':[n for n in candidate_names() if n.startswith('A3|')]};groups['A_selected']=groups['A0']+groups['A1']+groups['A2']+groups['A3']
    for c in ['C_time','C_process_TO','C_process_flow','C_optical_TO','C_optical_flow']:groups[c]=[f'{c}|{a}' for a in ALPHAS]
    Ametrics=pd.read_csv(P/'results/A_outer_metrics.csv');Bmetrics=pd.read_csv(P/'results/B_outer_metrics.csv');inference_checks=[]
    def verify(row,pred,baseline,outer,j):
        tr=[h for h in d.heats if h!=outer];y=d.y(outer,row.evaluation_label)[:,j];err=pred-y;rmse=np.sqrt(np.mean(err*err));ys=[d.y(h,row.evaluation_label)[:,j] for h in tr];scale=np.sqrt(np.mean([np.mean(y*y) for y in ys])-np.mean([y.mean() for y in ys])**2);br=np.sqrt(np.mean((baseline-y)**2))
        for x,v in [(rmse,row.rmse),(np.mean(abs(err)),row.mae),(np.mean(err*err),row.mse),(rmse/scale,row.nrmse),(100*(1-rmse/br),row.gain_percent),(np.trapezoid(err,dx=.5),row.integral_error_m3)]:ck(np.isclose(x,v,atol=1e-8,rtol=1e-8),'independent metrics')
    for outer in d.heats:
        for feature in ['hist5','shape_bright']:
            a=np.load(P/'results'/f'{outer}_{feature}_A_predictions.npz');m=next(m for m in a_context if m['feature']==feature and len(m['train'])==9 and outer not in m['train']);fresh=predict_A(d,m,outer)
            for name,p in fresh.items():error=float(np.max(abs(p-a[name])));ck(error<1e-8,'fresh A model inference');inference_checks.append(dict(outer=outer,feature=feature,candidate=name,max_error=error))
            for alpha in ALPHAS:ck(np.array_equal(a[f'A0|{alpha}'],a[f'A3|{alpha}|0']),'gamma zero exact A0')
            for r in a_choices[(a_choices.outer==outer)&a_choices.feature.eq(feature)].itertuples():
                q=a_cv[(a_cv.outer==outer)&a_cv.feature.eq(feature)&a_cv.column.eq(r.column)].groupby('candidate').nrmse.mean();names=groups[r.group];chosen=min(names,key=lambda n:(q[n],names.index(n)));ck(chosen==r.chosen,'A selection only inner scores');ck(np.array_equal(a['policy_'+r.group][:,int(r.column)],a[chosen][:,int(r.column)]),'A selected binding')
            for r in Ametrics[(Ametrics.outer==outer)&Ametrics.feature.eq(feature)].itertuples():j=2*[0,15,30].index(r.horizon_s)+['co','co2'].index(r.gas);verify(r,a[r.candidate][:,j],a['policy_C_time'][:,j],outer,j)
            if feature=='hist5':old=np.load(BASE/'phase2b/results'/f'{outer}_predictions.npz');ck(np.allclose(a['A0|0.1'],old['hist5_a1'],atol=1e-9),'same Ridge hist5 as frozen baseline')
        a=np.load(P/'results'/f'{outer}_B_predictions.npz');m=next(m for m in b_context if m['role']=='outer' and outer not in m['train']);fresh=predict_B(d,m,outer)
        old_process=np.load(BASE/'phase5/results'/f'{outer}_ablation_predictions.npz')['process_lgbm_no_flow']
        ck(np.allclose(a['process'],old_process[:,:2],atol=1e-9),'B process baseline matches frozen Phase5 ablation')
        for name,p in fresh.items():error=float(np.max(abs(p-a[name])));ck(error<1e-8,'fresh B checkpoint inference');inference_checks.append(dict(outer=outer,feature='B',candidate=name,max_error=error))
        for r in gates[gates.outer==outer].itertuples():
            q=b_cv[(b_cv.outer==outer)&b_cv.column.eq(r.column)];scores=q.groupby('candidate').nrmse.mean();names=[f'{r.group}|{x}' for x in B_ALPHAS];chosen=min(names,key=lambda n:(scores[n],names.index(n)));state_names=[f'state|{x}' for x in B_ALPHAS];state=min(state_names,key=lambda n:(scores[n],state_names.index(n)));ck(chosen==r.chosen and state==r.state_control,'B selected within training only');candidate=q[q.candidate.eq(chosen)].set_index('validation').rmse;base=q[q.candidate.eq('process')].set_index('validation').rmse;control=q[q.candidate.eq(state)].set_index('validation').rmse;g0=100*(1-candidate/base);gs=100*(1-candidate/control);passed=bool(g0.mean()>=1 and gs.mean()>=1 and (g0>0).sum()>=6 and (gs>0).sum()>=6);ck(passed==r.inner_gain_gate,'B gain gate exact');ck(r.final_trigger==(r.inner_gain_gate and r.whole_train_stability_pass),'B whole-train signal gate');ck(r.outer_correction_fitted==r.final_trigger,'outer fit only when triggered')
        for r in b_choices[b_choices.outer==outer].itertuples():
            eligible=gates[(gates.outer==outer)&gates.column.eq(r.column)&gates.final_trigger];expected=min(eligible.itertuples(),key=lambda x:(x.inner_score,list(BANKS).index(x.group))).chosen if len(eligible) else 'process';ck(expected==r.chosen,'B final choice');ck(np.array_equal(a['policy_B'][:,int(r.column)],a[expected][:,int(r.column)]),'B policy binding')
        for r in Bmetrics[Bmetrics.outer==outer].itertuples():j=['co','co2'].index(r.gas);verify(r,a[r.candidate][:,j],a['process'][:,j],outer,j)
    for p in ['experiment_a.py','experiment_b.py','models.py','data.py','correction.py']:ck(re.search(r'6[BC]\d{5}',(P/'src'/p).read_text()) is None,'no named-heat special case')
    for folder in (LOCAL/'linear').iterdir():
        m=json.loads((folder/'meta.json').read_text());ck(m['status']=='completed','all model units done');ck(sha256(m['checkpoint'])==m['checkpoint_sha256'],'linear checkpoint unchanged')
    paired=pd.read_csv(P/'results/paired_comparisons.csv')
    for r in paired.itertuples():ck(r.heats==10,'ten independent heats');ck(r.ci_low<=r.ci_high,'descriptive CI order')
    geometry=pd.read_csv(P/'results/A3_correction_geometry.csv')
    ck(len(geometry)==120,'all correction geometry outputs')
    for r in geometry.itertuples():
        ck(np.isclose(r.linear_mse_change+r.squared_mse_change,r.unclipped_mse_change,atol=1e-9),'exact quadratic correction identity')
        ck(np.isclose(r.unclipped_mse_change+r.clip_mse_change,r.actual_mse_change,atol=1e-9),'exact clipping adjustment')
    transfer=pd.read_csv(P/'results/matched_single_source_transfer.csv')
    ck(len(transfer)==2700 and (transfer.source!=transfer.target).all(),'90 matched source-target pairs, six outputs, five variants')
    ck(transfer.groupby(['source','target','gas','horizon_s']).n.nunique().eq(1).all(),'same sample support in matched transfer')
    ck(transfer.alpha.eq(.1).all(),'fixed matched-transfer regularization')
    for h in d.heats:
        x=d.x(h,'hist5')
        for feature,extra in [('matched_|hist5|time_oxygen',5),('matched_|hist5|process',7)]:
            joined=d.x(h,feature)
            ck(joined.shape[1]==264+extra and np.array_equal(joined[:,:264],x),'identical optical columns before process addition')
    dump(P/'audit/inference_checks.json',inference_checks);dump(P/'audit/validation.json',dict(passed=True,checks=count,outer_heats=10,A_contexts=110,B_contexts=55,old_outputs_unchanged=True,model_inference_verified=True,B_gain_gate_verified=True));print('Phase7 independent checks',count)
if __name__=='__main__':run()
