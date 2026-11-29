"""Training-only spectral signal probes and explicitly gated outer residual fits."""
import json,time,hashlib,concurrent.futures
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.spatial import cKDTree
from .data import Inputs,P,LOCAL
from .models import Store,ENGINE
from problem3.phase6.src.common import heat_moments
from problem3.phase6.src.relations import correlations
from problem3.continuous.src.common import key,dump
from problem3.continuous.src.cpu import all_train_sets
from problem3.continuous.src.evaluate import metric,aggregate
ALPHAS=[0,.25,.5,1.];BANKS={'hist5_sparse_control':np.arange(264),'background_shape':np.arange(264,328),'local_peak':np.arange(328,456),'conditional_components':np.arange(264,456)}
PROCESS=dict(algorithm='lgbm',feature='time_oxygen')
D=None;S=None

def init():
    global D,S
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);D=Inputs();S=Store(D)

from .correction import Correction

def stable_selection(rhos):
    med=np.median(rhos,axis=0);same=(np.sign(rhos)==np.sign(med)[None,:]).sum(0);eligible=(same>=int(np.ceil(.75*len(rhos))))&(abs(med)>=.15);scores=abs(med)*same/len(rhos);chosen=sorted(np.flatnonzero(eligible),key=lambda i:(-scores[i],i))[:5];return chosen,med,same,eligible

def conditional_bank(data,train,query,mu,sd):
    reference=[h for h in train if h!=query];rs=np.concatenate([data.state(h) for h in reference]);rq=np.concatenate([np.column_stack([data.x(h,'hist5'),data.components(h)]) for h in reference]);qs=data.state(query);q=np.column_stack([data.x(query,'hist5'),data.components(query)]);tree=cKDTree((rs-mu)/sd);_,ids=tree.query((qs-mu)/sd,k=min(32,len(rs)),workers=1);out=np.empty_like(q)
    for start in range(0,len(q),128):end=min(len(q),start+128);out[start:end]=q[start:end]-rq[ids[start:end]].mean(1)
    return out,reference

def build(train,allowed=None,role='probe'):
    data=D;store=S;signature=dict(train=sorted(train),allowed=allowed,role=role,engine=ENGINE,source=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('correction.py').read_bytes()).hexdigest());folder=LOCAL/'B_contexts'/key(signature);folder.mkdir(parents=True,exist_ok=True);mp=folder/'meta.json'
    if mp.exists() and json.loads(mp.read_text()).get('status')=='completed':return str(folder)
    start=time.perf_counter();dump(mp,dict(signature,status='running'));heldout=[h for h in data.heats if h not in train];mu,sd=heat_moments([data.state(h) for h in train]);residual={};provenance=[]
    for h in train:
        fit=[k for k in train if k!=h];prediction,path=store.prediction(fit,PROCESS,h,role='ordinary');residual[h]=data.y(h)[:,:2]-prediction[:,:2];provenance.append(dict(label_heat=h,process_train=fit,model=path))
    q={};references={}
    for h in train+heldout:q[h],references[h]=conditional_bank(data,train,h,mu,sd)
    models={};selection={};state_models=[]
    for j in range(2):state_models.append(Correction([data.state(h) for h in train],[residual[h][:,j] for h in train]))
    for name,indices in BANKS.items():
        models[name]=[];selection[name]=[]
        for j in range(2):
            rhos=np.array([correlations(q[h][:,indices],residual[h][:,j,None])[:,0] for h in train]);chosen,median,same,eligible=stable_selection(rhos);selected=indices[chosen];permitted=allowed is None or bool(allowed[name][j]);m=Correction([q[h][:,selected] for h in train],[residual[h][:,j] for h in train]) if len(selected) and permitted else None;models[name].append(m);selection[name].append(dict(column=j,feature_indices=selected.tolist(),eligible_count=int(eligible.sum()),median_rho=[float(median[i]) for i in chosen],same_sign_heats=[int(same[i]) for i in chosen],training_heats=len(train),permitted_by_inner_gain=permitted,correction_fitted=m is not None))
    process_model,path=store.get(train,PROCESS,role='ordinary');pred={}
    for h in heldout:
        base=np.maximum(0,process_model.predict(data,h))[:,:2];pred[h+'__process']=base
        ds=np.column_stack([state_models[j].predict(data.state(h)) for j in range(2)])
        for alpha in ALPHAS:pred[h+f'__state|{alpha}']=np.maximum(0,base+alpha*ds)
        for name in BANKS:
            delta=np.column_stack([models[name][j].predict(q[h][:,selection[name][j]['feature_indices']]) if models[name][j] is not None else np.zeros(len(base)) for j in range(2)])
            for alpha in ALPHAS:pred[h+f'__{name}|{alpha}']=np.maximum(0,base+alpha*delta)
    np.savez_compressed(folder/'predictions.npz',**pred);joblib.dump(dict(models=models,state_models=state_models),folder/'corrections.joblib',compress=3);dump(mp,dict(signature,status='completed',seconds=time.perf_counter()-start,heldout=heldout,state_mean=mu.tolist(),state_sd=sd.tolist(),reference_heats=references,process_oof_provenance=provenance,process_full=path,selection=selection,checkpoint=str(folder/'corrections.joblib'),outer_labels_used=False));return str(folder)

def worker(train):return build(train)

def run():
    start=time.perf_counter();data=Inputs();folders=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for i,path in enumerate(pool.map(worker,all_train_sets(data.heats,sizes=(8,)))):
            folders.append(path)
            if i%5==0:print('B training probes',i,'/45',flush=True)
    lookup={tuple(sorted(m['train'])):p for p in folders if (m:=json.loads((Path(p)/'meta.json').read_text()))};inner=[];gates=[];choices=[];metrics=[];outerfolders=[];init()
    for outer in data.heats:
        tr=[h for h in data.heats if h!=outer];cv=[];inner_predictions={}
        for val in tr:
            fit=[h for h in tr if h!=val];a=np.load(Path(lookup[tuple(sorted(fit))])/'predictions.npz');_,scale=data.train_moments(fit);inner_predictions[val]={n.split('__',1)[1]:a[n] for n in a.files if n.startswith(val+'__')}
            for name,p in inner_predictions[val].items():
                rmse=np.sqrt(np.mean((p-data.y(val)[:,:2])**2,0))
                for j in range(2):cv.append(dict(outer=outer,validation=val,candidate=name,column=j,rmse=float(rmse[j]),nrmse=float(rmse[j]/scale[j])))
        inner+=cv;cv=pd.DataFrame(cv);chosen_state={};best={};allowed={name:[False,False] for name in BANKS};gate_records={}
        for j in range(2):
            scores=cv[cv.column.eq(j)].groupby('candidate').nrmse.mean();state_names=[f'state|{a}' for a in ALPHAS];state=min(state_names,key=lambda n:(scores[n],state_names.index(n)));chosen_state[j]=state
            for name in BANKS:
                names=[f'{name}|{a}' for a in ALPHAS];chosen=min(names,key=lambda n:(scores[n],names.index(n)));p=cv[(cv.column==j)&cv.candidate.eq(chosen)].set_index('validation').rmse;b=cv[(cv.column==j)&cv.candidate.eq('process')].set_index('validation').rmse;s=cv[(cv.column==j)&cv.candidate.eq(state)].set_index('validation').rmse;g0=100*(1-p/b);gs=100*(1-p/s);passed=bool(g0.mean()>=1 and gs.mean()>=1 and (g0>0).sum()>=6 and (gs>0).sum()>=6);allowed[name][j]=passed;record=dict(outer=outer,column=j,gas=['co','co2'][j],group=name,chosen=chosen,state_control=state,inner_score=float(scores[chosen]),mean_gain_over_process=float(g0.mean()),mean_gain_over_state=float(gs.mean()),positive_vs_process=int((g0>0).sum()),positive_vs_state=int((gs>0).sum()),inner_gain_gate=passed);gates.append(record);gate_records[name,j]=record;best[name,j]=chosen
        path=build(tr,allowed,role='outer');outerfolders.append(path);meta=json.loads((Path(path)/'meta.json').read_text());a=np.load(Path(path)/'predictions.npz');output={n.split('__',1)[1]:a[n] for n in a.files if n.startswith(outer+'__')};state_pred=np.empty_like(output['process']);selected=np.empty_like(state_pred)
        for j in range(2):
            state_pred[:,j]=output[chosen_state[j]][:,j];eligible=[]
            for name in BANKS:
                record=gate_records[name,j];record['whole_train_stability_pass']=bool(meta['selection'][name][j]['feature_indices']);record['outer_correction_fitted']=meta['selection'][name][j]['correction_fitted'];record['final_trigger']=bool(record['inner_gain_gate'] and record['whole_train_stability_pass'])
                if record['final_trigger']:eligible.append(name)
            if eligible:
                name=min(eligible,key=lambda n:(gate_records[n,j]['inner_score'],list(BANKS).index(n)));chosen=best[name,j]
            else:chosen='process'
            selected[:,j]=output[chosen][:,j];choices.append(dict(outer=outer,column=j,gas=['co','co2'][j],chosen=chosen,triggered=bool(eligible),state_control=chosen_state[j]))
        output['policy_state']=state_pred;output['policy_B']=selected
        for name in BANKS:
            p=np.empty_like(selected)
            for j in range(2):p[:,j]=output[best[name,j]][:,j] if gate_records[name,j]['final_trigger'] else output['process'][:,j]
            output['policy_'+name]=p
        trscale=data.train_moments(tr)[1]
        for name,p in output.items():
            for j in range(2):
                for label in ['y','clean'] if name.startswith('policy_') or name=='process' else ['y']:
                    rv=np.concatenate([data.z[h]['rapid'][:,j] for h in tr]);weights=np.concatenate([np.full(len(data.z[h]['idx']),1/len(data.z[h]['idx'])) for h in tr]);order=np.argsort(rv);threshold=rv[order][np.searchsorted(np.cumsum(weights[order])/weights.sum(),.9)];rapid=(data.z[outer]['rapid'][:,j]>=threshold)&(data.z[outer]['rapid'][:,j]>0);_,scale=data.train_moments(tr,label);r=metric(data.y(outer,label)[:,j],p[:,j],scale[j],output['process'][:,j],rapid,data.z[outer]['bad'][:,j]);metrics.append(dict(stage='7B',outer=outer,candidate=name,horizon_s=0,gas=['co','co2'][j],evaluation_label=label,rapid_threshold=float(threshold),**r))
        np.savez_compressed(P/'results'/f'{outer}_B_predictions.npz',source_idx=data.z[outer]['idx'],**output);print('B evaluated',outer,choices[-2:],flush=True)
    df=pd.DataFrame(metrics);df.to_csv(P/'results/B_outer_metrics.csv',index=False);aggregate(df).to_csv(P/'results/B_macro_metrics.csv',index=False);pd.DataFrame(inner).to_csv(P/'results/B_inner_metrics.csv',index=False);pd.DataFrame(gates).to_csv(P/'results/B_gate_decisions.csv',index=False);pd.DataFrame(choices).to_csv(P/'results/B_choices.csv',index=False);dump(P/'audit/B_context_manifest.json',[json.loads((Path(p)/'meta.json').read_text())|dict(path=p) for p in folders+outerfolders]);dump(P/'audit/B_completion.json',dict(complete=True,seconds=time.perf_counter()-start,probe_contexts=len(folders),outer_contexts=len(outerfolders),triggered_outputs=sum(c['triggered'] for c in choices),outer_optical_corrections=sum(bool(r['outer_correction_fitted']) for r in gates),state_only_controls=True,gas_specific=True,named_heat_exceptions=False))
if __name__=='__main__':run()
