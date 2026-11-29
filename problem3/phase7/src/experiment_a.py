"""Fixed-expression global/group/domain/OOF-domain-correction comparison."""
import json,time,hashlib,concurrent.futures
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from .data import Inputs,P,LOCAL
from .models import Store,ENGINE
from problem3.continuous.src.common import BASE,key,dump
from problem3.continuous.src.cpu import all_train_sets
from problem3.continuous.src.evaluate import evaluate,aggregate
ALPHAS=[.001,.1,10.];GAMMAS=[0,.25,.5,1.];FEATURES=['hist5','shape_bright']
D=None;S=None;CONTEXTS=None

def init():
    global D,S,CONTEXTS
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);D=Inputs();S=Store(D);CONTEXTS={tuple(sorted(r['train'])):r for r in json.loads((BASE/'phase4/audit/context_manifest.json').read_text()) if r['scenario']=='spectral'}

def domain_groups(train,grid_hash):
    result={}
    for h in train:result.setdefault(grid_hash[h],[]).append(h)
    return result

def candidate_names():
    out=[]
    for a in ALPHAS:
        for name in ['A0','A1_soft','A1_hard','A2']:out.append(f'{name}|{a}')
        for g in GAMMAS:out.append(f'A3|{a}|{g}')
    return out

def choose(cv,names,column):
    scores={n:float(cv[(cv.candidate==n)&(cv.column==column)].nrmse.mean()) for n in names};return min(names,key=lambda n:(scores[n],names.index(n))),scores

def context(train,feature):
    signature=dict(train=sorted(train),feature=feature,engine=ENGINE,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());folder=LOCAL/'A_contexts'/key(signature);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'meta.json').exists() and json.loads((folder/'meta.json').read_text()).get('status')=='completed':return str(folder)
    started=time.perf_counter();dump(folder/'meta.json',dict(signature,status='running'));data=D;store=S;old=CONTEXTS[tuple(sorted(train))];groups=old['groups']['2'];domains=domain_groups(train,data.grid_hash);heldout=[h for h in data.heats if h not in train];predictions={};provenance=[];model_paths=[]
    for alpha in ALPHAS:
        cfg=dict(algorithm='ridge',feature=feature,alpha=alpha);base_model,base_path=store.get(train,cfg,role='ordinary');model_paths.append(base_path);base={h:np.maximum(0,base_model.predict(data,h)) for h in heldout};group_models=[]
        for group in groups:m,path=store.get(group,cfg,role='ordinary');group_models.append(m);model_paths.append(path)
        hard={};correction={};oof={}
        for h in train:
            fit=[k for k in train if k!=h];pv,path=store.prediction(fit,cfg,h,role='ordinary');oof[h]=data.y(h)-pv;provenance.append(dict(alpha=alpha,label_heat=h,global_fit=fit,base_model=path))
        for domain,members in domains.items():
            if len(members)<2:hard[domain]=None;correction[domain]=None;continue
            m,path=store.get(members,cfg,role='ordinary');hard[domain]=m;model_paths.append(path);r,path=store.get(members,cfg,labels=oof,role='domain_oof_residual');correction[domain]=r;model_paths.append(path)
        for h in heldout:
            p0=base[h];z=(data.x(h,'shape_bright')-np.asarray(old['mu']))/np.asarray(old['sd']);centers=np.asarray(old['group_centers']['2']);dist=np.mean((z[:,None,:]-centers[None,:,:])**2,-1);w=softmax(-dist,axis=1);gp=np.stack([np.maximum(0,m.predict(data,h)) for m in group_models],axis=1);predictions[h+f'__A0|{alpha}']=p0;predictions[h+f'__A1_soft|{alpha}']=np.sum(w[:,:,None]*gp,axis=1);predictions[h+f'__A1_hard|{alpha}']=gp[np.arange(len(z)),np.argmin(dist,axis=1)]
            domain=data.grid_hash[h];m=hard.get(domain);r=correction.get(domain);predictions[h+f'__A2|{alpha}']=np.maximum(0,m.predict(data,h)) if m is not None else p0;delta=r.predict(data,h) if r is not None else np.zeros_like(p0)
            for gamma in GAMMAS:predictions[h+f'__A3|{alpha}|{gamma}']=np.maximum(0,p0+gamma*delta)
    # Exact addition-only controls, keeping optical expression and history unchanged.
    control_features=dict(C_time='time',C_process_TO='time_oxygen',C_process_flow='process',C_optical_TO='matched_|'+feature+'|time_oxygen',C_optical_flow='matched_|'+feature+'|process')
    for name,f in control_features.items():
        for alpha in ALPHAS:
            cfg=dict(algorithm='ridge',feature=f,alpha=alpha);m,path=store.get(train,cfg,role='ordinary');model_paths.append(path)
            for h in heldout:predictions[h+f'__{name}|{alpha}']=np.maximum(0,m.predict(data,h))
    np.savez_compressed(folder/'predictions.npz',**predictions);dump(folder/'meta.json',dict(signature,status='completed',seconds=time.perf_counter()-started,heldout=heldout,groups=groups,domain_members=domains,training_grid_metadata={h:data.grid_metadata[h] for h in train},original_group_signature=old['signature'],residual_provenance=provenance,model_folders=sorted(set(model_paths)),operational_clip='nonnegative global and component group predictions; nonnegative final after residual addition'));return str(folder)

def worker(args):return context(*args)

def run():
    data=Inputs();start=time.perf_counter();tasks=[(train,f) for train in all_train_sets(data.heats) for f in FEATURES];folders=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for i,path in enumerate(pool.map(worker,tasks)):
            folders.append(path)
            if i%10==0:print('A contexts',i,'/',len(tasks),flush=True)
    lookup={(tuple(sorted(m['train'])),m['feature']):path for path in folders if (m:=json.loads((Path(path)/'meta.json').read_text()))};cv=[];choices=[];rows=[];groups=dict(A0=[n for n in candidate_names() if n.startswith('A0|')],A1=[n for n in candidate_names() if n.startswith('A1_soft|')],A1_hard_sensitivity=[n for n in candidate_names() if n.startswith('A1_hard|')],A2=[n for n in candidate_names() if n.startswith('A2|')],A3=[n for n in candidate_names() if n.startswith('A3|')]);groups['A_selected']=groups['A0']+groups['A1']+groups['A2']+groups['A3'];control_names=['C_time','C_process_TO','C_process_flow','C_optical_TO','C_optical_flow'];groups.update({c:[f'{c}|{a}' for a in ALPHAS] for c in control_names})
    for outer in data.heats:
        tr=[h for h in data.heats if h!=outer]
        for feature in FEATURES:
            inner=[]
            for val in tr:
                fit=[h for h in tr if h!=val];path=lookup[tuple(sorted(fit)),feature];a=np.load(Path(path)/'predictions.npz');_,scale=data.train_moments(fit)
                for ident in a.files:
                    if not ident.startswith(val+'__'):continue
                    name=ident.split('__',1)[1];rmse=np.sqrt(np.mean((a[ident]-data.y(val))**2,0))
                    for j in range(6):inner.append(dict(outer=outer,feature=feature,validation=val,candidate=name,column=j,rmse=float(rmse[j]),nrmse=float(rmse[j]/scale[j])))
            cv+=inner;df=pd.DataFrame(inner);outerfile=Path(lookup[tuple(sorted(tr)),feature])/'predictions.npz';a=np.load(outerfile);output={n.split('__',1)[1]:a[n] for n in a.files if n.startswith(outer+'__')}
            for name,names in groups.items():
                p=np.empty_like(data.y(outer))
                for j in range(6):chosen,scores=choose(df,names,j);p[:,j]=output[chosen][:,j];choices.append(dict(outer=outer,feature=feature,group=name,column=j,chosen=chosen,inner_score=scores[chosen]))
                output['policy_'+name]=p
            baseline=output['policy_C_time']
            for name,p in output.items():
                for r in evaluate(data,outer,name,p,baseline,'7A'):rows.append(dict(r,feature=feature))
                if name.startswith('policy_'):
                    for r in evaluate(data,outer,name,p,baseline,'7A','clean'):rows.append(dict(r,feature=feature))
            np.savez_compressed(P/'results'/f'{outer}_{feature}_A_predictions.npz',source_idx=data.z[outer]['idx'],**output);print('A evaluated',outer,feature,flush=True)
    df=pd.DataFrame(rows);df.to_csv(P/'results/A_outer_metrics.csv',index=False);pd.concat([aggregate(z).assign(feature=f) for f,z in df.groupby('feature')]).to_csv(P/'results/A_macro_metrics.csv',index=False);pd.DataFrame(cv).to_csv(P/'results/A_inner_metrics.csv',index=False);pd.DataFrame(choices).to_csv(P/'results/A_choices.csv',index=False);dump(P/'audit/A_context_manifest.json',[json.loads((Path(p)/'meta.json').read_text())|dict(path=p) for p in folders]);dump(P/'audit/A_completion.json',dict(complete=True,seconds=time.perf_counter()-start,contexts=len(folders),features=FEATURES,outer_heats=data.heats,primary_horizon=0,secondary_horizons=[15,30],no_named_heat_exceptions=True));print('A complete',time.perf_counter()-start)
if __name__=='__main__':run()
