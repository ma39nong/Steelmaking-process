"""Pre-registered staged nested LOHO; outer outcomes never update candidates."""
import json,time
from collections import OrderedDict
import numpy as np
from .common import P2,CFG,CACHE,dump,write_csv,sha256
from .data import Data
from .features import history_features,time_design
from .probes import Moments,fit_probe,fit_time,SmallRidge
from .metrics import measure,train_rapid_threshold
FAMILIES=['T','F0','F1_equal','F1_prior','F2','F3_single','F3_joint']
GASES=['co','co2']

def candidates(family,dim=None):
    dims=[dim] if dim is not None else (CFG['time_degrees'] if family=='T' else CFG['pca_dims'] if family=='F2' else CFG['pls_dims'] if family.startswith('F3') else [0])
    return [(int(d),float(a)) for d in dims for a in (CFG['pls_ridge_lambda'] if family.startswith('F3') else CFG['ridge_lambda'])]

class Experiment:
    def __init__(self,data):
        self.data=data;self.m=Moments(data);self.cv=[];self.metrics=[];self.selection=[];self.timefits={};self.zcache=OrderedDict();self.predfiles=[];self.contribution=[]
    def timefit(self,train,k,degree,label='raw'):
        key=(tuple(sorted(train)),k,degree,label)
        if key not in self.timefits:self.timefits[key]=fit_time(self.data,train,k,degree,label)
        return self.timefits[key]
    def add_cv(self,stage,outer,val,g,fam,k,L,dim,alpha,y,pred,scale,baseline):
        rmse=float(np.sqrt(np.mean((pred-y)**2)));br=float(np.sqrt(np.mean((baseline-y)**2)))
        r=dict(stage=stage,outer_test=outer,validation=val,gas=GASES[g],family=fam,horizon_s=CFG['horizons_s'][k],history=L,dim=dim,alpha=alpha,rmse=rmse,nrmse=rmse/scale,baseline_rmse=br,ratio=rmse/br)
        self.cv.append(r);return r
    @staticmethod
    def choose(rows,criterion='nrmse'):
        groups={}
        for r in rows:
            key=(r['dim'],r['alpha'],r['horizon_s'],r['history']);groups.setdefault(key,[]).append(r[criterion])
        key=min(groups,key=lambda k:(np.mean(groups[k]),k[2],k[3],k[0],k[1]));return dict(dim=int(key[0]),alpha=float(key[1]),horizon_s=int(key[2]),history=int(key[3]),inner_score=float(np.mean(groups[key])))
    def record(self,stage,outer,g,family,k,L,dim,alpha,pred,baseline,scale,label='raw',role='real_time',unclipped=None):
        y=self.data.y(outer,k,label)[:,g];train=[h for h in self.data.heats if h!=outer];threshold=train_rapid_threshold(self.data,train,k,g)
        mask=(self.data.targets[outer]['rapid'][:,k,g]>=threshold)&(self.data.targets[outer]['rapid'][:,k,g]>0)
        row=dict(stage=stage,outer_test=outer,gas=GASES[g],family=family,horizon_s=CFG['horizons_s'][k],history=L,dim=dim,alpha=alpha,evaluation_label=label,role=role,rapid_threshold=threshold,negative_prediction_fraction=float(np.mean(unclipped<0)) if unclipped is not None else 0.,**measure(y,pred,scale,baseline,mask,self.data.targets[outer]['outlier'][:,k,g]))
        self.metrics.append(row);return row
    def zfull(self,train,family,dim,k,g,mode='raw',label='raw'):
        key=(tuple(sorted(train)),family,dim,k,g,mode,label)
        if key not in self.zcache:
            model=fit_probe(self.m,train,family,dim,.001,k,g,mode,label)
            self.zcache[key]={h:model.project_full(h) for h in self.data.heats}
        self.zcache.move_to_end(key)
        while len(self.zcache)>6:self.zcache.popitem(last=False)
        return self.zcache[key]
    def historyfit(self,train,family,dim,k,L,g,mode='raw',label='raw',time_degree=0):
        zs=self.zfull(train,family,dim,k,g,mode,label);xs={h:history_features(zs[h],L)[self.data.targets[h]['idx']] for h in self.data.heats}
        if time_degree:
            tau=CFG['horizons_s'][k]
            xs={h:np.column_stack([xs[h],time_design(self.data.targets[h]['time'][self.data.targets[h]['idx']]+tau,time_degree)]) for h in self.data.heats}
        ys={h:self.data.y(h,k,label)[:,g,None] for h in self.data.heats};return SmallRidge(xs,ys,train)
    def execute_fold(self,outer):
        d=self.data;train=[h for h in d.heats if h!=outer];print('outer',outer,'baseline CV',flush=True);fold_start=time.perf_counter()
        # All time-baseline selections are training-only and target-matched.
        time_choices={};base_cv={}
        for k,tau in enumerate(CFG['horizons_s']):
            rt={g:[] for g in range(2)}
            for val in train:
                fit=[h for h in train if h!=val]
                for degree,alpha in candidates('T'):
                    m=self.timefit(fit,k,degree);pp=m.predict(val,alpha)
                    for g in range(2):
                        # Ratio=1 for each time candidate itself; select by NRMSE.
                        r=self.add_cv('time',outer,val,g,'T',k,1,degree,alpha,d.y(val,k)[:,g],pp[:,g],m.scale[g],pp[:,g]);rt[g].append(r)
            for g in range(2):
                choice=self.choose(rt[g]);time_choices[k,g]=choice
                for val in train:
                    fit=[h for h in train if h!=val];m=self.timefit(fit,k,choice['dim']);base_cv[k,g,val]=m.predict(val,choice['alpha'])[:,g]
        # A: feature dimensions are selected only at zero lead, per family and gas.
        print('outer',outer,'A feature CV',flush=True);A={}
        for val in train:
            fit=[h for h in train if h!=val]
            for fam in FAMILIES[1:]:
                for dim,alpha in candidates(fam):
                    for g in range(2):
                        m=fit_probe(self.m,fit,fam,dim,alpha,0,g);pred=m.predict_full(val)[d.targets[val]['idx']]
                        self.add_cv('A',outer,val,g,fam,0,1,dim,alpha,d.y(val,0)[:,g],pred,m.scale,base_cv[0,g,val])
        for fam in FAMILIES[1:]:
            for g in range(2):
                A[fam,g]=self.choose([r for r in self.cv if r['stage']=='A' and r['outer_test']==outer and r['family']==fam and r['gas']==GASES[g]])
        low={g:min(FAMILIES[2:],key=lambda f:(A[f,g]['inner_score'],FAMILIES.index(f))) for g in range(2)}
        # B: no dimension search across horizons, only the pre-registered penalty grid.
        print('outer',outer,'B horizon CV; low families',low,flush=True)
        fixed=np.empty((len(FAMILIES),len(CFG['horizons_s']),len(d.targets[outer]['idx']),2),dtype=np.float32);B={}
        for k,tau in enumerate(CFG['horizons_s']):
            for g in range(2):
                c=time_choices[k,g];m=self.timefit(train,k,c['dim']);p=m.predict(outer,c['alpha'])[:,g];fixed[0,k,:,g]=p
                self.record('B',outer,g,'T',k,1,c['dim'],c['alpha'],p,p,m.scale[g],unclipped=m.predict(outer,c['alpha'],False)[:,g])
            for fam in FAMILIES[1:]:
                for g in range(2):
                    dim=A[fam,g]['dim'];rr=[]
                    for val in train:
                        fit=[h for h in train if h!=val]
                        for _,alpha in candidates(fam,dim):
                            m=fit_probe(self.m,fit,fam,dim,alpha,k,g);p=m.predict_full(val)[d.targets[val]['idx']]
                            rr.append(self.add_cv('B',outer,val,g,fam,k,1,dim,alpha,d.y(val,k)[:,g],p,m.scale,base_cv[k,g,val]))
                    c=self.choose(rr);B[fam,k,g]=c;m=fit_probe(self.m,train,fam,dim,c['alpha'],k,g);pred=m.predict_full(outer)[d.targets[outer]['idx']];fixed[FAMILIES.index(fam),k,:,g]=pred
                    self.record('B',outer,g,fam,k,1,dim,c['alpha'],pred,fixed[0,k,:,g].astype(float),m.scale,unclipped=m.predict_full(outer,False)[d.targets[outer]['idx']])
                    if k==0 and fam in ['F3_single','F3_joint']:
                        self.contribution.append(dict(heat=outer,gas=GASES[g],family=fam,dim=dim,beta=m.coef/m.scale,projection=m.P))
        # C: history limited to a low-dimensional family chosen from training A.
        print('outer',outer,'C history CV',flush=True);C={};crows={g:[] for g in range(2)};history_pred=np.full((2,len(CFG['history_horizons_s']),len(CFG['history_frames']),len(d.targets[outer]['idx'])),np.nan,dtype=np.float32)
        for g in range(2):
            fam=low[g];dim=A[fam,g]['dim']
            for tau in CFG['history_horizons_s']:
                k=CFG['horizons_s'].index(tau)
                for val in train:
                    fit=[h for h in train if h!=val]
                    for L in CFG['history_frames']:
                        design=self.historyfit(fit,fam,dim,k,L,g)
                        for alpha in CFG['ridge_lambda']:
                            pred=design.predict(val,alpha)[:,0]
                            crows[g].append(self.add_cv('C',outer,val,g,fam,k,L,dim,alpha,d.y(val,k)[:,g],pred,design.scale[0],base_cv[k,g,val]))
                for L in CFG['history_frames']:
                    rr=[r for r in crows[g] if r['horizon_s']==tau and r['history']==L];choice=self.choose(rr);C[k,L,g]=choice
                    m=self.historyfit(train,fam,dim,k,L,g);pred=m.predict(outer,choice['alpha'])[:,0];history_pred[g,CFG['history_horizons_s'].index(tau),CFG['history_frames'].index(L)]=pred
                    self.record('C',outer,g,fam,k,L,dim,choice['alpha'],pred,fixed[0,k,:,g].astype(float),m.scale[0],unclipped=m.predict(outer,choice['alpha'],False)[:,0])
        # D chooses a prediction task by matched-baseline relative loss, not RMSE across unequal targets.
        policy={};diagnostics={};prior={}
        print('outer',outer,'D locked contrasts',flush=True)
        for g in range(2):
            fam=low[g];choice=self.choose(crows[g],'ratio');tau=choice['horizon_s'];k=CFG['horizons_s'].index(tau);L=choice['history'];dim=choice['dim'];alpha=choice['alpha'];policy[GASES[g]]=dict(family=fam,**choice);base=fixed[0,k,:,g].astype(float)
            for name,mode,label,degree,role in [('selected','raw','raw',0,'real_time'),('causal','causal','raw',0,'causal_diagnostic'),('offline','offline','raw',0,'offline_diagnostic'),('clean_train','raw','clean',0,'label_diagnostic'),('time_plus','raw','raw',time_choices[k,g]['dim'],'conditional_information_probe')]:
                m=self.historyfit(train,fam,dim,k,L,g,mode,label,degree);unclipped=m.predict(outer,alpha,False)[:,0];pred=np.maximum(0,unclipped)
                diagnostics[GASES[g]+'_'+name]=pred
                # Each result is evaluated on both raw and clean observed targets.
                for evaluation in ['raw','clean']:
                    if evaluation=='raw':baseline=base;scale=self.timefit(train,k,time_choices[k,g]['dim']).scale[g]
                    else:
                        bt=self.timefit(train,k,time_choices[k,g]['dim'],'clean');baseline=bt.predict(outer,time_choices[k,g]['alpha'])[:,g];scale=bt.scale[g]
                    self.record('D',outer,g,name,k,L,dim,alpha,pred,baseline,scale,evaluation,role,unclipped)
            observed=np.concatenate([d.targets[h]['delay_'+GASES[g]] for h in train]);q2=float(np.median(observed)) if len(observed)>=3 else None
            ptau=min(CFG['horizons_s'],key=lambda h:(abs(h-q2),h)) if q2 is not None else None
            prior[GASES[g]]=dict(training_windows=len(observed),median_observed_s=q2,proposed_horizon_s=ptau)
            if ptau is not None:
                kk=CFG['horizons_s'].index(ptau);c=B[fam,kk,g];pred=fixed[FAMILIES.index(fam),kk,:,g].astype(float);self.record('Q2_prior',outer,g,fam,kk,1,c['dim'],c['alpha'],pred,fixed[0,kk,:,g].astype(float),self.timefit(train,kk,time_choices[kk,g]['dim']).scale[g],role='training_only_response_reference')
            self.selection.append(dict(outer_test=outer,gas=GASES[g],family=fam,**choice,q2_training_windows=len(observed),q2_median_s=q2,q2_proposed_s=ptau))
        path=P2/'results'/f'{outer}_predictions.npz';np.savez_compressed(path,source_idx=d.targets[outer]['idx'],source_time=d.targets[outer]['time'][d.targets[outer]['idx']],families=FAMILIES,horizons_s=CFG['horizons_s'],fixed_prediction=fixed,history_frames=CFG['history_frames'],history_horizons_s=CFG['history_horizons_s'],history_prediction=history_pred,policy_json=json.dumps(policy),**diagnostics)
        self.predfiles.append(path.name)
        dump(P2/'results'/f'{outer}_selection.json',dict(outer_test=outer,training_heats=train,A={f+'_'+GASES[g]:v for (f,g),v in A.items()},time={str(CFG['horizons_s'][k])+'_'+GASES[g]:v for (k,g),v in time_choices.items()},policy=policy,q2_reference=prior))
        self.checkpoint();print('outer',outer,'finished seconds',round(time.perf_counter()-fold_start,2),flush=True)
    def checkpoint(self):
        write_csv(P2/'results/inner_validation.csv',self.cv);write_csv(P2/'results/outer_metrics.csv',self.metrics)
        if self.selection:write_csv(P2/'results/selected_policy.csv',self.selection)
        dump(P2/'audit/fit_scope.json',dict(fit_sets=[list(t) for t in sorted(self.m.fit_sets)],validation_unit='whole heat',no_global_feature_fit=True,policy_scope='each outer choice uses that outer training heats only'))
        if self.contribution:
            payload={}
            for r in self.contribution:
                key=r['heat']+'_'+r['gas']+'_'+r['family'];payload[key+'_beta']=r['beta'];payload[key+'_projection']=r['projection']
            np.savez_compressed(P2/'results/pls_contributions.npz',wavelength=np.linspace(*CFG['common_grid_nm'][:2],CFG['common_grid_nm'][2]),**payload)

def run(resume=False):
    if sha256(P2/'configs/protocol.json')!=json.loads((P2/'audit/frozen_phase1.json').read_text())['protocol_sha256']:raise ValueError('registered protocol changed')
    data=Data();e=Experiment(data);done=[]
    marker=P2/'audit/experiment_completion.json'
    if marker.exists():marker.unlink()
    if resume and (P2/'results/outer_metrics.csv').exists():
        import pandas as pd
        e.cv=pd.read_csv(P2/'results/inner_validation.csv').to_dict('records');e.metrics=pd.read_csv(P2/'results/outer_metrics.csv').to_dict('records');e.selection=pd.read_csv(P2/'results/selected_policy.csv').to_dict('records')
        done=sorted(set(r['outer_test'] for r in e.selection));e.predfiles=[h+'_predictions.npz' for h in done]
        old=np.load(P2/'results/pls_contributions.npz')
        for key in old.files:
            if key.endswith('_beta'):
                stem=key[:-5];h,g,fam=stem.split('_',2);P=old[stem+'_projection'];e.contribution.append(dict(heat=h,gas=g,family=fam,dim=P.shape[1],beta=old[key],projection=P))
        scope=P2/'audit/fit_scope.json'
        if scope.exists():e.m.fit_sets.update(tuple(t) for t in json.loads(scope.read_text())['fit_sets'])
        print('Resuming completed folds:',done,flush=True)
    for h in data.heats:
        if h not in done:e.execute_fold(h)
    dump(P2/'audit/experiment_completion.json',dict(outer_folds=10,inner_rows=len(e.cv),metric_rows=len(e.metrics),predictions=e.predfiles,complex_models_trained=False,protocol_sha256=sha256(P2/'configs/protocol.json')))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.resume)
