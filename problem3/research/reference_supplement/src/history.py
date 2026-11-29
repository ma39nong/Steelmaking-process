"""Availability-gated H0--H3 diagnostic; never an input to frozen Final."""
import argparse,json,time,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from .common import ROOT,P,CACHE,sha,dump
LAGS=np.array([1,2,4,10,20],dtype=int)  # 0.5,1,2,5,10 s; fixed before outcomes
ALPHAS=[.001,.1,10.]

def history_input(raw,source_idx,arrival_time,source_time):
    raw=np.asarray(raw);idx=np.asarray(source_idx,dtype=int);arrival=np.asarray(arrival_time);cutoff=np.asarray(source_time)
    past=idx[:,None]-LAGS[None,:]
    if past.min()<0:raise ValueError('history crosses heat start')
    if np.any(past>=idx[:,None]):raise ValueError('current/future gas input')
    if not np.all(arrival[past]<cutoff[:,None]):raise ValueError('historical observation not available strictly before cutoff')
    x=raw[past]
    if not np.isfinite(x).all():raise ValueError('nonfinite raw history; no offline cleaning')
    return x

def available(evidence):
    if evidence.get('diagnostic_mode')=='retrospective_sampling_clock':
        if not evidence.get('raw_past_values_confirmed') or not evidence.get('source'):raise ValueError('retrospective diagnostic requires explicit authorization and raw values')
        return True
    if not evidence.get('raw_history_available'):raise ValueError('raw gas history availability not confirmed')
    if not evidence.get('observation_timestamp_is_availability_time') and not evidence.get('arrival_files'):
        raise ValueError('need an availability clock or per-heat arrival timestamp arrays')
    if not evidence.get('source'):raise ValueError('availability evidence must name its source')
    return True

def run(evidence_path):
    evidence=json.loads(Path(evidence_path).read_text());available(evidence)
    cfg=json.loads((P/'configs/protocol.json').read_text())
    assert cfg['H_status']=='retrospective sampling-clock diagnostic authorized; no real-time availability claim'
    meta=json.loads((ROOT/'problem3/research/cache/continuous/data_current.json').read_text())
    heats=[a['heat'] for a in meta['heats']];data={h:dict(np.load(Path(meta['folder'])/(h+'.npz'))) for h in heats};fingerprints={};X={};Y={}
    for h in heats:
        z=data[h];idx=z['idx'];rawpath=ROOT/f'problem2/final/data/{h}_q2_processed.npz';q=np.load(rawpath)
        fingerprints[str(rawpath.relative_to(ROOT))]=sha(rawpath);fingerprints[str(Path(meta['folder'])/(h+'.npz'))]=sha(Path(meta['folder'])/(h+'.npz'))
        # Retrospective mode assumes past samples visible on the sampling clock; it does not assert actual arrival.
        arrival=q['time'] if evidence.get('diagnostic_mode')=='retrospective_sampling_clock' or evidence.get('observation_timestamp_is_availability_time') else np.load(evidence['arrival_files'][h])
        for g,gas in enumerate(['co','co2']):
            hist=history_input(q[gas+'_raw'],idx,arrival,z['time_axis'][idx]);opt=z['hist5'][idx];proc=z['time_oxygen'][idx]
            assert opt.shape[1]==264 and proc.shape[1]==5
            for name,features in [('H0',hist),('H1',np.c_[hist,opt]),('H2',np.c_[hist,proc]),('H3',np.c_[hist,proc,opt])]:X[h,g,name]=np.asarray(features,float)
            Y[h,g]=z['y'][:,g::2].astype(float)
            assert np.array_equal(Y[h,g],np.column_stack([q[gas+'_raw'][idx+int(v/.5)] for v in [0,15,30]]))
    signature=dict(protocol_sha=sha(P/'configs/protocol.json'),engine_sha=sha(__file__),evidence=evidence,inputs=fingerprints,lags_frames=LAGS.tolist(),alphas=ALPHAS)
    import hashlib
    tag=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:24];cache=CACHE/'history'/tag;cache.mkdir(parents=True,exist_ok=True)
    bank={};fitsets={};fitrows=[];start=time.perf_counter()
    for g in range(2):
        for name in ['H0','H1','H2','H3']:
            for h in heats:
                x=X[h,g,name];y=Y[h,g];bank[h,g,name]=(x.mean(0),x.T@x/len(x),y.mean(0),(y*y).mean(0),x.T@y/len(x))
    def model(train,g,name):
        key=(tuple(sorted(train)),g,name)
        if key in fitsets:return fitsets[key]
        ident='-'.join(key[0])+'_'+str(g)+'_'+name;p=cache/(ident+'.npz');status=cache/(ident+'.json')
        if p.exists() and status.exists() and json.loads(status.read_text())['status']=='completed':m=dict(np.load(p))
        else:
            dump(status,dict(status='running',train=list(key[0]),gas=g,model=name,signature=tag))
            mu,xx,ym,yy,xy=[np.mean([bank[h,g,name][k] for h in train],0) for k in range(5)]
            C=xx-np.outer(mu,mu);sd=np.sqrt(np.maximum(np.diag(C),0));sd[sd<1e-8]=1;C=C/sd[:,None]/sd[None,:]
            ev,U=eigh((C+C.T)/2,check_finite=False);ev=np.maximum(ev,0);D=(xy-mu[:,None]*ym)/sd[:,None]
            coef=np.stack([U@((U.T@D)/(ev[:,None]+a)) for a in ALPHAS]);scale=np.sqrt(np.maximum(yy-ym*ym,1e-12))
            m=dict(mu=mu,sd=sd,ym=ym,scale=scale,coef=coef);np.savez_compressed(p,**m)
            dump(status,dict(status='completed',train=list(key[0]),gas=g,model=name,signature=tag,checkpoint_sha256=sha(p)))
        fitsets[key]=m;fitrows.append(dict(train='|'.join(key[0]),gas=g,model=name,checkpoint=str(p),checkpoint_sha256=sha(p)));return m
    def predict(m,h,g,name,k):return np.maximum(0,m['ym']+((X[h,g,name]-m['mu'])/m['sd'])@m['coef'][k])
    metrics=[];cv=[];choices=[]
    for outer in heats:
        tr=[h for h in heats if h!=outer];saved={}
        for g,gas in enumerate(['co','co2']):
            for name in ['H0','H1','H2','H3']:
                loss=[]
                for val in tr:
                    train=[h for h in tr if h!=val];m=model(train,g,name)
                    values=[]
                    for k,a in enumerate(ALPHAS):
                        rmse=np.sqrt(np.mean((predict(m,val,g,name,k)-Y[val,g])**2,0));values.append(rmse/m['scale'])
                        for j,h in enumerate([0,15,30]):cv.append(dict(outer=outer,validation=val,gas=gas,model=name,horizon_s=h,alpha=a,rmse=float(rmse[j]),nrmse=float(rmse[j]/m['scale'][j])))
                    loss.append(values)
                scores=np.mean(loss,0);indices=np.argmin(scores,axis=0);m=model(tr,g,name);pred=np.column_stack([predict(m,outer,g,name,int(indices[j]))[:,j] for j in range(3)]);saved[gas+'_'+name]=pred
                for j,h in enumerate([0,15,30]):
                    y=Y[outer,g][:,j];err=pred[:,j]-y;rmse=float(np.sqrt(np.mean(err*err)))
                    metrics.append(dict(outer=outer,gas=gas,model=name,horizon_s=h,n=len(y),mae=float(np.mean(abs(err))),rmse=rmse,r2=float(1-np.mean(err*err)/np.var(y)),nrmse=rmse/float(m['scale'][j]),training_scale=float(m['scale'][j])))
                    choices.append(dict(outer=outer,gas=gas,model=name,horizon_s=h,alpha=ALPHAS[int(indices[j])],inner_score=float(scores[indices[j],j]),training_heats='|'.join(tr)))
        np.savez_compressed(cache/(outer+'_predictions.npz'),source_idx=data[outer]['idx'],**saved)
        dump(cache/(outer+'_status.json'),dict(status='completed',outer=outer,train=tr,config=signature));print('H0-H3 completed',outer,flush=True)
    df=pd.DataFrame(metrics);df.to_csv(P/'tables/history_per_heat.csv',index=False);pd.DataFrame(cv).to_csv(P/'tables/history_inner_validation.csv',index=False);pd.DataFrame(choices).to_csv(P/'tables/history_choices.csv',index=False)
    macros=[];paired=[];deletion=[]
    for (gas,h),z in df.groupby(['gas','horizon_s']):
        for name,v in z.groupby('model'):macros.append(dict(gas=gas,horizon_s=h,model=name,**{c:float(v[c].mean()) for c in ['mae','rmse','r2','nrmse']},worst_heat=str(v.loc[v.rmse.idxmax(),'outer']),worst_rmse=float(v.rmse.max())))
        for new,base in [('H1','H0'),('H2','H0'),('H3','H2'),('H3','H1')]:
            b=z[z.model==base].set_index('outer').loc[heats];n=z[z.model==new].set_index('outer').loc[heats];gains=100*(1-n.rmse.to_numpy()/b.rmse.to_numpy());rng=np.random.default_rng(20261129);draw=rng.integers(0,10,(2000,10));lo,hi=np.quantile(gains[draw].mean(1),[.025,.975])
            paired.append(dict(gas=gas,horizon_s=h,comparison=new+'/'+base,paired_mean_gain_percent=float(gains.mean()),ci_low=float(lo),ci_high=float(hi),positive_heats=int((gains>0).sum()),macro_rmse_ratio_gain_percent=float(100*(1-n.rmse.mean()/b.rmse.mean()))))
            for i,heat in enumerate(heats):deletion.append(dict(gas=gas,horizon_s=h,comparison=new+'/'+base,deleted_heat=heat,remaining_mean_gain_percent=float(np.delete(gains,i).mean())))
    pd.DataFrame(macros).to_csv(P/'tables/history_macro.csv',index=False);pd.DataFrame(paired).to_csv(P/'tables/history_paired_gains.csv',index=False);pd.DataFrame(deletion).to_csv(P/'tables/history_deletion_sensitivity.csv',index=False);pd.DataFrame(fitrows).to_csv(P/'audit/history_fit_manifest.csv',index=False)
    dump(P/'audit/history_result.json',dict(status='completed',signature=signature,fit_sets=len(fitsets),outer_tasks=len(choices),predictions_cache=str(cache),seconds=time.perf_counter()-start));return df
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--availability-evidence',required=True);run(parser.parse_args().availability_evidence)
