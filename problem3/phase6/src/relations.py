"""Source-only state matching, endpoint sensitivity, and train-nine feature stability."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from .common import *

REPRESENTATIONS=['raw64','brightness','shape64','background_shape64','peak_share64','peak_background_ratio64']

def correlations(X,Y):
    x=rankdata(X,axis=0);x-=x.mean(0);y=rankdata(Y,axis=0);y-=y.mean(0);den=np.sqrt((x*x).sum(0)[:,None]*(y*y).sum(0)[None,:]);return np.divide(x.T@y,den,out=np.zeros((X.shape[1],Y.shape[1])),where=den>0)

def select_stable(train_rhos):
    med=np.median(train_rhos,axis=0);agree=np.mean(np.sign(train_rhos)==np.sign(med)[None,:],axis=0);eligible=(agree>=7/9-1e-12)&(abs(med)>=.15);score=abs(med)*agree;chosen=sorted(np.flatnonzero(eligible),key=lambda j:(-score[j],j))[:5];return med,agree,eligible,chosen

def condition_features(state,feature,reference_state,reference_feature,mu,sd,k=32):
    distance,ids=cKDTree((reference_state-mu)/sd).query((state-mu)/sd,k=min(k,len(reference_state)),workers=1)
    if ids.ndim==1:ids=ids[:,None]
    return feature-reference_feature[ids].mean(1),np.asarray(distance).reshape(len(state),-1).mean(1)

def descriptors(d,features):
    rows=[];component=pd.read_csv(P/'results/spectral_components.csv');component=component[component.opening_channels.eq(61)].set_index('heat')
    for source in d.heats:
        iz=d.z[source]['idx'];fs=features[source];s=fs['state'][iz];mu,sd=heat_moments([s]);tree=cKDTree((s-mu)/sd)
        # Radius from source samples with >=20s temporal separation, fixed rule.
        # 81 nearest indices guarantee a possible outside +/-40 index neighborhood.
        dd,ii=tree.query((s-mu)/sd,k=min(101,len(s)),workers=1);separation=abs(ii-np.arange(len(s))[:,None]);temporal=np.where(separation>=40,dd,np.inf).min(1);threshold=np.quantile(temporal[np.isfinite(temporal)],.95)
        for target in d.heats:
            if target==source:continue
            it=d.z[target]['idx'];ft=features[target];q=ft['state'][it];dist,near=tree.query((q-mu)/sd);row=dict(source=source,target=target,process_distance_mean=dist.mean(),process_distance_median=np.median(dist),source_support_radius95=threshold,process_outside_radius_fraction=np.mean(dist>threshold),process_outside_range_fraction=np.mean(((q<s.min(0))|(q>s.max(0))).any(1)),log_brightness_gap=abs(np.log(ft['brightness'][it,0].mean()/fs['brightness'][iz,0].mean())),peak_energy_fraction_gap=abs(component.loc[target].peak_energy_fraction_mean-component.loc[source].peak_energy_fraction_mean),different_native_grid=int(source.startswith('6B')!=target.startswith('6B')))
            for rep in REPRESENTATIONS:
                x=fs[rep][iz].astype(float);y=ft[rep][it].astype(float);mx=x.mean(0);my=y.mean(0);floor=max(float(np.sqrt(np.mean(mx*mx))),1e-12);row[rep+'_mean_gap']=float(np.sqrt(np.mean((my-mx)**2))/floor);unmatched=np.mean((x*x).mean(0)+(y*y).mean(0)-2*mx*my);matched=np.mean((y-x[near])**2);row[rep+'_state_matching_mse_ratio']=float(matched/max(unmatched,1e-12))
            rows.append(row)
    result=pd.DataFrame(rows);result.to_csv(P/'results/pair_distribution_descriptors.csv',index=False);return result

def associations(desc):
    errors=pd.read_csv(P/'results/transfer_diagnostics.csv');res=pd.read_csv(P/'results/edge_residuals.csv');join=['scenario','family','source','target','gas','horizon_s'];z=errors.merge(res,on=join,validate='one_to_one').merge(desc,on=['source','target'],validate='many_to_one');columns=['log_brightness_gap','shape64_mean_gap','background_shape64_mean_gap','peak_share64_mean_gap','peak_background_ratio64_mean_gap','process_distance_mean','process_outside_radius_fraction','different_native_grid'];rows=[]
    for key,q in z.groupby(['scenario','family','gas','horizon_s']):
        meta=dict(zip(['scenario','family','gas','horizon_s'],key))
        for name in columns:
            rho=spearman(q[name],np.log(q.target_nrmse));rr=spearman(q[name],q.additive_log_error_residual);deleted=[spearman(v[name],v.additive_log_error_residual) for h in sorted(set(q.source)) if len(v:=q[(q.source!=h)&(q.target!=h)])>0];valid=np.array([v for v in deleted if np.isfinite(v)]);rows.append(dict(meta,descriptor=name,rho_log_target_nrmse=rho,rho_after_source_target_effects=rr,heat_delete_min=float(valid.min()) if len(valid) else np.nan,heat_delete_max=float(valid.max()) if len(valid) else np.nan,heat_delete_same_sign=int((np.sign(valid)==np.sign(rr)).sum()),heat_delete_n=len(valid)))
    pd.DataFrame(rows).to_csv(P/'results/error_descriptor_associations.csv',index=False)

def stability(d,features,a):
    rows=[];selection=[];split=[];variance=[];cfg=dict(algorithm='lgbm',feature='process');paths={}
    for outer in d.heats:
        train=[h for h in d.heats if h!=outer];reference_states={h:features[h]['state'][d.z[h]['idx']].astype(float) for h in d.heats};mu,sd=heat_moments([reference_states[h] for h in train]);split.append(dict(outer=outer,train=train,state_mean=mu.tolist(),state_sd=sd.tolist(),k=32,selection='sign>=7/9 and |median Spearman|>=.15, max5 by |median|*agreement'))
        residual={}
        for h in d.heats:
            fit=[k for k in train if k!=h];p=a.prediction(fit,cfg,h);residual[h]=d.y(h)[:,:2]-p[:,:2]
        for rep in REPRESENTATIONS:
            raw={h:features[h][rep][d.z[h]['idx']].astype(float) for h in d.heats};pool=np.concatenate([raw[h] for h in train]);muR=pool.mean(0);between=np.var([raw[h].mean(0) for h in train],axis=0);within=np.mean([raw[h].var(0) for h in train],axis=0);variance.append(dict(outer=outer,representation=rep,between_fraction=float(np.mean(between/np.maximum(between+within,1e-12)))))
            rawr={h:correlations(raw[h],d.y(h)[:,:2]) for h in d.heats};cond={}
            for h in d.heats:
                library=[k for k in train if k!=h];X=np.concatenate([raw[k] for k in library]);state=np.concatenate([reference_states[k] for k in library]);Z,dist=condition_features(reference_states[h],raw[h],state,X,mu,sd);cond[h]=correlations(Z,residual[h])
            for gas in range(2):
                trainr=np.array([cond[h][:,gas] for h in train]);med,agree,eligible,chosen=select_stable(trainr)
                for j in range(raw[outer].shape[1]):rows.append(dict(outer=outer,representation=rep,gas=GASES[gas],feature=j,train_median_rho=float(med[j]),train_sign_agreement=float(agree[j]),heldout_raw_rho=float(rawr[outer][j,gas]),heldout_conditional_rho=float(cond[outer][j,gas]),selected=j in chosen,heldout_same_sign=bool(np.sign(cond[outer][j,gas])==np.sign(med[j]))))
                selection.append(dict(outer=outer,representation=rep,gas=GASES[gas],eligible_features=int(eligible.sum()),selected_features=len(chosen),heldout_sign_consistent=sum(np.sign(cond[outer][j,gas])==np.sign(med[j]) for j in chosen),heldout_median_abs_rho=float(np.median(abs(cond[outer][chosen,gas]))) if len(chosen) else np.nan))
        print('Training-only spectral stability',outer,flush=True)
    pd.DataFrame(rows).to_csv(P/'results/spectral_conditional_associations.csv',index=False);pd.DataFrame(selection).to_csv(P/'results/spectral_stability_summary.csv',index=False);pd.DataFrame(variance).to_csv(P/'results/spectral_between_heat_fraction.csv',index=False);dump(P/'audit/stability_training_splits.json',split)

def run():
    a=Archive();d=a.data;features={h:dict(np.load(LOCAL/(h+'_spectral.npz'))) for h in d.heats};desc=descriptors(d,features);associations(desc);stability(d,features,a);old=json.loads((P/'audit/reused_fits.json').read_text());merged={r['path']:r for r in old};merged.update(a.used);dump(P/'audit/reused_fits.json',list(merged.values()));dump(P/'audit/relations_completion.json',dict(complete=True,prediction_fits=0,pairs=len(desc),outer_training_splits=10,feature_groups=REPRESENTATIONS,diagnostic_only=True))
if __name__=='__main__':run()
