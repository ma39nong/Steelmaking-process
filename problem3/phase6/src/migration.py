"""Three error scales, directed transfer, target difficulty and source quality."""
import json
import numpy as np
import pandas as pd
from .common import *
from problem3.phase4.src.ensembles import CONFIGS

def additive(z):
    heats=sorted(set(z.source)|set(z.target));s=np.array([heats.index(h) for h in z.source]);t=np.array([heats.index(h) for h in z.target]);eye=np.eye(len(heats))[:,1:];inter=np.ones((len(z),1));S=eye[s];T=eye[t];y=np.log(z.target_nrmse.to_numpy());total=np.sum((y-y.mean())**2)
    def project_statistics(X):p=X@np.linalg.lstsq(X,y,rcond=None)[0];return float(1-np.sum((y-p)**2)/total),p
    rs,_=project_statistics(np.c_[inter,S]);rt,_=project_statistics(np.c_[inter,T]);r,p=project_statistics(np.c_[inter,S,T]);return dict(source_only_r2=rs,target_only_r2=rt,additive_r2=r,pair_residual_fraction=1-r,source_increment_over_target=r-rt,target_increment_over_source=r-rs),y-p

def run():
    a=Archive();d=a.data;original=pd.read_csv(BASE/'phase4/results/transfer.csv');rows=[];stages=[];checks=[];targets={h:np.load(BASE/'phase3/results'/f'{h}_all_predictions.npz')['policy_time'] for h in d.heats};process={h:np.load(BASE/'phase3/results'/f'{h}_all_predictions.npz')['policy_process'] for h in d.heats};edges={h:weighted_quantile([d.z[k]['time_axis'][d.z[k]['idx']] for k in d.heats if k!=h],[.25,.5,.75]) for h in d.heats}
    lookup={(r.scenario,r.family,r.source,r.target,r.gas,r.horizon_s):r for r in original.itertuples()}
    for scenario,configs in CONFIGS.items():
        for family,cfg in zip(FAMILIES,configs):
            for source in d.heats:
                folder=a.folder([source],cfg);pred=np.load(folder/'predictions.npz');bt=np.load(a.folder([source],dict(algorithm='ridge',feature='time',alpha=.1))/'predictions.npz');_,source_scale=d.train_moments([source])
                for target in d.heats:
                    if target==source:continue
                    truth=d.y(target);p=pred[target];time=d.z[target]['time_axis'][d.z[target]['idx']];bins=np.searchsorted(edges[target],time,side='right');baseline=targets[target]
                    for j in range(6):
                        gas=GASES[j%2];horizon=HORIZONS[j//2];y=truth[:,j];e=p[:,j]-y;rmse=float(np.sqrt(np.mean(e*e)));ts=float(y.std());br=float(np.sqrt(np.mean((baseline[:,j]-y)**2)));sr=float(np.sqrt(np.mean((bt[target][:,j]-y)**2)));pr=float(np.sqrt(np.mean((process[target][:,j]-y)**2)));old=lookup[scenario,family,source,target,gas,horizon];assert np.isclose(rmse,old.rmse,atol=1e-9);assert np.isclose(rmse/source_scale[j],old.nrmse,atol=1e-9)
                        rows.append(dict(scenario=scenario,family=family,source=source,target=target,gas=gas,horizon_s=horizon,n=len(y),rmse=rmse,source_scale=float(source_scale[j]),source_nrmse=rmse/source_scale[j],target_scale=ts,target_nrmse=rmse/ts,source_time_rmse=sr,source_time_gain_percent=100*(1-rmse/sr),target_time_rmse=br,target_time_nrmse=br/ts,target_time_gain_percent=100*(1-rmse/br),target_process_rmse=pr,target_process_ratio=rmse/pr,bias=float(e.mean()),feature=cfg['feature'],input_dim=d.x(source,cfg['feature']).shape[1]))
                        for b in range(4):
                            mask=bins==b
                            if not mask.any():continue
                            rr=np.sqrt(np.mean(e[mask]**2));bb=np.sqrt(np.mean((baseline[mask,j]-y[mask])**2));stages.append(dict(scenario=scenario,family=family,source=source,target=target,gas=gas,horizon_s=horizon,stage=b+1,n=int(mask.sum()),rmse=rr,target_nrmse=rr/ts,target_time_gain_percent=100*(1-rr/bb),time_low_s=float(time[mask].min()),time_high_s=float(time[mask].max())))
    df=pd.DataFrame(rows);df.to_csv(P/'results/transfer_diagnostics.csv',index=False);pd.DataFrame(stages).to_csv(P/'results/transfer_stage_errors.csv',index=False)
    keys=['scenario','family','gas','horizon_s'];directions=[];difficulty=[];quality=[];decomp=[];residual=[]
    for key,z in df.groupby(keys):
        meta=dict(zip(keys,key));stats,res=additive(z);decomp.append(dict(meta,**stats));zz=z.copy();zz['additive_log_error_residual']=res;residual.append(zz[['source','target','additive_log_error_residual']].assign(**meta))
        for h,q in z.groupby('target'):
            best=q.loc[q.target_nrmse.idxmin()];worst=q.loc[q.target_nrmse.idxmax()];difficulty.append(dict(meta,target=h,mean_rmse=q.rmse.mean(),mean_target_nrmse=q.target_nrmse.mean(),median_target_nrmse=q.target_nrmse.median(),sd_target_nrmse=q.target_nrmse.std(),target_time_nrmse=q.target_time_nrmse.iloc[0],mean_target_time_gain_percent=q.target_time_gain_percent.mean(),best_source=best.source,best_target_nrmse=best.target_nrmse,worst_source=worst.source,worst_target_nrmse=worst.target_nrmse,source_spread=worst.target_nrmse-best.target_nrmse,positive_sources=int((q.target_time_gain_percent>0).sum()),mean_process_ratio=q.target_process_ratio.mean()))
        for h,q in z.groupby('source'):quality.append(dict(meta,source=h,mean_target_nrmse=q.target_nrmse.mean(),mean_target_time_gain_percent=q.target_time_gain_percent.mean(),positive_targets=int((q.target_time_gain_percent>0).sum()),sd_target_nrmse=q.target_nrmse.std()))
        for i,h in enumerate(d.heats):
            for k in d.heats[i+1:]:
                ab=z[(z.source==h)&(z.target==k)].iloc[0];ba=z[(z.source==k)&(z.target==h)].iloc[0];directions.append(dict(meta,A=h,B=k,A_to_B_target_nrmse=ab.target_nrmse,B_to_A_target_nrmse=ba.target_nrmse,direction_log2_ratio=np.log2(ab.target_nrmse/ba.target_nrmse),absolute_log2_ratio=abs(np.log2(ab.target_nrmse/ba.target_nrmse)),gain_A_to_B=ab.target_time_gain_percent,gain_B_to_A=ba.target_time_gain_percent))
    pd.DataFrame(directions).to_csv(P/'results/directionality.csv',index=False);pd.DataFrame(difficulty).to_csv(P/'results/target_difficulty.csv',index=False);pd.DataFrame(quality).to_csv(P/'results/source_quality.csv',index=False);pd.DataFrame(decomp).to_csv(P/'results/error_decomposition.csv',index=False);pd.concat(residual).to_csv(P/'results/edge_residuals.csv',index=False)
    pairs=df.pivot(index=['family','source','target','gas','horizon_s'],columns='scenario',values='rmse').reset_index();pairs['fusion_gain_percent']=100*(1-pairs.fusion/pairs.spectral);pairs.to_csv(P/'results/fusion_pairs.csv',index=False);counts=pairs.groupby(['gas','horizon_s']).fusion_gain_percent.agg(pairs='size',improved=lambda x:int((x>0).sum()),mean_gain_percent='mean',median_gain_percent='median').reset_index();counts.to_csv(P/'results/fusion_pair_summary.csv',index=False)
    stage_frame=pd.DataFrame(stages);stage_summary=[]
    for key,q in stage_frame.groupby(['scenario','gas','horizon_s']):
        per_heat=q.groupby(['target','stage'])[['target_nrmse','target_time_gain_percent','n']].mean().reset_index();eligible=per_heat.groupby('target').stage.nunique();matched=set(eligible[eligible.eq(4)].index)
        for scope,v in [('all_available',per_heat),('four_stage_targets',per_heat[per_heat.target.isin(matched)])]:
            for stage,z in v.groupby('stage'):stage_summary.append(dict(zip(['scenario','gas','horizon_s'],key),scope=scope,stage=stage,heats=len(z),mean_target_nrmse=z.target_nrmse.mean(),mean_target_time_gain_percent=z.target_time_gain_percent.mean(),mean_samples_per_heat=z.n.mean()))
    pd.DataFrame(stage_summary).to_csv(P/'results/transfer_stage_summary.csv',index=False)
    # Separate output specificity: A->B/B->A asymmetry for the same undirected edge.
    direct=pd.DataFrame(directions);cross=[]
    for key,z in direct.groupby(['scenario','family','horizon_s']):
        p=z.pivot(index=['A','B'],columns='gas',values='direction_log2_ratio');cross.append(dict(zip(['scenario','family','horizon_s'],key),gas_direction_spearman=spearman(p.co,p.co2),same_harder_direction=int((np.sign(p.co)==np.sign(p.co2)).sum()),pairs=45))
    pd.DataFrame(cross).to_csv(P/'results/gas_direction_consistency.csv',index=False);dump(P/'audit/stage_edges.json',{h:dict(train=[k for k in d.heats if k!=h],quartiles_seconds=edges[h].tolist()) for h in d.heats});a.save();dump(P/'audit/migration_completion.json',dict(complete=True,records=len(df),direction_pairs=len(directions),prediction_fits=0,raw_matrix_reproduced=True,target_baseline='nine-other-heat Phase3 policy_time; source baseline separately retained',input_design_confound='spectral hist5(264); fusion Ridge/LGBM current+process(73), ExtraTrees hist20+process(271); fusion contrasts compare complete existing designs, not a clean addition-only process ablation'));print(counts.to_string(index=False),flush=True)
if __name__=='__main__':run()
