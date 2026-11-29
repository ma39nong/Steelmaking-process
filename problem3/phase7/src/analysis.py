"""Paired heat uncertainty, all heat-deletion checks and matched addition effects."""
import numpy as np
import pandas as pd
from .data import P

def summarize_pair(a,b,meta,rng,rows,deleted):
    a=a.set_index('outer').sort_index();b=b.set_index('outer').loc[a.index];v=100*(1-a.rmse.to_numpy()/b.rmse.to_numpy());boot=v[rng.integers(0,len(v),(2000,len(v)))].mean(1);rows.append(dict(meta,heats=len(v),mean_gain_percent=v.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),positive_heats=int((v>0).sum()),worst_heat=a.index[np.argmin(v)],worst_gain_percent=v.min(),best_gain_percent=v.max(),macro_rmse=a.rmse.mean(),baseline_macro_rmse=b.rmse.mean(),delete_one_min=min(np.delete(v,i).mean() for i in range(len(v))),delete_one_max=max(np.delete(v,i).mean() for i in range(len(v)))))
    for i,h in enumerate(a.index):deleted.append(dict(meta,removed_heat=h,remaining_heats=len(v)-1,mean_gain_percent=np.delete(v,i).mean()))

def run():
    rng=np.random.default_rng(20261129);rows=[];deleted=[];a=pd.read_csv(P/'results/A_outer_metrics.csv');a=a[a.evaluation_label.eq('y')];b=pd.read_csv(P/'results/B_outer_metrics.csv');b=b[b.evaluation_label.eq('y')]
    comparisons=[('policy_A1','policy_A0'),('policy_A1_hard_sensitivity','policy_A0'),('policy_A2','policy_A0'),('policy_A3','policy_A0'),('policy_A_selected','policy_A0'),('policy_C_optical_TO','policy_A0'),('policy_C_optical_TO','policy_C_process_TO'),('policy_C_optical_flow','policy_A0'),('policy_C_optical_flow','policy_C_process_flow')]
    for (feature,gas,tau),z in a.groupby(['feature','gas','horizon_s']):
        for candidate,baseline in comparisons:summarize_pair(z[z.candidate.eq(candidate)],z[z.candidate.eq(baseline)],dict(experiment='A',feature=feature,gas=gas,horizon_s=tau,candidate=candidate,baseline=baseline),rng,rows,deleted)
    for gas,z in b.groupby('gas'):
        for candidate,baseline in [('policy_B','process'),('policy_B','policy_state'),('policy_hist5_sparse_control','process'),('policy_background_shape','process'),('policy_local_peak','process'),('policy_conditional_components','process')]:summarize_pair(z[z.candidate.eq(candidate)],z[z.candidate.eq(baseline)],dict(experiment='B',feature='conditional',gas=gas,horizon_s=0,candidate=candidate,baseline=baseline),rng,rows,deleted)
    pd.DataFrame(rows).to_csv(P/'results/paired_comparisons.csv',index=False);pd.DataFrame(deleted).to_csv(P/'results/leave_one_heat_sensitivity.csv',index=False)
    # Equal heat summaries within the two metadata domains, not a change in routing.
    z=a[a.candidate.isin(['policy_A0','policy_A1','policy_A2','policy_A3','policy_A_selected'])].copy();z['metadata_group']=z.outer.str[:2];z.groupby(['feature','gas','horizon_s','metadata_group','candidate']).agg(heats=('outer','nunique'),macro_rmse=('rmse','mean'),macro_nrmse=('nrmse','mean')).reset_index().to_csv(P/'results/A_domain_strata.csv',index=False)
    choices=pd.read_csv(P/'results/A_choices.csv');choices[choices.group.eq('A3')].assign(gamma=lambda q:q.chosen.str.split('|').str[2].astype(float),ridge_alpha=lambda q:q.chosen.str.split('|').str[1].astype(float)).to_csv(P/'results/A3_gamma_choices.csv',index=False)
if __name__=='__main__':run()
