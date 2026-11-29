"""Summarize held-out heat results with heat-level paired uncertainty."""
import json
import numpy as np
import pandas as pd
from .common import P2,CFG,dump,write_csv

def aggregate():
    df=pd.read_csv(P2/'results/outer_metrics.csv');out=[];rng=np.random.default_rng(CFG['bootstrap_seed'])
    keys=['stage','gas','family','horizon_s','history','evaluation_label','role']
    # D policies can have different per-heat horizons/history; retain that policy's ten heats.
    for stage in ['B','C','D','Q2_prior']:
        sub=df[df.stage==stage].copy()
        if stage in ['C','Q2_prior']:sub['family']='training_selected_low'
        groupkeys=[k for k in keys if not (stage in ['D','Q2_prior'] and k in ['horizon_s','history'])]
        for key,z in sub.groupby(groupkeys,sort=True,dropna=False):
            r=dict(zip(groupkeys,key));r.setdefault('horizon_s','policy');r.setdefault('history','policy');r['heats']=len(z)
            for m in ['mae','rmse','r2','nrmse','gain_percent','rapid_rmse','negative_prediction_fraction']:r['macro_'+m]=float(z[m].mean())
            r['worst_nrmse']=float(z.nrmse.max());r['worst_heat']=str(z.loc[z.nrmse.idxmax(),'outer_test']);r['positive_gain_heats']=int((z.gain_percent>0).sum())
            gains=z.gain_percent.to_numpy();samples=rng.integers(0,len(z),size=(CFG['bootstrap_heats'],len(z)));ci=np.quantile(gains[samples].mean(1),[.025,.975]);r['gain_ci_low']=float(ci[0]);r['gain_ci_high']=float(ci[1]);out.append(r)
    result=pd.DataFrame(out);result.to_csv(P2/'results/macro_metrics.csv',index=False)
    # Baseline ratios and feature rankings reported at fixed tasks, never used to redesign the protocol.
    main=df[(df.stage=='B')&(df.horizon_s==0)&(df.evaluation_label=='raw')]
    history=df[(df.stage=='C')&(df.evaluation_label=='raw')]
    paired=[]
    for (gas,tau),z in history.groupby(['gas','horizon_s']):
        one=z[z.history==1].set_index('outer_test')
        for L in CFG['history_frames']:
            a=z[z.history==L].set_index('outer_test').loc[one.index];gain=100*(1-a.rmse.to_numpy()/one.rmse.to_numpy());ci=np.quantile(gain[rng.integers(0,10,size=(2000,10))].mean(1),[.025,.975])
            paired.append(dict(gas=gas,horizon_s=int(tau),history=int(L),mean_gain_over_single_percent=float(gain.mean()),median_gain_over_single_percent=float(np.median(gain)),positive_heats=int((gain>0).sum()),ci_low=float(ci[0]),ci_high=float(ci[1])))
    pd.DataFrame(paired).to_csv(P2/'results/history_paired_gain.csv',index=False)
    summary={}
    for gas in ['co','co2']:
        feature=main[main.gas==gas].groupby('family')[['rmse','nrmse','gain_percent','rapid_rmse']].mean().sort_values('nrmse')
        D=df[(df.stage=='D')&(df.gas==gas)&(df.evaluation_label=='raw')];choice=pd.read_csv(P2/'results/selected_policy.csv');choice=choice[choice.gas==gas]
        summary[gas]=dict(zero_horizon_features=feature.reset_index().to_dict('records'),selected_policy_counts=choice.groupby(['family','horizon_s','history']).size().reset_index(name='heats').to_dict('records'),diagnostic_raw_evaluation=D.groupby('family')[['rmse','nrmse','gain_percent','rapid_rmse']].mean().reset_index().to_dict('records'),history= [r for r in paired if r['gas']==gas])
    dump(P2/'results/summary.json',summary)
    return df,result

if __name__=='__main__':aggregate()
