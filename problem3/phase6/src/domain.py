"""Acquisition-grid grouping as a diagnostic covariate, not a causal attribution."""
import numpy as np
import pandas as pd
from .common import *
from problem3.src.io import load_heat

def run():
    d=Data();metadata=[]
    for h in d.heats:
        s,_=load_heat(h);w=s['wavelength'];metadata.append(dict(heat=h,wavelength_first_nm=float(w[0]),wavelength_last_nm=float(w[-1]),spacing_mean_nm=float(np.diff(w).mean()),spacing_min_nm=float(np.diff(w).min()),spacing_max_nm=float(np.diff(w).max()),grid_sha256=__import__('hashlib').sha256(w.tobytes()).hexdigest(),group='6B-grid' if h.startswith('6B') else '6C-grid'))
    pd.DataFrame(metadata).to_csv(P/'results/native_grid_metadata.csv',index=False);error=pd.read_csv(P/'results/transfer_diagnostics.csv');desc=pd.read_csv(P/'results/pair_distribution_descriptors.csv');z=error.merge(desc,on=['source','target']);z['domain_relation']=np.where(z.different_native_grid.eq(1),'cross_grid','within_grid');summ=z.groupby(['scenario','family','gas','horizon_s','domain_relation']).agg(edges=('target_nrmse','size'),mean_target_nrmse=('target_nrmse','mean'),median_target_nrmse=('target_nrmse','median'),mean_time_gain_percent=('target_time_gain_percent','mean')).reset_index();summ.to_csv(P/'results/grid_stratified_errors.csv',index=False);extra=[];corr=[]
    for key,q in z.groupby(['scenario','family','gas','horizon_s']):
        meta=dict(zip(['scenario','family','gas','horizon_s'],key));eye=np.eye(10)[:,1:];s=np.array([d.heats.index(h) for h in q.source]);t=np.array([d.heats.index(h) for h in q.target]);X=np.c_[np.ones(len(q)),eye[s],eye[t]];y=np.log(q.target_nrmse);group=q.different_native_grid.to_numpy();base=X@np.linalg.lstsq(X,y,rcond=None)[0];aug=np.c_[X,group];adjusted=aug@np.linalg.lstsq(aug,y,rcond=None)[0];tss=np.sum((y-y.mean())**2);coef=np.linalg.lstsq(aug,y,rcond=None)[0][-1];extra.append(dict(meta,additive_r2=1-np.sum((y-base)**2)/tss,additive_plus_grid_r2=1-np.sum((y-adjusted)**2)/tss,extra_r2_grid=(np.sum((y-base)**2)-np.sum((y-adjusted)**2))/tss,multiplicative_cross_grid_error=np.exp(coef)))
        for name in ['log_brightness_gap','shape64_mean_gap','background_shape64_mean_gap','peak_share64_mean_gap','peak_background_ratio64_mean_gap','process_distance_mean']:
            v=q[name].to_numpy();xr=v-aug@np.linalg.lstsq(aug,v,rcond=None)[0];yr=y-adjusted;corr.append(dict(meta,descriptor=name,rho_after_source_target_grid=spearman(xr,yr),within_grid_rho=spearman(q.loc[group==0,name],np.log(q.loc[group==0,'target_nrmse'])),cross_grid_rho=spearman(q.loc[group==1,name],np.log(q.loc[group==1,'target_nrmse']))))
    from sklearn.metrics import adjusted_rand_score
    alignment=[]
    for outer in d.heats:
        for scenario in ['spectral','fusion']:
            context=json.loads((BASE/'phase4/results'/f'{outer}_{scenario}_context.json').read_text());train=context['train'];grid=[int(h.startswith('6C')) for h in train]
            for requested,groups in context['groups'].items():
                lab={h:i for i,g in enumerate(groups) for h in g};alignment.append(dict(outer=outer,scenario=scenario,requested_groups=int(requested),actual_groups=len(groups),adjusted_rand_with_native_grid=adjusted_rand_score(grid,[lab[h] for h in train]),groups=json.dumps(groups)))
    pd.DataFrame(alignment).to_csv(P/'results/existing_group_grid_alignment.csv',index=False)
    pd.DataFrame(extra).to_csv(P/'results/grid_additive_diagnosis.csv',index=False);pd.DataFrame(corr).to_csv(P/'results/grid_adjusted_associations.csv',index=False)
if __name__=='__main__':run()
