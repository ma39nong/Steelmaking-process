"""Heat-level nested selection and paired, target-matched error bookkeeping."""
import json
import numpy as np
import pandas as pd
from .common import HORIZONS,GASES,dump,CACHE
from .cpu import cpu_job

def prediction(data,train,cfg,val):
    folder=cpu_job(data,train,cfg);return np.load(folder/'predictions.npz')[val]

def inner_rows(data,outer,candidates):
    train=[h for h in data.heats if h!=outer];rows=[]
    for val in train:
        fit=[h for h in train if h!=val];_,scale=data.train_moments(fit)
        for name,cfg in candidates.items():
            pred=prediction(data,fit,cfg,val);rmse=np.sqrt(np.mean((pred-data.y(val))**2,0))
            for j in range(6):rows.append(dict(outer=outer,validation=val,candidate=name,horizon_s=HORIZONS[j//2],gas=GASES[j%2],column=j,rmse=float(rmse[j]),nrmse=float(rmse[j]/scale[j])))
    return rows

def choose(rows,names,column):
    selected=[r for r in rows if r['column']==column and r['candidate'] in names];scores={name:np.mean([r['nrmse'] for r in selected if r['candidate']==name]) for name in names};return min(names,key=lambda n:(scores[n],names.index(n))),scores

def metric(y,p,scale,baseline,rapid,bad,dt=.5):
    e=p-y;rmse=float(np.sqrt(np.mean(e*e)));v=float(np.var(y));b=float(np.sqrt(np.mean((baseline-y)**2)))
    integral=float(np.trapezoid(e,dx=dt));truth=float(np.trapezoid(y,dx=dt))
    return dict(n=len(y),mae=float(np.mean(abs(e))),mse=float(np.mean(e*e)),rmse=rmse,r2=1-float(np.mean(e*e))/v if v>1e-12 else None,nrmse=rmse/scale,training_scale=float(scale),bias=float(e.mean()),max_abs_error=float(abs(e).max()),baseline_rmse=b,gain_percent=100*(1-rmse/b),rapid_n=int(rapid.sum()),rapid_rmse=float(np.sqrt(np.mean(e[rapid]**2))) if rapid.any() else None,flagged_n=int(bad.sum()),flagged_rmse=float(np.sqrt(np.mean(e[bad]**2))) if bad.any() else None,unflagged_rmse=float(np.sqrt(np.mean(e[~bad]**2))) if (~bad).any() else None,integral_error_m3=integral,integral_relative_percent=100*integral/truth if truth else None)

def evaluate(data,outer,name,pred,base,stage,label='y'):
    train=[h for h in data.heats if h!=outer];_,scale=data.train_moments(train,label);rows=[]
    for j in range(6):
        values=np.concatenate([data.z[h]['rapid'][:,j] for h in train]);weights=np.concatenate([np.full(len(data.z[h]['idx']),1/len(data.z[h]['idx'])) for h in train]);o=np.argsort(values);threshold=values[o][np.searchsorted(np.cumsum(weights[o])/weights.sum(),.9)];rapid=(data.z[outer]['rapid'][:,j]>=threshold)&(data.z[outer]['rapid'][:,j]>0)
        rows.append(dict(stage=stage,outer=outer,candidate=name,horizon_s=HORIZONS[j//2],gas=GASES[j%2],evaluation_label=label,rapid_threshold=float(threshold),**metric(data.y(outer,label)[:,j],pred[:,j],scale[j],base[:,j],rapid,data.z[outer]['bad'][:,j])))
    return rows

def aggregate(df):
    rng=np.random.default_rng(20261129);rows=[]
    for keys,z in df.groupby(['candidate','horizon_s','gas','evaluation_label'],sort=True):
        r=dict(zip(['candidate','horizon_s','gas','evaluation_label'],keys));r['heats']=len(z)
        for col in ['mae','rmse','r2','nrmse','bias','max_abs_error','rapid_rmse','integral_relative_percent','gain_percent']:r['macro_'+col]=float(z[col].mean())
        gains=z.gain_percent.to_numpy();samples=rng.integers(0,len(z),(2000,len(z)));lo,hi=np.quantile(gains[samples].mean(1),[.025,.975]);r.update(gain_ci_low=float(lo),gain_ci_high=float(hi),positive_heats=int((gains>0).sum()),worst_heat=str(z.loc[z.nrmse.idxmax(),'outer']),worst_nrmse=float(z.nrmse.max()),median_rmse=float(z.rmse.median()),sd_rmse=float(z.rmse.std()),point_weighted_rmse=float(np.sqrt(np.average(z.mse,weights=z.n))));rows.append(r)
    return pd.DataFrame(rows)
