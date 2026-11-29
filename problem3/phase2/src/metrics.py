import numpy as np

def weighted_quantile(values,weights,q):
    order=np.argsort(values);v=np.asarray(values)[order];w=np.asarray(weights)[order]
    return float(v[np.searchsorted(np.cumsum(w)/sum(w),q)])

def train_rapid_threshold(data,train,k,gas):
    vals=[data.targets[h]['rapid'][:,k,gas] for h in train];return weighted_quantile(np.concatenate(vals),np.concatenate([np.full(len(v),1/len(v)) for v in vals]),.9)

def measure(y,pred,scale,baseline=None,rapid=None,bad=None):
    y=np.asarray(y);pred=np.asarray(pred);e=pred-y;n=len(y);rmse=float(np.sqrt(np.mean(e*e)));var=float(np.mean((y-y.mean())**2))
    result=dict(n=n,mae=float(np.mean(abs(e))),rmse=rmse,r2=1-float(np.mean(e*e))/var if var>1e-12 else float('nan'),nrmse=rmse/scale,training_scale=scale)
    if baseline is not None:
        br=float(np.sqrt(np.mean((baseline-y)**2)));result.update(baseline_rmse=br,gain_percent=100*(1-rmse/br) if br>0 else float('nan'))
    if rapid is not None:
        result.update(rapid_n=int(rapid.sum()),rapid_rmse=float(np.sqrt(np.mean(e[rapid]**2))) if rapid.any() else float('nan'))
    if bad is not None:
        result.update(unflagged_n=int((~bad).sum()),unflagged_rmse=float(np.sqrt(np.mean(e[~bad]**2))) if (~bad).any() else float('nan'),flagged_n=int(bad.sum()),flagged_rmse=float(np.sqrt(np.mean(e[bad]**2))) if bad.any() else float('nan'))
    return result
