"""Paired time-block inference and descriptive alignment helpers."""
import numpy as np
from scipy.stats import rankdata


def corr(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    x=x-x.mean(axis=-1,keepdims=True); y=y-y.mean(axis=-1,keepdims=True)
    den=np.sqrt(np.sum(x*x,axis=-1)*np.sum(y*y,axis=-1))
    return np.divide(np.sum(x*y,axis=-1),den,out=np.full_like(den,np.nan),where=den>1e-20)


def trend(t,x):
    t=np.asarray(t,float);tc=t-t.mean()
    return np.mean(x,axis=-1,keepdims=True)+np.sum((x-np.mean(x,axis=-1,keepdims=True))*tc,axis=-1,keepdims=True)/np.sum(tc*tc)*tc


def coefficients(x,y):
    return float(corr(x,y)),float(corr(rankdata(x),rankdata(y)))


def block_indices(n,length,replicates,rng):
    """Circular paired blocks; each original position has equal sampling chance."""
    starts=rng.integers(0,n,(replicates,int(np.ceil(n/length))))
    return ((starts[:,:,None]+np.arange(length))%n).reshape(replicates,-1)[:,:n]


def bootstrap(t,x,y,block_s,cfg,rng):
    """Conditional trend-preserving bootstrap; no iid correlation p values."""
    t=np.asarray(t,float);x=np.asarray(x,float);y=np.asarray(y,float)
    xt=trend(t,x);yt=trend(t,y);xr=x-xt;yr=y-yt
    result={}
    for label,a,b in [('level',x,y),('detrended',xr,yr)]:
        p,s=coefficients(a,b)
        result[label]=dict(pearson=p,spearman=s,pearson_low=None,pearson_high=None,spearman_low=None,spearman_high=None)
    step=float(np.median(np.diff(t)));length=max(1,int(np.ceil(block_s/step)))
    duration=float(t[-1]-t[0]+step);blocks=duration/(length*step)
    status='conditional_CI' if blocks>=cfg['minimum_record_blocks'] else 'insufficient_time_blocks'
    if status=='conditional_CI':
        draws=cfg['bootstrap_replicates'];values={k:[[],[]] for k in result}
        # Batch to keep memory bounded while refitting deterministic time trends.
        for start in range(0,draws,100):
            ix=block_indices(len(t),length,min(100,draws-start),rng)
            xx=xt+xr[ix];yy=yt+yr[ix]
            for label,a,b in [('level',xx,yy),('detrended',xx-trend(t,xx),yy-trend(t,yy))]:
                values[label][0].extend(corr(a,b).tolist())
                values[label][1].extend(corr(rankdata(a,axis=1),rankdata(b,axis=1)).tolist())
        for label,vs in values.items():
            for metric,v in zip(['pearson','spearman'],vs):
                v=np.asarray(v);finite=v[np.isfinite(v)]
                result[label][metric+'_valid_draws']=int(len(finite))
                if len(finite)>=.95*draws:
                    lo,hi=np.quantile(finite,[.025,.975]);result[label].update({metric+'_low':float(lo),metric+'_high':float(hi)})
                else:status='degenerate_bootstrap'
    return result,dict(block_seconds_requested=block_s,block_samples=length,block_seconds_actual=length*step,record_block_equivalents=blocks,ci_status=status)


def increments(t,x,y,h):
    t=np.asarray(t,float)
    grid=t[0]+np.arange(int(np.floor((t[-1]-t[0])/h+1e-10))+1)*h
    return (grid[:-1]+grid[1:])/2,np.diff(np.interp(grid,t,x)),np.diff(np.interp(grid,t,y))


def overlap_groups(centers,half=60):
    ends=None;count=0
    for c in sorted(centers):
        if ends is None or c-half>ends:count+=1
        ends=max(ends if ends is not None else -1,c+half)
    return count


def aligned_points(d,gas,offset=0.):
    valid=np.asarray(d['delay_'+gas+'_valid_mask'],bool)
    centers=d['delay_'+gas+'_center_index'][valid]
    delays=d['delay_'+gas+'_observed'][valid]
    source_t=d['time'][centers];target_t=source_t+delays+offset
    keep=(target_t>=d['time'][0])&(target_t<=d['time'][-1])
    return centers[keep],delays[keep],target_t[keep]
