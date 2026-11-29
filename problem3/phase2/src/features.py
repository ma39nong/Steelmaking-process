"""Causal spatial representations and left-sided spectral history."""
import numpy as np
from scipy.ndimage import median_filter
from .common import CFG

def regrid(x,w,grid):
    if grid[0]<w[0] or grid[-1]>w[-1]:raise ValueError('wavelength extrapolation forbidden')
    j=np.clip(np.searchsorted(w,grid,side='right')-1,0,len(w)-2);u=(grid-w[j])/(w[j+1]-w[j])
    return x[:,j]*(1-u)+x[:,j+1]*u

def causal_clean(x,w,settings=None):
    """Only same-frame neighbors and strictly previous raw frames inform replacement."""
    cfg=settings or CFG['causal'];x=np.asarray(x,float);out=x.copy();mask=np.zeros(x.shape,bool);n=cfg['history']
    if len(x)<=n:return out,mask
    frac=(w[1:-1]-w[:-2])/(w[2:]-w[:-2]);sp=x[:,:-2]*(1-frac)+x[:,2:]*frac
    spatial=x[:,1:-1]-sp
    scale=1.4826*median_filter(abs(spatial),size=(1,cfg['spatial_kernel']),mode='nearest')
    past=np.lib.stride_tricks.sliding_window_view(x[:-1,1:-1],n,axis=0)
    med=np.median(past,axis=-1);mad=1.4826*np.median(abs(past-med[:,:,None]),axis=-1)
    persistent=(np.sign(spatial[n:])==np.sign(spatial[n-1:-1])) & (abs(spatial[n-1:-1])>=.5*abs(spatial[n:]))
    flag=(abs(spatial[n:])>np.maximum(cfg['score_threshold']*scale[n:],cfg['floor_counts'])) & (abs(x[n:,1:-1]-med)>np.maximum(cfg['score_threshold']*mad,cfg['floor_counts'])) & ~persistent
    flag &= (x[n:,1:-1]!=65535) & (x[n:,:-2]!=65535) & (x[n:,2:]!=65535)
    mask[n:,1:-1]=flag;out[n:,1:-1]=np.where(flag,sp[n:],x[n:,1:-1])
    return out,mask

def band_statistics(x,w,edges):
    features=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        grid=np.r_[lo,w[(w>lo)&(w<hi)],hi];z=regrid(x,w,grid);width=hi-lo
        mean=np.trapezoid(z,grid,axis=1)/width
        var=np.maximum(0,np.trapezoid(z*z,grid,axis=1)/width-mean**2)
        u=grid-(lo+hi)/2;slope=np.trapezoid(z*u,grid,axis=1)/(width**3/12)
        features.append((mean,np.sqrt(var),slope))
    total=np.trapezoid(x,w,axis=1)/(w[-1]-w[0]);means=np.array([v[0] for v in features]).T
    return np.column_stack([means,np.array([v[1] for v in features]).T,np.array([v[2] for v in features]).T,means/np.maximum(total[:,None],1.)])

def history_features(z,length,dt=.5):
    z=np.asarray(z,float)
    if length==1:return z.copy()
    if length<1 or int(length)!=length:raise ValueError('history length must be integer >=1')
    n,p=z.shape;out=np.full((n,4*p),np.nan)
    if n<length:return out
    # Prefix moments are algebraically identical to direct left windows, O(n*p).
    sums=np.vstack([np.zeros(p),np.cumsum(z,axis=0)])
    sq=np.vstack([np.zeros(p),np.cumsum(z*z,axis=0)])
    wz=np.vstack([np.zeros(p),np.cumsum(z*np.arange(n)[:,None],axis=0)])
    ss=sums[length:]-sums[:-length];avg=ss/length
    sd=np.sqrt(np.maximum(0,(sq[length:]-sq[:-length])/length-avg*avg))
    ends=np.arange(length-1,n);center=ends-(length-1)/2
    numerator=(wz[length:]-wz[:-length]-center[:,None]*ss)*dt
    denominator=dt*dt*length*(length*length-1)/12
    slope=numerator/denominator
    out[length-1:]=np.column_stack([z[length-1:],avg,sd,slope]);return out

def source_indices(n,max_history=60,max_horizon_s=60,dt=.5):
    return np.arange(max_history-1,n-int(round(max_horizon_s/dt)),dtype=int)

def time_design(time,degree):
    t=np.asarray(time)/600.
    return np.column_stack([t**k for k in range(1,degree+1)])
