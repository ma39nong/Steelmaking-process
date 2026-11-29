"""Descriptive lag correlations. Positive lag: x(t) against y(t+lag)."""
import numpy as np
from scipy.fft import rfft,irfft,next_fast_len
from scipy.signal import detrend,find_peaks

def lag_corr(x,y,lags,min_overlap=20):
    """Overlap-specific Pearson, FFT cross-products, no padding in denominator."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.ndim==1:x=x[:,None]
    if len(x)!=len(y) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):raise ValueError('finite equal-length inputs required')
    # Translation reduces cancellation in cumulative second moments.
    x=x-x.mean(axis=0);y=y-y.mean();n=len(y);size=next_fast_len(2*n-1)
    cross=irfft(rfft(x[::-1],size,axis=0)*rfft(y,size)[:,None],size,axis=0)
    sx=np.vstack([np.zeros(x.shape[1]),np.cumsum(x,axis=0)]);sxx=np.vstack([np.zeros(x.shape[1]),np.cumsum(x*x,axis=0)])
    sy=np.r_[0,np.cumsum(y)];syy=np.r_[0,np.cumsum(y*y)];out=[]
    for k in lags:
        k=int(k);a=max(0,-k);b=min(n,n-k);m=b-a
        if m<min_overlap:out.append(np.full(x.shape[1],np.nan));continue
        xs=sx[b]-sx[a];ys=sy[b+k]-sy[a+k]
        vx=np.maximum(0,sxx[b]-sxx[a]-xs*xs/m);vy=max(0,syy[b+k]-syy[a+k]-ys*ys/m)
        den=np.sqrt(vx*vy);num=cross[n-1+k]-xs*ys/m
        out.append(np.divide(num,den,out=np.full_like(num,np.nan),where=den>1e-12))
    return np.clip(np.array(out),-1,1)

def transform(x,mode):
    if mode=='raw':return x
    if mode=='detrended':return detrend(x,axis=0,type='linear')
    if mode=='increment':return np.diff(x,axis=0)
    raise ValueError(mode)

def band_features(raw,wavelength,bands):
    """Same-frame trapezoidal averages, exact physical band endpoints."""
    cols=[]
    for left,right in bands:
        if left<wavelength[0] or right>wavelength[-1]:raise ValueError('band outside wavelength support')
        interior=(wavelength>left)&(wavelength<right);grid=np.r_[left,wavelength[interior],right]
        xx=np.column_stack([np.array([np.interp(left,wavelength,r) for r in raw]),raw[:,interior],np.array([np.interp(right,wavelength,r) for r in raw])])
        cols.append(np.trapezoid(xx,grid,axis=1)/(right-left))
    return np.column_stack(cols)

def peak_diagnostics(r,lags,cfg):
    r=np.asarray(r);a=np.abs(r)
    if not np.any(np.isfinite(a)):return dict(lag_s=None,r=None,status='undefined')
    j=int(np.nanargmax(a));top=a[j];near=a>=.95*top
    lo=hi=j
    while lo>0 and near[lo-1]:lo-=1
    while hi<len(r)-1 and near[hi+1]:hi+=1
    width=float(lags[hi]-lags[lo]);other=np.abs(lags-lags[j])>=cfg['peak_competitor_separation_s'];gap=float(top-np.nanmax(a[other])) if np.any(other) else 0.
    reasons=[]
    if top<cfg['peak_min_abs_r']:reasons.append('weak')
    if j in [0,len(r)-1]:reasons.append('boundary')
    if width>cfg['peak_max_width_s']:reasons.append('broad')
    if gap<cfg['peak_min_gap']:reasons.append('competing_or_flat')
    return dict(lag_s=float(lags[j]),r=float(r[j]),plateau_width_s=width,competitor_gap=gap,status='candidate' if not reasons else '|'.join(reasons))
