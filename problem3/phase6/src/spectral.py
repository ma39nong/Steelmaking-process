"""Same-frame background/peak diagnostics and exact original feature provenance."""
import json
import numpy as np
import pandas as pd
from scipy.ndimage import grey_opening,gaussian_filter1d
from .common import *
GRID=np.linspace(340.535,1023.303,2047);EDGES=np.linspace(GRID[0],GRID[-1],65)

def integration_weights(w,edges):
    W=np.zeros((len(edges)-1,len(w)))
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        nodes=np.r_[lo,w[(w>lo)&(w<hi)],hi];delta=np.diff(nodes);weights=np.r_[delta[0]/2,(delta[:-1]+delta[1:])/2,delta[-1]/2]/(hi-lo);j=np.clip(np.searchsorted(w,nodes,side='right')-1,0,len(w)-2);u=(nodes-w[j])/(w[j+1]-w[j]);np.add.at(W[i],j,weights*(1-u));np.add.at(W[i],j+1,weights*u)
    return W
W=integration_weights(GRID,EDGES);BW=integration_weights(GRID,[GRID[0],GRID[-1]])[0]

def decompose(x,size=61):
    x=np.asarray(x,float);background=grey_opening(x,size=(1,size),mode='nearest');background=gaussian_filter1d(background,5,axis=1,mode='nearest');background=np.minimum(x,np.maximum(0,background));return background,x-background

def representations(x,size=61):
    b,p=decompose(x,size);raw=x@W.T;bright=x@BW;bb=b@W.T;pp=p@W.T;den=np.maximum(bright,1e-12);return dict(raw64=raw,brightness=np.column_stack([bright,np.log1p(bright)]),shape64=raw/den[:,None],background_shape64=bb/den[:,None],peak_share64=pp/den[:,None],peak_background_ratio64=pp/(bb+.01*den[:,None]))

def native_weights(native_wavelength):
    w=np.asarray(native_wavelength);j=np.clip(np.searchsorted(w,GRID,side='right')-1,0,len(w)-2);u=(GRID-w[j])/(w[j+1]-w[j]);native=np.zeros((65,len(w)));common=np.vstack([W,BW])
    for band in range(65):np.add.at(native[band],j,common[band]*(1-u));np.add.at(native[band],j+1,common[band]*u)
    return native

def feature_map():
    primitive=[]
    for k in range(66):
        primitive.append(dict(primitive_index=k,name='relative_band_'+str(k+1) if k<64 else 'brightness' if k==64 else 'log_brightness',wavelength_low_nm=EDGES[k] if k<64 else GRID[0],wavelength_high_nm=EDGES[k+1] if k<64 else GRID[-1],formula='band_mean/max(B,1)' if k<64 else 'B=integral(S dlambda)/full_width' if k==64 else 'log(1+B)',raw_channels='band-local trapezoid numerator plus all channels via B' if k<64 else 'all2047'))
    rows=[]
    for block,name in enumerate(['current','history_mean','history_population_std','history_OLS_slope_per_second']):
        for r in primitive:rows.append(dict(feature_index=block*66+r['primitive_index'],block=name,**r,history5='current' if block==0 else 't-2s to t inclusive,5 frames',history20='current' if block==0 else 't-9.5s to t inclusive,20 frames'))
    pd.DataFrame(rows).to_csv(P/'results/feature_264_mapping.csv',index=False);pd.DataFrame(primitive).to_csv(P/'results/primitive_66_mapping.csv',index=False)
    configs=[]
    from problem3.phase4.src.ensembles import CONFIGS
    for scenario,cfgs in CONFIGS.items():
        for family,cfg in zip(FAMILIES,cfgs):configs.append(dict(scenario=scenario,family=family,feature=cfg['feature'],dimensions=264 if cfg['feature']=='hist5' else 73 if cfg['feature']=='fusion' else 271,history_frames=5 if cfg['feature']=='hist5' else 1 if cfg['feature']=='fusion' else 20,composition='4 x 66 optical primitives' if cfg['feature']=='hist5' else '7 current process +66 current optical' if cfg['feature']=='fusion' else '7 current process +4 x66 optical primitives'))
    from problem3.src.io import load_heat
    provenance=[]
    for label,heat in [('6B','6B03205'),('6C','6C02057')]:
        source,_=load_heat(heat);w=source['wavelength'];matrix=native_weights(w);path=P/'results'/('native_'+label+'_band_weights.csv');frame=pd.DataFrame(matrix[:64].T,columns=['band_'+str(k+1) for k in range(64)]);frame['brightness_weight']=matrix[64];frame['native_index']=np.arange(2047);frame['native_wavelength_nm']=w;frame.to_csv(path,index=False);provenance.append(dict(label=label,representative_heat=heat,path=str(path),native_wavelength_sha256=__import__('hashlib').sha256(w.tobytes()).hexdigest(),formula='W_native = W_common @ current-frame linear interpolation matrix',before_float32_quantization=True))
    dump(P/'audit/native_feature_mapping.json',provenance)
    pd.DataFrame(configs).to_csv(P/'results/expert_input_mapping.csv',index=False);pd.DataFrame(W.T,columns=['band_'+str(k+1) for k in range(64)]).assign(wavelength_nm=GRID).to_csv(P/'results/raw_channel_band_weights.csv',index=False)

def run():
    d=Data();feature_map();rows=[];profiles=[];manifest=[]
    for h in d.heats:
        x=d.z[h]['full'].astype(float);idx=d.z[h]['idx'];out=representations(x);out['state']=np.column_stack([d.z[h]['time_axis']/600,d.z[h]['oxygen_raw']/3500]);p=LOCAL/(h+'_spectral.npz');np.savez_compressed(p,**{k:v.astype('float32') for k,v in out.items()});manifest.append(dict(heat=h,path=str(p),sha256=sha256(p),n=len(x)))
        for size in [31,61,121]:
            bg,peak=decompose(x,size);B=x@BW;BG=bg@BW;PEAK=peak@BW;row=dict(heat=h,opening_channels=size,span_nm=(size-1)*(GRID[1]-GRID[0]),brightness_mean=float(B[idx].mean()),brightness_median=float(np.median(B[idx])),brightness_sd=float(B[idx].std()),peak_energy_fraction_mean=float(np.mean(PEAK[idx]/B[idx])),background_energy_fraction_mean=float(np.mean(BG[idx]/B[idx])),peak_energy_fraction_median=float(np.median(PEAK[idx]/B[idx])));rows.append(row)
            if size==61:
                for k,w in enumerate(GRID):profiles.append(dict(heat=h,wavelength_nm=w,raw_mean=x[idx,k].mean(),raw_sd=x[idx,k].std(),background_mean=bg[idx,k].mean(),positive_peak_mean=peak[idx,k].mean(),relative_shape_mean=np.mean(x[idx,k]/B[idx])))
        print('Spectral decomposition',h,flush=True)
    pd.DataFrame(rows).to_csv(P/'results/spectral_components.csv',index=False);pd.DataFrame(profiles).to_csv(P/'results/spectral_profiles.csv',index=False);dump(P/'audit/spectral_cache.json',manifest);dump(P/'audit/spectral_definition.json',dict(background='wavelength grey opening(61 channels) -> Gaussian sigma5 -> clip[0,S]',references=['https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html','https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter1d.html'],interpretation='operational broad-envelope/positive-structure decomposition, not calibrated physical continuum or identified atomic emission',causal_in_time=True,axis='wavelength only',kernel_selected_by_labels=False,source='same common-grid raw spectrum as frozen models',new_prediction_fits=0))
if __name__=='__main__':run()
