"""Same-frame spectral transforms and strictly causal process/history samples."""
import json
import numpy as np
from scipy.special import eval_legendre
from problem3.src.io import load_heat
from problem3.phase2.src.features import regrid,band_statistics,history_features,source_indices
from .common import BASE,CACHE,HORIZONS,GASES,dump,fingerprint_sources,key

FEATURES=['raw','brightness','shape','logshape','shape_bright','hist5','hist20','hist60','time','oxygen','time_oxygen','process','fusion','fusion_hist','fft','poly','wavelet']

def causal_process(time,oxygen):
    t=np.asarray(time,float)/600.;o=np.asarray(oxygen,float)/3500.;flows=[]
    for lag in [20,4]:
        j=np.maximum(0,np.arange(len(t))-lag);elapsed=np.asarray(time)-np.asarray(time)[j]
        flows.append(np.divide(np.maximum(0,np.asarray(oxygen)-np.asarray(oxygen)[j]),elapsed,out=np.zeros(len(t)),where=elapsed>0)/10.)
    T=np.column_stack([t,t*t,t*t*t]);O=np.column_stack([o,o*o,o*o*o]);TO=np.column_stack([T,o,o*o]);P=np.column_stack([TO,*flows])
    return dict(time=T,oxygen=O,time_oxygen=TO,process=P)

def spectral_features(x,w):
    # 64 fixed physical wavelength bins; sample normalization never uses other times.
    edges=np.linspace(w[0],w[-1],65);bins=np.column_stack([np.trapezoid(regrid(x,w,np.r_[lo,w[(w>lo)&(w<hi)],hi]),np.r_[lo,w[(w>lo)&(w<hi)],hi],axis=1)/(hi-lo) for lo,hi in zip(edges[:-1],edges[1:])])
    mean=np.trapezoid(x,w,axis=1)/(w[-1]-w[0]);brightness=np.column_stack([mean,np.log1p(mean)])
    shape=bins/np.maximum(mean[:,None],1.);logs=np.log1p(bins);logs-=logs.mean(1,keepdims=True)
    joint=np.column_stack([shape,brightness]);raw=band_statistics(x,w,[w[0],450,550,650,750,850,950,w[-1]])
    normalized=x/np.maximum(mean[:,None],1.);fft=np.column_stack([np.abs(np.fft.rfft(normalized,axis=1)[:,1:33])/x.shape[1],np.log1p(mean)])
    u=np.linspace(-1,1,x.shape[1]);V=np.column_stack([eval_legendre(k,u) for k in range(13)]);poly=np.column_stack([normalized@np.linalg.pinv(V).T,np.log1p(mean)])
    import pywt
    coeff=pywt.wavedec(normalized,'db4',level=4,axis=1);wave=np.column_stack([v for c in coeff for v in [c.mean(1),c.std(1),np.mean(c*c,axis=1)] ]+[np.log1p(mean)])
    return dict(raw=raw,brightness=brightness,shape=shape,logshape=logs,shape_bright=joint,hist5=history_features(joint,5),hist20=history_features(joint,20),hist60=history_features(joint,60),fft=fft,poly=poly,wavelet=wave)

def prepare():
    fp=fingerprint_sources();tag=key(dict(inputs=fp,code=[PathHash(__file__),PathHash(BASE/'continuous/src/common.py')],horizons=HORIZONS));folder=CACHE/'data'/tag;folder.mkdir(parents=True,exist_ok=True)
    grid=np.linspace(340.535,1023.303,2047);records=json.loads((BASE/'audit/source_audit.json').read_text())['records'];meta=[]
    for r in records:
        h=r['heat_id'];p=folder/f'{h}.npz'
        if not p.exists():
            print('prepare causal samples',h,flush=True);a,b=load_heat(h);x=regrid(a['raw'],a['wavelength'],grid);f=spectral_features(x,grid);f.update(causal_process(b['time'],b['oxygen_cumulative_raw']));f['fusion']=np.column_stack([f['process'],f['shape_bright']]);f['fusion_hist']=np.column_stack([f['process'],f['hist20']]);idx=source_indices(len(x))
            y=np.stack([np.column_stack([b[g+'_raw'][idx+int(tau/.5)] for g in GASES]) for tau in HORIZONS],axis=1).reshape(len(idx),-1)
            clean=np.stack([np.column_stack([b[g+'_clean'][idx+int(tau/.5)] for g in GASES]) for tau in HORIZONS],axis=1).reshape(len(idx),-1)
            bad=np.stack([np.column_stack([b['outlier_'+g][idx+int(tau/.5)] for g in GASES]) for tau in HORIZONS],axis=1).reshape(len(idx),-1)
            rapid=np.stack([np.column_stack([abs(np.diff(b[g+'_raw'],prepend=b[g+'_raw'][0]))/.5 for g in GASES])[idx+int(tau/.5)] for tau in HORIZONS],axis=1).reshape(len(idx),-1)
            np.savez(p,full=x.astype('float32'),time_axis=b['time'],oxygen_raw=b['oxygen_cumulative_raw'],idx=idx,y=y,clean=clean,bad=bad,rapid=rapid,**{k:v.astype('float32') for k,v in f.items()})
        z=np.load(p);meta.append(dict(heat=h,n=len(z['time_axis']),common_n=len(z['idx']),first_s=float(z['time_axis'][z['idx'][0]]),last_s=float(z['time_axis'][z['idx'][-1]])))
    dump(CACHE/'data_current.json',dict(tag=tag,folder=str(folder),inputs=fp,heats=meta,features=FEATURES));return folder

def PathHash(p):
    from problem3.src.io import sha256
    return sha256(p)

class Data:
    def __init__(self,folder=None):
        meta=json.loads((CACHE/'data_current.json').read_text());self.tag=meta['tag'];self.folder=folder or meta['folder'];self.heats=[r['heat'] for r in meta['heats']];self.z={h:dict(np.load(str(self.folder)+'/'+h+'.npz')) for h in self.heats}
    def x(self,h,feature,full=False):
        x=self.z[h][feature];return np.asarray(x if full else x[self.z[h]['idx']],float)
    def y(self,h,label='y'):return np.asarray(self.z[h][label],float)
    def train_moments(self,train,label='y'):
        ys=[self.y(h,label) for h in train];mu=np.mean([y.mean(0) for y in ys],0);sd=np.sqrt(np.maximum(np.mean([(y*y).mean(0) for y in ys],0)-mu*mu,1e-12));return mu,sd
