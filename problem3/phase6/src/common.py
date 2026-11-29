"""Read-only reuse of c060c72 fit artifacts; never call any fitting entry point."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from problem3.continuous.src.common import BASE,CACHE,dump
from problem3.continuous.src.data import Data
from problem3.src.io import ROOT,sha256
P=BASE/'phase6';LOCAL=CACHE/'phase6';LOCAL.mkdir(exist_ok=True)
FAMILIES=['Ridge','ExtraTrees','LightGBM'];GASES=['co','co2'];HORIZONS=[0,15,30]
class Archive:
    def __init__(self):
        self.data=Data();self.registry=pd.read_csv(BASE/'final/tables/fit_registry.csv');self.rows={};self.used={}
        for r in self.registry.itertuples():
            if r.kind!='cpu' or r.data_tag!=self.data.tag:continue
            cfg=json.loads(r.config);key=(tuple(sorted(r.train.split(';'))),json.dumps(cfg,sort_keys=True));self.rows[key]=Path(r.checkpoint).parent
    def folder(self,train,cfg):
        key=(tuple(sorted(train)),json.dumps(cfg,sort_keys=True))
        if key not in self.rows:raise FileNotFoundError('Existing fit required; training forbidden: '+str(key))
        folder=self.rows[key];meta=json.loads((folder/'meta.json').read_text());assert meta['status']=='completed' and sorted(meta['train'])==list(key[0]);self.used[str(folder)]=dict(path=str(folder),train=meta['train'],config=meta['config'],checkpoint_sha256=sha256(folder/'model.joblib'),prediction_sha256=sha256(folder/'predictions.npz'));return folder
    def prediction(self,train,cfg,target):return np.load(self.folder(train,cfg)/'predictions.npz')[target]
    def save(self):dump(P/'audit/reused_fits.json',list(self.used.values()))
def heat_moments(arrays):
    mean=np.mean([a.mean(0) for a in arrays],0);sd=np.sqrt(np.maximum(0,np.mean([(a*a).mean(0) for a in arrays],0)-mean*mean));sd=np.where(sd<1e-6,1.,sd);return mean,sd

def weighted_quantile(arrays,q):
    v=np.concatenate(arrays);w=np.concatenate([np.full(len(a),1/len(a)) for a in arrays]);order=np.argsort(v);return np.interp(q,np.cumsum(w[order])/w.sum(),v[order])

def spearman(x,y):
    from scipy.stats import rankdata
    x=np.asarray(x);y=np.asarray(y);ok=np.isfinite(x)&np.isfinite(y)
    if ok.sum()<10 or np.std(x[ok])<1e-12 or np.std(y[ok])<1e-12:return np.nan
    return float(np.corrcoef(rankdata(x[ok]),rankdata(y[ok]))[0,1])

def tab(df,cols,n=None):
    a=df if n is None else df.head(n);lines=['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]
    for row in a[cols].itertuples(index=False,name=None):lines.append('| '+' | '.join(f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)
