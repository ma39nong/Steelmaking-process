"""Resumable models in a separate cache; reuse exact old fits, preserve old artifacts."""
import json,time,hashlib,fcntl
from pathlib import Path
import numpy as np
import joblib
from problem3.continuous.src.cpu import Fit
from problem3.continuous.src.common import key,dump,BASE
from problem3.phase6.src.common import Archive
from .data import LOCAL,P
from problem3.src.io import sha256
ENGINE=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('data.py').read_bytes()).hexdigest()
class Store:
    def __init__(self,data,root=None,reuse=True):
        self.data=data;self.root=root or LOCAL/'linear';self.root.mkdir(parents=True,exist_ok=True);self.archive=Archive() if reuse else None;self.models={};self.used={}
    def get(self,train,cfg,labels=None,role='global'):
        train=sorted(train);lh=None
        if labels is not None:
            digest=hashlib.sha256()
            for h in train:digest.update(np.ascontiguousarray(labels[h],dtype='float64').tobytes())
            lh=digest.hexdigest()
        signature=dict(train=train,config=cfg,role=role,label_sha256=lh,data=self.data.tag,engine=ENGINE);ident=key(signature);folder=self.root/ident;folder.mkdir(exist_ok=True);mp=folder/'meta.json'
        with (folder/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if mp.exists() and json.loads(mp.read_text()).get('status')=='completed':meta=json.loads(mp.read_text())
            else:
                start=time.perf_counter();dump(mp,dict(signature,status='running'));path=None;origin='new_fit'
                if labels is None and self.archive is not None:
                    oldkey=(tuple(train),json.dumps(cfg,sort_keys=True));old=self.archive.rows.get(oldkey)
                    if old is not None:path=old/'model.joblib';origin='frozen_reuse'
                if path is None:
                    model=Fit(self.data,train,cfg,label_override=labels);path=folder/'model.joblib';joblib.dump(model,path,compress=3)
                meta=dict(signature,status='completed',id=ident,origin=origin,seconds=time.perf_counter()-start,checkpoint=str(path),checkpoint_sha256=sha256(path),model_input_dim=int(self.data.x(train[0],cfg['feature']).shape[1]));dump(mp,meta)
        if ident not in self.models:self.models[ident]=joblib.load(meta['checkpoint'])
        self.used[ident]=meta;return self.models[ident],str(folder)
    def prediction(self,train,cfg,target,labels=None,role='global',clip=True):
        m,path=self.get(train,cfg,labels,role);v=m.predict(self.data,target);return (np.maximum(0,v) if clip else v),path
