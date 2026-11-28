"""CPU probes, exact heat-equal normalization and cross-fitted residual targets."""
import itertools,json,time,traceback,os
from pathlib import Path
import numpy as np
import joblib
from scipy.linalg import eigh
from .common import CACHE,key,dump,state,scope_signature
from .data import Data

class Linear:
    def __init__(self,alpha=.1):self.alpha=alpha
    def fit(self,X,Y,w):
        C=X.T@(w[:,None]*X);D=X.T@(w[:,None]*Y);self.coef=np.linalg.solve(C+self.alpha*np.eye(X.shape[1]),D);return self
    def predict(self,X):return X@self.coef

class Fit:
    def __init__(self,data,train,cfg,label_override=None):
        self.train=list(train);self.cfg=cfg;self.feature=cfg['feature'];xs=[data.x(h,self.feature) for h in train];ys=[data.y(h) if label_override is None else label_override[h] for h in train]
        self.mu=np.mean([x.mean(0) for x in xs],0);self.sd=np.sqrt(np.maximum(np.mean([(x*x).mean(0) for x in xs],0)-self.mu*self.mu,1e-12));self.sd[self.sd<1e-6]=1
        self.ym=np.mean([y.mean(0) for y in ys],0);self.ys=np.sqrt(np.maximum(np.mean([(y*y).mean(0) for y in ys],0)-self.ym*self.ym,1e-12))
        X=np.concatenate([(x-self.mu)/self.sd for x in xs]);Y=np.concatenate([(y-self.ym)/self.ys for y in ys]);w=np.concatenate([np.full(len(x),1/(len(train)*len(x))) for x in xs]);self.projection=None
        if cfg.get('pca'):
            ev,U=eigh(X.T@(w[:,None]*X));self.projection=U[:,-cfg['pca']:];X=X@self.projection
        alg=cfg['algorithm'];self.models=[]
        if alg=='ridge':self.models=[Linear(cfg['alpha']).fit(X,Y,w)]
        elif alg=='pls':
            from problem3.phase2.src.probes import simpls
            C=X.T@(w[:,None]*X);D=X.T@(w[:,None]*Y);P=simpls(C,D,min(cfg.get('dim',4),X.shape[1]));m=Linear(cfg.get('alpha',0.)).fit(X@P,Y,w);m.coef=P@m.coef;self.models=[m]
        elif alg=='extra':
            from sklearn.ensemble import ExtraTreesRegressor
            m=ExtraTreesRegressor(n_estimators=120,max_depth=12,min_samples_leaf=20,max_features=.8,n_jobs=2,random_state=42);m.fit(X,Y,sample_weight=w*len(w));self.models=[m]
        elif alg=='lgbm':
            from lightgbm import LGBMRegressor
            for j in range(Y.shape[1]):
                m=LGBMRegressor(n_estimators=160,num_leaves=15,learning_rate=.04,min_child_samples=80,reg_lambda=10,verbosity=-1,n_jobs=2,random_state=42,deterministic=True,force_col_wise=True);m.fit(X,Y[:,j],sample_weight=w*len(w));self.models.append(m)
        elif alg=='xgb':
            from xgboost import XGBRegressor
            for j in range(Y.shape[1]):
                m=XGBRegressor(n_estimators=140,max_depth=3,learning_rate=.05,min_child_weight=40,reg_lambda=10,n_jobs=2,random_state=42,tree_method='hist',device='cpu');m.fit(X,Y[:,j],sample_weight=w*len(w));self.models.append(m)
        elif alg=='cat':
            from catboost import CatBoostRegressor
            m=CatBoostRegressor(iterations=140,depth=4,learning_rate=.05,l2_leaf_reg=10,loss_function='MultiRMSE',thread_count=2,random_seed=42,verbose=False,allow_writing_files=False);m.fit(X,Y,sample_weight=w*len(w));self.models=[m]
        elif alg=='svr':
            from sklearn.svm import SVR
            ids=[];offset=0
            for x in xs:
                ids.extend(offset+np.unique(np.linspace(0,len(x)-1,min(384,len(x))).astype(int)));offset+=len(x)
            X,Y,w=X[ids],Y[ids],w[ids];w=w/w.mean()
            for j in range(Y.shape[1]):
                m=SVR(C=3.,epsilon=.1,gamma='scale',cache_size=384);m.fit(X,Y[:,j],sample_weight=w);self.models.append(m)
        else:raise ValueError(alg)
    def transform(self,X):
        Z=(X-self.mu)/self.sd;return Z if self.projection is None else Z@self.projection
    def predict_x(self,X):
        Z=self.transform(X)
        if len(self.models)==1:p=np.asarray(self.models[0].predict(Z))
        else:p=np.column_stack([m.predict(Z) for m in self.models])
        return self.ym+p*self.ys
    def predict(self,data,h):return self.predict_x(data.x(h,self.feature))

class Residual:
    def __init__(self,data,train,cfg):
        self.cfg=cfg;self.train=list(train);self.base_cfg=dict(algorithm='ridge',feature=cfg['base'],alpha=.1);self.base=Fit(data,train,self.base_cfg)
        residual={}
        for val in train:
            fit=[h for h in train if h!=val]
            if not fit:raise ValueError('residual needs multiple heats')
            baseline=Fit(data,fit,self.base_cfg);residual[val]=data.y(val)-baseline.predict(data,val)
        self.res=Fit(data,train,dict(cfg,algorithm=cfg.get('res_algorithm','ridge')),residual)
    def predict(self,data,h):return self.base.predict(data,h)+self.cfg['shrink']*self.res.predict(data,h)
    def predict_x(self,X):raise ValueError('residual requires spectral and process input separately')


def train_one(data,train,cfg):return Residual(data,train,cfg) if cfg['algorithm']=='residual' else Fit(data,train,cfg)

def cpu_job(data,train,cfg,refresh=False):
    ident=key(dict(tag=data.tag,train=sorted(train),config=cfg,engine_sha=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()));folder=CACHE/'cpu'/ident;folder.mkdir(parents=True,exist_ok=True);meta=folder/'meta.json'
    if meta.exists() and not refresh:
        a=json.loads(meta.read_text())
        if a['status']=='completed':return folder
    start=time.perf_counter();state(ident,'running',kind='cpu',train=list(train),config=cfg,data_tag=data.tag)
    try:
        m=train_one(data,train,cfg);pred={h:np.maximum(0,m.predict(data,h)) for h in data.heats if h not in train};joblib.dump(m,folder/'model.joblib',compress=3);np.savez_compressed(folder/'predictions.npz',**pred)
        info=dict(status='completed',job_id=ident,train=list(train),config=cfg,data_tag=data.tag,seconds=time.perf_counter()-start,prediction_heats=list(pred),checkpoint=str(folder/'model.joblib'));dump(meta,info);state(ident,'completed',**{k:v for k,v in info.items() if k not in ['status','job_id']});return folder
    except Exception as exc:
        info=dict(status='failed',train=list(train),config=cfg,error=repr(exc),traceback=traceback.format_exc());dump(meta,info);state(ident,'failed',**{k:v for k,v in info.items() if k!='status'});raise

_WORKER=None

def init_worker():
    global _WORKER
    from threadpoolctl import threadpool_limits
    threadpool_limits(2);_WORKER=Data()

def worker_task(args):
    train,cfg=args;return str(cpu_job(_WORKER,train,cfg))

def all_train_sets(heats,sizes=(8,9)):return [list(z) for size in sizes for z in itertools.combinations(heats,size)]
