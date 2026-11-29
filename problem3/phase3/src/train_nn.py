"""Resumable GPU fits with train-only preprocessing and inner-heat early stopping."""
import json,time,traceback,hashlib,copy
from pathlib import Path
import numpy as np
import torch
from .networks import Forecast
from problem3.continuous.src.common import CACHE,dump,key,state

class Corpus:
    def __init__(self,data,cfg,device='cuda'):
        self.data=data;self.cfg=cfg;self.device=device;self.feature=cfg['feature'];self.length=cfg.get('history',1);self.rows={};self.frames={};self.frame_offsets={};features=[];process=[];bright=[];ys=[];src=[];offset=0;rowoff=0
        for h in data.heats:
            z=data.z[h];x=data.x(h,self.feature,True)
            if self.feature=='full':x=x/np.maximum(x.mean(1,keepdims=True),1.)
            features.append(x.astype('float32'));process.append(data.x(h,'process',True).astype('float32'));br=data.x(h,'brightness',True).astype('float32');bright.append(np.column_stack([br[:,0],br[:,1]]).astype('float32'));ys.append(data.y(h).astype('float32'));src.extend(offset+z['idx']);self.rows[h]=np.arange(rowoff,rowoff+len(z['idx']));self.frames[h]=offset+z['idx'];self.frame_offsets[h]=offset;offset+=len(x);rowoff+=len(z['idx'])
        self.X=torch.as_tensor(np.concatenate(features),device=device);self.P=torch.as_tensor(np.concatenate(process),device=device);self.B=torch.as_tensor(np.concatenate(bright),device=device);self.Y=torch.as_tensor(np.concatenate(ys),device=device);self.source=torch.as_tensor(np.array(src),device=device);self.lags=torch.arange(-self.length+1,1,device=device)
        self.bmu=None;self.bsd=None
    def batch(self,rows):
        source=self.source[rows];index=source[:,None]+self.lags[None,:];x=self.X[index];p=self.P[source];b=self.B[index]
        if self.bmu is not None:b=(b-self.bmu)/self.bsd
        return x,p,b
    def indices(self,heats):return torch.as_tensor(np.concatenate([self.rows[h] for h in heats]),device=self.device)
    def model(self,train):
        data=self.data;cfg=self.cfg;dim=self.X.shape[-1];m=Forecast(cfg,dim).to(self.device);arrays=[]
        for h in train:
            a=data.x(h,self.feature)
            if self.feature=='full':a=a/np.maximum(a.mean(1,keepdims=True),1.)
            arrays.append(a)
        mu=np.mean([x.mean(0) for x in arrays],0);sd=np.sqrt(np.maximum(np.mean([(x*x).mean(0) for x in arrays],0)-mu*mu,1e-10));sd[sd<1e-5]=1
        ps=[data.x(h,'process') for h in train];pmu=np.mean([x.mean(0) for x in ps],0);psd=np.sqrt(np.maximum(np.mean([(x*x).mean(0) for x in ps],0)-pmu*pmu,1e-10));psd[psd<1e-5]=1
        ym,ys=data.train_moments(train)
        for name,a in [('xmu',mu),('xsd',sd),('pmu',pmu),('psd',psd),('ym',ym),('ys',ys)]:getattr(m,name).copy_(torch.as_tensor(a,dtype=torch.float32,device=self.device))
        bs=[]
        for h in train:
            raw=data.x(h,'brightness');bs.append(np.column_stack([raw[:,0],raw[:,1]]))
        bm=np.mean([a.mean(0) for a in bs],0);bd=np.sqrt(np.maximum(np.mean([(a*a).mean(0) for a in bs],0)-bm*bm,1e-10));bd[bd<1e-5]=1
        # Brightness scaling belongs to the checkpoint, never to the held-out corpus.
        m.bmu.copy_(torch.as_tensor(bm,dtype=torch.float32,device=self.device));m.bsd.copy_(torch.as_tensor(bd,dtype=torch.float32,device=self.device));return m

@torch.no_grad()
def predict(model,corpus,rows,batch_size=512):
    model.eval();values=[];corpus.bmu=model.bmu;corpus.bsd=model.bsd
    for ids in rows.split(batch_size):
        x,p,b=corpus.batch(ids);values.append(model.physical(x,p,b).float().cpu().numpy())
    return np.maximum(0,np.concatenate(values))


def fit(data,corpus,train,cfg,seed=42,validation=None,epochs=None):
    signature=dict(data=data.tag,train=sorted(train),validation=validation,config=cfg,seed=seed,fixed_epochs=epochs,engine=hashlib.sha256((Path(__file__).read_bytes()+Path(__file__).with_name('networks.py').read_bytes())).hexdigest());ident=key(signature);folder=CACHE/'nn'/ident;folder.mkdir(parents=True,exist_ok=True);mp=folder/'meta.json'
    if mp.exists() and json.loads(mp.read_text()).get('status')=='completed':return folder
    start=time.perf_counter();state(ident,'running',kind='gpu',**signature);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats();model=corpus.model(train);corpus.bmu=model.bmu;corpus.bsd=model.bsd;ids=corpus.indices(train);ym=model.ym;ys=model.ys;weights=torch.cat([torch.full((len(corpus.rows[h]),),len(ids)/(len(train)*len(corpus.rows[h])),device='cuda') for h in train]);opt=torch.optim.AdamW(model.parameters(),lr=cfg.get('lr',.001),weight_decay=.0001);batch=cfg.get('batch',512);maximum=epochs if epochs is not None else cfg.get('max_epochs',80);best=float('inf');best_epoch=0;best_state=None;wait=0;curve=[];precision=cfg.get('precision','bf16')
    try:
        for epoch in range(1,maximum+1):
            model.train();order=torch.randperm(len(ids),device='cuda');loss_sum=0.;seen=0
            for block in order.split(batch):
                rows=ids[block];x,p,b=corpus.batch(rows);target=(corpus.Y[rows]-ym)/ys;opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):prediction=model(x,p,b);loss=((prediction.float()-target)**2).mean(1);loss=(loss*weights[block]).mean()
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();loss_sum+=float(loss.detach())*len(block);seen+=len(block)
            if validation is not None:
                pv=predict(model,corpus,corpus.indices([validation]));truth=data.y(validation);v=float(np.mean(((pv-truth)/ys.detach().cpu().numpy())**2))
            else:v=loss_sum/seen
            curve.append(dict(epoch=epoch,train_loss=loss_sum/seen,validation_loss=v if validation is not None else None))
            if validation is not None:
                if v<best-1e-5:best=v;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};wait=0
                else:wait+=1
                if epoch>=8 and wait>=cfg.get('patience',10):break
            else:best_epoch=epoch
        if best_state is not None:model.load_state_dict(best_state)
        evals=[validation] if validation is not None else [h for h in data.heats if h not in train];pred={h:predict(model,corpus,corpus.indices([h])) for h in evals}
        checkpoint=folder/'model.pt';torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},config=cfg,input_dim=corpus.X.shape[-1],train=list(train),seed=seed),checkpoint);np.savez_compressed(folder/'predictions.npz',**pred);dump(folder/'curve.json',curve)
        torch.cuda.synchronize();info=dict(status='completed',job_id=ident,train=list(train),validation=validation,config=cfg,seed=seed,data_tag=data.tag,best_epoch=best_epoch,trained_epochs=len(curve),seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),precision=precision,checkpoint=str(checkpoint),prediction_heats=evals)
        dump(mp,info);state(ident,'completed',**{k:v for k,v in info.items() if k not in ['status','job_id']});return folder
    except Exception as exc:
        dump(mp,dict(status='failed',error=repr(exc),signature=signature,traceback=traceback.format_exc()));state(ident,'failed',error=repr(exc),**signature);raise
