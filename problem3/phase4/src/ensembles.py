"""Strict-context heat experts, grouping, causal distances and OOF convex stacking."""
import json,hashlib,fcntl
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from problem3.continuous.src.common import CACHE,key,dump
from problem3.continuous.src.cpu import cpu_job

CONFIGS={
 'spectral':[
  dict(algorithm='ridge',feature='hist5',alpha=.1),
  dict(algorithm='extra',feature='hist5'),
  dict(algorithm='lgbm',feature='hist5')],
 'fusion':[
  dict(algorithm='ridge',feature='fusion',alpha=.1),
  dict(algorithm='extra',feature='fusion_hist'),
  dict(algorithm='lgbm',feature='fusion')]
}
TIME=[dict(algorithm='ridge',feature='time',alpha=a) for a in [.001,.1,10.]]
PROCESS=[dict(algorithm='ridge',feature='process',alpha=.1),dict(algorithm='extra',feature='process'),dict(algorithm='lgbm',feature='process')]

STRATEGIES=['global','equal']+['reliability_'+str(t) for t in [.3,1.,3.]]+['group_hard_'+str(k) for k in [2,3]]+['group_soft_'+str(k) for k in [2,3]]+['distance_'+str(t) for t in [.3,1.,3.]]+['hybrid_'+str(t) for t in [.3,1.,3.]]+['hybrid_ema']+['blend_'+str(a) for a in [.25,.5,1.]]+['algorithm_equal','algorithm_stack','dual_stack']


def cached_job(data,train,cfg):
    lockdir=CACHE/'locks';lockdir.mkdir(exist_ok=True)
    with (lockdir/(key(dict(tag=data.tag,train=sorted(train),config=cfg))+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return cpu_job(data,train,cfg)

def predict_fixed(data,train,cfg,test):return np.load(cached_job(data,train,cfg)/'predictions.npz')[test]

def simplex(P,y,w):
    # P[n,alg], exact nonnegative sum-one least squares on OOF predictions.
    C=P.T@(P*w[:,None]);D=P.T@(y*w);result=minimize(lambda z:float(z@C@z-2*z@D),np.full(P.shape[1],1/P.shape[1]),jac=lambda z:2*(C@z-D),bounds=[(0,1)]*P.shape[1],constraints=[dict(type='eq',fun=lambda z:z.sum()-1,jac=lambda z:np.ones_like(z))],method='SLSQP',options=dict(ftol=1e-10,maxiter=100))
    if not result.success:raise ValueError('simplex stacking did not converge: '+result.message)
    z=np.maximum(0,result.x);return z/z.sum()

def grouping(desc,k):
    labels=KMeans(n_clusters=min(k,len(desc)),n_init=20,random_state=42).fit_predict(desc)
    while True:
        ids=sorted(set(labels));small=[i for i in ids if (labels==i).sum()<2]
        if not small or len(ids)<2:break
        s=small[0];others=[i for i in ids if i!=s];center=desc[labels==s].mean(0);dest=min(others,key=lambda q:np.mean((desc[labels==q].mean(0)-center)**2));labels[labels==s]=dest
    unique=sorted(set(labels));return np.array([unique.index(i) for i in labels])

class Context:
    def __init__(self,data,train,scenario):
        self.data=data;self.train=list(train);self.scenario=scenario;self.configs=CONFIGS[scenario];self.state_feature='shape_bright' if scenario=='spectral' else 'fusion';self.signature=key(dict(data=data.tag,train=sorted(train),scenario=scenario,engine=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()));self.folder=CACHE/'ensembles'/self.signature;self.folder.mkdir(parents=True,exist_ok=True)
        if (self.folder/'context.json').exists():
            a=json.loads((self.folder/'context.json').read_text());self.restore(a);return
        self.build();dump(self.folder/'context.json',self.serialize())
    def restore(self,a):
        for k,v in a.items():setattr(self,k,np.array(v) if k in ['mu','sd','anchors','global_choice','expert_choice','errors','stack_global','stack_dual','gate_global','gate_dual','time_choice','process_choice'] else v)
    def build(self):
        d=self.data;tr=self.train;K=len(tr);_,self.scale=d.train_moments(tr);self.scale=self.scale.tolist();self.model_paths={};self.aux_paths={};self.inner_fit_sets=[]
        def fixed(train,cfg,test):
            folder=cached_job(d,train,cfg);self.model_paths[str(folder)]=dict(train=list(train),config=cfg);return np.load(folder/'predictions.npz')[test]
        # Off-diagonal source experts; each fixed model sees one heat only.
        source={};E=np.zeros((3,K,6));ooeq=[[] for _ in range(3)]
        for f,cfg in enumerate(self.configs):
            for i,h in enumerate(tr):
                ps=[]
                for val in tr:
                    if val==h:continue
                    pp=fixed([h],cfg,val);source[f,h,val]=pp;ps.append(np.sqrt(np.mean((pp-d.y(val))**2,0))/self.scale)
                E[f,i]=np.mean(ps,0)
        self.expert_choice=np.argmin(E.mean(1),axis=0);self.errors=np.column_stack([E[self.expert_choice[j],:,j] for j in range(6)])
        oof=[[] for _ in range(3)];ot=[[] for _ in TIME];op=[[] for _ in PROCESS];Y=[];W=[]
        for val in tr:
            fit=[h for h in tr if h!=val];self.inner_fit_sets.append(fit);Y.append(d.y(val));W.append(np.full(len(d.y(val)),1/(K*len(d.y(val)))))
            for f,cfg in enumerate(self.configs):
                oof[f].append(fixed(fit,cfg,val));ooeq[f].append(np.mean([source[f,h,val] for h in fit],0))
            for f,cfg in enumerate(TIME):ot[f].append(fixed(fit,cfg,val))
            for f,cfg in enumerate(PROCESS):op[f].append(fixed(fit,cfg,val))
        # Equal heat CV errors; choices never use the query heat.
        losses=np.array([[np.sqrt(np.mean((p-d.y(v))**2,0))/self.scale for p,v in zip(ps,tr)] for ps in oof]);self.global_choice=np.argmin(losses.mean(1),axis=0)
        self.time_choice=np.argmin(np.array([[np.sqrt(np.mean((p-d.y(v))**2,0))/self.scale for p,v in zip(ps,tr)] for ps in ot]).mean(1),axis=0);self.process_choice=np.argmin(np.array([[np.sqrt(np.mean((p-d.y(v))**2,0))/self.scale for p,v in zip(ps,tr)] for ps in op]).mean(1),axis=0)
        y=np.concatenate(Y);w=np.concatenate(W);pglobal=np.stack([np.concatenate(p) for p in oof],1);pdual=np.stack([np.concatenate(p) for p in ooeq],1);self.stack_global=np.zeros((3,6));self.stack_dual=np.zeros((3,6));self.gate_global=np.zeros(6,bool);self.gate_dual=np.zeros(6,bool)
        for j in range(6):
            for p,weights,gate in [(pglobal,self.stack_global,self.gate_global),(pdual,self.stack_dual,self.gate_dual)]:
                weights[:,j]=simplex(p[:,:,j]/self.scale[j],y[:,j]/self.scale[j],w);best=min(np.sqrt(np.sum(w*(p[:,f,j]-y[:,j])**2)) for f in range(3));err=np.sqrt(np.sum(w*((p[:,:,j]@weights[:,j])-y[:,j])**2));gate[j]=err<.99*best
        states=[d.x(h,self.state_feature) for h in tr];self.mu=np.mean([x.mean(0) for x in states],0);self.sd=np.sqrt(np.maximum(np.mean([(x*x).mean(0) for x in states],0)-self.mu*self.mu,1e-10));self.sd[self.sd<1e-5]=1;Z=[(x-self.mu)/self.sd for x in states];self.anchors=np.array([[piece.mean(0) for piece in np.array_split(z,3)] for z in Z]);desc=np.array([np.r_[z.mean(0),z.std(0)] for z in Z]);self.groups={};self.group_centers={}
        for k in [2,3]:
            labels=grouping(desc,k);self.groups[str(k)]=[[tr[i] for i in range(K) if labels[i]==j] for j in sorted(set(labels))];self.group_centers[str(k)]=[np.mean([Z[tr.index(h)].mean(0) for h in group],0).tolist() for group in self.groups[str(k)]]
        dist=[]
        for i,z in enumerate(Z):dist.append(np.min(np.mean((z[:,None,None,:]-np.delete(self.anchors,i,axis=0)[None,:,:,:])**2,-1),axis=(1,2)))
        values=np.concatenate(dist);ww=np.concatenate([np.full(len(v),1/len(v)) for v in dist]);order=np.argsort(values);self.ood_threshold=float(values[order][np.searchsorted(np.cumsum(ww[order])/ww.sum(),.99)])
        # Models are fit on the complete context or each actual group, never the query.
        for cfg in self.configs:
            cached_job(d,tr,cfg)
            for groups in self.groups.values():
                for group in groups:cached_job(d,group,cfg)
        for cfg in TIME+PROCESS:cached_job(d,tr,cfg)
        self.checkpoints=dict(global_models=[str(cached_job(d,tr,cfg)) for cfg in self.configs],experts={h:[str(cached_job(d,[h],cfg)) for cfg in self.configs] for h in tr},groups={k:[[str(cached_job(d,group,cfg)) for cfg in self.configs] for group in groups] for k,groups in self.groups.items()},time=[str(cached_job(d,tr,cfg)) for cfg in TIME],process=[str(cached_job(d,tr,cfg)) for cfg in PROCESS])
    def serialize(self):
        names=['train','scenario','signature','mu','sd','anchors','global_choice','expert_choice','errors','stack_global','stack_dual','gate_global','gate_dual','time_choice','process_choice','scale','groups','group_centers','ood_threshold','inner_fit_sets','model_paths','checkpoints']
        return {k:getattr(self,k).tolist() if isinstance(getattr(self,k),np.ndarray) else getattr(self,k) for k in names}
    def predict(self,test,save_weights=False,predictor=None):
        pf=predict_fixed if predictor is None else predictor
        d=self.data;tr=self.train;K=len(tr);z=(d.x(test,self.state_feature)-self.mu)/self.sd;n=len(z)
        gl=np.stack([pf(d,tr,cfg,test) for cfg in self.configs],1);source=np.stack([np.stack([pf(d,[h],cfg,test) for h in tr],1) for cfg in self.configs],2)
        global_pred=np.column_stack([gl[:,self.global_choice[j],j] for j in range(6)]);experts=np.stack([source[:,:,self.expert_choice[j],j] for j in range(6)],-1);distance=np.min(np.mean((z[:,None,None,:]-self.anchors[None,:,:,:])**2,-1),axis=2);equal=np.full((n,K,6),1/K);out={'global':global_pred,'equal':np.mean(experts,1)};weights={'equal':equal};all_groups={}
        for t in [.3,1.,3.]:
            wr=softmax(-self.errors/t,axis=0);wr=np.broadcast_to(wr,(n,K,6));wd=np.repeat(softmax(-distance/t,axis=1)[:,:,None],6,axis=2);wh=softmax(-distance[:,:,None]/t-self.errors[None,:,:]/t,axis=1)
            for name,w in [('reliability_'+str(t),wr),('distance_'+str(t),wd),('hybrid_'+str(t),wh)]:out[name]=np.sum(w*experts,1);weights[name]=w
        ema=weights['hybrid_1.0'].copy()
        for i in range(1,n):ema[i]=.2*ema[i]+.8*ema[i-1]
        weights['hybrid_ema']=ema;out['hybrid_ema']=np.sum(ema*experts,1)
        for k in [2,3]:
            groups=self.groups[str(k)];centers=np.asarray(self.group_centers[str(k)]);gd=np.mean((z[:,None,:]-centers[None,:,:])**2,-1);gp=[]
            for group in groups:
                ps=np.stack([pf(d,group,cfg,test) for cfg in self.configs],1);gp.append(np.column_stack([ps[:,self.expert_choice[j],j] for j in range(6)]))
            gp=np.stack(gp,1);hard=np.eye(len(groups))[np.argmin(gd,1)];soft=softmax(-gd,axis=1);out['group_hard_'+str(k)]=np.sum(gp*hard[:,:,None],1);out['group_soft_'+str(k)]=np.sum(gp*soft[:,:,None],1);all_groups[str(k)]=dict(hard=hard,soft=soft)
        ood=distance.min(1)>self.ood_threshold
        for alpha in [.25,.5,1.]:
            a=alpha*(~ood)[:,None];out['blend_'+str(alpha)]=(1-a)*global_pred+a*out['hybrid_1.0']
        stack=np.einsum('nfc,fc->nc',gl,self.stack_global);dualbase=source.mean(1);dual=np.einsum('nfc,fc->nc',dualbase,self.stack_dual);out['algorithm_equal']=np.where(self.gate_global[None,:],gl.mean(1),global_pred);out['algorithm_stack']=np.where(self.gate_global[None,:],stack,global_pred);out['dual_stack']=np.where(self.gate_dual[None,:],dual,global_pred)
        timepred=np.stack([pf(d,tr,cfg,test) for cfg in TIME],1);proc=np.stack([pf(d,tr,cfg,test) for cfg in PROCESS],1);out['time_baseline']=np.column_stack([timepred[:,self.time_choice[j],j] for j in range(6)]);out['process_baseline']=np.column_stack([proc[:,self.process_choice[j],j] for j in range(6)])
        if save_weights:return out,dict(weights=weights,groups=all_groups,distance=distance,ood=ood,global_family=gl,source_family=source)
        return out
