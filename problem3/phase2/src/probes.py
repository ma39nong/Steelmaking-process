"""Heat-equal Ridge, PCA and SIMPLS from training-only sufficient statistics."""
from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import numpy as np
from scipy.linalg import eigh,solve
from .common import CACHE,CFG,P2,sha256
from .features import time_design


def simpls(cov,cross,n_components):
    """SIMPLS: unit training-score variance; orthogonalized X-loadings deflate S."""
    S=np.array(cross,float,copy=True)
    if S.ndim==1:S=S[:,None]
    R=[];V=[]
    for k in range(n_components):
        if np.linalg.norm(S)<1e-12:break
        if S.shape[1]==1:r=S[:,0].copy()
        else:r=np.linalg.svd(S,full_matrices=False)[0][:,0]
        norm=np.sqrt(max(float(r@cov@r),0.))
        if norm<1e-12:break
        r/=norm;p=cov@r;v=p.copy()
        for _ in range(2):
            for q in V:v-=q*(q@v)
        vn=np.linalg.norm(v)
        if vn<1e-12:break
        v/=vn;R.append(r);V.append(v);S-=v[:,None]*(v@S)[None,:]
    if not R:raise ValueError('PLS has no identifiable component')
    return np.column_stack(R)


def equal_heat_moments(xs,ys):
    mu=np.mean([x.mean(axis=0) for x in xs],axis=0);ym=np.mean([y.mean(axis=0) for y in ys],axis=0)
    cov=np.mean([x.T@x/len(x) for x in xs],axis=0)-np.outer(mu,mu)
    cross=np.mean([x.T@y/len(x) for x,y in zip(xs,ys)],axis=0)-np.outer(mu,ym)
    yvar=np.mean([(y*y).mean(axis=0) for y in ys],axis=0)-ym*ym
    return mu,cov,ym,cross,np.sqrt(np.maximum(yvar,1e-12))

class Moments:
    def __init__(self,data):self.data=data;self.banks={};self.spaces=OrderedDict();self.fit_sets=set();self.projections={}
    def bank(self,kind,mode):
        key=(kind,mode)
        if key not in self.banks:
            out={}
            for h in self.data.heats:
                idx=self.data.targets[h]['idx'];x=np.asarray(self.data.x(h,kind,mode)[idx]);yr=self.data.targets[h]['y_raw'].reshape(len(idx),-1);yc=self.data.targets[h]['y_clean'].reshape(len(idx),-1)
                out[h]=dict(mu=x.mean(axis=0),xx=x.T@x/len(x),raw=x.T@yr/len(x),clean=x.T@yc/len(x))
            self.banks[key]=out
        return self.banks[key]
    def space(self,train,kind='spectrum',mode='raw'):
        train=tuple(sorted(train));key=(train,kind,mode);self.fit_sets.add(train)
        if key in self.spaces:self.spaces.move_to_end(key);return self.spaces[key]
        bank=self.bank(kind,mode);mu=np.mean([bank[h]['mu'] for h in train],axis=0);cov=np.mean([bank[h]['xx'] for h in train],axis=0)-np.outer(mu,mu)
        sd=np.sqrt(np.maximum(np.diag(cov),0));sd[sd<1e-8]=1.;C=(cov/sd[:,None])/sd[None,:];C=(C+C.T)/2
        # Cache geometry is not a fit across all heats: its key is the exact train set.
        tag=hashlib.sha256((sha256(P2/'src/features.py')+sha256(P2/'src/probes.py')+sha256(P2/'configs/protocol.json')).encode()).hexdigest()[:12]
        folder=CACHE/'geometry'/tag;folder.mkdir(parents=True,exist_ok=True);path=folder/(kind+'_'+mode+'_'+'-'.join(train)+'.npz')
        if path.exists():
            z=np.load(path);ev,U=z['ev'],z['U']
        else:
            ev,U=eigh(C,check_finite=False,driver='evd');ev=np.maximum(ev,0);np.savez(path,ev=ev,U=U)
        obj=Space(self,train,kind,mode,mu,sd,C,ev,U)
        self.spaces[key]=obj
        while sum(k[1]=='spectrum' for k in self.spaces)>12:
            oldest=next(k for k in self.spaces if k[1]=='spectrum');del self.spaces[oldest]
        return obj

@dataclass
class Space:
    moments:object;train:tuple;kind:str;mode:str;mu:np.ndarray;sd:np.ndarray;C:np.ndarray;ev:np.ndarray;U:np.ndarray
    def target(self,k,label='raw'):
        data=self.moments.data;ys=[data.y(h,k,label) for h in self.train];ym=np.mean([v.mean(axis=0) for v in ys],axis=0)
        scale=np.sqrt(np.maximum(np.mean([(v*v).mean(axis=0) for v in ys],axis=0)-ym*ym,1e-12))
        bank=self.moments.bank(self.kind,self.mode);xy=np.mean([bank[h][label][:,k*2:k*2+2] for h in self.train],axis=0)
        D=(xy-self.mu[:,None]*ym)/self.sd[:,None]
        return ym,scale,D
    def project(self,heat,P):return ((self.moments.data.x(heat,self.kind,self.mode)-self.mu)/self.sd)@P
    def ridge_coef(self,D,alpha):return self.U@((self.U.T@D)/(self.ev[:,None]+alpha))

@dataclass
class Model:
    space:object;coef:np.ndarray;mean:float;scale:float;P:object;family:str;dim:int;alpha:float;gas:int
    def predict_full(self,heat,clip=True):
        x=(self.space.moments.data.x(heat,self.space.kind,self.space.mode)-self.space.mu)/self.space.sd
        pred=self.mean+x@self.coef
        return np.maximum(0,pred) if clip else pred
    def project_full(self,heat):return self.space.project(heat,self.P)


def fit_probe(moments,train,family,dim,alpha,k,gas,mode='raw',label='raw'):
    kind={'F1_equal':'equal','F1_prior':'prior'}.get(family,'spectrum');s=moments.space(train,kind,mode);ym,scale,D=s.target(k,label)
    if family=='F0':P=None;b=s.ridge_coef(D[:,gas,None],alpha)[:,0]
    else:
        if family.startswith('F1'):P=np.eye(len(s.mu))
        elif family=='F2':
            vals=s.ev[-dim:][::-1];P=s.U[:,-dim:][:,::-1]/np.sqrt(np.maximum(vals,1e-12))
        elif family in ['F3_single','F3_joint']:
            key=(s.train,mode,label,k,family,gas if family=='F3_single' else -1)
            if key not in moments.projections:
                moments.projections[key]=simpls(s.C,D[:,gas]/scale[gas] if family=='F3_single' else D/scale,max(CFG['pls_dims']))
            P=moments.projections[key][:,:dim]
        else:raise ValueError(family)
        G=P.T@s.C@P;rhs=P.T@D[:,gas]
        b=P@(np.linalg.solve(G+alpha*np.eye(G.shape[0]),rhs) if alpha>0 else np.linalg.lstsq(G,rhs,rcond=1e-10)[0])
    return Model(s,b,float(ym[gas]),float(scale[gas]),P,family,dim,alpha,gas)

class SmallRidge:
    def __init__(self,xs,ys,train):
        self.train=tuple(train);self.xs=xs;self.ys=ys
        mu,cov,ym,D,scale=equal_heat_moments([xs[h] for h in train],[ys[h] for h in train])
        sd=np.sqrt(np.maximum(np.diag(cov),0));sd[sd<1e-8]=1.
        self.mu=mu;self.sd=sd;self.mean=ym;self.scale=scale;self.C=(cov/sd[:,None])/sd[None,:];self.D=D/sd[:,None]
        self.ev,self.U=eigh((self.C+self.C.T)/2,check_finite=False);self.ev=np.maximum(self.ev,0)
    def coefficient(self,alpha):return self.U@((self.U.T@self.D)/(self.ev[:,None]+alpha))
    def predict(self,heat,alpha,clip=True):
        pred=self.mean+((self.xs[heat]-self.mu)/self.sd)@self.coefficient(alpha)
        return np.maximum(0,pred) if clip else pred


def fit_time(data,train,k,degree,label='raw'):
    tau=CFG['horizons_s'][k];xs={h:time_design(data.targets[h]['time'][data.targets[h]['idx']]+tau,degree) for h in data.heats};ys={h:data.y(h,k,label) for h in data.heats}
    return SmallRidge(xs,ys,train)
