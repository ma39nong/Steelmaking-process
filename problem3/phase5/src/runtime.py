"""Label-free frame API: current spectrum/counter -> six forecasts, no future access."""
from collections import deque
from pathlib import Path
import json,time,warnings
import numpy as np
import joblib
from scipy.special import softmax
from problem3.phase2.src.features import regrid,history_features
from problem3.continuous.src.data import spectral_features,causal_process

GRID=np.linspace(340.535,1023.303,2047)

class FrameFeatures:
    def __init__(self):self.reset()
    def reset(self):self.heat=None;self.times=deque(maxlen=60);self.oxygen=deque(maxlen=60);self.spectra=deque(maxlen=60);self.joint=deque(maxlen=60);self.prior=deque(maxlen=60);self.previous=None;self.count=0
    def update(self,heat,time_s,w,spectrum,oxygen):
        if self.heat!=heat:self.reset();self.heat=heat
        if self.times and not np.isclose(time_s-self.times[-1],.5,atol=1e-9):raise ValueError('nonuniform source clock; explicit reset/new heat required')
        w=np.asarray(w,float);s=np.asarray(spectrum,float)
        if s.shape!=(2047,) or w.shape!=(2047,) or not np.all(np.diff(w)>0):raise ValueError('expected2047 ordered physical wavelength channels')
        good=np.isfinite(s)
        if not good.any():
            if self.previous is None:raise ValueError('first spectrum has no finite channel')
            x=self.previous.copy()
        else:
            if not good.all():s=np.interp(w,w[good],s[good])
            x=regrid(s[None,:],w,GRID)[0];self.previous=x.copy()
        if not np.isfinite(oxygen):
            if not self.oxygen:raise ValueError('first oxygen counter missing')
            oxygen=self.oxygen[-1]
        self.times.append(float(time_s));self.oxygen.append(float(oxygen));self.spectra.append(x);f=spectral_features(x[None,:],GRID);joint=f['shape_bright'][0];self.joint.append(joint);self.prior.append(f['raw'][0]);self.count+=1
        if self.count<60:return None
        for name,value in f.items():f[name]=value[0].astype('float32')
        joints=np.asarray(self.joint)
        for L in [5,20,60]:f['hist'+str(L)]=history_features(joints,L)[-1].astype('float32')
        p=causal_process(np.asarray(self.times),np.asarray(self.oxygen))
        for name,value in p.items():f[name]=value[-1].astype('float32')
        f['fusion']=np.r_[f['process'],f['shape_bright']].astype('float32');f['fusion_hist']=np.r_[f['process'],f['hist20']].astype('float32');f['time_joint_v1']=np.r_[f['time'],f['shape_bright']].astype('float32');f['time_hist5_v1']=np.r_[f['time'],f['hist5']].astype('float32');f['full']=x.astype('float32');f['_full_history']=np.asarray(self.spectra);f['_prior_history']=np.asarray(self.prior);f['_joint_history']=joints.astype('float32');f['_process_history']=p['process'].astype('float32');f['_time']=float(time_s);return f

class CPUModel:
    def __init__(self,path):self.model=joblib.load(Path(path)/'model.joblib')
    def _predict(self,m,f):
        if hasattr(m,'base') and hasattr(m,'res'):return self._predict(m.base,f)+m.cfg['shrink']*self._predict(m.res,f)
        X=np.asarray(f[m.feature],float)[None,:];Z=(X-m.mu)/m.sd
        if m.projection is not None:Z=Z@m.projection
        def out(model):
            if hasattr(model,'booster_'):return model.booster_.predict(Z,num_threads=1)
            if hasattr(model,'n_jobs'):model.n_jobs=1
            return model.predict(Z)
        if len(m.models)==1:p=np.asarray(out(m.models[0]))
        else:p=np.column_stack([out(mm) for mm in m.models])
        return (m.ym+p*m.ys)[0]
    def predict(self,f):return np.maximum(0,self._predict(self.model,f))

class NeuralModel:
    def __init__(self,path,device='cuda'):
        import torch
        from problem3.phase3.src.networks import Forecast
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        self.torch=torch;self.device=device;a=torch.load(path,map_location=device,weights_only=True);self.cfg=a['config'];self.model=Forecast(self.cfg,a['input_dim']).to(device).eval();self.model.load_state_dict(a['state_dict'])
    def predict(self,f):
        t=self.torch;cfg=self.cfg;L=cfg.get('history',1);feature=cfg['feature']
        if feature=='full':x=f['_full_history'][-L:].astype('float32').astype(float);x=x/np.maximum(x.mean(1,keepdims=True),1.)
        elif feature=='shape_bright':x=f['_joint_history'][-L:]
        elif feature=='process':x=f['_process_history'][-L:]
        else:
            if L!=1:raise ValueError('unsupported derived-feature history')
            x=f[feature][None,:]
        b=f['_joint_history'][-L:,-2:];p=f['process'];x=t.as_tensor(np.asarray(x,dtype='float32')[None,:,:],device=self.device);p=t.as_tensor(np.asarray(p,dtype='float32')[None,:],device=self.device);b=t.as_tensor(np.asarray(b,dtype='float32')[None,:,:],device=self.device);b=(b-self.model.bmu)/self.model.bsd
        with t.no_grad():a=self.model.physical(x,p,b).float().cpu().numpy()[0]
        return np.maximum(0,a)

class LegacyModel:
    def __init__(self,path):self.a=dict(np.load(path))
    def predict(self,f):
        y=[]
        for j in range(6):
            kind=str(self.a[f'kind{j}']);L=int(self.a[f'history{j}']);x=f['_full_history'] if kind=='spectrum' else f['_prior_history']
            if L==1:z=x[-1]
            else:z=history_features(x[-L:]@self.a[f'projection{j}']+self.a[f'offset{j}'],L)[-1]
            y.append(float(z@self.a[f'coef{j}']+self.a[f'intercept{j}']))
        return np.maximum(0,np.asarray(y))

class Registry:
    def __init__(self):self.models={};self.values={}
    def start_frame(self):self.values={}
    def load(self,spec):
        if isinstance(spec,list):
            for item in spec:self.load(item)
            return
        ident=spec['kind']+'|'+spec['path']
        if ident not in self.models:self.models[ident]=CPUModel(spec['path']) if spec['kind']=='cpu' else NeuralModel(spec['path']) if spec['kind']=='nn' else LegacyModel(spec['path'])
    def get(self,spec,f):
        # A spec may be a prespecified seed mean, never a test-chosen seed.
        if isinstance(spec,list):return np.mean([self.get(s,f) for s in spec],0)
        path=spec['path'];kind=spec['kind'];ident=kind+'|'+path
        if ident not in self.models:self.models[ident]=CPUModel(path) if kind=='cpu' else NeuralModel(path) if kind=='nn' else LegacyModel(path)
        if ident not in self.values:self.values[ident]=self.models[ident].predict(f)
        return self.values[ident]

class Ensemble:
    def __init__(self,context,registry):
        self.c=json.loads(Path(context).read_text()) if isinstance(context,(str,Path)) else context;self.registry=registry;self.previous=None
    def reset(self):self.previous=None
    def predict(self,f,methods,columns=None):
        c=self.c;tr=c['train'];K=len(tr);z=(f['shape_bright'] if c['scenario']=='spectral' else f['fusion']).astype(float);z=(z-np.asarray(c['mu']))/np.asarray(c['sd']);anchors=np.asarray(c['anchors']);distance=np.min(np.mean((z[None,None,:]-anchors)**2,-1),1);errors=np.asarray(c['errors']);hybrid=softmax(-distance[:,None]-errors,axis=0)
        ema=hybrid if self.previous is None else .2*hybrid+.8*self.previous;self.previous=ema;ood=bool(distance.min()>c['ood_threshold']);out=np.full(6,np.nan);paths=c['checkpoints']
        def p(path,j):return self.registry.get(dict(kind='cpu',path=path),f)[j]
        for j,name in enumerate(methods):
            if columns is not None and j not in columns:continue
            gi=int(c['global_choice'][j]);ei=int(c['expert_choice'][j])
            def globalp():return p(paths['global_models'][gi],j)
            def expert(w):return sum(w[k]*p(paths['experts'][h][ei],j) for k,h in enumerate(tr))
            if name=='global':out[j]=globalp()
            elif name=='equal':out[j]=expert(np.full(K,1/K))
            elif name.startswith('reliability_'):out[j]=expert(softmax(-errors[:,j]/float(name.split('_')[-1])))
            elif name.startswith('distance_'):out[j]=expert(softmax(-distance/float(name.split('_')[-1])))
            elif name=='hybrid_ema':out[j]=expert(ema[:,j])
            elif name.startswith('hybrid_'):T=float(name.split('_')[-1]);out[j]=expert(softmax((-distance-errors[:,j])/T))
            elif name.startswith('blend_'):
                alpha=0 if ood else float(name.split('_')[-1]);out[j]=(1-alpha)*globalp()+(alpha*expert(hybrid[:,j]) if alpha else 0)
            elif name.startswith('group_'):
                k=name.split('_')[-1];centers=np.asarray(c['group_centers'][k]);gd=np.mean((z[None,:]-centers)**2,-1);w=np.eye(len(centers))[np.argmin(gd)] if name.startswith('group_hard') else softmax(-gd);out[j]=sum(w[g]*p(paths['groups'][k][g][ei],j) for g in range(len(w)))
            elif name in ['algorithm_equal','algorithm_stack']:
                if not c['gate_global'][j]:out[j]=globalp()
                else:
                    w=np.full(3,1/3) if name=='algorithm_equal' else np.asarray(c['stack_global'])[:,j];out[j]=sum(w[a]*p(paths['global_models'][a],j) for a in range(3))
            elif name=='dual_stack':
                if not c['gate_dual'][j]:out[j]=globalp()
                else:
                    w=np.asarray(c['stack_dual'])[:,j];out[j]=sum(w[a]*np.mean([p(paths['experts'][h][a],j) for h in tr]) for a in range(3))
            else:raise ValueError('unknown validated strategy '+name)
        return np.maximum(0,out),dict(ood=ood,min_distance=float(distance.min()),hybrid_weights=hybrid)

class Forecaster:
    def __init__(self,plan,tasks=None,preload=True):
        started=time.perf_counter()
        self.plan=json.loads(Path(plan).read_text()) if isinstance(plan,(str,Path)) else plan;self.plan=dict(self.plan);self.plan['outputs']={k:v for k,v in self.plan['outputs'].items() if tasks is None or k in tasks};needed={v['ensemble'] for columns in self.plan['outputs'].values() for v in columns if 'ensemble' in v};self.plan['ensembles']={k:v for k,v in self.plan.get('ensembles',{}).items() if k in needed};self.registry=Registry();self.features=FrameFeatures();self.ensembles={k:Ensemble(v['context'],self.registry) for k,v in self.plan.get('ensembles',{}).items()};self.heat=None
        if preload:self.preload()
        self.startup_seconds=time.perf_counter()-started
    def preload(self):
        for columns in self.plan['outputs'].values():
            for item in columns:
                if 'model' in item:self.registry.load(item['model'])
        def paths(obj):
            if isinstance(obj,str):yield obj
            elif isinstance(obj,list):
                for v in obj:yield from paths(v)
            elif isinstance(obj,dict):
                for v in obj.values():yield from paths(v)
        for e in self.ensembles.values():
            for path in paths(e.c['checkpoints']):self.registry.load(dict(kind='cpu',path=path))
        warm=FrameFeatures();dummy=None
        for i in range(60):dummy=warm.update('synthetic kernel warmup',i*.5,GRID,np.full(2047,1000.),i*2.5)
        for model in self.registry.models.values():model.predict(dummy)
        self.registry.start_frame()
        if any(k.startswith('nn|') for k in self.registry.models):
            import torch
            torch.cuda.synchronize()
    def update(self,heat,time_s,w,spectrum,oxygen=None):
        start=time.perf_counter()
        if oxygen is None:
            if set(self.plan['outputs'])<=set(['pure','time']):oxygen=0.
            else:raise ValueError('raw oxygen is required for this process-capable input condition; pure mode can omit it')
        if heat!=self.heat:
            for e in self.ensembles.values():e.reset()
            self.heat=heat
        f=self.features.update(heat,time_s,w,spectrum,oxygen)
        if f is None:return dict(warm=False,source_time=time_s,seconds=time.perf_counter()-start)
        feature_end=time.perf_counter();self.registry.start_frame();ens={};routes={}
        for k,e in self.ensembles.items():
            active={j for cols in self.plan['outputs'].values() for j,item in enumerate(cols) if item.get('ensemble')==k}
            ens[k],routes[k]=e.predict(f,self.plan['ensembles'][k]['methods'],active)
        outputs={}
        for task,columns in self.plan['outputs'].items():
            y=[]
            for j,item in enumerate(columns):y.append(ens[item['ensemble']][j] if 'ensemble' in item else self.registry.get(item['model'],f)[j])
            outputs[task]=np.asarray(y)
        # Synchronize GPU before ending timer; transfers and preprocessing are included.
        if any(k.startswith('nn|') for k in self.registry.models):
            import torch
            torch.cuda.synchronize()
        return dict(warm=True,source_time=float(time_s),target_times=[float(time_s+h) for h in [0,15,30]],predictions=outputs,routing=routes,feature_seconds=feature_end-start,seconds=time.perf_counter()-start)
