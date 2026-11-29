import numpy as np
import joblib
from problem3.phase4.src.ensembles import Context,STRATEGIES

class Toy:
    def __init__(self):
        self.tag='synthetic-unit-only';self.heats=['a','b','c','d'];self.X={};self.Y={};self.P={};rng=np.random.default_rng(82)
        for h in self.heats:
            self.X[h]=rng.normal(size=(45,8));self.P[h]=rng.normal(size=(45,7));self.Y[h]=10+self.X[h][:,:6]+rng.normal(size=(45,6))*.2
    def x(self,h,f):
        if f in ['time','oxygen','time_oxygen','process']:return self.P[h]
        if f in ['fusion','fusion_hist']:return np.column_stack([self.P[h],self.X[h]])
        return self.X[h]
    def y(self,h):return self.Y[h]
    def train_moments(self,train):
        ys=[self.Y[h] for h in train];mu=np.mean([x.mean(0) for x in ys],0);sd=np.sqrt(np.mean([(x*x).mean(0) for x in ys],0)-mu*mu);return mu,sd

def test_context_weights_scope_and_future_prefix(tmp_path,monkeypatch):
    import problem3.continuous.src.common as common
    import problem3.continuous.src.cpu as cpu
    import problem3.phase4.src.ensembles as ens
    monkeypatch.setattr(common,'CACHE',tmp_path);monkeypatch.setattr(cpu,'CACHE',tmp_path);monkeypatch.setattr(ens,'CACHE',tmp_path)
    d=Toy();context=Context(d,['a','b','c'],'spectral')
    def fresh(data,tr,cfg,target):
        model=joblib.load(cpu.cpu_job(d,tr,cfg)/'model.joblib');return np.maximum(0,model.predict(data,target))
    out,extra=context.predict('d',True,predictor=fresh)
    for name,w in extra['weights'].items():
        assert (w>=0).all();np.testing.assert_allclose(w.sum(1),1,atol=1e-12)
    for group in extra['groups'].values():
        for w in group.values():np.testing.assert_allclose(w.sum(1),1,atol=1e-12)
    for v in context.model_paths.values():assert set(v['train'])<=set(context.train)
    d.Y['d']*=1e8;other=context.predict('d',predictor=fresh)
    for name in STRATEGIES:np.testing.assert_array_equal(out[name],other[name])
    d.X['d'][30:]*=1e6;changed=context.predict('d',predictor=fresh)
    for name in STRATEGIES:np.testing.assert_allclose(out[name][:30],changed[name][:30],rtol=0,atol=1e-10)
