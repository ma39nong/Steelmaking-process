import numpy as np
from problem3.continuous.src.cpu import Fit,Residual
class Data:
    heats=['a','b','c','d']
    def __init__(self,poison=False):
        rng=np.random.default_rng(3);self.X={h:rng.normal(size=(40+i*3,7)) for i,h in enumerate(self.heats)};self.Y={h:x[:,:6]+rng.normal(size=(len(x),6))*.1 for h,x in self.X.items()}
        if poison:self.X['d']*=1e6;self.Y['d']*=1e6
    def x(self,h,feature):return self.X[h]
    def y(self,h):return self.Y[h]
def test_held_out_labels_and_inputs_do_not_change_fit():
    a,b=Data(),Data(True);cfg=dict(algorithm='ridge',feature='shape',alpha=.1);m=Fit(a,['a','b','c'],cfg);n=Fit(b,['a','b','c'],cfg)
    for attr in ['mu','sd','ym','ys']:np.testing.assert_array_equal(getattr(m,attr),getattr(n,attr))
    np.testing.assert_array_equal(m.models[0].coef,n.models[0].coef)
def test_residual_crossfits_remove_each_label_heat(monkeypatch):
    import problem3.continuous.src.cpu as module
    original=module.Fit;calls=[]
    class Spy(original):
        def __init__(self,data,train,cfg,label_override=None):calls.append((list(train),label_override is not None));super().__init__(data,train,cfg,label_override)
    monkeypatch.setattr(module,'Fit',Spy);d=Data();Residual(d,['a','b','c'],dict(algorithm='residual',feature='shape',base='time',alpha=.1,shrink=.5))
    assert calls[1:4]==[(['b','c'],False),(['a','c'],False),(['a','b'],False)]
