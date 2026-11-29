import numpy as np
import torch
from problem3.phase3.src.train_nn import Corpus
class Toy:
    def __init__(self,poison=False):
        self.heats=['a','b','c','d'];self.z={};rng=np.random.default_rng(17)
        for h in self.heats:
            n=240;x=rng.normal(size=(n,12));p=rng.normal(size=(n,7));br=np.abs(rng.normal(size=(n,2)))+1;Y=rng.normal(size=(61,6))
            if poison and h=='d':x*=1e8;Y*=1e8
            self.z[h]=dict(idx=np.arange(59,120),shape_bright=x,process=p,brightness=br,y=Y)
    def x(self,h,feature,full=False):return self.z[h][feature] if full else self.z[h][feature][self.z[h]['idx']]
    def y(self,h):return self.z[h]['y']
    def train_moments(self,train):
        a=[self.y(h) for h in train];mu=np.mean([x.mean(0) for x in a],0);sd=np.sqrt(np.mean([(x*x).mean(0) for x in a],0)-mu*mu);return mu,sd

def test_gpu_loaded_test_labels_and_spectra_cannot_change_train_normalization():
    assert torch.cuda.is_available();cfg=dict(kind='mlp',feature='shape_bright',history=1);a=Corpus(Toy(),cfg);b=Corpus(Toy(True),cfg)
    torch.manual_seed(10);m=a.model(['a','b','c']);torch.manual_seed(10);n=b.model(['a','b','c'])
    for k,v in m.state_dict().items():torch.testing.assert_close(v,n.state_dict()[k],rtol=0,atol=0)

def test_checkpoint_roundtrip_keeps_all_preprocessing_buffers(tmp_path):
    from problem3.phase3.src.networks import Forecast
    cfg=dict(kind='mlp',feature='shape_bright',history=1);c=Corpus(Toy(),cfg);m=c.model(['a','b','c']).eval();p=tmp_path/'m.pt';torch.save(dict(state_dict=m.state_dict(),config=cfg,input_dim=12),p);a=torch.load(p,weights_only=True);n=Forecast(a['config'],a['input_dim']).cuda().eval();n.load_state_dict(a['state_dict']);x,p,b=c.batch(c.indices(['d'])[:4]);torch.testing.assert_close(m.physical(x,p,b),n.physical(x,p,b),rtol=0,atol=0)
