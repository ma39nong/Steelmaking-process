"""Independent compact wavelength encoders and strictly causal temporal networks."""
import torch
from torch import nn
from torch.nn import functional as F

class CausalBlock(nn.Module):
    def __init__(self,c,d,dropout=.1,k=3):
        super().__init__();self.pad=(k-1)*d;self.c1=nn.Conv1d(c,c,k,dilation=d);self.c2=nn.Conv1d(c,c,k,dilation=d);self.drop=nn.Dropout(dropout)
    def forward(self,x):
        z=self.drop(F.gelu(self.c1(F.pad(x,(self.pad,0)))));z=self.drop(F.gelu(self.c2(F.pad(z,(self.pad,0)))));return F.gelu(x+z)

class Temporal(nn.Module):
    def __init__(self,input_dim,hidden=32,blocks=3,dropout=.1):
        super().__init__();self.project=nn.Conv1d(input_dim,hidden,1);self.blocks=nn.Sequential(*[CausalBlock(hidden,2**i,dropout) for i in range(blocks)]);self.receptive_field=1+4*(2**blocks-1)
    def forward_sequence(self,x):return self.blocks(self.project(x.transpose(1,2))).transpose(1,2)
    def forward(self,x):return self.forward_sequence(x)[:,-1]

class SpectralCNN(nn.Module):
    def __init__(self,hidden=32):
        super().__init__();self.conv=nn.Sequential(nn.Conv1d(1,16,9,stride=4,padding=4),nn.GELU(),nn.Conv1d(16,32,5,stride=4,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(8));self.project=nn.Linear(256,hidden)
    def forward(self,x):return F.gelu(self.project(self.conv(x[:,None,:]).flatten(1)))

class Forecast(nn.Module):
    def __init__(self,cfg,input_dim,process_dim=7):
        super().__init__();self.cfg=cfg;kind=cfg['kind'];hidden=cfg.get('hidden',32);self.kind=kind;self.hidden=hidden
        self.register_buffer('xmu',torch.zeros(input_dim));self.register_buffer('xsd',torch.ones(input_dim));self.register_buffer('pmu',torch.zeros(process_dim));self.register_buffer('psd',torch.ones(process_dim));self.register_buffer('ym',torch.zeros(6));self.register_buffer('ys',torch.ones(6));self.register_buffer('bmu',torch.zeros(2));self.register_buffer('bsd',torch.ones(2))
        if kind in ['mlp','independent']:
            if kind=='independent':self.models=nn.ModuleList([nn.Sequential(nn.Linear(input_dim,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.GELU(),nn.Linear(32,3)) for _ in range(2)])
            else:self.body=nn.Sequential(nn.Linear(input_dim,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.GELU());encoded=32
        elif kind=='gru':self.gru=nn.GRU(input_dim,hidden,batch_first=True);encoded=hidden
        elif kind=='tcn':self.temporal=Temporal(input_dim,hidden,cfg.get('blocks',3));encoded=hidden
        elif kind in ['cnn','cnn_tcn']:
            self.cnn=SpectralCNN(hidden);self.bright=nn.Linear(2,hidden);self.frame=nn.Linear(hidden*2,hidden)
            if kind=='cnn_tcn':self.temporal=Temporal(hidden,hidden,cfg.get('blocks',3))
            encoded=hidden
        else:raise ValueError(kind)
        if cfg.get('fusion'):self.process=nn.Sequential(nn.Linear(process_dim,16),nn.GELU());encoded+=16
        if kind!='independent':self.head=nn.Sequential(nn.Linear(encoded,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,6))
    def forward(self,x,p=None,brightness=None):
        z=torch.clamp((x-self.xmu)/self.xsd,-10,10)
        if self.kind=='independent':
            a,b=[m(z[:,-1]) for m in self.models];return torch.stack([a,b],dim=-1).reshape(-1,6)
        if self.kind=='mlp':code=self.body(z[:,-1])
        elif self.kind=='gru':code=self.gru(z)[0][:,-1]
        elif self.kind=='tcn':code=self.temporal(z)
        else:
            B,L,W=z.shape;f=self.cnn(z.reshape(B*L,W)).reshape(B,L,-1);b=self.bright(brightness);f=F.gelu(self.frame(torch.cat([f,b],-1)));code=f[:,-1] if self.kind=='cnn' else self.temporal(f)
        if self.cfg.get('fusion'):code=torch.cat([code,self.process(torch.clamp((p-self.pmu)/self.psd,-10,10))],1)
        return self.head(code)
    def physical(self,x,p=None,brightness=None):return self.ym+self.ys*self.forward(x,p,brightness)
