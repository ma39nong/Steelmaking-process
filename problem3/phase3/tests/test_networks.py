import torch
from problem3.phase3.src.networks import Temporal,Forecast

def test_temporal_prefix_has_no_future_dependency():
    torch.manual_seed(4);m=Temporal(7,16,3,0).eval();x=torch.randn(2,60,7);y=x.clone();y[:,31:]=1e6
    torch.testing.assert_close(m.forward_sequence(x)[:,:31],m.forward_sequence(y)[:,:31],rtol=0,atol=0)
    assert m.receptive_field==29

def test_all_network_output_shapes_and_backward():
    for kind in ['mlp','independent','cnn','cnn_tcn','tcn','gru']:
        dim=2047 if kind.startswith('cnn') else 12;L=5 if kind in ['cnn_tcn','tcn','gru'] else 1;m=Forecast(dict(kind=kind),dim);x=torch.randn(3,L,dim);p=torch.randn(3,7);b=torch.randn(3,L,2)
        output=m(x,p,b);assert output.shape==(3,6);output.square().mean().backward();assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None)
