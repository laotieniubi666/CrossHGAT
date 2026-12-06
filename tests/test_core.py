import json
from pathlib import Path
import torch
from crosshgat.data import Dataset
from crosshgat.controlled import generate
from crosshgat.model import CrossHGAT, Bridge, segment_softmax
from crosshgat.explain import bridge_fidelity

CFG=json.loads((Path(__file__).parents[1]/'configs/reference.json').read_text())
def test_segment():
    a=segment_softmax(torch.tensor([1.,2.,5.]),torch.tensor([0,0,1]),3)
    assert torch.allclose(a[:2].sum(),torch.tensor(1.)) and a[2]==1

def test_bridge_unmatched_and_gate():
    b=Bridge(8); x=torch.randn(3,8); y=torch.randn(2,8); edges=(torch.tensor([0,0,1]),torch.tensor([0,1,1]),torch.ones(3,2)); z,d=b(x,y,edges)
    assert torch.equal(z[2],x[2]); assert d['gate'][2]==0; assert torch.allclose(d['gate'][:2],torch.tensor([.5,.5])); assert torch.allclose(d['attention'][:2].sum(),torch.tensor(1.))

def test_cutoff_and_masks():
    raw=generate(entities=36,transactions=60); row=raw['snapshots'][0]; n=dict(row['views']['ent']['nodes'][0],id='future',observed_at=100); row['views']['ent']['nodes'].append(n); row['views']['ent']['nodes'][0].pop('label'); ds=Dataset(raw); b=ds.build(row,CFG); assert 'future' not in b.ids['ent']; assert not b.masks['ent'][b.ids['ent'].index(row['views']['ent']['nodes'][0]['id'])]

def test_forward_backward_and_fidelity():
    torch.set_num_threads(1); ds=Dataset(generate(entities=36,transactions=60)); b=ds.build(ds.rows[0],CFG); model=CrossHGAT(ds,CFG); out=model(b); loss=model.loss(out,b); loss.backward(); assert torch.isfinite(loss); assert model.bridges['ent'].gate.weight.grad is not None
    i=int(b.anchors[0,0]); f=bridge_fidelity(model,b,i); assert f and f['eligible']>=1
