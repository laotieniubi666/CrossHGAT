"""Command-line interface for training and bridge diagnostics."""
import argparse,json,hashlib
from pathlib import Path
import torch
from .data import Dataset
from .train import train
from .model import CrossHGAT
from .explain import bridge_fidelity

def main():
    p=argparse.ArgumentParser(prog='crosshgat'); sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train'); t.add_argument('--data',required=True); t.add_argument('--config',required=True); t.add_argument('--output',required=True); t.add_argument('--seed',type=int,default=42); t.add_argument('--device',default='cpu'); t.add_argument('--epochs',type=int); t.add_argument('--mode',choices=['full','concat','mean','pairwise','no_gate','global_gate','fixed_gate','one_way','no_investment']); t.add_argument('--semantic',choices=['entity','global','uniform']); t.add_argument('--equal-tasks',action='store_true'); t.add_argument('--cross-entropy',action='store_true'); t.add_argument('--no-edge-attributes',action='store_true'); t.add_argument('--no-temporal',action='store_true')
    e=sub.add_parser('explain'); e.add_argument('--data',required=True); e.add_argument('--checkpoint',required=True); e.add_argument('--snapshot',type=int,required=True); e.add_argument('--view',choices=['ent','inv'],default='ent'); e.add_argument('--target',required=True); e.add_argument('--fraction',type=float,default=.1); e.add_argument('--ranking',choices=['score','attention','random'],default='score')
    a=p.parse_args(); ds=Dataset.load(a.data)
    if a.command=='train':
        cfg=json.loads(Path(a.config).read_text());
        if a.epochs is not None:cfg['max_epochs']=a.epochs
        if a.mode:cfg['mode']=a.mode
        if a.semantic:cfg['semantic']=a.semantic
        if a.equal_tasks:cfg['task_weighting']='equal'
        if a.cross_entropy:cfg['transaction_loss']='ce'
        if a.no_edge_attributes:cfg['edge_attributes']=False
        if a.no_temporal:cfg['temporal']=False
        r=train(ds,cfg,a.seed,a.device,a.output); Path(a.output,'input_manifest.json').write_text(json.dumps({'sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'config':cfg},indent=2)); print(json.dumps(r,indent=2))
    else:
        ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        if ck['schema']!=ds.schema:raise ValueError('Checkpoint schema mismatch')
        import numpy as np
        ds.stats={v:tuple(np.asarray(x) for x in s) for v,s in ck['stats'].items()}; b=ds.build(ds.rows[a.snapshot],ck['config']); model=CrossHGAT(ds,ck['config']); model.load_state_dict(ck['state_dict']); target=b.ids[a.view].index(a.target); print(json.dumps(bridge_fidelity(model,b,target,a.view,a.fraction,a.ranking),indent=2))
if __name__=='__main__': main()
