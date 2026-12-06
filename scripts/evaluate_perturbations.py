"""Evaluate a fixed checkpoint under observation and anchor perturbations."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from crosshgat.data import Dataset
from crosshgat.model import CrossHGAT
from crosshgat.train import predict
from crosshgat.metrics import scores
from crosshgat.perturb import perturb

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args();raw=json.loads(Path(a.data).read_text()); ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); results={}
    for kind,level in [('edge_delete',0),('edge_delete',.1),('edge_delete',.3),('feature_noise',.2),('anchor_remove',.3),('anchor_swap',.2)]:
        ds=Dataset(perturb(raw,kind,level,a.seed));
        if ds.schema!=ck['schema']:raise ValueError('Schema mismatch')
        ds.stats={v:tuple(np.asarray(x) for x in s) for v,s in ck['stats'].items()};model=CrossHGAT(ds,ck['config']);model.load_state_dict(ck['state_dict']); batches=[ds.build(r,ck['config']) for r in ds.rows if r['split']=='test']; predictions=predict(model,batches);results[f'{kind}:{level}']={v:scores(x['y'],x['p'],ck['thresholds'][v]) for v,x in predictions.items()}
    Path(a.output).write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
