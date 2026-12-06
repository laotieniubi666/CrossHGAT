"""Run independent seeds or retrained fusion and component controls."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--config',default='configs/reference.json');p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--suite',choices=['seeds','fusion','components'],default='seeds');p.add_argument('--epochs',type=int);a=p.parse_args();cfg=json.loads(Path(a.config).read_text()); root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    suites={'seeds':{'full':[]},'fusion':{m:['--mode',m] for m in ['full','no_investment','concat','mean','pairwise','no_gate','global_gate','fixed_gate','one_way']},'components':{'full':[],'global_semantic':['--semantic','global'],'uniform_semantic':['--semantic','uniform'],'one_way':['--mode','one_way'],'equal_tasks':['--equal-tasks'],'cross_entropy':['--cross-entropy'],'no_edges':['--no-edge-attributes'],'no_temporal':['--no-temporal']}}
    all_results={}
    for name,flags in suites[a.suite].items():
        results=[]
        for seed in cfg['seeds']:
            out=root/name/str(seed); cmd=[sys.executable,'-m','crosshgat.cli','train','--data',a.data,'--config',a.config,'--output',str(out),'--device',a.device,'--seed',str(seed),*flags];
            if a.epochs:cmd+=['--epochs',str(a.epochs)]
            subprocess.run(cmd,check=True);results.append(json.loads((out/'metrics.json').read_text()))
        summary={}
        for task in ('ent','txn','inv'):
            summary[task]={}
            for metric in ('mf1','auroc','ap'):
                vals=[r['test'][task][metric] for r in results if r['test'][task][metric] is not None]; summary[task][metric]={'mean':float(np.mean(vals)) if vals else None,'sample_sd':float(np.std(vals,ddof=1)) if len(vals)>1 else None,'n':len(vals)}
        all_results[name]=summary
    (root/'summary.json').write_text(json.dumps(all_results,indent=2))
if __name__=='__main__':main()
