"""Validation-only model selection and prediction export."""
import copy, csv, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from .data import VIEWS,Dataset
from .model import CrossHGAT
from .metrics import scores, threshold_on_validation

@torch.no_grad()
def predict(model,batches):
    model.eval(); out={v:{'y':[],'p':[],'id':[],'cutoff':[]} for v in VIEWS}
    for b in batches:
        logits=model(b)
        for v in VIEWS:
            if v=='inv' and model.cfg['mode']=='no_investment': continue
            m=b.masks[v]; out[v]['y'].extend(b.labels[v][m].cpu().tolist()); out[v]['p'].extend(logits[v].softmax(-1)[m,1].cpu().tolist()); out[v]['id'].extend([b.ids[v][i] for i in m.nonzero().flatten().cpu().tolist()]); out[v]['cutoff'].extend([b.cutoff]*int(m.sum()))
    return out

def train(dataset,cfg,seed,device,output):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    batches={s:[dataset.build(r,cfg).to(device) for r in dataset.rows if r['split']==s] for s in ('train','val','test')}
    best=None; grid=cfg['focal_alpha_grid'] if cfg['transaction_loss']=='focal' else [.5]; traces=[]
    for alpha in grid:
        torch.manual_seed(seed); local=dict(cfg,focal_alpha=alpha); model=CrossHGAT(dataset,local).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']); score=(-float('inf'),-float('inf')); stale=0
        for epoch in range(cfg['max_epochs']):
            start=time.perf_counter(); model.train(); losses=[]
            for b in batches['train']:
                # Target minibatches use the full cutoff-safe graph; labels outside the minibatch do not enter the objective.
                active=[v for v in VIEWS if not(v=='inv' and cfg['mode']=='no_investment') and b.masks[v].any()]
                indices={v:b.masks[v].nonzero().flatten() for v in active}
                chunks={v:ix[torch.randperm(len(ix),device=ix.device)].split(cfg['target_batch_size']) for v,ix in indices.items()}
                for j in range(max((len(c) for c in chunks.values()),default=0)):
                    sel={v:torch.zeros_like(b.masks[v]) for v in VIEWS}
                    for v in active:
                        if j<len(chunks[v]):sel[v][chunks[v][j]]=True
                    optimizer.zero_grad(); loss=model.loss(model(b),b,sel); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']); optimizer.step(); losses.append(float(loss.detach()))
            if not losses:raise ValueError('Training partition has no active labels')
            val=predict(model,batches['val']); m=[scores(x['y'],x['p']) for x in val.values()]; ap=[x['ap'] for x in m if x['ap'] is not None]; mf=[x['mf1'] for x in m if x['mf1'] is not None]
            if not ap:raise ValueError('Validation requires both classes in at least one active task')
            now=(float(np.mean(ap)),float(np.mean(mf))); traces.append({'alpha':alpha,'epoch':epoch+1,'train_loss':float(np.mean(losses)),'validation_ap':now[0],'validation_mf1':now[1],'seconds':time.perf_counter()-start})
            if now>score:
                score=now; stale=0; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; candidate=(score,state,local,epoch+1)
                if best is None or score>best[0]:best=candidate
            else: stale+=1
            if stale>=cfg['patience']:break
    _,state,local,epoch=best; model=CrossHGAT(dataset,local).to(device); model.load_state_dict(state)
    val=predict(model,batches['val']); thresholds={v:threshold_on_validation(x['y'],x['p']) for v,x in val.items()}; test=predict(model,batches['test'])
    metrics={v:scores(x['y'],x['p'],thresholds[v]) for v,x in test.items()}; report={'seed':seed,'selected_epoch':epoch,'selected_alpha':local['focal_alpha'],'thresholds':thresholds,'test':metrics,'parameters':sum(p.numel() for p in model.parameters())}
    torch.save({'state_dict':state,'config':local,'seed':seed,'thresholds':thresholds,'schema':dataset.schema,'stats':{v:[a.tolist() for a in dataset.stats[v]] for v in VIEWS}},output/'model.pt')
    (output/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)); (output/'training.json').write_text(json.dumps(traces,indent=2,allow_nan=False))
    with (output/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['task','id','cutoff','label','probability','threshold'])
        for v,x in test.items():
            for i,t,y,p in zip(x['id'],x['cutoff'],x['y'],x['p']):w.writerow([v,i,t,y,p,thresholds[v]])
    return report
