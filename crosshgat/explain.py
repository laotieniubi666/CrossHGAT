"""Bridge-message deletion and retention diagnostics, without test labels."""
import torch

@torch.no_grad()
def bridge_fidelity(model,batch,target,view='ent',fraction=.1,ranking='score',seed=42):
    if view not in ('ent','inv') or not 0<fraction<=1:raise ValueError('Invalid view or fraction')
    model.eval(); logits,details=model(batch,return_details=True)
    if view not in details:raise ValueError('This fusion mode has no bridge in the requested direction')
    d=details[view]; dst,_,_=batch.bridge[view]; eligible=(dst[d['index']]==target).nonzero().flatten()
    if not len(eligible):return None
    prob=logits[view][target].softmax(-1); c=int(prob.argmax()); n=max(1,round(fraction*len(eligible)))
    if ranking=='random':
        g=torch.Generator().manual_seed(seed); order=torch.randperm(len(eligible),generator=g).to(eligible.device)
    elif ranking in ('score','attention'):order=torch.argsort(d[ranking][eligible],descending=True,stable=True)
    else:raise ValueError('Unknown ranking')
    selected=d['index'][eligible[order[:n]]]; remove=torch.ones_like(dst,dtype=torch.bool); remove[selected]=False
    retain=dst!=target; retain[selected]=True
    pd=model(batch,keep={view:remove})[view][target].softmax(-1)[c]; pk=model(batch,keep={view:retain})[view][target].softmax(-1)[c]
    return {'class':c,'eligible':len(eligible),'selected':selected.cpu().tolist(),'deletion_drop':float(prob[c]-pd),'retention_error':float((prob[c]-pk).abs())}
