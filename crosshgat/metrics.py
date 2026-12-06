"""Binary ranking and thresholded classification metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

def scores(y,p,threshold=.5):
    y=np.asarray(y); p=np.asarray(p)
    if not len(y): return {'n':0,'mf1':None,'auroc':None,'ap':None}
    both=len(np.unique(y))==2
    return {'n':int(len(y)), 'mf1':float(f1_score(y,p>=threshold,labels=[0,1],average='macro',zero_division=0)), 'auroc':float(roc_auc_score(y,p)) if both else None,'ap':float(average_precision_score(y,p)) if both else None}

def threshold_on_validation(y,p):
    if not len(y) or len(np.unique(y))<2: return .5
    grid=np.unique(np.r_[np.linspace(.05,.95,91),.5])
    return float(max(grid,key=lambda t:(scores(y,p,t)['mf1'],-abs(t-.5))))

def cluster_interval(y,p,q,groups,metric='mf1',threshold=.5,other_threshold=.5,reps=2000,seed=42):
    y,p,q,groups=map(np.asarray,(y,p,q,groups)); ids=np.unique(groups); rng=np.random.default_rng(seed)
    members=[np.flatnonzero(groups==g) for g in ids]; values=[]
    for _ in range(reps):
        ix=np.concatenate([members[k] for k in rng.integers(len(ids),size=len(ids))]); a=scores(y[ix],p[ix],threshold)[metric]; b=scores(y[ix],q[ix],other_threshold)[metric]
        if a is not None and b is not None: values.append(a-b)
    return {'interval':np.quantile(values,[.025,.975]).tolist() if values else None,'valid_draws':len(values)}
