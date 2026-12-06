"""Controlled graph perturbations for sensitivity analysis."""
import copy
import numpy as np

def perturb(raw,kind,level,seed=42,split='test'):
    if level<0 or (kind!='feature_noise' and level>1):raise ValueError('Invalid level')
    if kind=='label_flip' and split!='train':raise ValueError('Label flips are restricted to training')
    out=copy.deepcopy(raw); rng=np.random.default_rng(seed)
    for row in out['snapshots']:
        if row['split']!=split:continue
        if kind=='anchor_remove':row['anchors']=[a for a in row.get('anchors',[]) if rng.random()>=level]
        elif kind=='anchor_swap':
            anchors=row.get('anchors',[]); eligible=[i for i,a in enumerate(anchors) if a['observed_at']<=row['cutoff'] and a.get('expires_at',float('inf'))>row['cutoff'] and a['provenance'] in ('verified','declared_synthetic')]; ix=rng.choice(eligible,size=int(len(eligible)*level),replace=False).tolist()
            if len(ix)>1:
                old=[anchors[i]['inv'] for i in ix];
                for i,x in zip(ix,old[1:]+old[:1]):anchors[i]['inv']=x;anchors[i]['provenance']='declared_synthetic'
        elif kind in ('edge_delete','feature_noise','label_flip'):
            for view in row['views'].values():
                if kind=='edge_delete':view['edges']=[e for e in view['edges'] if rng.random()>=level]
                else:
                    for n in view['nodes']:
                        if kind=='feature_noise':n['features']=[None if x is None else float(x+rng.normal(0,level)) for x in n['features']]
                        elif n.get('supervised') and n.get('label') in (0,1) and rng.random()<level:n['label']=1-n['label']
        else:raise ValueError('Unknown perturbation')
    return out
