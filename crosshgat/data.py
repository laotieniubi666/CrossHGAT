"""Cutoff-aware input assembly and typed metapath preprocessing."""
from collections import defaultdict
from dataclasses import dataclass
import json
import numpy as np
import torch

VIEWS = ('ent', 'txn', 'inv')

@dataclass
class Path:
    dst: torch.Tensor
    src: torch.Tensor
    # Each path instance contributes equally; relation-wise sums preserve linear projections.
    attr: torch.Tensor  # [pairs, relation types, edge feature width]
    mass: torch.Tensor  # [pairs, relation types]
    count: torch.Tensor

@dataclass
class Snapshot:
    cutoff: float
    x: dict
    types: dict
    paths: dict
    anchors: torch.Tensor
    anchor_conf: torch.Tensor
    counterpart: dict
    bridge: dict
    history: list
    endpoints: torch.Tensor
    labels: dict
    masks: dict
    ids: dict
    def to(self, device):
        for group in (self.x,self.types,self.counterpart,self.labels,self.masks):
            for k,v in group.items(): group[k]=v.to(device)
        for view in VIEWS:
            for p in self.paths[view]:
                for k in ('dst','src','attr','mass','count'): setattr(p,k,getattr(p,k).to(device))
        for k in ('anchors','anchor_conf','endpoints'): setattr(self,k,getattr(self,k).to(device))
        self.bridge={k:tuple(v.to(device) for v in vs) for k,vs in self.bridge.items()}
        self.history=[v.to(device) for v in self.history]
        return self

class Dataset:
    def __init__(self, raw):
        self.raw=raw; self.schema=raw['schema']; self.rows=raw['snapshots']
        if not self.rows: raise ValueError('No snapshots')
        self.relations={v: sorted(self.schema[v]['relations']) for v in VIEWS}
        self.types={v: sorted(self.schema[v]['types']) for v in VIEWS}
        self.dims={v:int(self.schema[v]['feature_dim']) for v in VIEWS}
        self.edge_width={v:int(self.schema[v]['edge_feature_dim']) for v in VIEWS}
        self.path_specs={v:self.schema[v]['metapaths'] for v in VIEWS}
        self.stats={}
        times={s:[r['cutoff'] for r in self.rows if r['split']==s] for s in ('train','val','test')}
        if any(not ts for ts in times.values()) or max(times['train'])>min(times['val']) or max(times['val'])>min(times['test']):
            raise ValueError('Require chronological train/val/test snapshots')
        for v in VIEWS:
            # Only training snapshots, never validation/test labels or statistics.
            xs=[]
            for row in self.rows:
                if row['split']=='train':
                    xs.extend([self.feature(n,row['cutoff'],v) for n in row['views'][v]['nodes'] if n['observed_at']<=row['cutoff'] and n.get('event_time',-float('inf'))<=row['cutoff']])
            a=np.asarray(xs,dtype=float).reshape(-1,self.dims[v]); finite=np.isfinite(a)
            count=finite.sum(0); mu=np.where(finite,a,0).sum(0)/np.maximum(count,1)
            sd=np.sqrt(np.where(finite,(a-mu)**2,0).sum(0)/np.maximum(count,1)); sd=np.where(sd>1e-8,sd,1)
            self.stats[v]=(mu,sd)
    @classmethod
    def load(cls,path):
        with open(path,encoding='utf-8') as f: return cls(json.load(f))
    def feature(self,n,cutoff,v):
        if n['feature_at']>cutoff: return [np.nan]*self.dims[v]
        a=n['features']
        if len(a)!=self.dims[v]: raise ValueError('Feature width mismatch')
        return [np.nan if x is None else float(x) for x in a]
    def build(self,row,cfg):
        cut=row['cutoff']; ids={}; indices={}; nodes={}; x={}; ty={}; labels={}; masks={}; paths={}
        for v in VIEWS:
            ns=sorted((n for n in row['views'][v]['nodes'] if n['observed_at']<=cut and n.get('event_time',-float('inf'))<=cut),key=lambda n:n['id']); nodes[v]=ns
            ids[v]=[n['id'] for n in ns]; ix={s:i for i,s in enumerate(ids[v])}; indices[v]=ix
            if len(ix)!=len(ns): raise ValueError('Duplicate node IDs')
            a=np.asarray([self.feature(n,cut,v) for n in ns],dtype=float).reshape(-1,self.dims[v]); ok=np.isfinite(a); mu,sd=self.stats[v]
            x[v]=torch.tensor(np.concatenate([np.where(ok,(a-mu)/sd,0),~ok],axis=1),dtype=torch.float32)
            ty[v]=torch.tensor([self.types[v].index(n['type']) for n in ns],dtype=torch.long)
            y=[]; m=[]
            target_type='transaction' if v=='txn' else 'enterprise'
            for n in ns:
                label=n.get('label'); valid=n['type']==target_type and label in (0,1) and n.get('label_at',float('inf'))<=row.get('label_cutoff',cut) and n.get('supervised',False)
                if valid and v=='txn' and n.get('event_time')!=cut: raise ValueError('Supervised transactions require a snapshot at their event time')
                y.append(float(label) if valid else 0.); m.append(valid)
            labels[v]=torch.tensor(y,dtype=torch.long); masks[v]=torch.tensor(m,dtype=torch.bool)
            adj=defaultdict(list); rels=self.relations[v]; ew=self.edge_width[v]
            # Edges are directed; inverse relations must be explicit in the input.
            for e in row['views'][v]['edges']:
                if e['observed_at']>cut or e['src'] not in ix or e['dst'] not in ix: continue
                if e.get('expires_at',float('inf'))<=cut: continue
                rid=rels.index(e['relation']); feat=np.asarray(e['features'],dtype=np.float32)
                if feat.shape!=(ew,) or not np.isfinite(feat).all(): raise ValueError('Invalid edge attributes')
                if e['relation']=='owns' and e.get('fraction',1)<cfg.get('ownership_threshold',.05): continue
                if e['relation']=='controls' and e.get('fraction',1)<cfg.get('control_threshold',.5): continue
                adj[(ix[e['src']],e['relation'])].append((ix[e['dst']],rid,feat))
            for a in adj.values(): a.sort(key=lambda item:item[0])
            paths[v]=[]
            for spec in self.path_specs[v]:
                seq=spec['relations']; start=spec['start_type']; end=spec['end_type']; pairs=[]
                for dst,n in enumerate(ns):
                    if n['type']!=start: continue
                    # Enumerate walks from the target to eligible endpoints, preserving all instances.
                    frontier=[(dst,[]) ]
                    for rel in seq:
                        frontier=[(u,h+[(r,f)]) for a,h in frontier for u,r,f in adj[(a,rel)]]
                    agg={}
                    for src,h in frontier:
                        if ns[src]['type']!=end: continue
                        if src not in agg: agg[src]=[np.zeros((len(rels),ew),np.float32),np.zeros(len(rels),np.float32),0]
                        z=agg[src]; z[2]+=1
                        for r,f in h: z[0][r]+=f; z[1][r]+=1
                    for src in sorted(agg)[:cfg['neighbor_cap']]:
                        a,m,c=agg[src]; denom=c*len(seq); pairs.append((dst,src,a/denom,m/denom,c))
                d,s,a,m,c=zip(*pairs) if pairs else ([],[],[],[],[])
                paths[v].append(Path(torch.tensor(d,dtype=torch.long),torch.tensor(s,dtype=torch.long),torch.tensor(np.asarray(a),dtype=torch.float32).reshape(-1,len(rels),ew),torch.tensor(np.asarray(m),dtype=torch.float32).reshape(-1,len(rels)),torch.tensor(c,dtype=torch.float32)))
        cp={v:torch.full((len(nodes[v]),),-1,dtype=torch.long) for v in ('ent','inv')}; conf={v:torch.zeros(len(nodes[v])) for v in cp}; anchors=[]; ac=[]
        for a in row.get('anchors',[]):
            if a['observed_at']>cut or a.get('expires_at',float('inf'))<=cut or a['provenance'] not in ('verified','declared_synthetic'): continue
            if a['ent'] not in indices['ent'] or a['inv'] not in indices['inv']: continue
            e,i=indices['ent'][a['ent']],indices['inv'][a['inv']]
            if nodes['ent'][e]['type']!='enterprise' or nodes['inv'][i]['type']!='enterprise': raise ValueError('Anchor must match enterprise nodes')
            if cp['ent'][e]>=0 or cp['inv'][i]>=0: raise ValueError('Ambiguous anchor mapping')
            c=float(a.get('confidence',1));
            if not 0<=c<=1: raise ValueError('Invalid confidence')
            cp['ent'][e]=i; cp['inv'][i]=e; conf['ent'][e]=c; conf['inv'][i]=c; anchors.append((e,i)); ac.append(c)
        bridge={}
        for target,source in [('ent','inv'),('inv','ent')]:
            neighborhoods=defaultdict(set)
            for p in paths[source]:
                for d,s in zip(p.dst.tolist(),p.src.tolist()):
                    if nodes[source][s]['type']=='enterprise': neighborhoods[d].add(s)
            d,s,b=[],[],[]
            for j,k in enumerate(cp[target].tolist()):
                if k<0: continue
                candidates=[k]+sorted(neighborhoods[k]-{k})[:max(cfg['bridge_cap']-1,0)]
                for u in candidates: d.append(j); s.append(u); b.append([float(u==k),float(conf[target][j])])
            bridge[target]=(torch.tensor(d,dtype=torch.long),torch.tensor(s,dtype=torch.long),torch.tensor(b,dtype=torch.float32).reshape(-1,2))
        endpoints=torch.full((len(nodes['txn']),2),-1,dtype=torch.long); history=[[] for _ in nodes['ent']]
        for a in row.get('transaction_links',[]):
            if a['observed_at']>cut or a['provenance'] not in ('verified','declared_synthetic'): continue
            j=indices['txn'].get(a['txn'],-1)
            if j<0: continue
            if nodes['txn'][j]['type']!='transaction' or nodes['txn'][j].get('event_time',float('inf'))>cut: continue
            k=0 if a['role']=='sender' else 1 if a['role']=='receiver' else -1
            if k<0: raise ValueError('Unknown participant role')
            e=indices['ent'].get(a['ent'],-1)
            if e<0: continue
            if endpoints[j,k]>=0 and endpoints[j,k]!=e: raise ValueError('Ambiguous transaction endpoint')
            endpoints[j,k]=e; history[e].append(j)
        history=[torch.tensor(sorted(set(h),key=lambda j:(nodes['txn'][j]['event_time'],ids['txn'][j])),dtype=torch.long) for h in history]
        return Snapshot(cut,x,ty,paths,torch.tensor(anchors,dtype=torch.long).reshape(-1,2),torch.tensor(ac),cp,bridge,history,endpoints,labels,masks,ids)
