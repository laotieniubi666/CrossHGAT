"""Typed metapath attention, CGBAM and cutoff-prefix temporal pooling."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from .data import VIEWS


def segment_softmax(scores, dst, n):
    if not len(dst): return scores
    shape=(n,)+scores.shape[1:]; idx=dst.reshape((-1,)+(1,)*(scores.ndim-1)).expand_as(scores)
    maximum=scores.new_full(shape,-torch.inf).scatter_reduce_(0,idx,scores,reduce='amax',include_self=True)
    e=(scores-maximum[dst]).exp()
    denom=scores.new_zeros(shape).scatter_add_(0,idx,e)
    return e/denom[dst].clamp_min(1e-12)

def aggregate(values,dst,n):
    return values.new_zeros((n,)+values.shape[1:]).index_add_(0,dst,values)

def lookup(x,indices):
    return torch.cat([x,x.new_zeros((1,x.shape[-1]))],0)[torch.where(indices>=0,indices,len(x))]

class MetapathAttention(nn.Module):
    def __init__(self,d,h,dr,relations,raw_edge_dim,edge_attributes=True):
        super().__init__(); self.d=d; self.h=h; self.edge_attributes=edge_attributes
        self.query=nn.Linear(d,h*d,bias=False); self.key=nn.Linear(d,h*d,bias=False)
        self.value=nn.Linear(d,d,bias=False)
        self.edge_weight=nn.Parameter(torch.empty(relations,raw_edge_dim,dr)); nn.init.xavier_uniform_(self.edge_weight)
        self.edge_bias=nn.Parameter(torch.zeros(relations,dr)); self.count=nn.Linear(1,dr,bias=False)
        self.attn=nn.Parameter(torch.empty(h,2*d+dr)); nn.init.xavier_uniform_(self.attn)
    def forward(self,x,p):
        n=len(x); d=self.d; h=self.h
        if not len(p.dst): return x.new_zeros(n,d),torch.zeros(n,dtype=torch.bool,device=x.device)
        q=self.query(x).reshape(n,h,d)[p.dst]; k=self.key(x).reshape(n,h,d)[p.src]
        edge=torch.einsum('prf,rfd->pd',p.attr,self.edge_weight)+p.mass@self.edge_bias+self.count(p.count.log1p()[:,None])
        if not self.edge_attributes: edge=torch.zeros_like(edge)
        logits=F.leaky_relu((torch.cat([q,k,edge[:,None,:].expand(-1,h,-1)],-1)*self.attn).sum(-1),.2)
        alpha=segment_softmax(logits,p.dst,n)
        val=self.value(x).reshape(n,h,d//h)[p.src]
        z=F.elu(aggregate(alpha[...,None]*val,p.dst,n)).reshape(n,d)
        mask=torch.zeros(n,dtype=torch.bool,device=x.device); mask[p.dst]=True
        return z,mask

class ViewLayer(nn.Module):
    def __init__(self,d,h,dr,npaths,nrelations,edge_width,cfg):
        super().__init__(); self.semantic=cfg['semantic']
        self.paths=nn.ModuleList([MetapathAttention(d,h,dr,nrelations,edge_width,cfg['edge_attributes']) for _ in range(npaths)])
        self.score=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1,bias=False)); self.out=nn.Linear(d,d,bias=False); self.norm=nn.LayerNorm(d); self.drop=nn.Dropout(cfg['dropout'])
    def forward(self,x,paths):
        if not self.paths: return x
        out=[m(x,p) for m,p in zip(self.paths,paths)]; z=torch.stack([a for a,b in out],1); valid=torch.stack([b for a,b in out],1)
        score=self.score(z).squeeze(-1)
        if self.semantic=='global': score=((score*valid).sum(0)/valid.sum(0).clamp_min(1))[None,:].expand_as(score)
        elif self.semantic=='uniform': score=torch.zeros_like(score)
        weights=torch.softmax(score.masked_fill(~valid,-1e9),dim=1)*valid
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-12)
        updated=self.norm(x+self.drop(self.out((weights[...,None]*z).sum(1))))
        return torch.where(valid.any(1,keepdim=True),updated,x)

class ViewEncoder(nn.Module):
    def __init__(self,ds,v,cfg):
        super().__init__(); d=cfg['embedding']; self.proj=nn.ModuleList([nn.Linear(2*ds.dims[v],d) for _ in ds.types[v]])
        self.layers=nn.ModuleList([ViewLayer(d,cfg['heads'],cfg['edge_dim'],len(ds.path_specs[v]),len(ds.relations[v]),ds.edge_width[v],cfg) for _ in range(cfg['layers'])])
    def forward(self,x,types,paths):
        out=x.new_zeros(len(x),self.proj[0].out_features)
        for i,p in enumerate(self.proj): out[types==i]=F.elu(p(x[types==i]))
        for layer in self.layers: out=layer(out,paths)
        return out

class Bridge(nn.Module):
    def __init__(self,d):
        super().__init__(); self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False); self.v=nn.Linear(d,d,bias=False); self.bias=nn.Linear(2,1,bias=False)
        self.gate=nn.Linear(2*d+2,1); nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias); self.global_gate=nn.Parameter(torch.zeros(()))
    def forward(self,target,source,edges,mode='full',keep=None):
        dst,src,attr=edges; n,d=target.shape
        eligible=torch.ones(len(dst),dtype=torch.bool,device=dst.device)
        if mode=='pairwise': eligible &= attr[:,0].bool()
        if keep is not None: eligible &= keep
        idx=eligible.nonzero().flatten(); dst,src,attr=dst[idx],src[idx],attr[idx]
        scores=(self.q(target)[dst]*self.k(source)[src]).sum(-1)/d**.5+self.bias(attr).flatten()
        alpha=segment_softmax(scores,dst,n); val=self.v(source)[src]; msg=aggregate(alpha[:,None]*val,dst,n)
        available=aggregate(torch.ones_like(alpha),dst,n)>0; confidence=aggregate(alpha*attr[:,1],dst,n)
        gate=torch.sigmoid(self.gate(torch.cat([target,msg,available[:,None].float(),confidence[:,None]],1))).flatten()
        if mode=='no_gate': gate=torch.ones_like(gate)
        elif mode=='global_gate': gate=torch.sigmoid(self.global_gate).expand_as(gate)
        elif mode=='fixed_gate': gate=torch.full_like(gate,.5)
        gate=gate*available; result=target+gate[:,None]*msg
        ranking=gate[dst]*alpha*val.norm(dim=-1)
        return result,{'index':idx,'attention':alpha,'score':ranking,'gate':gate}

class TemporalPool(nn.Module):
    def __init__(self,d,h):
        super().__init__(); self.lstm=nn.LSTM(d,h,batch_first=True,bidirectional=True); self.score=nn.Sequential(nn.Linear(2*h,d),nn.Tanh(),nn.Linear(d,1,bias=False)); self.proj=nn.Identity() if 2*h==d else nn.Linear(2*h,d); self.d=d
    def forward(self,txn,history):
        out=txn.new_zeros((len(history),self.d)); valid=[i for i,h in enumerate(history) if len(h)]
        if not valid:return out
        seq=[txn[history[i]] for i in valid]; lens=torch.tensor([len(x) for x in seq]); padded=pad_sequence(seq,batch_first=True)
        packed=pack_padded_sequence(padded,lens,batch_first=True,enforce_sorted=False); encoded,_=self.lstm(packed); h,_=pad_packed_sequence(encoded,batch_first=True)
        mask=torch.arange(h.shape[1],device=h.device)[None,:]<lens.to(h.device)[:,None]
        w=torch.softmax(self.score(h).squeeze(-1).masked_fill(~mask,-1e9),1)
        out[torch.tensor(valid,device=txn.device)]=self.proj((w[...,None]*h).sum(1)); return out

class CrossHGAT(nn.Module):
    def __init__(self,ds,cfg):
        super().__init__(); self.cfg=cfg; d=cfg['embedding']
        if d%cfg['heads']: raise ValueError('Embedding must be divisible by heads')
        self.enc=nn.ModuleDict({v:ViewEncoder(ds,v,cfg) for v in VIEWS}); self.bridges=nn.ModuleDict({v:Bridge(d) for v in ('ent','inv')}); self.pool=TemporalPool(d,cfg['lstm_hidden'])
        self.heads=nn.ModuleDict({v:nn.Sequential(nn.Linear(k*d+m,d),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(d,2)) for v,k,m in [('ent',3,2),('txn',3,2),('inv',2,1)]}); self.logvars=nn.Parameter(torch.zeros(3))
    def forward(self,b,keep=None,return_details=False):
        cfg=self.cfg; mode=cfg['mode']; z={v:self.enc[v](b.x[v],b.types[v],b.paths[v]) for v in VIEWS}; e,i=z['ent'],z['inv']; details={}
        ei=lookup(i,b.counterpart['ent']); ie=lookup(e,b.counterpart['inv']); ea=(b.counterpart['ent']>=0); ia=(b.counterpart['inv']>=0)
        if mode=='no_investment': ei=torch.zeros_like(e); ie=torch.zeros_like(i); ea=torch.zeros_like(ea); ia=torch.zeros_like(ia)
        elif mode=='mean': e=torch.where(ea[:,None],(e+ei)/2,e); i=torch.where(ia[:,None],(i+ie)/2,i)
        elif mode!='concat':
            e,details['ent']=self.bridges['ent'](z['ent'],z['inv'],b.bridge['ent'],mode,None if keep is None else keep.get('ent'))
            if mode!='one_way': i,details['inv']=self.bridges['inv'](z['inv'],z['ent'],b.bridge['inv'],mode,None if keep is None else keep.get('inv'))
        hist=self.pool(z['txn'],b.history) if cfg['temporal'] else torch.zeros_like(e)
        ha=torch.tensor([bool(len(h)) and cfg['temporal'] for h in b.history],device=e.device)
        ep=b.endpoints; send=lookup(e,ep[:,0]); recv=lookup(e,ep[:,1]);
        logits={'ent':self.heads['ent'](torch.cat([e,hist,ei,ea[:,None].float(),ha[:,None].float()],1)), 'txn':self.heads['txn'](torch.cat([z['txn'],send,recv,(ep>=0).float()],1)), 'inv':self.heads['inv'](torch.cat([i,ie,ia[:,None].float()],1))}
        return (logits,details) if return_details else logits
    def loss(self,logits,b,selection=None):
        terms=[]; cfg=self.cfg
        for j,v in enumerate(VIEWS):
            mask=b.masks[v] if selection is None else selection[v]
            if not mask.any() or (v=='inv' and cfg['mode']=='no_investment'):continue
            y=b.labels[v][mask]; lp=F.log_softmax(logits[v][mask],1); chosen=lp.gather(1,y[:,None]).squeeze(1)
            if v=='txn' and cfg['transaction_loss']=='focal':
                a=cfg.get('focal_alpha',.5); w=torch.where(y==1,a,1-a); loss=-(w*(1-chosen.exp()).pow(cfg['focal_gamma'])*chosen).mean()
            else: loss=-chosen.mean()
            s=self.logvars[j].clamp(-6,6)
            terms.append(.5*torch.exp(-s)*loss+.5*s if cfg['task_weighting']=='uncertainty' else loss)
        if not terms: raise ValueError('No labeled targets in batch')
        return torch.stack(terms).sum()
