"""Independent controlled graph benchmark for detector development.

All identifiers and labels produced here are artificial. No published score is an input.
"""
import argparse,json
from pathlib import Path
import numpy as np
import networkx as nx


def generate(scenario='mixed',seed=42,entities=1050,transactions=2100):
    if entities<25 or transactions<25:raise ValueError('At least 25 entities and transactions required')
    rng=np.random.default_rng(seed)
    schema={
      'ent':{'types':['enterprise','legal_person','shareholder','executive','telephone','email'],'feature_dim':8,'edge_feature_dim':3,'relations':['related','has_contact','contact_of'],'metapaths':[{'start_type':'enterprise','end_type':'enterprise','relations':['related']},{'start_type':'enterprise','end_type':'enterprise','relations':['has_contact','contact_of']}]},
      'txn':{'types':['transaction','sender','receiver','network','device'],'feature_dim':8,'edge_feature_dim':3,'relations':['sent_by','sends','received_by','receives','uses_device','device_of','uses_network','network_of','shared_receivable'],'metapaths':[{'start_type':'transaction','end_type':'transaction','relations':r} for r in [['sent_by','sends'],['received_by','receives'],['uses_device','device_of'],['uses_network','network_of'],['shared_receivable']]]},
      'inv':{'types':['enterprise','fund','investor','executive'],'feature_dim':12,'edge_feature_dim':3,'relations':['owns','owned_by','controlled_by','controls','board_member','board_of','fund_invested','fund_investor'],'metapaths':[{'start_type':'enterprise','end_type':'enterprise','relations':r} for r in [['owns','owns'],['controlled_by','controls'],['board_member','board_of'],['fund_invested','fund_investor']]]}}
    snapshots=[]; en=[int(entities*.68),int(entities*.12)]; en.append(entities-sum(en)); tn=[int(transactions*.68),int(transactions*.12)]; tn.append(transactions-sum(tn))
    for split,cut,n,m in zip(('train','val','test'),(1,2,3),en,tn):
        views={v:{'nodes':[],'edges':[]} for v in schema}; anchors=[]; links=[]; flags={v:set() for v in schema}; prefix=split+'-'
        def ident(v,i):return prefix+v+str(i)
        def node(v,i,kind,supervised=False):
            name=ident(v,i); obj={'id':name,'type':kind,'observed_at':cut,'feature_at':cut,'features':rng.normal(0,1,schema[v]['feature_dim']).round(6).tolist(),'supervised':supervised}
            if v=='txn' and kind=='transaction':obj['event_time']=cut
            views[v]['nodes'].append(obj); return name
        def edge(v,s,d,r,rev=None):
            f=rng.normal(0,1,3).round(6).tolist(); a={'src':s,'dst':d,'relation':r,'features':f,'observed_at':cut}; views[v]['edges'].append(a)
            if rev:views[v]['edges'].append(dict(a,src=d,dst=s,relation=rev))
        es=[node('ent',i,'enterprise',True) for i in range(n)]; iv=[node('inv',i,'enterprise',True) for i in range(n)]; ts=[node('txn',i,'transaction',True) for i in range(m)]
        for i in range(n):anchors.append({'ent':es[i],'inv':iv[i],'observed_at':cut,'provenance':'declared_synthetic','confidence':1.0})
        ba=nx.barabasi_albert_graph(n,min(4,n-1),seed=int(rng.integers(2**31-1)))
        for i,j in ba.edges():edge('ent',es[i],es[j],'related','related'); edge('inv',iv[i],iv[j],'owns','owned_by')
        ctrl=[node('inv','controller'+str(i),'investor') for i in range(max(2,n//4))]; funds=[node('inv','fund'+str(i),'fund') for i in range(max(2,n//5))]; boards=[node('inv','board'+str(i),'executive') for i in range(max(2,n//4))]
        contacts=[node('ent','contact'+str(i),'telephone') for i in range(max(2,n//3))]
        for i in range(n):
            edge('inv',iv[i],ctrl[int(rng.integers(len(ctrl)))],'controlled_by','controls'); edge('inv',iv[i],funds[int(rng.integers(len(funds)))],'fund_invested','fund_investor'); edge('inv',iv[i],boards[int(rng.integers(len(boards)))],'board_member','board_of'); edge('ent',es[i],contacts[int(rng.integers(len(contacts)))],'has_contact','contact_of')
        senders=[node('txn','s'+str(i),'sender') for i in range(n)]; receivers=[node('txn','r'+str(i),'receiver') for i in range(n)]; devices=[node('txn','d'+str(i),'device') for i in range(max(2,n//2))]; nets=[node('txn','net'+str(i),'network') for i in range(max(2,n//4))]
        selected=set(rng.choice(m,size=max(1,int(.2*m)),replace=False).tolist()); motif_ctrl=node('inv','shared','investor'); repeated_targets=[]
        for j,t in enumerate(ts):
            a,b=rng.integers(n,size=2).tolist(); mode=scenario if scenario!='mixed' else ['fabricated','self_financing','repeated'][j%3]
            device=devices[int(rng.integers(len(devices)))]; network=nets[int(rng.integers(len(nets)))];
            if j in selected:
                flags['txn'].add(t); flags['ent'].update((es[a],es[b])); flags['inv'].update((iv[a],iv[b]))
                if mode=='self_financing':edge('inv',iv[a],motif_ctrl,'controlled_by','controls'); edge('inv',iv[b],motif_ctrl,'controlled_by','controls')
                elif mode=='repeated':repeated_targets.append(t)
                elif mode=='fabricated':views['txn']['nodes'][j]['features'][0]+=2.0
                else:raise ValueError('Unknown scenario')
            edge('txn',t,senders[a],'sent_by','sends'); edge('txn',t,receivers[b],'received_by','receives'); edge('txn',t,device,'uses_device','device_of'); edge('txn',t,network,'uses_network','network_of')
            for role,k in [('sender',a),('receiver',b)]:links.append({'txn':t,'ent':es[k],'role':role,'observed_at':cut,'provenance':'declared_synthetic'})
        for start in range(0,len(repeated_targets),3):
            group=repeated_targets[start:start+3]
            for a in range(len(group)):
                for b in range(a+1,len(group)):edge('txn',group[a],group[b],'shared_receivable','shared_receivable')
        for v in schema:
            for nd in views[v]['nodes']:
                if nd['supervised']:nd.update(label=int(nd['id'] in flags[v]),label_at=cut)
        snapshots.append({'split':split,'cutoff':cut,'views':views,'anchors':anchors,'transaction_links':links})
    return {'schema':schema,'snapshots':snapshots,'provenance':{'kind':'independent_controlled_benchmark','scenario':scenario,'seed':seed,'notes':'Artificial identifiers and motif labels; independent graph construction. Repeated-pattern groups are represented by a shared-receivable relation; no receivable identifiers enter node features.'}}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scenario',choices=['mixed','fabricated','self_financing','repeated'],default='mixed'); p.add_argument('--seed',type=int,default=42);p.add_argument('--entities',type=int,default=1050);p.add_argument('--transactions',type=int,default=2100);p.add_argument('--output',required=True); a=p.parse_args(); path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(generate(a.scenario,a.seed,a.entities,a.transactions)))
if __name__=='__main__': main()
