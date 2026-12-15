from pathlib import Path
import collections, csv, gzip, hashlib, json, sys
H=Path(__file__).resolve().parent
O=H.parent
S=O/'rmi_s23_interaction_20261215'
R=O/'rmi_reciprocal_repair_20261215'
P=H/'RMI_S24_RESEARCH_SYNC_AND_SOLUTION'
def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p, entries):
    for k,v in entries.items():
        if sha(p/k)!=v: raise ValueError(f'Hash mismatch {p/k}')
def save(p,x):
    with p.open('x',encoding='utf-8') as f: json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def main():
    verify(P,read(P/'SHA256SUMS.json'))
    verify(H.parents[1]/'rmi_v93_external_20261210',read(P/'CORE_SHA256SUMS.json'))
    verify(R/'corrected',read(R/'repair/contract.json')['source'])
    lock=read(S/'FROZEN.json')
    assert lock['contract']==sha(S/'RUN_CONTRACT.json')
    evaluation=read(S/'EVALUATION_COMPLETE.json')
    assert evaluation['freeze']==sha(S/'FROZEN.json')
    totals={a:collections.Counter() for a in 'BCDE'}
    records=[]
    for q,h in lock['records'].items():
        d=S/'runs'/q; ev=S/'evaluation'/q
        assert sha(d/'terminal.json')==h
        assert sha(ev/'done.json')==evaluation['results'][q]
        verify(d,read(d/'terminal.json')['files'])
        verify(ev,read(ev/'done.json')['sha'])
        meta={a:read(d/(a+'.json')) for a in 'ABCDE'}
        def pool(a):
            with gzip.open(ev/((meta[a].get('reuse') or a)+'.csv.gz'),'rt',encoding='utf8') as f:
                return {x['expression']:x['topology'] for x in csv.DictReader(f)}
        base=pool('A')
        def pick(a):
            s=meta[a]['selected']
            assert s['expression'] in pool(a)
            return (s['selection_mdl'],s['nodes'],s['expression'])
        a_score=pick('A')
        for a in totals:
            curr=pool(a)
            b_score=pick(a)
            shared=set(base)&set(curr);removed=set(base)-set(curr);added=set(curr)-set(base)
            assert all(base[e]==curr[e] for e in shared)
            row=dict(q=q,arm=a,intersection=len(shared),union=len(set(base)|set(curr)),
                     lost=len(removed),added=len(added),lost_topology=sum(base[e]=='HIT' for e in removed),
                     new_topology=sum(curr[e]=='HIT' for e in added),baseline_winner_missing=int(a_score[2] not in curr),
                     union_prefers_A=int(a_score<b_score))
            records.append(row);totals[a].update({k:v for k,v in row.items() if isinstance(v,int)})
            totals[a]['tasks_losing_candidates']+=bool(removed)
    with (H/'OLD_POOL_REPLAY.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
    save(H/'OLD_POOL_SUMMARY.json',dict(tasks=len(lock['records']),totals=totals,
         method='Exact expression set union. For fixed per-expression MDL, the minimum of the union is the minimum of the two recorded pool minima.'))
    print(totals)
if __name__=='__main__': main()
