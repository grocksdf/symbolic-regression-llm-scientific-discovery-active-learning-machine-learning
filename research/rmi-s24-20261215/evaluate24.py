"""Only usable after all 240 generation/selection terminals have frozen."""
from run24 import *
import csv
from collections import Counter
E=H/'evaluation'
ARMS=('A',*search.ARMS)

def evaluate(q,job,terminal):
    d=H/'runs'/q
    assert sha(d/'DONE.json')==terminal
    record=read(d/'DONE.json')
    verify(d,record['outputs'])
    dest=E/(q+'.json')
    if dest.exists(): return read(dest)
    sys.path.insert(0,str(S))
    from score import assess, audit, PR
    item=read(PR/'INPUT_LOCK.json')['inputs'][q]
    assert item['freeze']==read(S/'RUN_CONTRACT.json')['historical_freeze']
    ref=audit.reference(item)
    g=load_gz(d/'GENERATION.json.gz')
    s=read(d/'SELECTION.json')
    rms=read(S/'runs'/q/'A.json')['rms']
    with gzip.open(S/'evaluation'/q/'A.csv.gz','rt',encoding='utf8') as f:
        cache={r['expression']:(r['topology'],r['canonical_exact']=='1',r['reason']) for r in csv.DictReader(f)}
    assert cache
    a_state=read(S/'evaluation'/q/'done.json')['rows'][0]['pool']
    assert len(cache)==s['A']['base_count']
    base=set(cache)
    shared_cpu=min(g[a]['elapsed'].get('cpu_seconds',0) for a in search.ARMS)
    rows={};assessment={}
    for a in ARMS:
        hits=[];unknown=0;common_cpu_hits=0
        for c in (g[a]['candidates'] if a!='A' else []):
            expr=c['expression']
            if expr in base:
                continue
            if expr not in cache:
                cache[expr]=assess(ref,f'({rms:.17g})*({expr})')
            st,exact,reason=cache[expr]
            assessment[expr]=dict(status=st,exact=exact,reason=reason)
            if st=='HIT':
                hits.append(c)
                common_cpu_hits+=int(c['elapsed']['cpu_seconds']<=shared_cpu)
            unknown+=st=='UNKNOWN'
        top=s[a]['top']
        st,exact,_=cache[top['expression']]
        rows[a]=dict(status=s[a]['status'],pool='HIT' if hits else (
                     'UNKNOWN' if unknown and a_state!='HIT' else a_state),
                     top=st,top_exact=exact,added_hit=bool(hits) and a_state!='HIT',
                     added_hit_resolved=bool(hits) and a_state=='NO_HIT',
                     hits=len(hits),common_cpu_hit=bool(common_cpu_hits) and a_state!='HIT',
                     first_hit_cpu=min((i['elapsed']['cpu_seconds'] for i in hits),default=None),
                     selection_mse=top['selection_mse'],nodes=top['nodes'],
                     added_unknown=unknown,base_count=s[a]['base_count'],new_count=s[a].get('new_count',0),
                     cost=g.get(a,{}).get('cost',{}),elapsed=g.get(a,{}).get('elapsed',{}))
    v=dict(q=q,task=item['task'],family=item['family'],terminal=terminal,rows=rows,
           key=str(item['task']).split('/')[-1].split('_')[0] if item['family']=='lsr_transform' else item['task'],
           assessment=assessment)
    save(dest,v)
    return v

def summarize(results):
    summaries={};pair={}
    for arm in ARMS:
        rr=[v['rows'][arm] for v in results]
        summaries[arm]=dict(top=Counter(r['top'] for r in rr),pool=Counter(r['pool'] for r in rr),
             status=Counter(r['status'] for r in rr),top_exact=sum(r['top_exact'] for r in rr),
             added_hit=sum(r['added_hit'] for r in rr),added_hit_resolved=sum(r['added_hit_resolved'] for r in rr),
             common_cpu_hit=sum(r['common_cpu_hit'] for r in rr),
             new_count=sum(r['new_count'] for r in rr),
             mean_selection_mse=float(np.mean([r['selection_mse'] for r in rr])),
             incremental_cpu=sum(r['elapsed'].get('cpu_seconds',0) for r in rr),
             counts=dict(Counter({k:sum(r['cost'].get(k,0) for r in rr) for k in set().union(*(r['cost'] for r in rr))})))
    for a,b in [('G1','G0'),('G2','G1'),('G3','G2'),('G3','G4')]:
        groups=defaultdict(list);family=defaultdict(list)
        transitions=Counter()
        for v in results:
            x,y=(v['rows'][arm]['added_hit'] for arm in (a,b))
            delta=int(x)-int(y)
            groups[v['key']].append(delta)
            family[v['family']].append(delta)
            transitions[str(delta)]+=1
        agg=np.array([(sum(x),len(x)) for x in groups.values()])
        samples=np.random.default_rng(2601).integers(len(agg),size=(10000,len(agg)))
        draws=agg[samples].sum(axis=1)
        pair[a+'-'+b]=dict(mean=float(agg[:,0].sum()/len(results)),transitions=transitions,
                           ci95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),
                           family={k:dict(n=len(v),mean=float(np.mean(v))) for k,v in family.items()})
    return dict(tasks=len(results),summary=summaries,contrasts=pair,
                interpretation='Historical development. Intervals are grouped descriptive bootstrap. S2 independent 0/8 NOT_RUN.')

def main():
    c=prepared();fr=read(H/'FULL_FROZEN.json')
    assert fr['contract']==sha(LOCK) and set(fr['terminals'])==set(c['jobs']) and len(c['jobs'])==240
    for q,h in fr['terminals'].items():
        d=H/'runs'/q
        assert sha(d/'DONE.json')==h
        verify(d,read(d/'DONE.json')['outputs'])
    E.mkdir(exist_ok=True)
    results=[]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        fs=[ex.submit(evaluate,q,c['jobs'][q],h) for q,h in fr['terminals'].items()]
        for n,f in enumerate(as_completed(fs),1):
            r=f.result()
            assert r['terminal']==fr['terminals'][r['q']]
            results.append(r)
            print(n,r['q'],flush=True)
    results.sort(key=lambda r:r['q'])
    save(H/'RESULTS.json',summarize(results))

if __name__=='__main__': main()
