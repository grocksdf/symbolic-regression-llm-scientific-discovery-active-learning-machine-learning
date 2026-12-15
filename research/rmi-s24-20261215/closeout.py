"""Verify upstream proof artifacts and summarize the fit-only common skeleton diagnostic."""
from audit24 import *
import itertools, math
from statistics import median

def reciprocal():
    original=H.parents[1]/'rmi_v93_external_20261210'
    contract=read(R/'repair/contract.json')
    verify(R/'corrected',contract['source'])
    changed=[p for p,v in contract['source'].items() if sha(original/p)!=v]
    assert changed==['budget_induction.py']
    hashes={}
    counts={}
    for arm in ('original','repair'):
        c=R/arm/'contract.json'
        f=R/arm/'freeze.json'
        lock=read(f)
        assert lock['contract']==sha(c)
        assert read(c)['requests']==contract['requests']
        assert set(lock['records'])==set(contract['requests'])
        for q,entry in lock['records'].items():
            verify(R/arm/q,entry['files'])
        hashes[arm]=dict(contract=sha(c),freeze=sha(f))
        counts[arm]=dict(collections.Counter(t['status'] for t in lock['records'].values()))
    p=R/'interaction/interaction.csv'
    mixed=collections.Counter()
    with p.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):mixed[row['stage']]+=1
    return dict(changed=changed,hashes=hashes,counts=counts,mixed_partial=mixed,
                scope='Checked original/repaired terminal and source identities. Mixed-partial witness table recorded, not analytically rerun.')

def agreement():
    full=read(H/'FULL_FROZEN.json')
    pairs=[];out=collections.Counter(); costs=collections.Counter()
    for q,h in full['terminals'].items():
        root=H/'runs'/q
        assert sha(root/'DONE.json')==h
        term=read(root/'DONE.json')
        verify(root,term['outputs'])
        with gzip.open(root/'GENERATION.json.gz','rt',encoding='utf8') as f:g=json.load(f)
        for arm,ledger in g.items():
            for failure in ('NOT_PROVEN','CAP','FIT_REJECT','PROBE_REJECT','EXPORT_MISMATCH'):
                costs[arm+'_'+failure]+=ledger['cost'].get(failure,0)
        a={v['template']:v['cv_sse'] for v in g['G1']['skeletons']}
        b={v['template']:v['cv_sse'] for v in g['G2']['skeletons']}
        for t in sorted(set(a)&set(b)):
            if 'p' not in t.split('(')[-1] and not __import__('re').search(r'\bp\b',t):
                continue
            diff=b[t]-a[t]
            out['paired']+=1
            code='better' if diff < -1e-10 else 'worse' if diff > 1e-10 else 'tied'
            out[code]+=1
            pairs.append(dict(q=q,template=t,G1=a[t],G2=b[t],delta=diff,status=code))
        chosen=lambda arm:{(r['depth'],r['child']) for r in g[arm]['trials'] if r.get('chosen')}
        out['G3_differs_G2']+=chosen('G3')!=chosen('G2')
        out['G3_differs_G4']+=chosen('G3')!=chosen('G4')
        out['G4_moved']+=g['G4']['cost'].get('PLACEBO_MOVED',0)
    with (H/'SHARED_SKELETON.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,['q','template','G1','G2','delta','status']);w.writeheader();w.writerows(pairs)
    return dict(stat=out,costs=costs,median_delta=median(r['delta'] for r in pairs))

if __name__=='__main__':
    save(H/'PROOF_REVIEW.json',reciprocal())
    save(H/'MECHANISM_RESULTS.json',agreement())
