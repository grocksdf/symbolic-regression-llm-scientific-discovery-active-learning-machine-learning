"""Post-freeze structural assessment of repaired exports, no model search."""
from pathlib import Path
from collections import Counter
import json,hashlib
import pyarrow.parquet as pq
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.run_r2_structural_analysis import write,file_hash
from scripts.run_r2_run0007_matrix import read
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import decode_fixed_formula_term
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/e2e_export_replay_20261202'
TRUTH=ROOT/'llm-srbench-data/data/lsr_transform-00000-of-00001.parquet'

def main():
    result=read(RUN/'RESULT.json')
    barrier=RUN/'ALL_DECISIONS_FROZEN.json'
    if file_hash(barrier)!=result['decision_barrier_sha256']:raise ValueError('Barrier differs')
    rows=[];winners=[]
    for row in result['rows']:
        if 'decisions' not in row:continue
        if file_hash(row['decisions'])!=row['sha256']:raise ValueError('Decision changed')
        d=read(row['decisions']); repaired=d['repaired']
        raw=[x for x in repaired.get('raw',[]) if x.get('recovery')=='verified_tan_lowering']
        if not raw:continue
        ref=pq.read_table(TRUTH,columns=['symbols','expression'],filters=[('name','=',row['task'].split('/')[1])]).to_pylist()
        if len(ref)!=1:raise ValueError('Reference identity ambiguous')
        ref=ref[0];names=tuple(ref['symbols'][1:])
        for c in raw:
            rows.append({'task':row['task'],'seed':row['seed'],'rank':c.get('upstream_rank'),
                         'raw_assessment':assess_symbolic(c['expression'],ref['expression'],names)})
        a,z=d['legacy'].get('winner'),repaired.get('winner')
        if a and z and a['expression']!=z['expression']:
            expr='+'.join(f'({float(v)!r})*({"1" if t=="intercept" else decode_fixed_formula_term(t,len(names))})'
                          for t,v in zip(z['support'],z['coefficients'],strict=True))
            winners.append({'task':row['task'],'seed':row['seed'],
                 'raw_assessment':assess_symbolic(z['expression'],ref['expression'],names),
                 'fitted_assessment':assess_symbolic(expr,ref['expression'],names)})
    report={'recovered_count':len(rows),'raw_topology':dict(Counter(str(r['raw_assessment']['topology_match']) for r in rows)),
            'raw_proven_exact':sum(r['raw_assessment']['canonical_exact'] is True for r in rows),
            'changed_winners':winners,'recovered':rows,'reference_sha256':file_hash(TRUTH),
            'result_sha256':file_hash(RUN/'RESULT.json'),'api_calls':0,'new_generation':False,
            'reference_timing':'post-completed-frozen-replay'}
    write(RUN/'POSTHOC_STRUCTURE_AUDIT.json',report)
    print({k:v for k,v in report.items() if k not in ('changed_winners','recovered')})
    print('winner fitted topology',[r['fitted_assessment']['topology_match'] for r in winners])
if __name__=='__main__':main()
