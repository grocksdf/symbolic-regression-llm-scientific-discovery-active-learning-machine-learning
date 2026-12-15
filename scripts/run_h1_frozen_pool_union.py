"""Compare frozen H1 and LLM coverage inventories, without recomputing distance."""
import argparse,json
from pathlib import Path
from scripts.run_r2_structural_analysis import file_hash,write

ROOT=Path(__file__).resolve().parents[2]
FILES=[ROOT/'outputs/h1_structural_utility_audit_20261202/RESULT.json',
       ROOT/'outputs/h1_llm_archive_coverage_20261202/RESULT.json']
def main(output):
    old,llm=(json.loads(p.read_bytes()) for p in FILES)
    rows=[]
    for a,b in zip(old['rows'],llm['rows'],strict=True):
        if (a['task'],a['seed'])!=(b['task'],b['seed']):raise ValueError('Coordinates differ')
        primary=[e for e in b['events'] if e['slot_role']=='primary' and e['candidate'] is not None]
        known_hit=any(e['raw_structure_assessment']['topology_match'] is True for e in primary)
        unknown=any(e['raw_structure_assessment']['topology_match'] is None for e in primary)
        low,high=a['topology_pool_bounds']
        rows.append({'task':a['task'],'seed':a['seed'],'baseline_bounds':[low,high],
          'with_llm_raw_primary_bounds':[int(bool(low or known_hit)),int(bool(high or known_hit or unknown))],
          'llm_primary_topology_hit':known_hit,'new_verified_vs_known_baseline':known_hit and low==0,
          'new_proven_missing_baseline':known_hit and high==0})
    summary={'coordinates':len(rows),'raw_primary_LLM_hit_coordinates':sum(r['llm_primary_topology_hit'] for r in rows),
      'new_vs_proven_missing_baseline':sum(r['new_proven_missing_baseline'] for r in rows)}
    for key in ('baseline_bounds','with_llm_raw_primary_bounds'):
        summary[key]=[sum(r[key][i] for r in rows) for i in (0,1)]
    output.mkdir(exist_ok=False)
    write(output/'RESULT.json',{'summary':summary,'rows':rows,'inputs':{str(p):file_hash(p) for p in FILES},
         'fit_support_and_numeric_recovery_not_reassessed':True,'distance_recomputed':False,'api_calls':0})
    print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True)
    main(p.parse_args().output_root)
