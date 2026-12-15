"""Join archival LLM lineage and assess raw topology without reopening responses."""
from collections import Counter
from pathlib import Path
import json
import pyarrow.parquet as pq
from scripts.run_r2_structural_analysis import file_hash,write
from scripts.formula_discovery_evaluator import assess_symbolic

ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_bytes())

def main():
    source=ROOT/'outputs/paper_core_static_r2_overlap_20261130.json'
    output=ROOT/'outputs/h1_llm_archive_coverage_20261202'
    output.mkdir(exist_ok=False)
    inventory=[]
    for block in read(source)['rows']:
        folder=Path(block['static_source'])
        events=[]
        for path in sorted(folder.glob('*/cycle_*/EXECUTION_FROZEN.json')):
            for e in read(path)['events']:
                c=e.get('candidate')
                events.append({'arm':path.parts[-3],'cycle':path.parts[-2],
                  'plan_id':e['plan_id'],'slot_role':e['slot_role'],'status':e['status'],
                  'candidate':c,'artifact':str(path),'sha256':file_hash(path),
                  'eligible_for_bank':e.get('eligible_for_bank')})
        inventory.append({'task':block['task'],'seed':block['seed'],'events':events})
    frozen=output/'LLM_INVENTORY_FROZEN.json'
    write(frozen,inventory)
    truth=ROOT/'llm-srbench-data/data/lsr_transform-00000-of-00001.parquet'
    results=[]
    for block in inventory:
        key=block['task'].split('/')[1]
        ref=pq.read_table(truth,columns=['symbols','expression'],filters=[('name','=',key)]).to_pylist()
        if len(ref)!=1:raise ValueError('Reference metadata missing')
        r=ref[0]; events=[]
        for e in block['events']:
            c=e['candidate']
            assessment=assess_symbolic(c['expression'],r['expression'],tuple(r['symbols'][1:])) if c else None
            events.append({**e,'raw_structure_assessment':assessment})
        results.append({**block,'events':events})
    flat=[e for b in results for e in b['events']]
    summary={'coordinates':len(results),'events':len(flat),
      'materialized':sum(e['candidate'] is not None for e in flat),
      'primary_materialized':sum(e['slot_role']=='primary' and e['candidate'] is not None for e in flat),
      'topology_hits':sum(e['raw_structure_assessment'] is not None and e['raw_structure_assessment']['topology_match'] is True for e in flat),
      'topology_unknown':sum(e['raw_structure_assessment'] is not None and e['raw_structure_assessment']['topology_match'] is None for e in flat),
      'statuses':dict(Counter(e['status'] for e in flat))}
    write(output/'RESULT.json',{'summary':summary,'rows':results,'inventory_sha256':file_hash(frozen),
        'truth_sha256':file_hash(truth),'response_arrays_opened':False,'api_calls':0,
        'scope':'raw proposals; mixture deployment is not a single Top1 formula'})
    print(summary)
if __name__=='__main__':main()
