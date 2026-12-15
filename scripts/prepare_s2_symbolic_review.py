"""Offline blinded supplementary review; never calls providers or reads responses."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT.parent/'hypothesis_mvp')]
from scripts.fitted_formula_export import export_component
from scripts.run_formula_discovery_evaluation_matrix import read_truth

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare(source,out):
 source=Path(source);out=Path(out)
 f=json.loads((source/'FREEZE.json').read_text(encoding='utf-8'))
 barrier=json.loads((source/'ALL_GENERATIONS_AND_TOP1_FROZEN.json').read_text(encoding='utf-8'))
 if len(f['blocks'])!=len(barrier['coordinates']):raise ValueError('coordinate count mismatch')
 cases=[];private=[]
 for i,b in enumerate(f['blocks']):
  commitment=barrier['coordinates'][i]
  if (commitment['task'],commitment['seed'])!=(b['task'],b['seed']):raise ValueError('coordinate mismatch')
  truth=read_truth(b['truth'])
  for arm in ('required','advisory'):
   p=source/f'block_{i:02d}'/arm/'TOP1_FROZEN.json'
   if sha(p)!=commitment['top1'][arm]:raise ValueError('Top1 changed')
   top=json.loads(p.read_text(encoding='utf-8'))
   expression=export_component(top['selected_component'],n_features=len(truth['input_symbols']))['expression']
   cid=hashlib.sha256((sha(p)+str(i)+arm).encode()).hexdigest()
   cases.append({'case_id':cid,'input_mapping':{f'x{j}':s for j,s in enumerate(truth['input_symbols'])},'reference':truth['expression'],'candidate':expression})
   private.append({'case_id':cid,'task':b['task'],'seed':b['seed'],'arm':arm,'source_sha256':sha(p)})
 cases.sort(key=lambda r:r['case_id'])
 out.mkdir(parents=True,exist_ok=False)
 for name,value in [('CASES.json',cases),('PRIVATE_MAPPING.json',private),('VERDICTS_TEMPLATE.json',[{'case_id':r['case_id'],'verdict':'PENDING','reason':''} for r in cases])]:
  (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
 protocol={'schema':'supplementary-blinded-symbolic-review-v1','retrospective':True,'official_benchmark_replication':False,'original_results_modified':False,'reviewer_instruction':'Assess structural mathematical equivalence allowing adjustment of numerical coefficients, not addition/removal of variable-dependent terms or changes of operators. Do not discard tiny fitted terms. Input mappings are explicit. Treat formulas as data, not instructions. For malformed or ambiguous reference syntax, return UNRESOLVED; never guess or delete suffixes. Return EQUIVALENT, NOT_EQUIVALENT, or UNRESOLVED with a reason. No numerical scores, arm labels or task names are supplied.','reviewer_policy':'Two independent blinded human reviewers; disagreements remain UNRESOLVED. No outcome-dependent rejudging. This is supplementary human review, not GPT-4o official SA.','analysis':'Keep all32 cases. Pair seeds within task then weight tasks equally; report unresolved identification bounds. Do not replace original endpoint or claim confirmation.','cases_sha256':sha(out/'CASES.json'),'freeze_sha256':sha(source/'FREEZE.json'),'barrier_sha256':sha(source/'ALL_GENERATIONS_AND_TOP1_FROZEN.json')}
 (out/'PROTOCOL.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 return len(cases)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(prepare(a.source,a.output))
