"""Training-only paired pool materialization, followed by separately frozen evaluation.

Retrospective development only. No provider or truth reader is called here.
"""
import argparse
import ast
import json
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), os.environ.get('HYPOTHESIS_MVP_ROOT', str(ROOT.parent/'hypothesis_mvp'))]
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import decode_fixed_formula_term
from scripts import run_deficit_structural_repair as io
from scripts.run_formula_discovery_evaluation_matrix import bind_inputs
from scripts.train_only_inner_fit import InnerFitPolicy, fit_inner_parameters


def literal_policy(expression):
    tree = ast.parse(expression, mode='eval')
    forbidden = {id(n) for p in ast.walk(tree) if isinstance(p, ast.BinOp) and isinstance(p.op, ast.Pow) for n in ast.walk(p.right)}
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) in (int, float)]
    # Syntax-only policy: no task responses, no recovery truth, no fitted gains.
    indices = tuple(i for i,n in enumerate(nodes) if id(n) not in forbidden and type(n.value) is float and n.value != 0)
    if not indices or len(indices)>8:
        return None
    return InnerFitPolicy(indices, tuple(float(nodes[i].value)/10 for i in indices),
                          tuple(float(nodes[i].value)*10 for i in indices), 100)


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args()
    manifest=json.loads(a.manifest.read_text(encoding='utf-8-sig'))
    bound=bind_inputs(manifest)  # Existing physical-role and file-identity checks.
    root=a.output_root
    root.mkdir(parents=True,exist_ok=False)
    def save(name,value):
        (root/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
    save('PLAN.json',{'bound_inputs':bound,'policy':'nonzero_float_literals_except_powers_max8_bounds_0.1x_to_10x_100_designs_one_start',
                     'failure_policy':'retain_original_component_and_record_failure','retrospective_development':True,
                     'source_hashes':{str(v):__import__('hashlib').sha256(v.read_bytes()).hexdigest() for v in [Path(__file__),ROOT/'scripts/train_only_inner_fit.py']}})
    rows=[];audits=[]
    for number,row in enumerate(bound['rows']):
        if row['arm']!='evidence_tracking':continue
        _,fit=io._load_role(row['fit'],DataRole.DEVELOPMENT)
        source=json.loads(Path(row['pool']['path']).read_text(encoding='utf-8-sig'))['components']
        optimized=dict(source)
        for identity,component in source.items():
            expression='+'.join('1' if t=='intercept' else '('+decode_fixed_formula_term(t,fit.X.shape[1])+')' for t in component['support'])
            policy=literal_policy(expression)
            result={'status':'not_eligible'} if policy is None else fit_inner_parameters(expression,fit.X,fit.y,policy=policy)
            audits.append({'row':number,'component':identity,'result':result})
            if result['status']=='success':optimized[digest(result['component'])]=result['component']
        for arm,pool in [('fixed_inner',source),('train_fitted_expansion',optimized)]:
            path=root/f'pool_{number}_{arm}.json';save(path.name,{'components':pool})
            original=next(v for v in manifest['rows'] if v['task']==row['task'] and v['seed']==row['seed'] and v['arm']=='evidence_tracking')
            rows.append({**original,'arm':arm,'pool':str(path.resolve())})
    save('FIT_AUDIT.json',audits)
    save('EVALUATION_MANIFEST.json',{**manifest,'arms':['fixed_inner','train_fitted_expansion'],
         'primary_compare':['train_fitted_expansion','fixed_inner'],'rows':rows})
    save('GENERATION_FROZEN.json',{'pool_generation_complete':True,'rows':len(rows),'truth_opened':False,'reporting_opened':False})
    print('Training pools frozen. Evaluation requires a separate prepare/execute step.')

if __name__=='__main__':main()
