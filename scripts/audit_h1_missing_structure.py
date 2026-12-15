"""Post-hoc missing-pool mechanism audit. No generation or response reads."""
import ast
from collections import Counter
import json
from pathlib import Path

import pyarrow.parquet as pq
import sympy as sp

from hypothesis_mvp.discovery.formula_recovery import _parse
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.run_r2_structural_analysis import file_hash,write

ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/'outputs/h1_structure_utility_run_20261202/RESULT.json'
TRUTH=ROOT/'llm-srbench-data/data/lsr_transform-00000-of-00001.parquet'
RUN=ROOT/'outputs/r2_five_arm_run0007_20261130'


def signature(expression):
    functions=sorted({str(x.func) for x in sp.preorder_traversal(expression) if isinstance(x,sp.Function)})
    powers=[]
    for x in sp.preorder_traversal(expression):
        if isinstance(x,sp.Pow) and x.exp.is_Rational:
            powers.append(str(x.exp))
    return {'functions':functions,'rational_powers':sorted(set(powers)),
            'inputs':sorted(str(s) for s in expression.free_symbols if str(s).startswith('x'))}


def main(output):
    r=json.loads(RESULT.read_bytes())
    rows=[]
    stamps=json.loads((RUN/'ALL_DECISIONS_FROZEN.json').read_bytes())['decisions']
    for i,row in enumerate(r['rows']):
        if row['missing_topology_label'] is not True:
            continue
        p=RUN/f'DECISION_{i:03d}.json'
        record={'task':row['task'],'seed':row['seed'],'candidate_states':row['candidate_states'],
                'unique_fitted_supports':row['unique_fitted_supports']}
        truth=pq.read_table(TRUTH,columns=['symbols','expression'],
                          filters=[('name','=',row['task'].split('/')[1])]).to_pylist()
        if len(truth)!=1:raise ValueError('Reference metadata ambiguous')
        t=truth[0]
        expression,parameters=_parse(t['expression'],tuple(t['symbols'][1:]),truth=True,max_ast_nodes=512)
        record['reference_signature']=signature(expression)
        record['unbound_parameters']=parameters
        try:
            if parameters:raise ValueError('Unbound reference parameters; compiler test indeterminate')
            support=compile_fixed_formula_support(str(expression),len(t['symbols'])-1)
            record['compiler_syntax_status']='accepted'
            record['reference_support_terms']=len(support)
        except (ValueError,SyntaxError,TypeError) as error:
            record['compiler_syntax_status']='unresolved_or_rejected'
            record['compiler_reason']=str(error)
        record['export_surface_functions_outside']=sorted(
            set(record['reference_signature']['functions'])-{'sin','cos','tanh','exp','log','Abs'})
        record['feature_presence']={}
        for func in record['reference_signature']['functions']:
            hits=0
            for c in row['candidates']:
                try:
                    tree,_=_parse(c['expression'],tuple(t['symbols'][1:]),truth=False,max_ast_nodes=512)
                    hits += func in signature(tree)['functions']
                except (ValueError,SyntaxError):
                    pass
            record['feature_presence'][func]=hits
        if p.name in stamps:
            if file_hash(p)!=stamps[p.name]:raise ValueError('Frozen direct candidate changed')
            d=json.loads(p.read_bytes())['D']
            record['direct_generation_status']=d['status']
            record['direct_export_rejections']=[{'rank':x.get('upstream_rank'),'reason':x.get('error'),
                'raw_tree_saved':bool(x.get('raw_tree'))} for x in d.get('raw',[]) if not x.get('expression')]
            record['direct_fit_rejections']=[{'rank':x.get('rank'),'reason':x.get('reason'),
                'status':x.get('status')} for x in d.get('candidates',[]) if x.get('status')!='scored']
        record['causal_conclusion']='No verified topology after adaptation. Exact search expressibility and loss of a correct raw tree remain unproven.'
        rows.append(record)
    if len(rows)!=38:raise ValueError('Expected all 38 frozen definite gaps')
    summary={'coordinates':len(rows),'tasks':len({r['task'] for r in rows}),
             'compiler_syntax':dict(Counter(r['compiler_syntax_status'] for r in rows)),
             'export_surface_mismatch_coordinates':sum(bool(r['export_surface_functions_outside']) for r in rows),
             'reference_functions':dict(Counter(f for r in rows for f in r['reference_signature']['functions'])),
             'search_language_fully_proved':False,'api_calls':0,'response_arrays_read':False,
             'generation_authorized':False}
    output.mkdir(exist_ok=False)
    write(output/'RESULT.json',{'summary':summary,'rows':rows,
                               'input_sha256':file_hash(RESULT),'truth_sha256':file_hash(TRUTH)})
    print(summary,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True)
    main(p.parse_args().output_root)
