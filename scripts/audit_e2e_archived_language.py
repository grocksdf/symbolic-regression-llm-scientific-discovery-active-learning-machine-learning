"""Inspect every saved direct-E2E tree without reading observation arrays."""
import argparse,ast
from collections import Counter
from pathlib import Path

from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.e2e_archived_tree import archived_tree
from scripts.r2_e2e_worker import export_tree
from scripts.run_r2_structural_analysis import file_hash,write
from scripts.run_r2_run0007_matrix import read

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'outputs/r2_five_arm_run0007_20261130'
SOURCE=ROOT/'registrations/r2_five_arm_run0007_20261130/MATRIX_FREEZE.json'


def main(output):
    source=read(SOURCE)
    barrier=read(RUN/'ALL_DECISIONS_FROZEN.json')
    if file_hash(SOURCE)!=barrier['freeze_sha256']:raise ValueError('Source changed')
    rows=[]
    for i,b in enumerate(source['blocks']):
        p=RUN/f'DECISION_{i:03d}.json'
        if p.name not in barrier['decisions']:
            rows.append({'task':b['task'],'seed':b['seed'],'status':'no_frozen_decision'})
            continue
        if file_hash(p)!=barrier['decisions'][p.name]:raise ValueError('Tree source changed')
        d=read(p)['D']
        for j,c in enumerate(d.get('raw',[])):
            row={'task':b['task'],'seed':b['seed'],'rank':j,'source':str(p),
                 'source_sha256':barrier['decisions'][p.name],'original_error':c.get('error')}
            rows.append(row)
            if c.get('expression'):
                row['status']='historically_exported'
                continue
            if not c.get('raw_tree') or c.get('feature_map') is None:
                row['status']='missing_raw_tree_or_mapping'
                continue
            fmap=c['feature_map']
            try:
                if (len(fmap)!=len(set(fmap)) or any(type(v) is not int or not 0<=v<b['shape'][1]-1 for v in fmap)):
                    raise ValueError('Invalid frozen feature map')
                tree=archived_tree(c['raw_tree'],use_abs=c.get('export_semantics',{}).get('use_abs'))
                expression=export_tree(tree,b['shape'][1]-1,fmap)
                compile_fixed_formula_support(expression,b['shape'][1]-1)
                row.update(status='syntax_adaptable_requires_prediction_verification',
                           expression=expression,ast_nodes=len(list(ast.walk(ast.parse(expression,mode='eval')))))
            except (ValueError,SyntaxError,TypeError,OverflowError,RecursionError) as error:
                row.update(status='unadaptable_or_unknown',reason=str(error))
    output.mkdir(exist_ok=False)
    summary={'records':len(rows),'statuses':dict(Counter(r['status'] for r in rows)),
             'reasons':dict(Counter(r['reason'] for r in rows if 'reason' in r)),
             'responses_opened':False,'new_generation':False,'api_calls':0,
             'eligible_for_effect_replay':False,
             'next_requirement':'all retained syntax candidates need original-tree prediction comparison and domain checks under a new uniform replay contract'}
    write(output/'RESULT.json',{'summary':summary,'rows':rows})
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True)
    main(p.parse_args().output_root)
