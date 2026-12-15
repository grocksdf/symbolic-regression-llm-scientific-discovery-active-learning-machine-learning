"""Frozen-pool, development-only single-formula evaluation matrix.

All fitted pools are supplied explicitly. Every Top-1 commitment is durably
written before truth or final responses are read. No LLM, fitting, generation,
benchmark task selection, test/OOD file discovery or resume mechanism exists.
"""
import argparse,json,os,sys
from pathlib import Path
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent/'hypothesis_mvp')).resolve()
sys.path[:0]=[str(ROOT),str(MAIN)]
import numpy as np
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import run_deficit_structural_repair as io
from scripts.formula_discovery_evaluator import EvaluationPolicy
from scripts.formula_discovery_selection import select_top1,evaluate_top1,summarize_endpoints
from scripts.run_bank_calibration_factorial import source_identity,runtime_identity
from scripts.run_regional_structural_matrix import hash_file,write

SCHEMA='frozen-pool-top1-development-matrix-v1'

def bind_file(path):
    p=io._absolute(path)
    return {'path':str(p),'sha256':hash_file(p)}

def bind_truth(value):
    if isinstance(value,str):return bind_file(value)
    if (not isinstance(value,dict) or set(value)!={'path','task','input_symbols'}
            or not isinstance(value['task'],str) or not value['task']
            or not isinstance(value['input_symbols'],list) or not value['input_symbols']
            or any(not isinstance(s,str) or not s.isidentifier() for s in value['input_symbols'])
            or len(set(value['input_symbols']))!=len(value['input_symbols'])):
        raise ValueError('explicit deferred truth metadata descriptor required')
    record=bind_file(value['path'])
    if Path(record['path']).suffix!='.parquet':raise ValueError('deferred truth source must be parquet')
    return {**record,'task':value['task'],'input_symbols':value['input_symbols'],'format':'task-filtered-parquet'}

def read_truth(record):
    if hash_file(record['path'])!=record['sha256']:raise ValueError('truth metadata changed')
    if record.get('format')=='task-filtered-parquet':
        import pyarrow.parquet as pq
        table=pq.read_table(record['path'],columns=['expression'],filters=[('name','=',record['task'])])
        if table.num_rows!=1:raise ValueError('truth task missing or duplicated')
        return {'expression':str(table.column('expression')[0].as_py()),'input_symbols':record['input_symbols']}
    return io._read_json(record['path'])

def bind_inputs(manifest):
    if (set(manifest)!={'development_only','arms','primary_compare','policy','require_ood','rows'}
            or manifest['development_only'] is not True or type(manifest['require_ood']) is not bool
            or not isinstance(manifest['arms'],list) or len(manifest['arms'])<2
            or len(set(manifest['arms']))!=len(manifest['arms'])
            or any(not isinstance(a,str) or not a for a in manifest['arms'])
            or not isinstance(manifest['primary_compare'],list) or len(manifest['primary_compare'])!=2
            or len(set(manifest['primary_compare']))!=2
            or not set(manifest['primary_compare'])<=set(manifest['arms'])
            or not isinstance(manifest['rows'],list) or not manifest['rows']):
        raise ValueError('explicit paired development matrix required')
    policy=EvaluationPolicy(**manifest['policy']);rows=[];seen=set()
    for row in manifest['rows']:
        if set(row)!={'task','seed','arm','pool','fit','selection','evaluation','generation_ids','truth_metadata'}:
            raise ValueError('unexpected row fields')
        key=(row['task'],row['seed'],row['arm'])
        if (not isinstance(row['task'],str) or not row['task'] or type(row['seed']) is not int
                or row['seed']<0 or row['arm'] not in manifest['arms'] or key in seen):
            raise ValueError('coordinate identity mismatch')
        seen.add(key)
        if set(row['evaluation'])!=({'ID','OOD'} if manifest['require_ood'] else {'ID'}):
            raise ValueError('all rows must share registered ID/OOD design')
        fit=io._bound_role(row['fit']);selection=io._bound_role(row['selection'])
        evaluation={k:io._bound_role(v) for k,v in row['evaluation'].items()}
        used=row['generation_ids'];reserved=selection['row_ids']+sum((e['row_ids'] for e in evaluation.values()),[])
        if (not isinstance(used,list) or not used or any(not isinstance(i,str) or not i for i in used)
                or len(set(used))!=len(used) or not set(fit['row_ids'])<=set(used)
                or len(set(reserved))!=len(reserved) or set(used)&set(reserved)):
            raise ValueError('generation/selection/evaluation role overlap')
        entries=[fit,selection,*evaluation.values()]
        for i,a in enumerate(entries):
            for b in entries[i+1:]:
                if a['path']==b['path'] and a.get('dataset')==b.get('dataset'):
                    if 'indices' not in a or 'indices' not in b or set(a['indices'])&set(b['indices']):
                        raise ValueError('physical source rows overlap')
        rows.append({**row,'pool':bind_file(row['pool']),'truth_metadata':bind_truth(row['truth_metadata']),
            'fit':fit,'selection':selection,'evaluation':evaluation})
    for task,seed in {(r['task'],r['seed']) for r in rows}:
        pair=[r for r in rows if (r['task'],r['seed'])==(task,seed)]
        if {r['arm'] for r in pair}!=set(manifest['arms']):raise ValueError('missing paired arm')
        if len({digest({k:r[k] for k in ('fit','selection','evaluation','truth_metadata')}) for r in pair})!=1:
            raise ValueError('arms have different fitting/selection/evaluation permissions')
    return {**manifest,'policy':asdict(policy),'rows':rows}

def prepare(manifest_path,destination):
    manifest_path=io._absolute(manifest_path);destination=io._absolute(destination)
    if destination.exists():raise FileExistsError('freeze exists')
    bound=bind_inputs(io._read_json(manifest_path))
    f={'schema':SCHEMA,'manifest':bind_file(manifest_path),**bound,
        'benchmark':source_identity(ROOT),'mainline':source_identity(MAIN),'runtime':runtime_identity(),
        'primary_definition':'topology_AND_allpoint_numeric_accuracy_not_exact_recovery',
        'bootstrap_seed':20261117,'bootstrap_resamples':10000,
        'truth_before_all_top1_frozen':False,'confirmation_access_authorized':False,
        'failure_policy':'terminal_preserve_no_partial_aggregate'}
    f['identity']=digest(f);write(destination,f);return f

def verify(f):
    if (f.get('schema')!=SCHEMA or f.get('identity')!=digest({k:v for k,v in f.items() if k!='identity'})
            or f['benchmark']!=source_identity(ROOT) or f['mainline']!=source_identity(MAIN)
            or f['runtime']!=runtime_identity() or f['confirmation_access_authorized'] is not False):
        raise ValueError('registered source/runtime identity mismatch')
    if hash_file(f['manifest']['path'])!=f['manifest']['sha256']:raise ValueError('manifest changed')
    bound=bind_inputs(io._read_json(f['manifest']['path']))
    if any(f[k]!=v for k,v in bound.items()):raise ValueError('registered inputs changed')

def aggregate(f,results):
    counts={arm:summarize_endpoints([r['result'] for r in results if r['arm']==arm]) for arm in f['arms']}
    task_bounds={};paired=[]
    for task in sorted({r['task'] for r in results}):
        task_bounds[task]={}
        for arm in f['arms']:
            a=summarize_endpoints([r['result'] for r in results if r['task']==task and r['arm']==arm])
            task_bounds[task][arm]=[a['success_rate_lower_bound'],a['success_rate_upper_bound']]
        t,c=f['primary_compare'];tl,tu=task_bounds[task][t];cl,cu=task_bounds[task][c]
        paired.append([tl-cu,tu-cl])
    lower=float(np.mean([p[0] for p in paired]));upper=float(np.mean([p[1] for p in paired]))
    point=lower if all(p[0]==p[1] for p in paired) else None
    ci=None
    if point is not None:
        rng=np.random.default_rng(f['bootstrap_seed']);a=np.array([p[0] for p in paired])
        ci=np.quantile(rng.choice(a,size=(f['bootstrap_resamples'],len(a)),replace=True).mean(axis=1),[.025,.975]).tolist()
    return {'counts':counts,'task_bounds':task_bounds,'task_mean_contrast_bounds':[lower,upper],
        'task_mean_contrast':point,'task_bootstrap_ci95':ci,'unknown_rows_dropped':False}

def execute(freeze_path,output_root):
    freeze_path=io._absolute(freeze_path);root=io._absolute(output_root)
    f=io._read_json(freeze_path);verify(f);root.mkdir(parents=True,exist_ok=False)
    (root/'FREEZE.json').write_bytes(freeze_path.read_bytes())
    commitments=[];results=[];coordinate=None;phase='selection'
    try:
        for i,row in enumerate(f['rows']):
            coordinate={k:row[k] for k in ('task','seed','arm')}
            pool=io._read_json(row['pool']['path'])
            if not isinstance(pool,dict) or set(pool)!={'components'}:raise ValueError('components-only frozen pool required')
            fit_ids,fit=io._load_role(row['fit'],DataRole.DEVELOPMENT)
            selection_ids,selection=io._load_role(row['selection'],DataRole.VALIDATION)
            commitment=select_top1(components=pool['components'],fit=fit,fit_ids=fit_ids,
                generation_ids=row['generation_ids'],selection=selection,selection_ids=selection_ids,
                evaluation_ids={k:v['row_ids'] for k,v in row['evaluation'].items()},
                policy=EvaluationPolicy(**f['policy']),require_ood=f['require_ood'])
            path=root/f'SELECTION_{i:03d}.json';write(path,commitment)
            commitments.append({'coordinate':coordinate,'identity':commitment['identity'],
                'path':str(path),'sha256':hash_file(path)})
        write(root/'ALL_TOP1_FROZEN.json',{'commitments':commitments,'registered_rows':len(f['rows'])})
        phase='evaluation'
        for i,(row,c) in enumerate(zip(f['rows'],commitments)):
            coordinate=c['coordinate']
            if not (root/'ALL_TOP1_FROZEN.json').exists() or hash_file(c['path'])!=c['sha256']:
                raise ValueError('global selection barrier/commitment mismatch')
            if hash_file(row['truth_metadata']['path'])!=row['truth_metadata']['sha256']:raise ValueError('truth metadata changed')
            truth=read_truth(row['truth_metadata'])
            if (set(truth)-{'expression','input_symbols','parameter_bindings'}
                    or not {'expression','input_symbols'}<=set(truth)):
                raise ValueError('registered evaluator-only truth metadata required')
            def reader(split):return io._load_role(row['evaluation'][split],DataRole.VALIDATION)
            result=evaluate_top1(io._read_json(c['path']),frozen_selection_identity=c['identity'],
                truth=truth['expression'],input_symbols=tuple(truth['input_symbols']),
                parameter_bindings=truth.get('parameter_bindings'),read_evaluation=reader)
            record={**coordinate,'result':result};write(root/f'EVALUATION_{i:03d}.json',record);results.append(record)
        result={'schema':SCHEMA,'protocol_complete':True,'registered_rows':len(f['rows']),
            'results':results,'analysis':aggregate(f,results),'provider_calls':0,'predictive_refits':0,
            'confirmation_accessed':False,'efficacy_demonstrated':False,'exact_recovery_claimed':False}
        write(root/'RESULT.json',result);return result
    except Exception as error:
        write(root/'FAILURE.json',{'phase':phase,'coordinate':coordinate,'error_type':type(error).__name__,
            'selected_rows':len(commitments),'evaluated_rows':len(results),'protocol_complete':False,
            'aggregate_primary':None,'retry_authorized':False})
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',type=Path)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--output-root',type=Path);a=p.parse_args()
    if a.prepare:
        if a.output_root:p.error('prepare takes no output-root')
        r=prepare(a.prepare,a.freeze);print(json.dumps({'freeze':str(a.freeze),'identity':r['identity']}))
    else:
        if not a.output_root:p.error('output-root required')
        r=execute(a.freeze,a.output_root);print(json.dumps(r['analysis'],indent=2))
if __name__=='__main__':main()
