"""Read-only H1 on frozen Run 0007 candidates and historical diagnosis rows."""
import argparse
from collections import Counter
from pathlib import Path

import h5py
import pyarrow.parquet as pq
from hypothesis_mvp.discovery.structural_identifiability import (
    Candidate, H1Input, H1Policy, analyze, freeze_candidate_identity, pcpi_reference_view,
)
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.run_r2_run0007_matrix import load, read, file_hash, write

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'outputs/r2_five_arm_run0007_20261130'
R2 = ROOT/'outputs/r2_run0007_predictive_20261126'
TRUTH = ROOT/'llm-srbench-data/data/lsr_transform-00000-of-00001.parquet'
POLICY = H1Policy(1, None, 'No independently verified observation noise in Run 0007')


def main(output):
    contract = read(read(RUN/'RESEARCH_SUPERVISOR_RECEIPT.json')['contract'])
    freeze = read(contract['freeze'])
    decision_barrier = read(RUN/'ALL_DECISIONS_FROZEN.json')
    if (file_hash(contract['freeze']) != decision_barrier['freeze_sha256']
            or file_hash(RUN/'ALL_DECISIONS_FROZEN.json') != read(RUN/'RESULT.json')['decisions_sha256']):
        raise ValueError('Historical commitment differs')
    source = read(freeze['source'])
    for file in (source['hdf5'], str(R2/'CALIBRATION_FROZEN.json')):
        if file_hash(file)!=freeze['inputs'][file]:
            raise ValueError('Historical source changed')
    output.mkdir(exist_ok=False)
    pool, stamps = [], read(R2/'CALIBRATION_FROZEN.json')
    for i,(b,stamp) in enumerate(zip(freeze['blocks'],stamps,strict=True)):
        path = RUN/f'DECISION_{i:03d}.json'
        r2path = R2/stamp['path']
        if file_hash(b['bank_path'])!=b['bank_sha256'] or file_hash(r2path)!=stamp['sha256']:
            raise ValueError('Candidate provenance differs')
        imported = []
        for j,row in enumerate(read(b['bank_path'])['shared']['E0_rows']):
            imported.append(dict(candidate_id=f'E0:{j}', expression=row['expression'],
                                 source=row['source'], origin='initial_engine', state='eligible', artifact=b['bank_path']))
        if path.name in decision_barrier['decisions']:
            if file_hash(path)!=decision_barrier['decisions'][path.name]:
                raise ValueError('Direct E2E decision changed')
            direct = read(path)['D']
            for j,row in enumerate(direct.get('raw',[])):
                expr = row.get('expression')
                imported.append(dict(candidate_id=f'D:{j}',expression=expr,source='direct_e2e',
                                     origin='direct_search',state='eligible' if expr else 'export_rejected',
                                     artifact=str(path), reason=row.get('error')))
        else:
            direct = {'status':'unavailable'}
        residual = read(r2path)
        for j,row in enumerate(residual.get('raw',[])):
            imported.append(dict(candidate_id=f'R2:{j}',expression=row.get('expression'),source='r2_e2e_residual',
                                 origin='bank_residual',state='bank_dependent_offset' if row.get('expression')
                                 else 'export_rejected',artifact=str(r2path),
                                 reason='Raw residual component is not the full Bank mean plus correction'
                                 if row.get('expression') else row.get('error')))
        pool.append({'task':b['task'],'seed':b['seed'],'inventory':imported,
                     'direct_status':direct['status'],'r2_status':residual['status']})
    inventory = output/'CANDIDATES_FROZEN.json'
    write(inventory,pool)
    reports=[]
    with h5py.File(source['hdf5'],'r') as handle:
        for b, record in zip(freeze['blocks'],pool,strict=True):
            row = {k:record[k] for k in ('task','seed')}
            reports.append(row)
            ids = b['indices']
            # Take prefix in the frozen input order. This uses no responses.
            f,c = (ids[k][:10000] for k in ('fit','diagnosis'))
            ds = handle[b['dataset']]
            cs=[]
            for item in record['inventory']:
                if item['state']!='eligible':
                    continue
                try:
                    cs.append(Candidate(**{k:item[k] for k in ('candidate_id','expression','source','origin')}))
                except ValueError as error:
                    row.setdefault('adapter_errors',{})[item['candidate_id']]=str(error)
            try:
                data=H1Input(load(ds,f,'fit'),load(ds,c,'diagnosis'),None,
                             tuple(map(str,f)),tuple(map(str,c)),(),tuple(i%3 for i in range(len(f))),
                             freeze_candidate_identity(cs))
                result=analyze(cs,data,POLICY)
                row['h1']=result
                try:
                    row['pcpi']=pcpi_reference_view(cs,data,POLICY,NormalInverseGammaPrior())
                except (ValueError, TypeError, KeyError, SyntaxError, OverflowError, FloatingPointError, RuntimeError) as error:
                    row['pcpi']={'status':'blocked','reason':str(error)}
            except (ValueError, FloatingPointError, RuntimeError) as error:
                row['h1_failure']=str(error)
    commitment=output/'DIAGNOSIS_FROZEN.json'
    write(commitment,{'input_sha256':file_hash(inventory),'rows':reports,
                      'measurement_domain':'unregistered; no actual acquisition array',
                      'noise':'unknown', 'reporting_test_ood_opened':False})
    truth_rows=[]
    for b, record, report in zip(freeze['blocks'],pool,reports,strict=True):
        family,key = b['task'].split('/')
        if family!='lsr_transform':
            truth_rows.append({'task':b['task'],'seed':b['seed'],'status':'unknown_reference_mapping'})
            continue
        values=pq.read_table(TRUTH,columns=['symbols','expression'],filters=[('name','=',key)]).to_pylist()
        if len(values)!=1 or len(values[0]['symbols'])!=b['shape'][1]:
            truth_rows.append({'task':b['task'],'seed':b['seed'],'status':'unknown_reference_mapping'})
            continue
        ref=values[0]
        valid={r['candidate_id'] for r in report.get('h1',{}).get('candidates',[]) if r['status']=='evaluated'}
        outcomes=[]
        for item in record['inventory']:
            if item['state']=='eligible':
                q=assess_symbolic(item['expression'],ref['expression'],tuple(ref['symbols'][1:]))
                outcomes.append({'candidate_id':item['candidate_id'],'source':item['source'],
                                 'h1_evaluable':item['candidate_id'] in valid,'assessment':q})
        truth_rows.append({'task':b['task'],'seed':b['seed'],'candidates':outcomes})
    pair_rows=[p for r in reports for p in r.get('h1',{}).get('pairs',[])]
    refs=[p for r in truth_rows for p in r.get('candidates',[])]
    summary={'coordinates':len(reports),'h1_completed':sum('h1' in r for r in reports),
        'pcpi_completed':sum('operational_classes' in r.get('pcpi',{}) for r in reports),
        'inventory_states':dict(Counter(c['state'] for r in pool for c in r['inventory'])),
        'candidate_states':dict(Counter(c['status'] for r in reports for c in r.get('h1',{}).get('candidates',[]))),
        'fixed_relations':dict(Counter(p['fixed_formula_relation'] for p in pair_rows)),
        'support_relations':dict(Counter(p['refit_support_relation'] for p in pair_rows)),
        'observed_resolution':dict(Counter(p['observed_resolution'] for p in pair_rows)),
        'adequacy':dict(Counter(r['h1']['adequacy_status'] for r in reports if 'h1' in r)),
        'point_distances':sum('raw_check_mean_gap' in p for p in pair_rows),
        'topology_hits':sum(r['assessment']['topology_match'] is True for r in refs),
        'topology_hits_in_evaluable_h1':sum(r['h1_evaluable'] and r['assessment']['topology_match'] is True for r in refs),
        'topology_unknown':sum(r['assessment']['topology_match'] is None for r in refs),
        'exact_hits':sum(r['assessment']['canonical_exact'] is True for r in refs),
        'diagnosis_sha256':file_hash(commitment),'truth_sha256':file_hash(TRUTH),
        'api_calls':0,'new_generation':False,'confirmation':False}
    write(output/'REFERENCE_COVERAGE.json',truth_rows)
    write(output/'SUMMARY.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    main(p.parse_args().output_root)
