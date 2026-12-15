"""Separate post-freeze topology label contract. The current project evaluator supplies
true/false/null labels; this module never reads truth or changes search decisions.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from hypothesis_mvp.discovery import bcsc_solver_upgrade as c,r2_structural_analysis as r
from run_r2_structural_analysis import write


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def prepare(run,output):
    run=Path(run);manifest=read(run/'RUN_MANIFEST.json');spec=manifest['manifest'];done=read(run/'ALL_SELECTIONS_FROZEN.json')
    if done['coordinate_ids']!=[x['id'] for x in spec['coordinates']] or len(done['freeze_hashes'])!=len(spec['coordinates']):raise ValueError('matrix freeze identity mismatch')
    coords=[];items=[]
    for i,coord in enumerate(spec['coordinates']):
        folder=run/f'coordinate_{i:04d}';expected=done['freeze_hashes'][i]
        cc={k:coord[k] for k in ('id','task','seed')};cc['arms']={};coords.append(cc)
        if coord['id'] in done['failed_coordinates']:
            if r.digest(read(folder/'FAILURE.json'))!=expected:raise ValueError('failure freeze changed')
            for name in spec['arms']:cc['arms'][name]={'incomplete':True,'fitted_pool':[],'predictive_top1':None,'standalone_top1':None,'raw_returned':[]}
            continue
        frozen=read(folder/'SELECTIONS_FROZEN.json');c.validate_freeze(frozen)
        if frozen['freeze_hash']!=expected or ('bank_id' in coord and frozen['bank_id']!=coord['bank_id']):
            raise ValueError('coordinate freeze mismatch')
        if set(frozen['arms'])!=set(spec['arms']):raise ValueError('arm freeze mismatch')
        pool=c.candidate_pool(frozen)
        for name,arm in frozen['arms'].items():
            a={'incomplete':arm.get('status')=='backend_failed' or arm.get('partial_backend_failure',False),'fitted_pool':[],'predictive_top1':None,'standalone_top1':None,'raw_returned':[]}
            cc['arms'][name]=a
            def add(stage,expression,rank):
                if not isinstance(expression,str) or not expression:raise ValueError('missing frozen expression')
                item={'coordinate':coord['id'],'arm':name,'stage':stage,'rank':rank,'expression':expression,'freeze_hash':expected}
                key=r.digest(item);items.append({'label_id':key,**item});return key
            ranks={}
            for row in arm['records']:
                if row['status']=='scored':
                    key=add('fitted_pool',row['fitted_expression'],row['rank']);a['fitted_pool'].append(key);ranks[row['rank']]=key
                if row.get('materialized_expression') and row.get('status')!='not_evaluated_budget' and not pool[name]['raw_exported']:
                    a['raw_returned'].append(add('raw_returned',row['materialized_expression'],row['rank']))
            for j,row in enumerate(pool[name]['raw_exported']):
                if row['status']=='validated':a['raw_returned'].append(add('raw_returned',row['raw_completed_expression'],j+1))
            for path in ('predictive','standalone'):
                rank=arm['winners'][path]
                if rank is not None:a[path+'_top1']=ranks[rank]
    out={'schema':'bcsc-topology-label-request-v1','coordinate_count':len(coords),'coordinates':coords,'items':items,'comparisons':spec['comparisons'],
         'definition':'Use the exact project-frozen reference topology rule. If primary is new structure, label hit only when absent from frozen initial Engine Bank; unknown=null. No truth is included.',
         'scope_note':'Raw stage is exported/materialized candidates only; SR4MDL returns official final eqtree, not its internal pool. Primary fitted_pool is common registered output pool.'}
    out['request_hash']=r.digest(out);write(Path(output),out);return out


def score(request,labels,output):
    q=read(request);l=read(labels)
    if q.get('schema')!='bcsc-topology-label-request-v1' or q['request_hash']!=r.digest({k:v for k,v in q.items() if k!='request_hash'}):raise ValueError('label request changed')
    if l.get('request_hash')!=q['request_hash'] or not l.get('evaluator_identity'):raise ValueError('label provenance missing')
    mapping={}
    for row in l['labels']:
        if set(row)!={'label_id','hit'} or row['label_id'] in mapping or (row['hit'] is not None and type(row['hit']) is not bool):raise ValueError('invalid/duplicate label')
        mapping[row['label_id']]=row['hit']
    if set(mapping)!={item['label_id'] for item in q['items']}:raise ValueError('must label every requested item, null allowed')
    applicability=l.get('reference_applicability')
    if not isinstance(applicability,dict) or set(applicability)!={x['id'] for x in q['coordinates']} or any(v is not None and type(v) is not bool for v in applicability.values()):raise ValueError('per-coordinate reference applicability required')
    stages=('fitted_pool','raw_returned','predictive_top1','standalone_top1');rows=[]
    for coord in q['coordinates']:
        arms={};rows.append({'id':coord['id'],'task':coord['task'],'seed':coord['seed'],'arms':arms})
        for name,a in coord['arms'].items():
            v={};arms[name]=v
            for st in stages:
                ids=a[st] if isinstance(a[st],list) else ([a[st]] if a[st] else [])
                hits=[mapping[i] for i in ids]
                # A known hit is observed even when some search slots failed. A miss cannot
                # be certified on an incomplete execution; no candidate on complete search is a miss.
                v[st]=None if applicability[coord['id']] is not True else (True if any(h is True for h in hits) else (None if a['incomplete'] or None in hits else False))
    contrasts={}
    for hi,lo in q['comparisons']:
        for st in stages:
            groups={};pairs=[]
            for row in rows:
                a,b=row['arms'][hi][st],row['arms'][lo][st]
                al,ah=(0,1) if a is None else (int(a),int(a));bl,bh=(0,1) if b is None else (int(b),int(b))
                groups.setdefault(row['task'],[]).append((al-bh,ah-bl))
                pairs.append({'id':row['id'],'high':a,'low':b})
            task_bounds=np.array([np.mean(v,axis=0) for v in groups.values()]);bounds=task_bounds.mean(axis=0).tolist();complete=all(p['high'] is not None and p['low'] is not None for p in pairs)
            ci=None
            if complete and len(task_bounds)>=2:
                vals=task_bounds[:,0];ci=np.quantile(np.random.default_rng(4401).choice(vals,(10000,len(vals)),replace=True).mean(axis=1),[.025,.975]).tolist()
            contrasts[f'{hi}_minus_{lo}/{st}']={'registered_coordinates':len(rows),'known_pairs':sum(p['high'] is not None and p['low'] is not None for p in pairs),
                  'full_task_equal_effect':bounds[0] if complete else None,'identification_bounds':bounds,'bootstrap_95ci':ci,'pairs':pairs,
                  'note':'positive favors high; null is unknown; degenerate CI does not establish equivalence'}
    out={'status':'POST_FREEZE_LABELED_DEVELOPMENT','request_hash':q['request_hash'],'evaluator_identity':l['evaluator_identity'],'coordinates':rows,'comparisons':contrasts}
    write(Path(output),out);return out


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    pp=sub.add_parser('prepare');pp.add_argument('--run',required=True);pp.add_argument('--output',required=True)
    ps=sub.add_parser('score');ps.add_argument('--request',required=True);ps.add_argument('--labels',required=True);ps.add_argument('--output',required=True)
    a=p.parse_args();out=prepare(a.run,a.output) if a.cmd=='prepare' else score(a.request,a.labels,a.output)
    print(json.dumps({'output':a.output,'status':out.get('status','LABEL_REQUEST_CREATED')},indent=2))
if __name__=='__main__':main()
