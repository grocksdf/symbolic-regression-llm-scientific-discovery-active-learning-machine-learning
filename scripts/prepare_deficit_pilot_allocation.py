"""Allocate historical development blocks using names/shapes only, no arrays."""
import argparse
from pathlib import Path
import os,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),os.environ.get('HYPOTHESIS_MVP_ROOT',str(ROOT.parent/'hypothesis_mvp'))]
import h5py
import numpy as np
from scripts.run_regional_structural_matrix import hash_file,write
from scripts.run_deficit_structural_repair import _absolute,_read_json
from methods.hypothesis_mvp_pcpi.drr_adapter import three_arm_role_indices

def allocate(source_freeze,output_root):
    source=_absolute(source_freeze);root=_absolute(output_root)
    f=_read_json(source)
    if f.get('retrospective_development') is not True or f.get('confirmation_access_authorized') is not False:
        raise ValueError('historical development registration required')
    data=_absolute(f['hdf5'])
    if hash_file(data)!=f['hdf5_sha256']:raise ValueError('dataset hash mismatch')
    rows=f['coordinates'];tasks=sorted({(r['family'],r['task']) for r in rows})
    rule=lambda t:hashlib.sha256(('deficit-pilot-20261116|'+ '/'.join(t)).encode()).hexdigest()
    eligible=[t for t in tasks if {r['seed'] for r in rows if (r['family'],r['task'])==t}>={2201,2202}]
    selected=sorted(eligible,key=rule)[:4]
    if len(selected)!=4:raise ValueError('insufficient historical paired tasks')
    if any(t[0]!='lsr_transform' for t in selected):raise ValueError('dataset mapping requires explicit extension')
    root.mkdir(parents=True,exist_ok=False)
    blocks=[]
    with h5py.File(data,'r') as h:
        for family,task in selected:
            dataset=f'{family}/{task}/train'
            count=len(h[dataset])  # shape only; never slice response values
            for old_seed,new_seed in ((2201,3301),(2202,3302)):
                r=next(r for r in rows if r['family']==family and r['task']==task and r['seed']==old_seed)
                bank=_absolute(r['bank'])
                if hash_file(bank)!=r['bank_sha256']:raise ValueError('historical bank changed')
                shared=_read_json(bank)['shared']
                if shared['task']!=task or shared['seed']!=old_seed:raise ValueError('bank coordinate mismatch')
                idx=three_arm_role_indices(count,task_name=task,seed=old_seed)
                def role(indices):
                    values=[int(i) for i in indices]
                    return {'path':str(data),'dataset':dataset,'indices':values,
                        'row_ids':[f'{dataset}:{i}' for i in values]}
                split=np.array_split(idx['discovery_validation'],6)
                if min(map(len,split))<16:raise ValueError('insufficient diagnostic/search rows')
                roles={'fit':role(idx['discovery_development']),'reporting':role(idx['reporting'])}
                for i,name in enumerate(('diagnosis','left','right')):
                    roles[name]=[role(split[2*i+c]) for c in (0,1)]
                for name,key in (('calibration','gap_audit'),('admission','gap_admission')):
                    roles[name]=[role(a) for a in np.array_split(idx[key],2)]
                blocks.append({'task':family+'/'+task,'seed':new_seed,'historical_split_seed':old_seed,
                    'bank':str(bank),'bank_sha256':r['bank_sha256'],'E0':shared['E0_rows'],'data':roles})
    result={'schema':'deficit-pilot-response-free-allocation-v1','source_freeze':str(source),
        'source_freeze_sha256':hash_file(source),'hdf5_sha256':f['hdf5_sha256'],
        'selection_rule':'lowest SHA256(deficit-pilot-20261116|family/task), historical paired seeds only',
        'selected_tasks':['/'.join(t) for t in selected],'eligible_task_count':len(eligible),
        'blocks':blocks,'response_arrays_opened':False,'ground_truth_opened':False,
        'confirmation_accessed':False,'status':'allocation_only_provider_preflight_and_final_freeze_pending'}
    write(root/'ALLOCATION.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-freeze',required=True);p.add_argument('--output-root',required=True)
    a=p.parse_args();r=allocate(a.source_freeze,a.output_root)
    print(json.dumps({k:r[k] for k in ('selected_tasks','eligible_task_count','response_arrays_opened','status')},indent=2))
