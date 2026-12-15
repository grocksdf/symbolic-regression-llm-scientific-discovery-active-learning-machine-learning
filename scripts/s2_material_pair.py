"""Shared-plan execution harness only; no fitting, selection, admission or data readers.

Not a scientific experiment runner. Prospective data/metric/analysis registration
must still be supplied before any real provider execution is authorized.
"""
import copy
from dataclasses import asdict
from pathlib import Path

from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.deficit_repair_protocol import execute_repair
from scripts.s2_plan_contract import SCHEMA as PLAN_CONTRACT_V1
from scripts.structured_edit_protocol import validate_plan
from scripts.run_regional_structural_matrix import write


def check_material_contracts(plan_ids, records):
    if not isinstance(records, dict) or set(records) != set(plan_ids):
        raise ValueError('material contract records must exactly cover the shared plan set')
    for plan_id, record in records.items():
        if (not isinstance(record, dict) or record.get('schema') != PLAN_CONTRACT_V1
                or record.get('plan_id') != plan_id):
            raise ValueError('material contract record has wrong schema or plan identity')


def execute_material_pair(*, plans, selected_plan_ids, catalog, context,
                          runtime_factory, output_root, order_seed, material_contracts=None):
    root=Path(output_root)
    if root.exists():raise FileExistsError('new paired execution root required')
    selected=tuple(selected_plan_ids)
    if type(order_seed) is not int or order_seed<0 or not selected or len(set(selected))!=len(selected):
        raise ValueError('frozen nonempty selected plan IDs and order seed required')
    by_id={p.identity:p for p in plans}
    if len(by_id)!=len(plans) or not set(selected)<=set(by_id):raise ValueError('unique shared plan set required')
    for plan in plans:validate_plan(plan,catalog,context_identity=digest(context))
    contract_snapshot = {}
    if material_contracts is not None:
        check_material_contracts(by_id, material_contracts)
        contract_snapshot = {'plan_contract': PLAN_CONTRACT_V1, 'material_contracts': material_contracts}
    runtimes={arm:runtime_factory(arm) for arm in ('required','advisory')}
    if runtimes['required'] is runtimes['advisory']:raise ValueError('isolated arm runtimes required')
    root.mkdir(parents=True,exist_ok=False)
    snapshot=digest({'catalog':catalog,'context':context})
    orders={pid:(('required','advisory') if int(digest({'seed':order_seed,'plan':pid}),16)%2==0
                 else ('advisory','required')) for pid in selected}
    write(root/'PAIR_EXECUTION_FROZEN.json',{'shared_plans':[asdict(p) for p in plans],
        'selected_plan_ids':selected,'unexecuted_plan_ids':[p.identity for p in plans if p.identity not in selected],
        'catalog_context_identity':snapshot,'arm_orders':orders,'order_seed':order_seed,
        'refill_authorized':False,'fitting_performed':False,'admission_performed':False,**contract_snapshot})
    results=[];coordinate=None
    try:
        for slot,pid in enumerate(selected):
            for arm in orders[pid]:
                coordinate={'slot':slot,'plan_id':pid,'arm':arm}
                options = {'material_contract': copy.deepcopy(material_contracts[pid])} if material_contracts is not None else {}
                candidate,audit=execute_repair(runtimes[arm],by_id[pid],copy.deepcopy(catalog),
                    copy.deepcopy(context),root/f'slot_{slot:02d}'/arm,selected,material_policy=arm,**options)
                if snapshot!=digest({'catalog':catalog,'context':context}):raise ValueError('shared context mutated')
                results.append({**coordinate,'candidate':candidate,'audit':audit})
        result={'schema':'s2-shared-plan-material-pair-v1','execution_complete':True,
                'rows':results,'logical_execution_slots':len(results),
                'reporting_accessed':False,'admission_performed':False,'efficacy_demonstrated':False}
        write(root/'PAIR_RESULT.json',result);return result
    except Exception as error:
        write(root/'PAIR_FAILURE.json',{'coordinate':coordinate,'error_type':type(error).__name__,
            'execution_complete':False,'retry_authorized':False,'completed_slots':len(results)})
        raise
