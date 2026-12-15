from dataclasses import replace
import json
import pytest
from scripts import deficit_repair_protocol as repair
from scripts import structured_edit_protocol as edits
from scripts.s2_material_pair import PLAN_CONTRACT_V1,execute_material_pair
from hypothesis_mvp.discovery.region_site_attribution import digest
from test_deficit_repair_protocol import fixture,Provider


def inputs():
    catalog,fitting,diagnostic=fixture();context=repair.build_repair_context(fitting,diagnostic)
    material=catalog['materials'][0]['material_id']
    plan=edits.EditPlan(0,(),(material,),'replace','synthetic plan',catalog['identity'],digest(context),0,catalog['bank_identity'])
    return catalog,context,plan


def test_same_frozen_plan_two_isolated_arms_no_refill(tmp_path):
    catalog,context,plan=inputs();unused=replace(plan,rationale='unselected fixture')
    # Deliberately invalid execution in one arm must not allocate a replacement slot.
    runtimes={'required':Provider('x1'),'advisory':Provider('sin(x0)')}
    root=tmp_path/'pair'
    result=execute_material_pair(plans=[plan,unused],selected_plan_ids=[plan.identity],catalog=catalog,context=context,
        runtime_factory=runtimes.__getitem__,output_root=root,order_seed=7)
    assert result['execution_complete'] and len(result['rows'])==2
    assert all(len(v.calls)==1 for v in runtimes.values())
    assert json.loads((root/'PAIR_EXECUTION_FROZEN.json').read_bytes())['unexecuted_plan_ids']==[unused.identity]
    rows={r['arm']:r for r in result['rows']}
    assert rows['required']['candidate'] is None and rows['advisory']['candidate'] is not None
    assert result['admission_performed'] is False


def test_same_runtime_rejected_before_calls(tmp_path):
    catalog,context,plan=inputs();provider=Provider()
    with pytest.raises(ValueError,match='isolated'):
        execute_material_pair(plans=[plan],selected_plan_ids=[plan.identity],catalog=catalog,context=context,
            runtime_factory=lambda _:provider,output_root=tmp_path/'pair',order_seed=7)
    assert not provider.calls and not (tmp_path/'pair').exists()


@pytest.mark.parametrize('fault',['missing_unselected','crossed_id','schema'])
def test_pair_rejects_incomplete_or_crossed_contract_registry_before_calls(tmp_path, fault):
    catalog, context, plan = inputs()
    unused = replace(plan, rationale='other proposed plan')
    records = {p.identity: {'schema': PLAN_CONTRACT_V1, 'plan_id':p.identity} for p in (plan, unused)}
    if fault == 'missing_unselected':
        del records[unused.identity]
    elif fault == 'crossed_id':
        records[unused.identity]['plan_id'] = plan.identity
    else:
        records[unused.identity]['schema'] = 'unknown'
    def forbid_runtime(_):
        pytest.fail('constructed runtime before validating plan registry')
    with pytest.raises(ValueError, match='material contract'):
        execute_material_pair(plans=[plan, unused], selected_plan_ids=[plan.identity],
            catalog=catalog, context=context, runtime_factory=forbid_runtime,
            output_root=tmp_path/'pair', order_seed=3, material_contracts=records)
    assert not (tmp_path/'pair').exists()


def test_provider_failure_terminal_preserved_not_abstention(tmp_path):
    catalog,context,plan=inputs()
    class Broken(Provider):
        def complete_json(self,**kwargs):raise RuntimeError('fixture transport failure')
    with pytest.raises(RuntimeError):
        execute_material_pair(plans=[plan],selected_plan_ids=[plan.identity],catalog=catalog,context=context,
            runtime_factory=lambda _:Broken(),output_root=tmp_path/'pair',order_seed=7)
    failure=json.loads((tmp_path/'pair/PAIR_FAILURE.json').read_bytes())
    assert failure['retry_authorized'] is False and failure['completed_slots']==0
    assert not (tmp_path/'pair/PAIR_RESULT.json').exists()
