"""Artificial edit fixtures only: no scientific tasks or external provider."""
import copy
from dataclasses import replace
import json

import pytest

from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import structured_edit_protocol as edits
from scripts import deficit_repair_protocol as repair


def fixture(operation='replace', path=()):
    context={'fixture':'no responses or readers'}
    catalog=edits.build_catalog([{'expression':'x0+sin(x1)'}],2,'synthetic-bank',0)
    material=next(m['material_id'] for m in catalog['materials'] if m['expression']=='x0')
    plan=edits.EditPlan(0,path,(material,),operation,'synthetic mechanism fixture',
                        catalog['identity'],digest(context),0,catalog['bank_identity'])
    return catalog,context,plan


class Provider:
    def __init__(self,replacement='sin(x1)'):
        self.replacement=replacement;self.calls=[]
    def complete_json(self,*,system_message,payload):
        self.calls.append((system_message,copy.deepcopy(payload)))
        return {'plan_id':payload['plan_id'],'replacement':self.replacement}, {
            'provider_outcomes':[{'provider_http_status':200,'provider_prompt_tokens':10,
                                  'provider_completion_tokens':8}]}


def test_only_material_obligation_is_relaxed():
    catalog,context,plan=fixture();raw={'plan_id':plan.identity,'replacement':'sin(x1)'}
    before=copy.deepcopy((catalog,context,plan))
    with pytest.raises(ValueError,match='materials were not used'):
        edits.materialize(plan,catalog,context,raw)
    candidate=edits.materialize(plan,catalog,context,raw,material_policy='advisory')
    assert candidate['expression']=='sin(x1)'
    assert candidate['omitted_material_ids']==list(plan.materials)
    assert candidate['used_material_ids']==[]
    assert (catalog,context,plan)==before


@pytest.mark.parametrize('operation',edits.OPERATIONS)
def test_used_alias_same_formula_and_default_output_unchanged(operation):
    catalog,context,plan=fixture(operation)
    raw={'plan_id':plan.identity,'replacement':'m0**2'}
    a=edits.materialize(plan,catalog,context,raw)
    b=edits.materialize(plan,catalog,context,raw,material_policy='required')
    c=edits.materialize(plan,catalog,context,raw,material_policy='advisory')
    assert a==b
    assert 'material_policy' not in a
    assert a['expression']==c['expression'] and a['support_id']==c['support_id']
    assert c['used_material_ids']==list(plan.materials)


@pytest.mark.parametrize('replacement',[
    '__import__("os")','x0.__class__','x2','unknown(x0)','m1','x0**5',
    '[x0 for x0 in x1]','(lambda: x0)()',
])
@pytest.mark.parametrize('policy',edits.MATERIAL_POLICIES)
def test_safety_grammar_not_relaxed(replacement,policy):
    catalog,context,plan=fixture()
    with pytest.raises((ValueError,SyntaxError,TypeError)):
        edits.materialize(plan,catalog,context,{'plan_id':plan.identity,'replacement':replacement},material_policy=policy)


@pytest.mark.parametrize('policy',edits.MATERIAL_POLICIES)
def test_plan_identity_and_edit_boundary_not_relaxed(policy):
    catalog,context,plan=fixture(path=(0,))
    raw={'plan_id':plan.identity,'replacement':'x0**2'}
    candidate=edits.materialize(plan,catalog,context,raw,material_policy=policy)
    assert candidate['expression']=='x0 ** 2 + sin(x1)'
    with pytest.raises(ValueError):
        edits.materialize(replace(plan,operation='new_skeleton'),catalog,context,
                          {'plan_id':replace(plan,operation='new_skeleton').identity,'replacement':'x0'},material_policy=policy)
    with pytest.raises(ValueError):
        edits.materialize(plan,catalog,context,{'plan_id':'other','replacement':'x0'},material_policy=policy)


def test_request_policy_and_failure_no_refill(tmp_path):
    catalog,context,plan=fixture();providers=[Provider(),Provider()]
    a,aa=edits.execute(providers[0],plan,catalog,context,tmp_path/'required',[plan.identity])
    b,ba=edits.execute(providers[1],plan,catalog,context,tmp_path/'advisory',[plan.identity],material_policy='advisory')
    assert a is None and b is not None
    assert all(len(p.calls)==1 for p in providers)
    sa,pa=providers[0].calls[0];sb,pb=providers[1].calls[0]
    assert sa==edits.EXECUTE_SYSTEM
    assert pb.pop('execution_material_policy')=='advisory' and pa==pb
    assert 'at least once' in sa and 'optional suggestions' in sb
    assert aa['logical_calls']==ba['logical_calls']==1
    assert ba['independent_admission_performed'] is False
    assert (tmp_path/'required/EXECUTION_REJECTED.json').exists()
    assert json.loads((tmp_path/'advisory/REQUEST.json').read_bytes())['payload']['execution_material_policy']=='advisory'


@pytest.mark.parametrize('bad',[None,False,'optional','unknown'])
def test_invalid_policy_rejected_before_provider_and_output(tmp_path,bad):
    catalog,context,plan=fixture();provider=Provider()
    with pytest.raises(ValueError):
        edits.execute(provider,plan,catalog,context,tmp_path/'never',[plan.identity],material_policy=bad)
    assert not provider.calls and not (tmp_path/'never').exists()


def test_empty_materials_no_change_in_mathematical_behavior():
    catalog,context,plan=fixture();plan=replace(plan,materials=())
    raw={'plan_id':plan.identity,'replacement':'sin(x1)'}
    a=edits.materialize(plan,catalog,context,raw)
    b=edits.materialize(plan,catalog,context,raw,material_policy='advisory')
    assert a['expression']==b['expression'] and b['omitted_material_ids']==[]


@pytest.mark.parametrize('policy',edits.MATERIAL_POLICIES)
def test_ast_budget_unchanged(policy):
    catalog,context,plan=fixture()
    with pytest.raises(ValueError,match='AST exceeds'):
        edits.materialize(plan,catalog,context,
            {'plan_id':plan.identity,'replacement':'+'.join(['x0']*180)},material_policy=policy)


def test_deficit_adapter_forwards_policy_without_leaking_independent_outcomes(tmp_path):
    from test_deficit_repair_protocol import fixture as deficit_fixture
    catalog,fitting,diagnostic=deficit_fixture()
    context=repair.build_repair_context(fitting,diagnostic)
    material=catalog['materials'][0]['material_id']
    plan=edits.EditPlan(0,(),(material,),'replace','synthetic test',catalog['identity'],digest(context),0,catalog['bank_identity'])
    provider=Provider('sin(x0)')
    candidate,audit=repair.execute_repair(provider,plan,catalog,context,tmp_path/'ok',[plan.identity],material_policy='advisory')
    assert candidate is not None and audit['material_policy']=='advisory'
    assert audit['candidate_identity']==digest(candidate)
    assert audit['deployed_parent_mutated'] is False
    # Even re-identified independent outcomes cannot enter the generation context.
    bad=copy.deepcopy(context);bad['diagnostic_targets']['reporting_scores']=[999]
    bad['identity']=digest({k:v for k,v in bad.items() if k!='identity'})
    badplan=replace(plan,context_identity=digest(bad));rejected=Provider('sin(x0)')
    with pytest.raises(ValueError):
        repair.execute_repair(rejected,badplan,catalog,bad,tmp_path/'bad',[badplan.identity],material_policy='advisory')
    assert not rejected.calls
