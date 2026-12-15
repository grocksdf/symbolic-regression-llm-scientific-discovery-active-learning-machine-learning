"""V2 target contract tests. All examples are synthetic, no real experiment claims."""
from copy import deepcopy
import pytest
from scripts.s2_target_subtree_contract import (
    TargetContractError, expression_hash, preflight, verify_execution, enforce_postflight,
)

PARENT = 'x0 + sqrt(x1)'
MATERIALS = {'mat_x1': 'x1', 'mat_x0': 'x0'}
ACTIONS = ('multiply', 'new_skeleton', 'replace_subtree')


def plan():
    return dict(plan_id='synthetic_1', parent_hash=expression_hash(PARENT),
                action='multiply', site_path=[1], material_id='mat_x1',
                target_status='explicit', target_subtree='x1', result_path=[1,1])


def test_preflight_preserves_literal_target_and_material():
    p=plan()
    q=preflight(p,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    assert p==plan()  # no modification
    assert q['target_subtree']=='x1'
    assert q['material_id']=='mat_x1'
    assert q['material_expression']=='x1'
    assert q['result_path']==[1,1]
    assert q['request_identity']


def test_correct_target_inserted_at_exact_site():
    q=preflight(plan(),parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    r=verify_execution(q,'x0 + sqrt(x1) * x1')
    assert r['target_matched'] and r['status']=='matched_exact_syntax'
    enforce_postflight(r)


def test_x1_target_changed_to_x0_is_detected_even_if_x1_exists_elsewhere():
    q=preflight(plan(),parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    r=verify_execution(q,'x0 + sqrt(x1) * x0')
    assert r['status']=='mismatch'
    assert r['target_matched'] is False
    with pytest.raises(TargetContractError,match='mismatches'):
        enforce_postflight(r)


def test_target_in_other_location_does_not_count_as_realization():
    q=preflight(plan(),parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    r=verify_execution(q,'x1 + sqrt(x1) * x0')
    assert not r['target_matched']


def test_missing_location_is_mismatch_not_false_pass():
    q=preflight(plan(),parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    assert verify_execution(q,'x0')['status']=='mismatch'


def test_open_skeleton_has_explicit_unverified_status_not_false_failure():
    d=plan()
    d.update(action='new_skeleton', site_path=None, target_status='unspecified',
             target_subtree=None,result_path=None,material_id=None)
    q=preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    r=verify_execution(q,'x0 + x1**(1/3)')
    assert r['status']=='unverified_open_target'
    assert r['target_matched'] is None
    enforce_postflight(r)


def test_unknown_material_and_parent_hash_fail_closed():
    d=plan(); d['material_id']='nonexistent'
    with pytest.raises(TargetContractError,match='material'):
        preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    d=plan(); d['parent_hash']='wrong'
    with pytest.raises(TargetContractError,match='parent_hash'):
        preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)


def test_result_path_required_if_explicit():
    d=plan(); d['result_path']=None
    with pytest.raises(TargetContractError,match='result_path'):
        preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)


def test_unregistered_expression_function_rejected_without_execution():
    d=plan(); d['target_subtree']="__import__('os').system('rm -rf /')"
    with pytest.raises(TargetContractError):
        preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)


def test_tampered_request_cannot_pass_postflight():
    q=preflight(plan(),parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    q['target_subtree']='x0'
    with pytest.raises(TargetContractError,match='modified'):
        verify_execution(q,'x0 + sqrt(x1)*x0')


def test_exact_ast_not_false_claim_about_math_equivalence():
    d=plan(); d['target_subtree']='sqrt(x1)'
    d['result_path']=[1,0]
    q=preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    r=verify_execution(q,'x0 + x1**0.5 * x1')
    assert r['status']=='mismatch'
    assert r['math_equivalence_proven'] is False


def test_invalid_call_kwargs_or_attribute_rejected():
    d=plan(); d['target_subtree']='sqrt(x1, bad=1)'
    with pytest.raises(TargetContractError):
        preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    d['target_subtree']='x1.real'
    with pytest.raises(TargetContractError):
        preflight(d,parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)


def test_material_id_mismatch_in_executor_trace_is_rejected():
    q=preflight(plan(),parent_expression=PARENT,material_catalog=MATERIALS,allowed_actions=ACTIONS)
    v=verify_execution(q,'x0+sqrt(x1)*x1',observed_material_id='mat_x0')
    assert v['material_id_check']=='mismatch'
    assert v['status']=='mismatch'
