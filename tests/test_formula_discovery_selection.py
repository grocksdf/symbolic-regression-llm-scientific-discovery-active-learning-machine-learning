"""Synthetic selection/data-boundary fixtures, not benchmark efficacy."""
import copy
import numpy as np
import pytest
from hypothesis_mvp.data.roles import RoleDataset,DataRole
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from scripts.reference_regression_predictive import fit_reference_regression
from scripts.formula_discovery_selection import select_top1,evaluate_top1,summarize_endpoints

def fixture():
    def data(offset,role):
        x=np.linspace(.2,2,80)[:,None]+offset
        return RoleDataset(role,x,3*x[:,0]**2+.001*np.sin(13*x[:,0]))
    fit=data(0,DataRole.DEVELOPMENT);selection=data(.001,DataRole.VALIDATION)
    evaluation={'ID':data(.002,DataRole.VALIDATION),'OOD':data(.1,DataRole.VALIDATION)}
    ids={r:tuple(f'{r}:{i}' for i in range(80)) for r in ('fit','selection','ID','OOD')}
    components={}
    for name,expression in [('linear','x0'),('quadratic','99*x0**2')]:
        support=compile_fixed_formula_support(expression,1)
        components[name]={'support':support,'predictor':fit_reference_regression(design_matrix(fit.X,support),fit.y).snapshot()}
    args={'components':components,'fit':fit,'fit_ids':ids['fit'],'generation_ids':ids['fit'],
        'selection':selection,'selection_ids':ids['selection'],'evaluation_ids':{r:ids[r] for r in evaluation}}
    return args,evaluation,ids

def test_top1_selection_is_truth_blind_and_final_outcomes_do_not_reselect():
    args,evaluation,ids=fixture();r=select_top1(**args)
    assert r['selected_id']=='quadratic' and not r['truth_accessed']
    original=copy.deepcopy(r)
    good=evaluate_top1(r,frozen_selection_identity=r['identity'],truth='3*t**2',input_symbols=('t',),
        read_evaluation=lambda s:(ids[s],evaluation[s]))
    assert good['primary_endpoint'] is True and not good['formula_recovery_claimed']
    bad=evaluate_top1(r,frozen_selection_identity=r['identity'],truth='sin(t)',input_symbols=('t',),
        read_evaluation=lambda s:(ids[s],evaluation[s]))
    assert bad['primary_endpoint'] is False and r==original

def test_exact_error_ties_use_complexity_then_stable_name():
    args,_,_=fixture();c=args['components']['quadratic'];args['components']={'z':c,'a':copy.deepcopy(c)}
    assert select_top1(**args)['selected_id']=='a'

def test_fit_selection_overlap_and_evaluation_reservation_rejected():
    args,_,ids=fixture()
    with pytest.raises(ValueError):select_top1(**{**args,'selection':args['fit']})
    with pytest.raises(ValueError):select_top1(**{**args,'evaluation_ids':{'ID':ids['selection']}})
    with pytest.raises(ValueError):select_top1(**{**args,'require_ood':True,'evaluation_ids':{'ID':ids['ID']}})

def test_wrong_fitting_scope_cannot_enter_selection():
    args,_,_=fixture();fit=args['fit']
    other=RoleDataset(DataRole.DEVELOPMENT,fit.X+.3,fit.y)
    with pytest.raises(ValueError,match='undeclared'):select_top1(**{**args,'fit':other})

def test_committed_candidate_tamper_blocked_before_truth_scoring_or_reads():
    args,_,_=fixture();r=select_top1(**args);identity=r['identity'];r['selected_id']='linear'
    with pytest.raises(ValueError,match='identity'):
        evaluate_top1(r,frozen_selection_identity=identity,truth='3*t**2',input_symbols=('t',),
            read_evaluation=lambda _:pytest.fail('independent responses opened'))

def test_evaluation_row_ids_and_response_overlap_rejected():
    args,_,ids=fixture();r=select_top1(**args)
    with pytest.raises(ValueError,match='role mismatch'):
        evaluate_top1(r,frozen_selection_identity=r['identity'],truth='3*t**2',input_symbols=('t',),
            read_evaluation=lambda s:(ids[s],args['selection']))

def test_empty_pool_is_retained_as_failed_selection_not_refilled():
    args,_,_=fixture();r=select_top1(**{**args,'components':{}})
    assert r['status']=='no_valid_formula'
    result=evaluate_top1(r,frozen_selection_identity=r['identity'],truth='3*t**2',input_symbols=('t',),
        read_evaluation=lambda _:pytest.fail('no valid formula should not read responses'))
    assert summarize_endpoints([result])['failure']==1

def test_unknown_symbolic_outcomes_remain_in_denominator():
    r=summarize_endpoints([{'primary_endpoint':True},{'primary_endpoint':False},{'primary_endpoint':None}])
    assert r['registered_rows']==3 and r['unresolved']==1
    assert r['success_rate_lower_bound']==pytest.approx(1/3)
    assert r['success_rate_upper_bound']==pytest.approx(2/3)
