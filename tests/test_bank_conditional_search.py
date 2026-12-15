"""Synthetic search-contract checks; no provider, benchmark or efficacy."""
from dataclasses import replace
import numpy as np
import pytest
from scripts import bank_conditional_search as search


def pool():
    x=np.linspace(.1,1.,8)
    return search.freeze_pool(entries=[{'candidate_id':str(i),'expression':f'x0**{(i+2)/2}',
                'prediction':(x**((i+2)/2)).tolist()} for i in range(2,7)],
        n_features=1,core_expressions=['x0'],bank_predictions=[x],bank_identity='bank',
        fitting_identity='fit',fingerprint_row_ids=[f'f{i}' for i in range(8)],
        search_row_ids=['s0','s1','s2','s3'],forbidden_row_ids=['report','admission','calibration'],
        shared_feature_cost_units=5)


def run(p,mode='bcds',full_shift=0.,alter=None,sink=None):
    def score(candidate,fidelity):
        observation=search.ScoreObservation(candidate.candidate_id,p.identity,fidelity+'-identity',
            fidelity,('s0','s1') if fidelity=='low' else ('s0','s1','s2','s3'),
            float(candidate.candidate_id)+(full_shift if fidelity=='full' else 0.),
            1 if fidelity=='low' else 4)
        return alter(observation) if alter else observation
    return search.run_search(p,mode=mode,seed=15,budget=search.SearchBudget(4,2,1,4),
        low_scoring_identity='low-identity',full_scoring_identity='full-identity',
        low_row_ids=('s0','s1'),full_row_ids=('s0','s1','s2','s3'),score=score,publish=sink)


def test_all_policies_share_pool_opportunities_and_cost():
    p=pool();results=[run(p,mode) for mode in search.MODES]
    assert len({r['pool_identity'] for r in results})==1
    assert len({tuple(r['screened_ids']) for r in results})==1
    for r in results:
        assert r['protocol_complete'] and r['charged_search_units']==12
        assert len(r['score_attempts'])==6 and len(r['selected_ids'])==2
        assert r['shared_feature_cost_units']==5
        assert all(a['wall_time_seconds']>=0 for a in r['score_attempts'])


@pytest.mark.parametrize('mode',search.MODES)
def test_full_scores_cannot_change_already_frozen_selection(mode):
    events=[]
    first=run(pool(),mode,sink=lambda stage,audit:events.append((stage,audit)))
    second=run(pool(),mode,full_shift=-1000.)
    assert first['selected_ids']==second['selected_ids']
    assert first['selection_identity']==second['selection_identity']
    frozen=next(a for s,a in events if s=='selection_frozen')
    assert all(o['fidelity']=='low' for o in frozen['observations'])


@pytest.mark.parametrize('change',[
    {'gain':float('nan')},{'gain':True},{'cost_units':0},
    {'pool_identity':'other'},{'row_ids':('s2','s3')},
    {'row_ids':('s1','s0')},{'row_ids':('report',)},
])
def test_failed_score_is_terminal_charged_and_not_imputed(change):
    with pytest.raises(search.SearchFailure) as e:
        run(pool(),alter=lambda obs:replace(obs,**change))
    assert not e.value.audit['protocol_complete']
    assert e.value.audit['charged_search_units']==1
    assert e.value.audit['observations']==[] and e.value.audit['selected_ids']==[]


def test_callback_exception_preserved_without_replacement():
    def error(obs):raise TimeoutError('synthetic timeout')
    with pytest.raises(search.SearchFailure) as e:run(pool(),alter=error)
    assert e.value.audit['failure']['type']=='TimeoutError'
    assert len(e.value.audit['score_attempts'])==1


def test_exact_support_only_dedup_not_finite_sample_similarity():
    p=search.freeze_pool(entries=[
        {'candidate_id':'a','expression':'2*x0','prediction':[1.,2.]},
        {'candidate_id':'b','expression':'x0**2','prediction':[1.,2.]},
        {'candidate_id':'c','expression':'3*x0**2','prediction':[1.,2.]},
        {'candidate_id':'d','expression':'sin(x0)','prediction':[1.,2.]}],
        n_features=1,core_expressions=['x0'],bank_predictions=[[1.,2.]],bank_identity='b',
        fitting_identity='f',fingerprint_row_ids=['f1','f2'],search_row_ids=['s1','s2'],
        forbidden_row_ids=['r'],shared_feature_cost_units=4)
    assert [c.candidate_id for c in p.candidates]==['b','d']
    assert len(p.rejected)==2


def test_mutating_publisher_cannot_change_state():
    expected=run(pool())
    actual=run(pool(),sink=lambda _,audit:audit['selected_ids'].append('forged'))
    assert expected['selected_ids']==actual['selected_ids']


def test_no_refill_when_budget_exceeds_pool():
    p=pool()
    with pytest.raises(ValueError):
        search.run_search(p,mode='bcds',seed=1,budget=search.SearchBudget(6,2,1,4),
            low_scoring_identity='l',full_scoring_identity='f',low_row_ids=['s0'],
            full_row_ids=['s0','s1'],score=lambda *a:pytest.fail('must not score'))


def test_pool_cannot_be_reconstructed_with_mutable_or_cross_role_values():
    p=pool()
    with pytest.raises(ValueError):replace(p,bank_predictions=[list(p.bank_predictions[0])])
    with pytest.raises(ValueError,match='overlap'):replace(p,search_row_ids=p.fingerprint_row_ids)
    with pytest.raises(ValueError,match='support'):replace(p,candidates=(replace(p.candidates[0],support=()),))
