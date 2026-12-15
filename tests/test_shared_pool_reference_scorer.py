import numpy as np
import pytest
from hypothesis_mvp.data.roles import RoleDataset,DataRole
from scripts.structured_feedback_loop import Law,REFERENCE_BACKEND
from scripts.bank_conditional_search import freeze_pool,run_search,SearchBudget
from scripts.shared_pool_reference_scorer import Fidelity,SharedPoolReferenceScorer


def test_budgeted_scoring_end_to_end_without_independent_readers():
    def data(offset,role):
        x=np.linspace(.1,2,40)[:,None]+offset
        return RoleDataset(role,x,2*x[:,0]**2+.1*np.sin(15*x[:,0]))
    fit=data(0,DataRole.DEVELOPMENT);left=data(.001,DataRole.VALIDATION);right=data(.002,DataRole.VALIDATION)
    fit_ids=tuple(f'f{i}' for i in range(40));li=tuple(f'l{i}' for i in range(40));ri=tuple(f'r{i}' for i in range(40))
    base=Law([{'expression':'x0'}],fit,fit_ids,backend=REFERENCE_BACKEND)
    pool=freeze_pool(entries=[{'candidate_id':str(i),'expression':f'x0**{i}','prediction':(fit.X[:,0]**i).tolist()} for i in (2,3)],
        n_features=1,core_expressions=['x0'],bank_predictions=[fit.X[:,0]],bank_identity=base.identity,
        fitting_identity=fit.fingerprint,fingerprint_row_ids=fit_ids,search_row_ids=li+ri,
        forbidden_row_ids=['report','admission'],shared_feature_cost_units=2)
    sub=lambda d:RoleDataset(d.role,d.X[:20],d.y[:20])
    scorer=SharedPoolReferenceScorer(pool=pool,base=base,fit=fit,fit_ids=fit_ids,
        low=Fidelity(sub(left),sub(right),li[:20],ri[:20],1),full=Fidelity(left,right,li,ri,4),seed=1,max_low=2,max_full=1)
    result=run_search(pool,mode='bcds',seed=1,budget=SearchBudget(2,1,1,4),
        low_scoring_identity=scorer.identities['low'],full_scoring_identity=scorer.identities['full'],
        low_row_ids=li[:20]+ri[:20],full_row_ids=li+ri,score=scorer)
    assert result['protocol_complete'] and result['charged_search_units']==6
    assert len(scorer.ledger)==3 and all(r['status']=='scored' for r in scorer.ledger)
    with pytest.raises(ValueError,match='duplicate'):scorer(pool.candidates[0],'low')
