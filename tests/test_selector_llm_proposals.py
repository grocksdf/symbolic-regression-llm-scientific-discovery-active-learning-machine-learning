"""Synthetic contract checks; provider transport is replaced, no efficacy."""
from types import SimpleNamespace
import json
import numpy as np
import pytest
from scripts import selector_llm_proposals as module


def test_fixed_budget_training_only_collection(monkeypatch,tmp_path):
    monkeypatch.setattr(module,'_key',lambda p:'not-a-real-key')
    calls=[]
    def complete(self,*,system_message,payload):
        calls.append(payload)
        c=payload['call_index']
        return {'candidates':[{'equation':f'x0**{c*4+i+1}','parent_index':0,'rationale':'test'} for i in range(4)]}, {
            'provider_outcomes':[{'provider_http_status':200,'provider_prompt_tokens':10,'provider_completion_tokens':20}]}
    monkeypatch.setattr(module.ProposalRuntime,'complete_json',complete)
    fit=SimpleNamespace(X=np.arange(1.,41.)[:,None],y=np.arange(1.,41.))
    plans,audits=module.generate({'provider_url':'https://example.test/v1','provider_model':'test','provider_env':'unused','thinking_type':'enabled','reasoning_effort':'low'},
        {'E0_rows':[{'expression':'x0'}]},fit,[{'id':'r'}],tmp_path/'collection')
    assert len(calls)==8 and len(plans)==32 and len(audits)==8
    assert all(set(c)=={'contract','call_index','parents','n_features','training_examples','previous_equations','allowed_parent_indices'} for c in calls)
    assert (tmp_path/'collection'/'COLLECTION_FROZEN.json').exists()
    assert len({p.identity for p in plans})==32
    assert audits[0]['prompt_tokens']==10


def test_transport_failure_preserves_request_and_response(monkeypatch,tmp_path):
    monkeypatch.setattr(module,'_key',lambda p:'not-a-real-key')
    monkeypatch.setattr(module.ProposalRuntime,'complete_json',lambda *a,**k: ({'candidates':[]},{'provider_outcomes':[{'provider_http_status':429}]}))
    with pytest.raises(ValueError,match='provider failure'):
        module.generate({'provider_url':'https://example.test/v1','provider_model':'test','provider_env':'unused','thinking_type':'enabled','reasoning_effort':'low'},
            {'E0_rows':[{'expression':'x0'}]},SimpleNamespace(X=np.ones((2,1)),y=np.ones(2)),[{'id':'r'}],tmp_path/'bad')
    assert (tmp_path/'bad'/'RESPONSE_00.json').exists()
    assert not (tmp_path/'bad'/'COLLECTION_FROZEN.json').exists()


def test_score_blind_pool_budget_preserves_unscored_alternatives():
    from scripts.run_predictive_plan_matrix import selection_blocks
    for size in range(4,100):
        assert 2*selection_blocks(size)<=size/2
        assert 1<=selection_blocks(size)<=8
    for size in (0,1,2,3):
        with pytest.raises(ValueError): selection_blocks(size)


def test_bad_parent_rejects_candidate_without_remapping_or_aborting_batch(monkeypatch,tmp_path):
    monkeypatch.setattr(module,'_key',lambda p:'not-a-real-key')
    def complete(*a,**kw):
        return {'candidates':[{'equation':'x0','parent_index':i,'rationale':'test'} for i in range(4)]},{'provider_outcomes':[{'provider_http_status':200}]}
    monkeypatch.setattr(module.ProposalRuntime,'complete_json',complete)
    plans,audits=module.generate({'provider_url':'https://example.test/v1','provider_model':'test','provider_env':'unused','thinking_type':'enabled','reasoning_effort':'low'},
        {'E0_rows':[{'expression':'x0'}]},SimpleNamespace(X=np.ones((2,1)),y=np.ones(2)),[{'id':'r'}],tmp_path/'partial')
    assert len(plans)==8
    frozen=json.loads((tmp_path/'partial'/'COLLECTION_FROZEN.json').read_text())
    assert len(frozen['rejections'])==24 and len(audits)==8


def _generation_fixture():
    from hypothesis_mvp.data.roles import DataRole, RoleDataset
    from hypothesis_mvp.discovery.bank_search_feedback import feedback_from_posterior
    from hypothesis_mvp.discovery.pcpi_adapter import freeze_expanded_formula_model, EXPANDED_FORMULA_POLICY
    from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior
    x=np.linspace(-1.,1.,24)[:,None]
    fit=RoleDataset(DataRole.DEVELOPMENT,x,1.+x[:,0]+.2*x[:,0]**2)
    rows=[{'expression':'x0','source':'fixture'}]
    model=freeze_expanded_formula_model(rows,n_features=1,prior=NormalInverseGammaPrior(),
        exploration_identity=module.digest('correctness-fixture'),coefficient_policy=EXPANDED_FORMULA_POLICY,minimum_supports=1)
    engine=model.engine(model.stable_hash)
    feedback=feedback_from_posterior(engine,engine.fit_batch(fit.X,fit.y),fit,
        search_row_ids=tuple(f'fit-{i}' for i in range(len(x))),forbidden_row_ids=('sealed-0',),
        bank_identity=model.stable_hash,include_bank_inventory=True,diagnostic_axes=(0,))
    return fit,rows,feedback


def test_local_is_in_every_request_before_generation_and_blind_shares_inventory(monkeypatch,tmp_path):
    fit,rows,feedback=_generation_fixture()
    monkeypatch.setattr(module,'_key',lambda p:'not-a-real-key')
    calls=[]
    def complete(*args,**kwargs):
        payload=kwargs['payload'];calls.append(payload)
        assert payload['bank_predictive_search_feedback']['diagnostic_scope']=='local'
        assert (tmp_path/'local'/'GENERATION_CONTEXT_FROZEN.json').exists()
        return {'candidates':[{'equation':'x0','parent_index':0,'rationale':'fixture'} for _ in range(4)]}, {
            'provider_outcomes':[{'provider_http_status':200}]}
    monkeypatch.setattr(module.ProposalRuntime,'complete_json',complete)
    freeze={'provider_url':'https://example.test/v1','provider_model':'test','provider_env':'unused',
            'thinking_type':'enabled','reasoning_effort':'low','proposal_context_contract':module.CONTEXT_CONTRACT,
            'proposal_context_mode':'local'}
    args={'feedback':feedback,'expected_bank_identity':feedback.bank_identity,'forbidden_row_ids':('sealed-0',)}
    module.generate(freeze,{'E0_rows':rows},fit,[{'id':'r'}],tmp_path/'local',**args)
    assert len(calls)==8
    local=calls[0]['bank_predictive_search_feedback']
    blind=module.generation_feedback_packet({**freeze,'proposal_context_mode':'blind'},fit,**args)
    assert local['regions'] and local['global_summary'] is None
    assert blind['regions']==[] and blind['global_summary'] is None
    assert local['bank_inventory']==blind['bank_inventory']
    assert local['bank_inventory_identity']==blind['bank_inventory_identity']
    assert all(c['allowed_parent_indices']==[0] for c in calls)


@pytest.mark.parametrize('defect',['rows','bank','overlap','contract','role'])
def test_bad_generation_context_rejected_before_credentials_or_transport(defect,monkeypatch,tmp_path):
    fit,rows,feedback=_generation_fixture()
    freeze={'proposal_context_contract':module.CONTEXT_CONTRACT,'proposal_context_mode':'local'}
    args={'feedback':feedback,'expected_bank_identity':feedback.bank_identity,'forbidden_row_ids':('sealed-0',)}
    if defect=='rows': fit=SimpleNamespace(X=fit.X,y=fit.y+1.)
    elif defect=='role':
        from hypothesis_mvp.data.roles import DataRole, RoleDataset
        fit=RoleDataset(DataRole.VALIDATION,fit.X,fit.y)
    elif defect=='bank': args['expected_bank_identity']='wrong-bank'
    elif defect=='overlap': args['forbidden_row_ids']=('fit-0',)
    else: freeze['proposal_context_contract']='unregistered'
    def forbidden(*args,**kwargs): raise AssertionError('provider/credential accessed')
    monkeypatch.setattr(module,'_key',forbidden)
    monkeypatch.setattr(module.ProposalRuntime,'complete_json',forbidden)
    with pytest.raises(ValueError):
        module.generate(freeze,{'E0_rows':rows},fit,[{'id':'r'}],tmp_path/'bad',**args)
    assert not (tmp_path/'bad').exists()


def test_legacy_cannot_silently_receive_feedback():
    fit,_,feedback=_generation_fixture()
    with pytest.raises(ValueError,match='legacy generation'):
        module.generation_feedback_packet({},fit,feedback=feedback)
