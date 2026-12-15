"""Algebraic contract checks; no provider/data/effect experiment."""
import pytest
from scripts import structured_edit_protocol as protocol
from scripts import structured_prompt_codec as codec
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support as support


@pytest.mark.parametrize('left,right',[
    ('2*x0+3*sin(x1)','-9*x0+7*sin(x1)'),
    ('sin(1.7*x0)','4*sin(1.7*x0)'),
    ('x0/(1+x1**2)','-3*x0/(1+x1**2)')])
def test_outer_amplitude_changes_are_not_new_support(left,right):
    assert support(left,2)==support(right,2)


@pytest.mark.parametrize('left,right',[
    ('sin(1.7*x0)','sin(2.1*x0)'),
    ('x0/(1+x1**2)','x0/(2+x1**2)')])
def test_inner_constant_changes_remain_different_basis(left,right):
    assert support(left,2)!=support(right,2)


@pytest.mark.parametrize('formula',['x0+x0','2*x0-3*x0','sin(x0)+4*sin(x0)','x0+x1+x0**2+x0'])
def test_duplicate_and_cancellation_checks_not_relaxed(formula):
    with pytest.raises(ValueError,match='duplicate or cancelling'):support(formula,2)


def test_provider_gets_same_fitting_rules_for_both_stages(tmp_path):
    class Provider:
        def __init__(self):self.calls=[]
        def complete_json(self,*,system_message,payload):
            self.calls.append(payload)
            assert payload['fitting_contract']==codec.fitting_contract()
            if payload['stage']=='propose':
                value={'plans':[{'parent_index':0,'site_path':[1],'materials':[],
                                 'operation':'replace','rationale':'synthetic'}]}
            else:value={'plan_id':payload['plan_id'],'replacement':'sin(1.7*x1)'}
            return value,{'provider_outcomes':[{'provider_http_status':200}]}
    p=Provider();catalog=protocol.build_catalog([{'expression':'x0+x1'}],2,'fixture',0)
    plans,_=protocol.propose(p,catalog,{'regions':[]},tmp_path/'plan',count=1)
    candidate,_=protocol.execute(p,plans[0],catalog,{'regions':[]},tmp_path/'edit',[plans[0].identity])
    assert support(candidate['expression'],2)==support('x0+sin(1.7*x1)',2)
    assert len(p.calls)==2
