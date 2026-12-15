from types import SimpleNamespace
from dataclasses import replace
import pytest
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.diagnostic_edit_alignment import bind_target,audit_alignment

def fixture():
    plan=SimpleNamespace(identity='p',bank_identity='b')
    d={'bank_identity':'b','probe_evidence':[{'probe':'x0*x2','advisory_location_signal':True}]}
    d['identity']=digest(d)
    return plan,d,bind_target(plan,d,'x0*x2')

@pytest.mark.parametrize('expr,status',[
    ('x0*x2','introduced_exact_monomial_witness'),
    ('2*x2*x0','introduced_exact_monomial_witness'),
    ('x0+x2','no_exact_witness_unresolved'),
    ('x0*x1','no_exact_witness_unresolved'),
    ('sin(x0+x2)','no_exact_witness_unresolved')])
def test_interaction_requires_product_witness_not_variable_cooccurrence(expr,status):
    p,d,b=fixture();r=audit_alignment(b,p,d,{'plan_id':'p','expression':expr,'parent_expression':'x0'})
    assert r['status']==status and not r['predictive_repair_proven'] and not r['admission_authority']

def test_existing_witness_not_new_repair():
    p,d,b=fixture();r=audit_alignment(b,p,d,{'plan_id':'p','expression':'2*x0*x2','parent_expression':'x0*x2'})
    assert r['status']=='witness_already_present'

def test_stale_target_and_wrong_candidate_rejected():
    p,d,b=fixture()
    with pytest.raises(ValueError):audit_alignment(replace(b,plan_id='other'),p,d,None)
    with pytest.raises(ValueError):bind_target(p,d,'x0*x1')
    with pytest.raises(ValueError):audit_alignment(b,p,d,{'plan_id':'other'})
