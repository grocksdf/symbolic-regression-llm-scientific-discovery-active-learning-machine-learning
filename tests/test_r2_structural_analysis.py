import copy
import json
import numpy as np
import pytest
from hypothesis_mvp.discovery.r2_structural_analysis import (
    Block, Config, split_fit, run_search, evaluate_frozen, evidence_report,
    logpdf, mixture, calibrate_alpha, evaluate, substitute, grammar_backend,
    append_s2_evidence, verify_s2_evidence,
)


def fixture(kind='root', density=True):
    x=np.linspace(.2,6.,160)[:,None];z=x[:,0]
    y=z+z**(1/3) if kind=='root' else z+z**2
    p=z.copy();lp=logpdf(y,p,1.) if density else None
    # Interleave an untouched diagnosis block over the same domain.
    t=np.arange(len(y))%4!=0
    def b(mask,role):
        return Block(x[mask],y[mask],p[mask],tuple(str(i) for i in np.flatnonzero(mask)),role,'bank1',p[mask],None if lp is None else lp[mask])
    return split_fit(b(t,'fit'),19),b(~t,'diagnosis')


def search(blocks,**kw):
    return run_search(*blocks,config=Config(seed=19),parent_expr='x0',bank_expr='x0',**kw)

@pytest.mark.parametrize('kind',['root','square'])
def test_mixed_search_finds_synthetic_relation(kind):
    bs,d=fixture(kind);f=search(bs,arms=('grammar_direct','grammar_bank','grammar_residual'))
    r=evaluate_frozen(f,d,development_blocks=bs)
    assert r['arms']['grammar_bank']['candidate_mse']<1e-16
    assert r['arms']['grammar_residual']['candidate_mse']<1e-16
    assert r['arms']['grammar_bank']['fixed_bank_mixture_logscore_gain']>0
    assert all(a['raw_count']<=32 for a in f['arms'].values())
    assert len(f['arms']['grammar_bank']['backend_trace'][0]['attempts'])<=192


def test_legacy_real_backend():
    bs,d=fixture();f=search(bs,arms=('legacy_parent',));r=evaluate_frozen(f,d,development_blocks=bs)
    assert r['arms']['legacy_parent']['status']=='evaluated'
    assert f['arms']['legacy_parent']['backend_trace'][0]['backend']=='grammar-executable-g'


def test_augment_and_residual_exact_targets():
    bs,d=fixture();seen=[]
    def backend(X,y,cfg):
        seen.append((X.copy(),y.copy()));return [{'expression':'x0**(1/3)' if X.shape[1]==1 else 'x1+x0**(1/3)'}],{'backend':'test_double'}
    f=search(bs,arms=('e2e_direct','e2e_parent','e2e_bank','e2e_residual'),e2e=backend)
    for X,y in seen[:3]:np.testing.assert_allclose(y,X[:,0]+X[:,0]**(1/3))
    np.testing.assert_allclose(seen[2][0][:,1],seen[2][0][:,0]);np.testing.assert_allclose(seen[3][1],seen[3][0][:,0]**(1/3))
    assert f['arms']['e2e_bank']['records'][0]['status']=='scored'
    assert evaluate_frozen(f,d,development_blocks=bs)['arms']['e2e_bank']['candidate_mse']<1e-16


def test_no_bank_expression_is_hint_only():
    bs,_=fixture();f=run_search(*bs,arms=('e2e_bank',),e2e=lambda X,y,c:([{'expression':'x1+x0**(1/3)'}],{}))
    r=f['arms']['e2e_bank']['records'][0]
    assert r['status']=='hint_only' and 'analysis_only_selection_mse' in r
    assert f['arms']['e2e_bank']['winner_rank'] is None
    assert evidence_report(f)['arms']['e2e_bank']['analysis_only_hints']


def test_missing_e2e_fails_no_fallback():
    bs,_=fixture()
    with pytest.raises(RuntimeError,match='not configured'):search(bs,arms=('e2e_bank',))


def test_no_density_no_fake_logscore():
    bs,d=fixture(density=False);f=search(bs,arms=('grammar_bank',));r=evaluate_frozen(f,d,development_blocks=bs)
    assert f['objective']=='standalone_mse_only'
    assert r['arms']['grammar_bank']['fixed_bank_mixture_logscore_gain'] is None


def test_mixture_math_and_calibration():
    b=np.log([.1,.2,.3]);g=np.log([.4,.1,.2]);a=.25
    np.testing.assert_allclose(np.exp(mixture(b,g,a)),(1-a)*np.exp(b)+a*np.exp(g))
    assert calibrate_alpha(b,b-1,.5)==0
    assert calibrate_alpha(b,b+1,.5)==.5


def test_nonfinite_and_domain_rejected():
    x=np.array([[-2.],[-1.],[1.],[2.]])
    with pytest.raises(FloatingPointError):evaluate('x0**(1/3)',x)
    with pytest.raises(FloatingPointError):evaluate('log(x0)',x)
    with pytest.raises(ValueError):evaluate('__import__("os").system("echo unsafe")',x)
    with pytest.raises(ValueError):evaluate('x1',x)
    np.testing.assert_allclose(evaluate('x0**3',x),x[:,0]**3)


def test_materialization_not_string_substitution():
    assert substitute('x10 + x1',10,'x0**2')=='x0 ** 2 + x1'
    with pytest.raises(ValueError):substitute('x1',1,None)


def test_mismatched_bank_expression_rejected():
    bs,_=fixture()
    with pytest.raises(ValueError,match='does not reproduce'):run_search(*bs,bank_expr='x0**2')


def test_role_and_freeze_checks():
    bs,d=fixture();f=search(bs,arms=('grammar_bank',))
    altered=copy.deepcopy(f);altered['arms']['grammar_bank']['winner_rank']=None
    with pytest.raises(ValueError,match='hash'):evaluate_frozen(altered,d,development_blocks=bs)
    with pytest.raises(ValueError,match='roles'):run_search(bs[0],bs[1],d)
    with pytest.raises(ValueError,match='roles'):evaluate_frozen(f,bs[2],development_blocks=bs)
    b=bs[0];overlap=Block(b.X,b.y,b.bank,b.ids,'diagnosis',b.bank_id,b.parent,b.logp)
    with pytest.raises(ValueError,match='overlap'):evaluate_frozen(f,overlap,development_blocks=bs)


def test_selection_no_diagnosis_adaptation_and_prompt():
    bs,d=fixture();f=search(bs,arms=('grammar_bank',));old=f['freeze_hash'];r=evaluate_frozen(f,d,development_blocks=bs)
    dd=Block(d.X,d.y+1,d.bank,d.ids,d.role,d.bank_id,d.parent,d.logp)
    r2=evaluate_frozen(f,dd,development_blocks=bs)
    assert f['freeze_hash']==old and r['arms']['grammar_bank']['winner_rank']==r2['arms']['grammar_bank']['winner_rank']
    prompt,h=append_s2_evidence('Plan a structure',f);assert verify_s2_evidence(prompt,f)==h
    assert 'diagnosis_hash' not in prompt and 'diagnosis_mse' not in prompt
    with pytest.raises(ValueError):verify_s2_evidence(prompt[:-20],f)
    with pytest.raises(ValueError):append_s2_evidence(prompt,f)


def test_integer_fractional_mixed_fair_attempt_ceiling():
    bs,_=fixture();f=search(bs,arms=('grammar_integer','grammar_fractional','grammar_mixed'))
    for a in f['arms'].values():assert a['raw_count']<=32 and a['backend_trace'][0]['attempt_count']<=192
    fam=lambda a:{r['family'] for r in f['arms'][a]['backend_trace'][0]['attempts']}
    assert 'fractional_power' not in fam('grammar_integer') and 'integer_power' not in fam('grammar_fractional')
    assert {'fractional_power','integer_power'}<=fam('grammar_mixed')


def test_full_model_compiler_rejects_duplicate_and_budget_trace():
    bs,_=fixture();f=search(bs,arms=('e2e_direct',),e2e=lambda X,y,c:([{'expression':'x0+x0'},{'error':'tree mismatch'},{'expression':'x0+x0**(1/3)'}],{}))
    rr=f['arms']['e2e_direct']['records']
    assert rr[0]['status']=='rejected' and rr[1]['status']=='export_rejected' and rr[2]['status']=='scored'


def test_hybrid_preserves_both_sources():
    bs,_=fixture();f=search(bs,arms=('hybrid_bank',),e2e=lambda X,y,c:([{'expression':'x0**2'}],{}))
    assert {r['source'] for r in f['arms']['hybrid_bank']['records']}=={'grammar','e2e'}


def test_bad_roles_ids_nonfinite():
    b=fixture()[0][0]
    with pytest.raises(ValueError):Block(b.X,b.y,b.bank,b.ids,'reporting','b')
    with pytest.raises(ValueError):Block(b.X,b.y,b.bank,('a',)*len(b.y),'fit','b')
    with pytest.raises(ValueError):Block(b.X,b.y*np.nan,b.bank,b.ids,'fit','b')


def test_analysis_hint_held_out_without_bank_expression():
    bs,d=fixture();f=run_search(*bs,arms=('e2e_bank',),e2e=lambda X,y,c:([{'expression':'x1+x0**(1/3)'}],{}))
    r=evaluate_frozen(f,d,development_blocks=bs)['arms']['e2e_bank']
    assert r['status']=='no_scored_candidate'
    assert r['analysis_hint']['mse']<1e-16


def test_bank_mean_expression_exact_and_validated():
    from hypothesis_mvp.discovery.r2_structural_analysis import bank_mean_expression
    e=bank_mean_expression(['x0','x0**2'],[.3,.7],1);x=np.linspace(1,2,10)[:,None]
    np.testing.assert_allclose(evaluate(e,x),.3*x[:,0]+.7*x[:,0]**2)
    with pytest.raises(ValueError):bank_mean_expression(['x0'],[.5],1)


def test_backend_failure_is_not_grammar_fallback():
    bs,d=fixture()
    def fail(X,y,c):raise RuntimeError('worker failed')
    f=search(bs,arms=('e2e_bank','grammar_bank'),e2e=fail)
    assert f['arms']['e2e_bank']['status']=='backend_failed'
    assert f['arms']['e2e_bank']['records']==[]
    r=evaluate_frozen(f,d,development_blocks=bs)
    assert r['arms']['e2e_bank']['status']=='backend_failed'
    assert r['arms']['grammar_bank']['status']=='evaluated'
