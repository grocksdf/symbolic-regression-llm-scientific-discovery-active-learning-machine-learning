import ast
import math
import numpy as np
import pytest
from hypothesis_mvp.discovery import bcsc_semantic_completion as c
from hypothesis_mvp.discovery import r2_structural_analysis as r


def blocks(task='cube',n=100,seed=1):
    rng=np.random.default_rng(seed);out=[]
    for role in ('fit','calibration','selection','diagnosis'):
        X=rng.uniform(.3,4,(n,2));x=X[:,0];p=x
        y=x+x**(1/3) if task=='cube' else x+x*x
        out.append(r.Block(X,y,p,tuple(f'{role}:{i}' for i in range(n)),role,'demo',p,r.logpdf(y,p,1.)))
    return tuple(out)


def cfg(**kwargs):return r.Config(**{'proposal_cap':12,'grammar_attempt_cap':64,'beam_width':4,'max_input_points':64,**kwargs})


@pytest.mark.parametrize('expression', ['x0+H0','x0*x1-H0/x1','-H0*x1+2','(x0+H0)*x1','H0'])
def test_affine_symbolic_decomposition(expression):
    X=np.random.default_rng(4).uniform(.1,3,(40,2));t=c.Template('t',expression,(0,1))
    _,a,b=c.validate_template(t,2)
    for z in ('x1**2','sin(x0)'):
        pred=r.evaluate(c.fill_template(t,z,2),X)
        np.testing.assert_allclose(pred,r.evaluate(a,X)+r.evaluate(b,X)*r.evaluate(z,X),atol=1e-12)


@pytest.mark.parametrize('expression',['H0+H0','exp(H0)','1/H0','H0**2','x0','H0+__import__("os")','x9+H0','H0(x0)'])
def test_invalid_holes(expression):
    with pytest.raises((ValueError,SyntaxError)):c.validate_template(c.Template('t',expression,(0,)),2)


def test_variable_contract_and_llm_json():
    data={'templates':[{'id':'one','expression':'x0+H0','variables':[1],'max_nodes':20}]}
    ts=c.parse_template_response(data,2);assert ts[0].source=='llm'
    assert 'x1' in c.fill_template(ts[0],'x1**2',2)
    with pytest.raises(ValueError):c.fill_template(ts[0],'x0',2)
    with pytest.raises(ValueError):c.fill_template(ts[0],'2',2)
    with pytest.raises(ValueError):c.parse_template_response({'templates':[dict(data['templates'][0],extra=1)]},2)
    with pytest.raises(ValueError):c.parse_template_response({'templates':data['templates']*2},2)


def test_program_templates_include_new_skeleton_and_affine_only():
    ts=c.program_templates(2,'x0+sin(x1)',c.Settings(max_templates=4))
    assert ts[0].expression=='H0';assert any('sin(x1)' in t.expression for t in ts[1:]);assert len(ts)<=4
    for t in ts:c.validate_template(t,2)


def test_intervals_and_exact_utility():
    y=np.array([1.,1.,1.,1.]);a=np.zeros(4);b=np.array([2.,-2.,0.,1.]);lp=np.array([-2.,-2.,-5.,2.]);s=.5;alpha=.2;tau=.1
    rows=c.semantic_intervals(y,a,b,lp,s,alpha,tau)
    assert [v['status'] for v in rows]==['bounded','bounded','all_values','infeasible']
    for i in (0,1):
        for z in (rows[i]['lower'],rows[i]['upper']):
            assert c.gain_rows(y[i:i+1],a[i:i+1]+b[i:i+1]*z,lp[i:i+1],s,alpha)[0]==pytest.approx(tau,abs=1e-12)
    assert c.semantic_intervals([1.],[0.],[0.],[2.],s,alpha)[0]['status']=='infeasible_constant'


def test_bank_utility_stable_and_responsibility_curvature():
    y=np.array([1.,1.]);lp=np.array([-1000.,0.]);a=.2;s=.7
    g=c.gain_rows(y,y,lp,s,a);assert np.isfinite(g).all() and g[0]>g[1]
    rho=c.responsibility_at_target(lp,s,a);assert rho[0]>rho[1]>0
    h=1e-4;fd=(c.gain_rows(y,y+h,lp,s,a)-2*g+c.gain_rows(y,y-h,lp,s,a))/h**2
    np.testing.assert_allclose(fd,-rho/s**2,atol=1e-4)


def test_gain_agrees_with_r2_mixture():
    y=np.array([1.,2.,3.]);p=np.array([.5,2.1,2.9]);lp=np.array([-2.,-4.,-1.]);s=.8;a=.3
    np.testing.assert_allclose(c.gain_rows(y,p,lp,s,a),r.mixture(lp,r.logpdf(y,p,s),a)-lp)


def test_augmented_fragments_not_misrepresented_as_standalone():
    lib=c.fragment_library(['x2+sin(x1)'],2,augmented=True)
    assert 'sin(x1)' in lib and 'x2' not in lib and 'x2 + sin(x1)' not in lib


def test_three_arms_freeze_diagnosis_and_budget():
    b=blocks();config=cfg();settings=c.Settings(max_templates=2)
    frozen=c.run_search(*b[:3],config=config,settings=settings,parent_expression='x0',bank_expression='x0')
    assert set(frozen['arms'])==set(c.ARMS)
    for name in ('bcsc','ordinary_completion'):
        arm=frozen['arms'][name];assert arm['grammar_attempt_count']<=config.grammar_attempt_cap
        assert arm['final_candidate_attempts']<=config.proposal_cap
        assert arm['winners']['predictive'] is not None
        assert arm['winners']['standalone'] is not None
        assert any(x['status']=='scored' and x['construction_status']=='verified' for x in arm['records'])
    out=c.evaluate_frozen(frozen,b[3],development_blocks=b[:3]);assert out['arms']['bcsc']['paths']['predictive']['status']=='evaluated'
    assert c.candidate_pool(frozen)['bcsc']
    frozen['anchor_sigma']=999
    with pytest.raises(ValueError):c.evaluate_frozen(frozen,b[3],development_blocks=b[:3])


def test_missing_log_density_fails_closed_and_role_overlap_rejected():
    fit,cal,sel,diag=blocks()
    without=[r.Block(x.X,x.y,x.bank,x.ids,x.role,x.bank_id,x.parent) for x in (fit,cal,sel)]
    with pytest.raises(ValueError,match='densities'):c.run_search(*without)
    overlap=r.Block(fit.X,fit.y,fit.bank,fit.ids,'calibration',fit.bank_id,fit.parent,fit.logp)
    with pytest.raises(ValueError,match='overlap'):c.run_search(fit,overlap,sel)
    with pytest.raises(ValueError):c.run_search(fit,diag,sel)


def test_bank_condition_changes_search_trajectory():
    rng=np.random.default_rng(22);X=rng.uniform(.3,4,(220,1));x=X[:,0]
    y=np.where(x<2.1,5*x,1.3*x*x);bank=np.where(x<2.1,y,0.)
    f=r.Block(X,y,bank,tuple(map(str,range(len(x)))),'fit','b',None,r.logpdf(y,bank,.4))
    t=c.Template('root','H0',(0,));config=cfg(grammar_attempt_cap=22,proposal_cap=4,beam_width=3,max_input_points=100);settings=c.Settings(max_templates=1,r2_arm='grammar_direct')
    ordinary,ot,_=c._search_template(t,f,config,settings,'ordinary_completion',2.,22,4,[],None)
    bank,bt,_=c._search_template(t,f,config,settings,'bcsc',2.,22,4,[],None)
    assert bt['rho_range'][0]<bt['rho_range'][1]
    assert [a['expression'] for a in ot['attempts']]!=[a['expression'] for a in bt['attempts']]
    assert [a[1] for a in ordinary]!=[a[1] for a in bank]


def test_e2e_adapter_target_variable_mapping_and_holdout():
    b=blocks('square',n=180);calls=[]
    def e2e(X,y,config):
        calls.append((X.copy(),y.copy()));return [{'expression':'x0**2','family':'stub'}],{'backend':'test_double'}
    t=c.Template('t','x0+H0',(0,))
    settings=c.Settings(backend='e2e',r2_arm='grammar_parent',max_templates=1)
    f=c.run_search(*b[:3],config=cfg(max_input_points=48),settings=settings,parent_expression='x0',templates=[t],e2e=e2e)
    assert len(calls)==2
    for X,y in calls:assert X.shape[1]==1;np.testing.assert_allclose(y,X[:,0]**2,atol=1e-12)
    for name in ('bcsc','ordinary_completion'):
        a=f['arms'][name];tr=a['search_trace'][0];assert tr['e2e']['status']=='returned';assert not set(tr['e2e']['row_ids'])&set(tr['inner_validation_ids']);assert a['winners']['standalone'] is not None
    assert c._remap_fragment('x0+x1',(1,0)) in ('x1 + x0','x1+x0')


def test_e2e_backend_error_preserved_no_silent_fallback():
    def failure(*a):raise RuntimeError('test timeout')
    b=blocks();s=c.Settings(backend='e2e',r2_arm='grammar_parent',max_templates=1)
    f=c.run_search(*b[:3],config=cfg(),settings=s,parent_expression='x0',e2e=failure)
    for name in ('bcsc','ordinary_completion'):
        a=f['arms'][name];assert a['winners']['predictive'] is None;assert a['search_trace'][0]['e2e']['status']=='backend_failed'


def test_optional_r2_fragment_reuse_and_restricted_library():
    b=blocks();s=c.Settings(max_templates=1,reuse_r2_fragments=True,max_library_fragments=5)
    f=c.run_search(*b[:3],config=cfg(),settings=s,parent_expression='x0',library_expressions=['x1+log(x0)'])
    assert len(f['library'])<=5 and 'x0' in f['library']
    for g in f['library']:r.parse(g,2)


def test_unregistered_fragment_domains_are_not_protected():
    t=c.Template('t','H0',(0,));x=np.array([[-1.],[1.]])
    with pytest.raises(FloatingPointError):r.evaluate(c.fill_template(t,'log(x0)',1),x)


@pytest.mark.parametrize('unit', [1e-18, 1.0, 1e18])
def test_affine_hole_identifiability_is_invariant_to_fragment_units(unit):
    x = np.linspace(-1., 1., 40)
    y = 2. + 3. * x
    a, b = np.zeros_like(x), np.ones_like(x)
    weight = np.linspace(.1, 1., len(x))
    coeff = c._weighted_affine(a, b, unit*x, y, weight)
    np.testing.assert_allclose(coeff[0] + coeff[1]*unit*x, y, atol=2e-14)
    with pytest.raises(ValueError, match='rank-deficient'):
        c._weighted_affine(a, b, np.full_like(x, unit), y, weight)


@pytest.mark.parametrize('backend, expected_status', [
    ('e2e', 'backend_failed'), ('hybrid', 'partial_backend_failure')])
def test_backend_accounting_survives_to_diagnosis(backend, expected_status):
    b = blocks()
    def timeout(*args):
        raise TimeoutError('worker timed out')
    frozen = c.run_search(*b[:3], config=cfg(), parent_expression='x0',
                          settings=c.Settings(backend=backend, max_templates=1), e2e=timeout)
    diag = c.evaluate_frozen(frozen, b[3], development_blocks=b[:3])
    for name in ['ordinary_completion', 'bcsc']:
        arm = frozen['arms'][name]
        assert arm['e2e_failure_count'] == arm['e2e_call_count'] == 1
        assert arm['status'] == diag['arms'][name]['search_status'] == expected_status
        assert diag['arms'][name]['paths']['predictive']['status'] == (
            'backend_failed' if backend == 'e2e' else 'evaluated')


def test_restricted_e2e_feature_map_preserves_tree_evidence_for_each_rank():
    b = blocks()
    def ranked(X, y, config):
        return [
            {'upstream_rank': 1, 'expression': 'x1-x0', 'raw_tree': 'sub(x1, x0)'},
            {'upstream_rank': 2, 'error': 'unexportable', 'raw_tree': 'unavailable'},
        ], {'backend': 'unit test'}
    template = c.Template('swapped', 'H0', (1, 0))
    frozen = c.run_search(*b[:3], config=cfg(), settings=c.Settings(backend='e2e'),
                          templates=[template], parent_expression='x0', e2e=ranked)
    for name in ['ordinary_completion', 'bcsc']:
        trace = frozen['arms'][name]['search_trace'][0]
        assert trace['e2e']['local_variable_to_global'] == [1, 0]
        first, second = trace['attempts']
        assert first['variable_remap_verified']
        assert first['expression'] == 'x0 - x1'
        assert first['upstream_record']['raw_tree'] == 'sub(x1, x0)'
        assert second['status'] == 'rejected'
        assert second['upstream_record']['upstream_rank'] == 2
        assert second['upstream_record']['error'] == 'unexportable'


def test_hole_with_insufficient_inverse_rows_is_not_backend_failure():
    x = np.zeros((100, 2))
    x[:, 0] = np.linspace(1, 2, len(x))
    x[:2, 1] = 1
    y = x[:, 0]**2
    fit = r.Block(x, y, np.zeros_like(y), tuple(map(str, range(len(y)))),
                  'fit', 'fixture', logp=r.logpdf(y, np.zeros_like(y), 1.))
    def unexpected(*args):
        raise AssertionError('uninvertible target sent to the worker')
    template = c.Template('sparse', 'x1*H0', (0,))
    _, trace, _ = c._search_template(template, fit, cfg(), c.Settings(backend='e2e'),
                                     'bcsc', 1., 20, 4, [], unexpected)
    assert trace['e2e']['status'] == 'input_unavailable'
    assert not trace['e2e']['call_attempted']


def test_validation_responses_do_not_set_search_anchor():
    from dataclasses import replace
    b = blocks('square')
    config = cfg()
    settings = c.Settings(max_templates=1)
    old = c.run_search(*b[:3], config=config, settings=settings, parent_expression='x0')
    target = b[0].y.copy()
    train, valid, _ = c._inner_split(len(target), config)
    target[valid] += 1000.
    modified = replace(b[0], y=target, logp=r.logpdf(target, b[0].bank, 1.))
    new = c.run_search(modified, *b[1:3], config=config, settings=settings, parent_expression='x0')
    assert new['anchor_fit_ids'] == old['anchor_fit_ids'] == [b[0].ids[j] for j in train]
    assert new['anchor_sigma'] == old['anchor_sigma']


def test_bank_density_alone_changes_beam_extensions():
    # Same X, responses, Bank mean, seed, primitive pool and candidate budget.
    x = np.linspace(-2., 2., 240)
    y = np.where(x < 0., np.sin(x), x**2)
    config = cfg(grammar_attempt_cap=22, max_input_points=124, beam_width=3)
    settings = c.Settings(max_templates=1, r2_arm='grammar_direct')
    template = c.Template('root', 'H0', (0,))
    def attempted(mode, lp):
        fit = r.Block(x[:, None], y, np.zeros_like(y), tuple(map(str, range(len(x)))),
                      'fit', 'fixture', logp=lp)
        _, trace, _ = c._search_template(template, fit, config, settings, mode,
                                         .2, 22, 4, [], None)
        return [row['expression'] for row in trace['attempts']]
    # Only the predictive densities of the two subdomains are interchanged.
    lp = np.where(x < 0., -12., 3.)
    other_lp = lp[::-1].copy()
    assert attempted('ordinary_completion', lp) == attempted('ordinary_completion', other_lp)
    first = attempted('bcsc', lp)
    second = attempted('bcsc', other_lp)
    assert first != second
    initial = (22 + 1) // 2
    assert first[:initial] == second[:initial]
    assert any(a != b for a, b in zip(first[initial:], second[initial:]))


def test_recursive_grammar_reuses_new_subexpressions_under_same_budget():
    X = np.random.default_rng(148).uniform(0.4, 3.0, size=(128, 3))
    y = X[:, 0] / X[:, 1]
    bank = np.zeros_like(y)
    fit = r.Block(X, y, bank, tuple(f'fit:{i}' for i in range(len(y))),
                  'fit', 'fixture', logp=r.logpdf(y, bank, 1.))
    config = cfg(grammar_depth=3, beam_width=12, grammar_attempt_cap=384)
    template = c.Template('root', 'H0', (0, 1, 2))

    def search(composition, block=fit):
        _, trace, _ = c._search_template(
            template, block, config, c.Settings(grammar_composition=composition),
            'ordinary_completion', 1., config.grammar_attempt_cap, config.proposal_cap, [], None)
        assert trace['grammar_attempts'] <= config.grammar_attempt_cap
        return trace['attempts']

    legacy = search('legacy')
    recursive = search('recursive')
    assert not any(row['family'] == 'quotient' for row in legacy)
    assert any(row['family'] == 'quotient' and row['status'] == 'scored' for row in recursive)
    second_layer = {
        ast.dump(ast.parse(row['expression'], mode='eval').body)
        for row in recursive if row['grammar_depth'] == 2 and row['status'] == 'scored'
    }
    third_layer_quotients = [
        ast.parse(row['expression'], mode='eval').body for row in recursive
        if row['grammar_depth'] == 3 and row['family'] == 'quotient' and row['status'] == 'scored'
    ]
    assert any(ast.dump(quotient.left) in second_layer or ast.dump(quotient.right) in second_layer
               for quotient in third_layer_quotients)
    assert recursive == search('recursive')

    singular_X = X.copy()
    singular_X[-1, 1] = 0.
    singular = r.Block(singular_X, y, bank, fit.ids, 'fit', 'fixture', logp=fit.logp)
    assert any(row['family'] == 'quotient' and row['status'] == 'rejected'
               and 'divide by zero' in row['reason'] for row in search('recursive', singular))
