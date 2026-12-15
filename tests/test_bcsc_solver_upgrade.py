import copy
import math
import numpy as np
import pytest
from hypothesis_mvp.discovery import bcsc_solver_upgrade as c, bcsc_semantic_completion as b, r2_structural_analysis as r


def blocks():
    rng=np.random.default_rng(4401);out=[]
    for role,n in [('fit',96),('calibration',36),('selection',36),('diagnosis',40)]:
        X=rng.uniform(.5,4.,(n,2));y=X[:,0]+X[:,1]**(1/3);p=X[:,0]
        out.append(r.Block(X,y,p,tuple(f'{role}:{i}' for i in range(n)),role,'fixture',p,r.logpdf(y,p,1.)))
    return tuple(out)


def request(mode='bank'):
    X=np.array([[1.,2.],[2.,3.],[3.,4.],[4.,5.]])
    return {'backend':'pysr','objective':mode,'X':X.tolist(),'y':[1.,2.,5.,8.],'a':[1.,1.,1.,1.],'b':[0.,1.,2.,-1.],
            'bank_logp':[-.1,-5.,-1.,-10.],'sigma':1.4,'alpha':.2,'seed':4,
            'limits':{'max_evals':500,'niterations':5,'populations':2,'population_size':10,'ncycles_per_iteration':10,'maxsize':20},
            'binary':['+','-','*','/'],'unary':['square','sin','positive_cbrt'],'export_cap':12,'node_cap':40}


def record(req,expr):
    X,y,a,bb,lp=c.validate_request(req);p=r.evaluate(expr,X)
    return {'expression':expr,'prediction':p.tolist(),'search_loss':c.objective(y,p,a,bb,lp,req['sigma'],req['alpha'],req['objective'])}


def fake(req):
    exprs=['x0','x0**(1/3)','x0**2','sin(x0)']
    if len(req['X'][0])>1:exprs+=['x0+x1**(1/3)']
    return {'request_hash':r.digest(req),'candidates':[record(req,e) for e in exprs],
            'metadata':{'test_double':True}}


@pytest.mark.parametrize('sigma,alpha',[(.01,.01),(1.,.2),(5.,.49)])
def test_exact_shift(sigma,alpha):
    rng=np.random.default_rng(1);y=rng.normal(size=80);p=rng.normal(size=80);lp=rng.uniform(-20,2,80)
    expected=r.mixture(lp,r.logpdf(y,y,sigma),alpha)-r.mixture(lp,r.logpdf(y,p,sigma),alpha)
    np.testing.assert_allclose(c.shifted_bank_loss(y,p,lp,sigma,alpha),expected,atol=2e-13,rtol=2e-12)


def test_extreme_density_and_perfect_match():
    y=np.array([1.,1.,1.]);lp=np.array([-1e15,1000.,-1000.])
    v=c.shifted_bank_loss(y,y+1,lp,1.,.2)
    assert np.isfinite(v).all();assert v[0]==pytest.approx(.5);assert v[1]==0.;assert np.all(c.shifted_bank_loss(y,y,lp,1.,.2)==0)


def test_bank_loss_can_reverse_search_ranking():
    y=np.zeros(4);lp=np.array([0.,0.,-20.,-20.]);p=np.array([0.,0.,1.,1.]);q=np.array([2.,2.,0.,0.])
    assert r._mse(y,p)<r._mse(y,q)
    assert np.mean(c.shifted_bank_loss(y,p,lp,1.,.2))>np.mean(c.shifted_bank_loss(y,q,lp,1.,.2))


def test_julia_loss_contains_real_row_order_guard_and_fixed_density_not_feature():
    q=request();text=c.julia_loss(q)
    assert 'dataset.X != XX' in text and 'dataset.y != Y' in text
    assert 'reshape(Float64[1,2,2,3,3,4,4,5], 2, 4)' in text
    assert 'B .* z' in text and 'gap = lin' in text
    assert 'gap = lin' not in c.julia_loss(request('ordinary'))


@pytest.mark.parametrize('change',[{'X':[[1.],[2.]]},{'bank_logp':[0.]},{'sigma':0.},{'alpha':1.},{'binary':['evil(x)']},{'unary':['evil']},{'extra':'truth'}])
def test_bad_request(change):
    q={**request(),**change}
    with pytest.raises(ValueError):c.validate_request(q)


def test_export_guard_and_registered_variables():
    q=request();e=record(q,'x1**(1/3)');text,loss,err=c.verify_export(q,e)
    assert text and err==0.;assert loss==pytest.approx(e['search_loss'])
    with pytest.raises(ValueError,match='loss mismatch'):c.verify_export(q,{**e,'search_loss':e['search_loss']+1})
    with pytest.raises(ValueError,match='prediction mismatch'):c.verify_export(q,{**e,'prediction':[9.]*4})
    with pytest.raises(ValueError):c.verify_export(q,{**e,'expression':'x2'})
    with pytest.raises(ValueError):c.verify_export(q,{**e,'expression':'__import__("os").getcwd()'})


def test_signed_cbrt_not_silently_protected():
    q=request();q['X'][0][0]=-1.
    with pytest.raises((ValueError,FloatingPointError)):c.verify_export(q,{'expression':'positive_cbrt(x0)','prediction':[-1.,1.,1.,1.],'search_loss':0.})


def test_equal_b_c_skeletons_variables_and_caps():
    f,ca,s,d=blocks();calls=[]
    def backend(req):calls.append(copy.deepcopy(req));return fake(req)
    ts=[b.Template('one','x0+H0',(1,),30),b.Template('root','H0',(0,1),30)]
    cfg=r.Config(proposal_cap=8,max_input_points=48,grammar_attempt_cap=20)
    out=c.run_search(f,ca,s,config=cfg,settings=c.Settings(max_templates=2),arms=('pysr_ordinary','pysr_bank'),templates=ts,external=backend,parent_expression='x0')
    assert len(calls)==4
    for u,v in zip(calls[:2],calls[2:]):
        assert u.pop('objective')=='ordinary' and v.pop('objective')=='bank' and u==v
    for a in out['arms'].values():
        assert a['winners']['standalone'] is not None
        assert sum(t['limits']['max_evals'] for t in a['search_trace'])==12000
        assert a['final_candidate_attempts']<=8
        assert a['search_trace'][0]['template']['variables']==(1,)
    # The local x0 of the hole must map to global x1; no scoring metadata variables.
    raw=out['arms']['pysr_bank']['search_trace'][0]['returned_rows']
    assert any('x1' in x.get('fragment','') for x in raw)
    result=c.evaluate_frozen(out,d,development_blocks=(f,ca,s));assert result['arms']['pysr_bank']['paths']['standalone']['candidate_mse']<1e-20
    modified=copy.deepcopy(out);modified['config']['seed']=1
    with pytest.raises(ValueError,match='freeze'):c.evaluate_frozen(modified,d,development_blocks=(f,ca,s))


def test_backends_fail_without_fallback():
    f,ca,s,d=blocks()
    with pytest.raises(ValueError,match='worker'):c.run_search(f,ca,s,arms=('pysr_bank',))
    def failed(req):raise RuntimeError('no julia')
    out=c.run_search(f,ca,s,arms=('pysr_bank',),settings=c.Settings(max_templates=1),external=failed)
    a=out['arms']['pysr_bank'];assert a['status']=='backend_failed' and not a['records']
    assert c.evaluate_frozen(out,d,development_blocks=(f,ca,s))['arms']['pysr_bank']['paths']['predictive']['status']=='backend_failed'


def test_worker_hash_guard():
    f,ca,s,d=blocks()
    out=c.run_search(f,ca,s,arms=('pysr_bank',),settings=c.Settings(max_templates=1),external=lambda req:{'request_hash':'wrong','candidates':[]})
    assert out['arms']['pysr_bank']['status']=='backend_failed'


def test_legacy_and_direct_arms_are_separate():
    f,ca,s,d=blocks();out=c.run_search(f,ca,s,arms=('r2','bcsc_grammar','pysr_direct'),external=fake,
        settings=c.Settings(max_templates=2),config=r.Config(proposal_cap=8,grammar_attempt_cap=32,max_input_points=48),parent_expression='x0',bank_expression='x0')
    assert set(out['arms'])=={'r2','bcsc_grammar','pysr_direct'} and len(out['arms']['pysr_direct']['search_trace'])==1
    assert 'bcsc' in out['legacy']


def test_sr4mdl_is_explicit_point_target_and_filters_zero_b():
    f,ca,s,d=blocks();calls=[]
    def mdl(req):
        calls.append(req);return {'request_hash':r.digest(req),'candidates':[record(req,'x0')],'metadata':{'test_double':True,'bank_loss_supported':False}}
    out=c.run_search(f,ca,s,arms=('sr4mdl_direct','sr4mdl_completion'),settings=c.Settings(max_templates=1),templates=[b.Template('t','x0*H0',(1,),30)],external=mdl)
    assert all(q['backend']=='sr4mdl' and q['objective']=='ordinary' for q in calls)
    assert calls[0]['limits']['n_iter']==calls[1]['limits']['n_iter']
    q={**calls[0],'objective':'bank'}
    with pytest.raises(ValueError,match='no Bank objective'):c.validate_request(q)
    assert out['arms']['sr4mdl_completion']['backend_calls']==1


def test_missing_density_or_role_overlap_refused():
    f,ca,s,d=blocks();bad=r.Block(f.X,f.y,f.bank,f.ids,'fit',f.bank_id,f.parent,None)
    with pytest.raises(ValueError):c.run_search(bad,ca,s,arms=('r2',))
    overlap=r.Block(f.X,f.y,f.bank,f.ids,'calibration',f.bank_id,f.parent,f.logp)
    with pytest.raises(ValueError,match='overlap'):c.run_search(f,overlap,s,arms=('r2',))
