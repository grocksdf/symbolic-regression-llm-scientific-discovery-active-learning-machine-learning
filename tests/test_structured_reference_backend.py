"""Reference backend integration with fake provider and synthetic roles only."""
import json
import numpy as np
import pytest
from scipy.special import logsumexp
from hypothesis_mvp.data.roles import RoleDataset,DataRole
from scripts import structured_feedback_loop as loop
from scripts.reference_regression_predictive import CONTRACT,UnsupportedReferenceRegression
from scripts import structured_edit_protocol as protocol


def fixture(*,two_features=False,exact=False):
    def data(offset,role=DataRole.VALIDATION,shift=0):
        x=np.linspace(.1,2,40)[:,None]+offset
        y=3*x[:,0]**2+(0 if exact else .1*np.sin(15*x[:,0]))+shift
        return RoleDataset(role,np.column_stack((x,x)) if two_features else x,y)
    roles={'fit':data(0,DataRole.DEVELOPMENT),'left':data(.001),'right':data(.002)}
    shards={(r,c):data(.003+c*.001+(0 if r=='calibration' else .002)) for r in ('calibration','admission') for c in range(2)}
    ids={r:tuple(f'{r}:{i}' for i in range(40)) for r in roles}
    ids.update({r:[tuple(f'{r}:{c}:{i}' for i in range(40)) for c in range(2)] for r in ('calibration','admission')})
    ids['reporting']=tuple(f'report:{i}' for i in range(40))
    return roles,shards,ids,data


class Provider:
    def __init__(self,replacement='x0**2'):self.requests=[];self.replacement=replacement
    def complete_json(self,*,system_message,payload):
        self.requests.append(payload)
        if payload['stage']=='propose':
            raw={'plans':[{'parent_index':0,'site_path':[],'materials':[],
                'operation':op,'rationale':f'synthetic {op}'} for op in ('replace','new_skeleton')]}
        else:raw={'plan_id':payload['plan_id'],'replacement':self.replacement}
        return raw,{'provider_outcomes':[{'provider_http_status':200}]}


def run(tmp_path,*,replacement='x0**2',two_features=False,exact=False,report_shift=0):
    roles,shards,ids,data=fixture(two_features=two_features,exact=exact)
    runtimes={a:Provider(replacement) for a in loop.ARMS}
    def reader(c,r):
        assert (tmp_path/f'CYCLE_{c:02d}_GENERATIONS_FROZEN.json').exists()
        return ids[r][c],shards[r,c]
    def report():
        assert (tmp_path/'ALL_ARMS_FROZEN.json').exists()
        return ids['reporting'],data(.007,shift=report_shift)
    result=loop.run_loop_matrix(E0=[{'expression':'x0'}],**roles,row_ids=ids,
        read_cycle=reader,read_reporting=report,runtimes=runtimes,output_root=tmp_path,
        seed=9,predictive_backend=CONTRACT)
    return result,runtimes


def test_reference_density_atoms_and_equal_support_weights_agree():
    roles,_,ids,_=fixture();fit=roles['fit']
    law=loop.Law([{'expression':'x0'},{'expression':'sin(x0)'},{'expression':'2*x0'}],fit,ids['fit'],backend=CONTRACT)
    atoms=law.atoms(fit.X)
    assert len(atoms)==2 and all(a[3]==pytest.approx(-np.log(2)) for a in atoms)
    lpd,_,_=loop.mixture_location_feedback(np.column_stack([a[0] for a in atoms]),
        np.column_stack([a[1] for a in atoms]),[a[2] for a in atoms],[a[3] for a in atoms],fit.y)
    np.testing.assert_allclose(lpd,law.logpdf(fit),atol=1e-12)
    assert law.snapshot()['component_weight_rule']=='equal_unique_fixed_supports_no_structure_evidence'


def test_dynamic_admission_and_next_cycle_reference_context(tmp_path):
    result,runtimes=run(tmp_path/'run')
    assert result['protocol_complete'] and result['test_ood_accessed'] is False
    changed=0
    for arm in loop.ARMS:
        root=tmp_path/'run'/arm
        deployed=json.loads((root/'cycle_00'/'DEPLOYED_BANK.json').read_bytes())
        changed+=int(deployed['admitted'])
        second=json.loads((root/'cycle_01'/'CONTEXT_FROZEN.json').read_bytes())
        expected=deployed['law']['identity'] if 'feedback' in arm else result['initial_bank_identity']
        assert second['base_identity']==expected
        execution=json.loads((root/'cycle_00'/'EXECUTION_FROZEN.json').read_bytes())
        assert execution['events'][0]['eligible_for_bank'] and not execution['events'][1]['eligible_for_bank']
        assert len(runtimes[arm].requests)==6
    assert changed>0


@pytest.mark.parametrize('kwargs,reason',[
    ({'replacement':'x0+x1','two_features':True},'reference_rank_deficient'),
    ({'exact':True},'reference_residual_unresolved')])
def test_unsupported_candidate_keeps_bank_without_retry(tmp_path,kwargs,reason):
    result,runtimes=run(tmp_path/'run',**kwargs)
    for arm in loop.ARMS:
        assert result['compute_and_funnel'][arm]['admitted_cycles']==0
        assert len(runtimes[arm].requests)==6
        for cycle in (0,1):
            root=tmp_path/'run'/arm/f'cycle_{cycle:02d}'
            events=json.loads((root/'EXECUTION_FROZEN.json').read_bytes())['events']
            assert all(e['status']=='reference_unsupported' and e['reason']==reason for e in events)
            assert all(e['fold_gains']==[0.,0.] for e in events)
            deployed=json.loads((root/'DEPLOYED_BANK.json').read_bytes())
            assert deployed['law']['identity']==result['initial_bank_identity']


def test_unsupported_protected_core_stops_before_provider_or_independent_reads(tmp_path):
    roles,_,ids,_=fixture(two_features=True);runtimes={a:Provider() for a in loop.ARMS}
    with pytest.raises(UnsupportedReferenceRegression,match='rank deficiency'):
        loop.run_loop_matrix(E0=[{'expression':'x0+x1'}],**roles,row_ids=ids,
            read_cycle=lambda *a:pytest.fail('independent role opened'),
            read_reporting=lambda:pytest.fail('reporting opened'),runtimes=runtimes,
            output_root=tmp_path/'bad',seed=9,predictive_backend=CONTRACT)
    assert all(not p.requests for p in runtimes.values())
    assert (tmp_path/'bad'/'FAILURE.json').exists()


def test_reporting_changes_do_not_change_reference_generation_or_deployment(tmp_path):
    run(tmp_path/'first');run(tmp_path/'second',report_shift=100)
    assert (tmp_path/'first'/'ALL_ARMS_FROZEN.json').read_bytes()==(tmp_path/'second'/'ALL_ARMS_FROZEN.json').read_bytes()
    for arm in loop.ARMS:
        assert (tmp_path/'first'/arm/'cycle_01'/'CONTEXT_FROZEN.json').read_bytes()==(tmp_path/'second'/arm/'cycle_01'/'CONTEXT_FROZEN.json').read_bytes()


def test_numerical_failure_is_terminal_not_candidate_abstention(tmp_path,monkeypatch):
    original=loop.fit_reference_regression;calls=0
    def broken(*args):
        nonlocal calls
        calls+=1
        if calls>1:raise FloatingPointError('synthetic numerical fault')
        return original(*args)
    monkeypatch.setattr(loop,'fit_reference_regression',broken)
    with pytest.raises(FloatingPointError,match='numerical fault'):run(tmp_path/'failed')
    assert (tmp_path/'failed'/'FAILURE.json').exists()
    assert not (tmp_path/'failed'/'ALL_ARMS_FROZEN.json').exists()


def test_reference_rows_and_mixture_weight_mutations_are_detected():
    roles,_,ids,_=fixture();fit=roles['fit']
    a=loop.Law([{'expression':'x0'}],fit,ids['fit'],backend=CONTRACT)
    b=loop.Law([{'expression':'x0**2'}],fit,ids['fit'],backend=CONTRACT)
    mixture=loop.Law(children=[a,b],weights=[.2,.8]);mixture.weights=(.8,.2)
    with pytest.raises(ValueError,match='law changed'):mixture.logpdf(fit)
    a.rows[0]['expression']='sin(x0)'
    with pytest.raises(ValueError,match='law changed'):a.atoms(fit.X)
