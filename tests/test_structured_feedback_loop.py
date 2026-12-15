"""Synthetic correctness fixtures: no real provider, benchmark or efficacy."""
from dataclasses import replace
import json
import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole,RoleDataset
from scripts import structured_edit_protocol as protocol
from scripts import structured_feedback_loop as loop
from scripts.structured_plan_selector import PreExecutionSelector,ExecutionOutcome


class Provider:
    def __init__(self): self.requests=[]
    def complete_json(self,*,system_message,payload):
        self.requests.append(payload)
        if payload['stage']=='propose':
            raw={'plans':[{'parent_index':0,'site_path':[],'materials':[],
                'operation':op,'rationale':'synthetic correctness edit'} for op in protocol.OPERATIONS]}
        else:
            raw={'plan_id':payload['plan_id'],'replacement':'x0**2'}
        return raw,{'provider_outcomes':[{'provider_http_status':200,'provider_prompt_tokens':10,'provider_completion_tokens':5}]}


@pytest.mark.parametrize('bad_cycle,valid_count',[(0,0),(0,1),(1,0),(1,1)])
def test_insufficient_plans_keep_bank_and_continue_without_replacement(tmp_path,bad_cycle,valid_count):
    class Sparse(Provider):
        def complete_json(self,**kwargs):
            raw,cost=super().complete_json(**kwargs)
            p=kwargs['payload']
            if p['stage']=='propose' and p['catalog']['cycle']==bad_cycle:
                raw['plans']=raw['plans'][:valid_count]
            return raw,cost
    roles,shards,ids,data=fixture();runtimes={a:Sparse() for a in loop.ARMS}
    result=loop.run_loop_matrix(E0=[{'expression':'x0','source':'engine'}],**roles,row_ids=ids,
        read_cycle=lambda c,r:(ids[r][c],shards[r,c]),read_reporting=lambda:(ids['reporting'],data(.007)),
        runtimes=runtimes,output_root=tmp_path/'run',seed=9)
    assert result['protocol_complete']
    for arm,runtime in runtimes.items():
        assert len(runtime.requests)==4  # two proposals and only one executed pair
        folder=tmp_path/'run'/arm/f'cycle_{bad_cycle:02d}'
        assert (folder/'GENERATION_REJECTED.json').exists()
        selector=json.loads((folder/'EXECUTION_FROZEN.json').read_bytes())['selector_after']
        assert selector['pending_step'] is None and selector['observation_count']==bad_cycle
        deployed=json.loads((folder/'DEPLOYED_BANK.json').read_bytes())
        previous=(result['initial_bank_identity'] if bad_cycle==0 else
            json.loads((tmp_path/'run'/arm/'cycle_00'/'DEPLOYED_BANK.json').read_bytes())['law']['identity'])
        assert deployed['law']['identity']==previous and not deployed['admitted']


def fixture():
    def data(offset,role=DataRole.VALIDATION,shift=0):
        x=np.linspace(.1,2,24)[:,None]+offset
        return RoleDataset(role,x,3*x[:,0]**2+.1*np.sin(15*x[:,0])+shift)
    roles={'fit':data(0,DataRole.DEVELOPMENT),'left':data(.001),'right':data(.002)}
    shards={('calibration',0):data(.003),('calibration',1):data(.004),
            ('admission',0):data(.005),('admission',1):data(.006)}
    ids={r:tuple(f'{r}:{i}' for i in range(24)) for r in roles}
    ids.update({r:[tuple(f'{r}:{c}:{i}' for i in range(24)) for c in range(2)] for r in ('calibration','admission')})
    ids['reporting']=tuple(f'report:{i}' for i in range(24))
    return roles,shards,ids,data


def execute(tmp_path,shift=0):
    roles,shards,ids,data=fixture();runtimes={a:Provider() for a in loop.ARMS}
    def read_cycle(c,role):
        assert (tmp_path/f'CYCLE_{c:02d}_GENERATIONS_FROZEN.json').exists()
        return ids[role][c],shards[role,c]
    def read_report():
        assert (tmp_path/'ALL_ARMS_FROZEN.json').exists()
        return ids['reporting'],data(.007,shift=shift)
    result=loop.run_loop_matrix(E0=[{'expression':'x0','source':'engine'}],**roles,row_ids=ids,
        read_cycle=read_cycle,read_reporting=read_report,runtimes=runtimes,output_root=tmp_path,seed=9)
    return result,runtimes


def test_real_protocol_select_execute_admit_feedback_and_reporting(tmp_path):
    result,runtimes=execute(tmp_path/'one')
    assert result['protocol_complete'] and set(result['scores_relative_to_E0'])==set(loop.ARMS)
    assert all(c['logical_calls']==6 and c['executed_slots']==4 for c in result['compute_and_funnel'].values())
    for arm,runtime in runtimes.items():
        assert [p['stage'] for p in runtime.requests]==['propose','execute','execute']*2
        for c in range(2):
            folder=tmp_path/'one'/arm/f'cycle_{c:02d}'
            selected=json.loads((folder/'SELECTED_PLANS.json').read_bytes())
            executions=[r for r in runtime.requests[c*3:(c+1)*3] if r['stage']=='execute']
            assert [e['plan_id'] for e in executions]==selected['plan_ids']
            event=json.loads((folder/'EXECUTION_FROZEN.json').read_bytes())['events']
            assert event[0]['eligible_for_bank'] and not event[1]['eligible_for_bank']
        first=json.loads((tmp_path/'one'/arm/'cycle_00'/'DEPLOYED_BANK.json').read_bytes())
        second=json.loads((tmp_path/'one'/arm/'cycle_01'/'CONTEXT_FROZEN.json').read_bytes())
        assert second['base_identity']==(first['law']['identity'] if 'feedback' in arm else result['initial_bank_identity'])
    assert runtimes['blind_static_random'].requests[0]['context']['regions']==[]
    assert runtimes['local_static_random'].requests[0]['context']['regions']
    # Ensure this fixture actually exercises accepted feedback, not only no-op banks.
    assert any(json.loads((tmp_path/'one'/a/'cycle_00'/'DEPLOYED_BANK.json').read_bytes())['admitted']
               for a in ('local_feedback_random','local_feedback_thompson'))


def test_reporting_values_cannot_change_any_generation_or_final_law(tmp_path):
    execute(tmp_path/'a');execute(tmp_path/'b',shift=100)
    assert (tmp_path/'a'/'ALL_ARMS_FROZEN.json').read_bytes()==(tmp_path/'b'/'ALL_ARMS_FROZEN.json').read_bytes()
    for a in loop.ARMS:
        for c in range(2):
            p=f'{a}/cycle_{c:02d}/CONTEXT_FROZEN.json'
            assert (tmp_path/'a'/p).read_bytes()==(tmp_path/'b'/p).read_bytes()


def test_cycle_overlap_rejected_before_provider(tmp_path):
    roles,shards,ids,data=fixture();ids['admission'][1]=ids['admission'][0]
    runtimes={a:Provider() for a in loop.ARMS}
    with pytest.raises(ValueError,match='overlap'):
        loop.run_loop_matrix(E0=[{'expression':'x0'}],**roles,row_ids=ids,runtimes=runtimes,
            read_cycle=lambda *a:pytest.fail('read'),read_reporting=lambda:pytest.fail('read'),output_root=tmp_path/'bad',seed=1)
    assert all(not r.requests for r in runtimes.values())


def test_actual_mixture_feedback_density_equals_deployed_density():
    roles,_,ids,_=fixture();fit=roles['fit']
    a=loop.Law([{'expression':'x0','source':'engine'}],fit,ids['fit']);b=loop.Law([{'expression':'x0**2','source':'engine'}],fit,ids['fit'])
    mixed=loop.Law(children=[a,b],weights=[.2,.8]);atoms=mixed.atoms(fit.X)
    density,_,_=loop.mixture_location_feedback(np.column_stack([v[0] for v in atoms]),
        np.column_stack([v[1] for v in atoms]),[v[2] for v in atoms],[v[3] for v in atoms],fit.y)
    np.testing.assert_allclose(density,mixed.logpdf(fit),rtol=1e-12,atol=1e-12)


def test_unselected_stale_and_wrong_site_cannot_execute(tmp_path):
    catalog=protocol.build_catalog([{'expression':'x0+x1'}],2,'bank',0);context={'training_only':True}
    plan=protocol.parse_plan({'parent_index':0,'site_path':[1],'materials':[],
        'operation':'replace','rationale':'test'},catalog,context)
    provider=Provider()
    with pytest.raises(ValueError,match='selected'):
        protocol.execute(provider,plan,catalog,context,tmp_path/'bad',['other'])
    with pytest.raises(ValueError,match='stale'):
        protocol.execute(provider,replace(plan,cycle=1),catalog,context,tmp_path/'stale',[plan.identity])
    candidate=protocol.materialize(plan,catalog,context,{'plan_id':plan.identity,'replacement':'x1**2'})
    assert candidate['expression']=='x0 + x1 ** 2'
    assert not provider.requests


@pytest.mark.parametrize('bad',["__import__('os').system('echo bad')",'x0.__class__','[x0][0]','lambda x:x'])
def test_unsafe_execution_rejected(bad):
    c=protocol.build_catalog([{'expression':'x0'}],1,'bank',0);context={}
    p=protocol.parse_plan({'parent_index':0,'site_path':[],'materials':[],'operation':'replace','rationale':'test'},c,context)
    with pytest.raises(ValueError): protocol.materialize(p,c,context,{'plan_id':p.identity,'replacement':bad})


def test_transport_failure_is_terminal_preserves_trace_and_closes_reporting(tmp_path):
    roles,_,ids,_=fixture()
    class Failed(Provider):
        def complete_json(self,**kwargs): return {},{'provider_outcomes':[{'provider_http_status':429}]}
    runtimes={a:Failed() for a in loop.ARMS}
    with pytest.raises(ValueError,match='provider failure'):
        loop.run_loop_matrix(E0=[{'expression':'x0','source':'engine'}],**roles,row_ids=ids,runtimes=runtimes,
            read_cycle=lambda *a:pytest.fail('read'),read_reporting=lambda:pytest.fail('read'),output_root=tmp_path/'fail',seed=1)
    assert (tmp_path/'fail'/'FAILURE.json').exists()
    assert not (tmp_path/'fail'/'ALL_ARMS_FROZEN.json').exists()


def test_selector_learns_only_selected_search_pair_once():
    c=protocol.build_catalog([{'expression':'x0+x1'}],2,'bank',0);context={}
    plans=[protocol.parse_plan({'parent_index':0,'site_path':[],'materials':[],'operation':op,'rationale':'test'},c,context)
           for op in protocol.OPERATIONS]
    selector=PreExecutionSelector(seed=1,task_identity='synthetic',scoring_identity='search')
    pair=selector.choose_pair(0,plans,c,context_identity=protocol.digest(context))
    before=selector.audit()
    assert before['observation_count']==0
    outcomes=[ExecutionOutcome(p.identity,'scored',(float(i),float(i))) for i,p in enumerate(pair)]
    kwargs=dict(primary_outcome=outcomes[0],control_outcome=outcomes[1],evidence_id='e',scoring_identity='search')
    selector.observe_pair(0,**kwargs)
    assert selector.audit()['update_count']==1
    with pytest.raises(ValueError): selector.observe_pair(0,**kwargs)


def test_material_aliases_must_be_used_and_expand_only_at_selected_site():
    c=protocol.build_catalog([{'expression':'x0+x1'}],2,'bank',0);context={}
    material=next(m['material_id'] for m in c['materials'] if m['expression']=='x0')
    p=protocol.parse_plan({'parent_index':0,'site_path':[1],'materials':[material],
        'operation':'multiply','rationale':'test'},c,context)
    with pytest.raises(ValueError,match='not used'):
        protocol.materialize(p,c,context,{'plan_id':p.identity,'replacement':'x1'})
    row=protocol.materialize(p,c,context,{'plan_id':p.identity,'replacement':'sin(m0)'})
    assert row['expression']=='x0 + x1 * sin(x0)'
    inline=protocol.materialize(p,c,context,{'plan_id':p.identity,'replacement':'sin(x0)'})
    assert inline['expression']==row['expression']


def test_plan_cannot_contain_execution_expression_or_score():
    c=protocol.build_catalog([{'expression':'x0'}],1,'bank',0)
    raw={'parent_index':0,'site_path':[],'materials':[],'operation':'replace','rationale':'test'}
    for field in ('expression','replacement','predicted_gain'):
        with pytest.raises(ValueError,match='only parent'):
            protocol.parse_plan({**raw,field:'x0'},c,{})


def test_selector_prior_isolated_between_arms_and_copy_safe():
    a=PreExecutionSelector(seed=1,task_identity='t',scoring_identity='s')
    b=PreExecutionSelector(seed=1,task_identity='t',scoring_identity='s')
    state=a.audit();state['posterior']['mean'][0]=100
    assert a.audit()['posterior']==b.audit()['posterior']


def test_invalid_candidate_is_recorded_without_retry_or_provider_failure(tmp_path):
    c=protocol.build_catalog([{'expression':'x0'}],1,'bank',0);context={}
    p=protocol.parse_plan({'parent_index':0,'site_path':[],'materials':[],'operation':'replace','rationale':'test'},c,context)
    class Invalid(Provider):
        def complete_json(self,**kwargs):
            raw,t=super().complete_json(**kwargs);raw['replacement']='x0.__class__';return raw,t
    runtime=Invalid();candidate,audit=protocol.execute(runtime,p,c,context,tmp_path/'reject',[p.identity])
    assert candidate is None and audit['status']=='invalid_execution_contract' and len(runtime.requests)==1
    assert (tmp_path/'reject'/'EXECUTION_REJECTED.json').exists()
