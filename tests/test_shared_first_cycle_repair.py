"""Real shared-prefix/branch chain on synthetic rows and fake providers."""
import json
from dataclasses import replace
import numpy as np
import pytest
from hypothesis_mvp.data.roles import RoleDataset,DataRole
from scripts.deficit_structural_repair import RepairLoopConfig,run_repair_loop
from scripts.shared_first_cycle_repair import run_shared_matrix,BRANCHES

class Provider:
    def __init__(self):self.requests=[]
    def complete_json(self,*,system_message,payload):
        self.requests.append(payload)
        if payload['stage']=='propose':
            raw={'plans':[{'parent_index':0,'site_path':[],'materials':[],
                'operation':op,'rationale':'synthetic structure'} for op in ('replace','new_skeleton')]}
        else:raw={'plan_id':payload['plan_id'],'replacement':'x0**2'}
        return raw,{'provider_outcomes':[{'provider_http_status':200,
            'provider_prompt_tokens':10,'provider_completion_tokens':5}]}

def block(root):
    def data(offset,role=DataRole.VALIDATION):
        x=np.linspace(.1,2,40)[:,None]+offset
        return RoleDataset(role,x,3*x[:,0]**2+.1*np.sin(15*x[:,0]))
    fit=data(0,DataRole.DEVELOPMENT)
    ids={'fit':tuple(f'f:{i}' for i in range(40)),'reporting':tuple(f'r:{i}' for i in range(40))}
    roles=('diagnosis','left','right','calibration','admission')
    for role in roles:ids[role]=[tuple(f'{role}:{c}:{i}' for i in range(40)) for c in (0,1)]
    reads=[]
    def cycle(c,role):
        reads.append((c,role));return ids[role][c],data(.001*(1+roles.index(role)*2+c))
    def reporting():
        assert (root/'ALL_BRANCHES_FROZEN.json').exists()
        reads.append('report');return ids['reporting'],data(.1)
    return {'task':'synthetic','seed':7,'E0':[{'expression':'x0'}],'fit':fit,
        'fit_ids':ids['fit'],'row_ids':ids,'read_cycle':cycle,'read_reporting':reporting},reads

def test_common_first_cycle_catalog_isolation_budget_and_global_report_barrier(tmp_path):
    root=tmp_path/'run';b,reads=block(root);providers={}
    def factory(i,stage):providers[stage]=Provider();return providers[stage]
    result=run_shared_matrix(blocks=[b],runtime_factory=factory,output_root=root,
        config=RepairLoopConfig(plans_per_cycle=2,tested_mixture_count=3))
    assert result['protocol_complete'] and len(providers)==3
    assert all(len(p.requests)==3 for p in providers.values())  # 9 total, not 12
    assert len([v for v in reads if v==(0,'diagnosis')])==1
    assert len([v for v in reads if v==(1,'diagnosis')])==2
    assert reads[-2:]==['report','report']
    contexts=[json.loads((root/'block_00'/name/'cycle_01'/'CONTEXT_FROZEN.json').read_bytes())
        for name in BRANCHES]
    assert contexts[0]['catalog']==contexts[1]['catalog']
    assert contexts[0]['deployed_bank_identity']==contexts[1]['deployed_bank_identity']
    assert contexts[0]['context']['previous_search_outcomes']==[]
    assert contexts[1]['context']['previous_search_outcomes']==[]
    assert 'diagnostic_targets' in contexts[0]['context']
    assert 'diagnostic_targets' not in contexts[1]['context']
    plans=[json.loads((root/'block_00'/name/'PLAN.json').read_bytes()) for name in BRANCHES]
    assert plans[0]['shared_checkpoint_identity']==plans[1]['shared_checkpoint_identity']
    assert not any((root/'block_00'/name/'cycle_00').exists() for name in BRANCHES)

def test_runtime_sharing_fails_before_reporting(tmp_path):
    root=tmp_path/'fail';b,reads=block(root);p=Provider()
    with pytest.raises(ValueError,match='isolated'):
        run_shared_matrix(blocks=[b],runtime_factory=lambda *args:p,output_root=root,
            config=RepairLoopConfig(plans_per_cycle=2,tested_mixture_count=3))
    assert 'report' not in reads and not (root/'ALL_BRANCHES_FROZEN.json').exists()
    assert (root/'FAILURE.json').exists()

def test_checkpoint_tampering_and_config_change_fail_before_provider(tmp_path):
    b,_=block(tmp_path/'unused');cfg=RepairLoopConfig(plans_per_cycle=2,tested_mixture_count=3)
    kwargs={k:b[k] for k in ('E0','fit','fit_ids','row_ids','read_cycle','read_reporting')}
    checkpoint=run_repair_loop(**kwargs,runtime=Provider(),output_root=tmp_path/'prefix',
        config=cfg,stop_after_first=True)
    with pytest.raises(ValueError,match='configuration'):
        checkpoint.validate(b['fit'],b['fit_ids'],b['row_ids'],replace(cfg,seed=8),b['E0'])
    checkpoint.deployed.rows[0]['expression']='sin(x0)'
    with pytest.raises(ValueError):checkpoint.validate(b['fit'],b['fit_ids'],b['row_ids'],cfg,b['E0'])


def test_evidence_intervention_changes_only_registered_branch_prompt(tmp_path):
    root=tmp_path/'tracking';b,reads=block(root);providers={}
    class EvidenceProvider(Provider):
        def complete_json(self,**kwargs):
            raw,cost=super().complete_json(**kwargs)
            if kwargs['payload']['stage']=='propose' and 'diagnostic_evidence_catalog' in kwargs['payload']:
                for row in raw['plans']:row.update(diagnostic_claim='exploratory',evidence_ids=[])
            return raw,cost
    def factory(index,name):providers[name]=EvidenceProvider();return providers[name]
    result=run_shared_matrix(blocks=[b],runtime_factory=factory,output_root=root,
        config=RepairLoopConfig(plans_per_cycle=2,tested_mixture_count=3),intervention='evidence_tracking')
    assert result['protocol_complete'] and result['intervention']=='evidence_tracking'
    assert all(len(p.requests)==3 for p in providers.values())
    assert 'diagnostic_evidence_catalog' in providers['evidence_tracking'].requests[0]
    assert 'diagnostic_evidence_catalog' not in providers['original_diagnostic'].requests[0]
    assert 'diagnostic_evidence_catalog' not in providers['shared_prefix'].requests[0]
    assert all('diagnostic_targets' in providers[n].requests[0]['context']
        for n in ('evidence_tracking','original_diagnostic'))
    assert all(e['diagnostic_evidence']['status']=='declared_exploration'
        for r in result['rows'] if r['stage']=='evidence_tracking' for e in r['events'])
