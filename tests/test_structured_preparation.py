"""Exercise both live-preflight branches using a fake provider only."""
import json
import sys
import pytest
from pathlib import Path
from scripts import prepare_structured_feedback_experiment as preparation


@pytest.mark.parametrize('one_rejected',[False,True])
@pytest.mark.parametrize('extra_plan',[False,True])
def test_both_contexts_run_before_registration(tmp_path,monkeypatch,one_rejected,extra_plan):
    import hypothesis_mvp.discovery.proposal_runtime as transport
    import scripts.run_structured_feedback_matrix as matrix
    requests=[]
    class Provider:
        def __init__(self,*args):pass
        def complete_json(self,*,system_message,payload):
            requests.append(payload)
            if payload['stage']=='propose':
                value={'plans':[{'parent_index':0,'site_path':[],'materials':[],
                    'operation':op,'rationale':'synthetic fixture'} for op in ('replace','add','multiply','new_skeleton')]}
                if extra_plan:
                    value['plans'].append({'parent_index':999,'site_path':[],'materials':[],
                        'operation':'replace','rationale':'must never be parsed or executed'})
            else:value={'plan_id':payload['plan_id'],'replacement':
                'x0.__class__' if one_rejected and len(requests) in (2,5) else 'x4**2'}
            return value,{'provider_outcomes':[{'provider_http_status':200}]}
    monkeypatch.setattr(transport,'ProposalRuntime',Provider)
    def fake_transport(command,**kwargs):
        Path(command[command.index('--output')+1]).write_text('{}')
    monkeypatch.setattr(preparation.subprocess,'run',fake_transport)
    called=[]
    def register(*args,**kwargs):
        gate=json.loads((tmp_path/'out'/'CONTRACT_GATE.json').read_bytes())
        assert gate['both_contexts_validated'] and set(gate['context_audits'])=={'blind','local'}
        assert all(v['rejected_count']==int(one_rejected) for v in gate['context_audits'].values())
        assert all(v['proposal_audit']['excess_count']==int(extra_plan) for v in gate['context_audits'].values())
        called.append(args)
    monkeypatch.setattr(matrix,'prepare',register)
    env=tmp_path/'provider.env';env.write_text('OPENAI_API_KEY=synthetic')
    config=tmp_path/'config.yaml';config.write_text('llm_api_url: https://fixture.invalid\nllm_model: fixture\n')
    monkeypatch.setattr(sys,'argv',['prepare','--output-root',str(tmp_path/'out'),
                                  '--provider-env',str(env),'--config',str(config)])
    assert preparation.main()==0 and len(called)==1 and len(requests)==6
    assert requests[0]['context']['regions']==[] and requests[3]['context']['regions']
    assert len(requests[3]['catalog']['parents'])==8 and len(requests[3]['context']['training_examples'])==32
