"""Response-free transport fixtures; no real API requests."""
import json
from types import SimpleNamespace
import pytest
from hypothesis_mvp.discovery.proposal_runtime import ProposalRuntime,ProviderRoute,ProviderSettings,ProviderInfrastructureError
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from scripts.structured_edit_protocol import _request


def runtime(retry):
    return ProposalRuntime(EquationRuntime(1),1,ProviderSettings(
        routes=(ProviderRoute('https://fixture.invalid','fixture','not-a-real-secret'),),
        attempts=2,retry_empty_content=retry,min_request_interval_s=0,retry_backoff_s=0),4)


def response(content,finish='stop'):
    return SimpleNamespace(status_code=200,text='',json=lambda:{
        'choices':[{'finish_reason':finish,'message':{'content':content,'reasoning_content':'PRIVATE REASONING'}}],
        'usage':{'prompt_tokens':10,'completion_tokens':20,'total_tokens':30},'private_metadata':'DO NOT SAVE'})


def test_empty_then_valid_is_bounded_and_both_costs_preserved(monkeypatch,tmp_path):
    replies=iter([response(''),response('{"plans":[]}')]);calls=[]
    def post(*a,**kw):calls.append(kw['json']);return next(replies)
    monkeypatch.setattr('hypothesis_mvp.discovery.proposal_runtime.requests.post',post)
    raw,audit=_request(runtime(True),'test',{'artificial':True},tmp_path/'ok')
    assert raw=={'plans':[]} and len(calls)==2 and calls[0]==calls[1]
    assert audit['provider_attempts']==2 and audit['completion_tokens']==40
    assert audit['provider_outcomes'][0]['provider_reasoning_chars']==17
    assert 'PRIVATE REASONING' not in json.dumps(audit) and 'not-a-real-secret' not in json.dumps(audit)


@pytest.mark.parametrize('finish,retry,expected',[('length',True,1),('stop',False,1),('stop',True,2)])
def test_no_unbounded_retry_or_reasoning_as_answer(monkeypatch,tmp_path,finish,retry,expected):
    calls=[]
    def post(*a,**kw):calls.append(1);return response('',finish)
    monkeypatch.setattr('hypothesis_mvp.discovery.proposal_runtime.requests.post',post)
    with pytest.raises(ProviderInfrastructureError,match='content-missing'):
        _request(runtime(retry),'test',{},tmp_path/'failed')
    assert len(calls)==expected
    saved=json.loads((tmp_path/'failed'/'FAILURE.json').read_bytes())['transport']
    assert saved['provider_attempts']==expected
    assert saved['provider_outcomes'][-1]['provider_finish_reason']==finish
    assert saved['provider_outcomes'][-1]['provider_http_status']==200
    assert saved['completion_tokens']==20*expected
    assert 'PRIVATE REASONING' not in json.dumps(saved)


def test_malformed_choice_preserves_safe_diagnostics(monkeypatch):
    monkeypatch.setattr('hypothesis_mvp.discovery.proposal_runtime.requests.post',lambda *a,**kw:
        SimpleNamespace(status_code=200,text='',json=lambda:{'choices':[None]}))
    r=runtime(False)
    with pytest.raises(ProviderInfrastructureError):r.complete_json(system_message='test',payload={})
    assert r.telemetry[-1]['provider_outcomes'][0]['provider_content_chars']==0


def test_registered_read_timeout_retry_can_succeed(monkeypatch,tmp_path):
    import requests
    calls=[]
    def post(*a,**kw):
        calls.append(kw['json'])
        if len(calls)==1:raise requests.exceptions.ReadTimeout('synthetic timeout')
        return response('{"ok":true}')
    monkeypatch.setattr('hypothesis_mvp.discovery.proposal_runtime.requests.post',post)
    raw,audit=_request(runtime(True),'test',{},tmp_path/'recovered')
    assert raw=={'ok':True} and calls[0]==calls[1]
    assert audit['provider_attempts']==2 and audit['prompt_tokens'] is None
    assert audit['provider_outcomes'][0]['provider_error'].startswith('ReadTimeout(')
