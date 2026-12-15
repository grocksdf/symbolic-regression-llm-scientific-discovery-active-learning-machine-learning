"""Prompt compression preserves AST support and blocks spend before transport."""
import ast
import copy
import json
from types import SimpleNamespace
import pytest
from scripts import structured_prompt_codec as codec
from scripts import structured_edit_protocol as protocol


def expanded(nodes,key):
    op,*args=nodes[key]
    if op=='var':return ast.Name(id=args[0],ctx=ast.Load())
    if op=='const':return ast.Constant(value=args[0])
    if op=='call':return ast.Call(func=ast.Name(id=args[0],ctx=ast.Load()),args=[expanded(nodes,args[1])],keywords=[])
    if op in ('neg','pos'):return ast.UnaryOp(op=ast.USub() if op=='neg' else ast.UAdd(),operand=expanded(nodes,args[0]))
    ops={'+':ast.Add,'-':ast.Sub,'*':ast.Mult,'/':ast.Div,'**':ast.Pow}
    return ast.BinOp(left=expanded(nodes,args[0]),op=ops[op](),right=expanded(nodes,args[1]))


def test_every_parent_site_and_material_roundtrip_without_pruning():
    cat=protocol.build_catalog([{'expression':e} for e in
        ('sin(x0)+cos(x1)','x0/(1+x1**2)','exp(-x0)*tanh(x1)','log(1+Abs(x0))+sqrt(x1)')],2,'bank',0)
    wire,aliases=codec.compact_catalog(cat)
    for p,w in zip(cat['parents'],wire['parents']):
        root=expanded(wire['nodes'],w['root'])
        assert ast.dump(root)==ast.dump(ast.parse(p['expression'],mode='eval').body)
        assert [list(path) for path,n in protocol._sites(root)]==[s['path'] for s in p['sites']]
    by_id={m['material_id']:m['expression'] for m in cat['materials']}
    for alias,mid in aliases.items():
        assert ast.dump(expanded(wire['nodes'],alias))==ast.dump(ast.parse(by_id[mid],mode='eval').body)


def test_audit_ids_stay_local_and_short_aliases_execute_exact_edit(tmp_path):
    cat=protocol.build_catalog([{'expression':'x0+x1'}],2,'bank',0)
    context={'fit_row_ids':[f'PRIVATE_ROW_{i}' for i in range(32000)],'regions':[{'axis':0}],
             'training_examples':[{'x':[1,2],'y':3}]}
    snapshot=copy.deepcopy(context);wire,aliases=codec.compact_catalog(cat)
    mid=next(m['material_id'] for m in cat['materials'] if m['expression']=='x0')
    alias=next(a for a,v in aliases.items() if v==mid)
    class Provider:
        def complete_json(self,*,system_message,payload):
            assert 'PRIVATE_ROW_' not in json.dumps(payload)
            assert payload['context']['training_examples']==context['training_examples']
            if payload['stage']=='propose':
                raw={'plans':[{'parent_index':0,'site_path':[1],'operation':'multiply',
                              'materials':[alias],'rationale':'fixture'}]}
            else:
                assert 'sites' not in payload['parent']
                assert payload['parent']['selected_site']['expression']=='x1'
                raw={'plan_id':payload['plan_id'],'replacement':'m0'}
            return raw,{'provider_outcomes':[{'provider_http_status':200}]}
    plans,_=protocol.propose(Provider(),cat,context,tmp_path/'p',count=1)
    candidate,_=protocol.execute(Provider(),plans[0],cat,context,tmp_path/'e',[plans[0].identity])
    assert candidate['expression']=='x0 + x1 * x0' and context==snapshot
    assert 'PRIVATE_ROW_' in (tmp_path/'p'/'REQUEST.json').read_text()
    assert 'PRIVATE_ROW_' not in (tmp_path/'p'/'PROVIDER_REQUEST.json').read_text()


def test_size_limit_precedes_provider_and_never_truncates(tmp_path):
    class Forbidden:
        def complete_json(self,**kw):pytest.fail('network must stay closed')
    with pytest.raises(ValueError,match='byte budget'):
        protocol._request(Forbidden(),'fixture',{'large':'a'*60000},tmp_path/'large')
    assert not json.loads((tmp_path/'large/PROMPT_BUDGET.json').read_bytes())['within_limit']


def test_run_budget_and_format_repair_cannot_bypass_limits(tmp_path):
    class Transport:
        settings=SimpleNamespace(attempts=2)
        def __init__(self):self.calls=0
        def _request(self,messages,prompt_hash):self.calls+=1;return None
        def complete_json(self,*,system_message,payload):
            self._request([{'content':system_message},{'content':json.dumps(payload)}],'first')
            self._request([{'content':'a'*50000}],'repair')
    r=Transport();original=r._request
    with pytest.raises(ValueError,match='format-repair'):
        protocol._request(r,'fixture',{'artificial':True},tmp_path/'repair')
    assert r.calls==1 and r._request==original
    r=Transport();r.structured_input_budget=codec.RunInputBudget(1,tmp_path/'ledger')
    with pytest.raises(ValueError,match='total input'):
        protocol._request(r,'fixture',{'artificial':True},tmp_path/'total')
    assert r.calls==0
    b=codec.RunInputBudget(100,tmp_path/'bounded');b.reserve(20,2,'first');b.reserve(30,2,'second')
    with pytest.raises(ValueError):b.reserve(1,1,'third')
    assert b.reserved==100
