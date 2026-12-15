import pytest

from scripts import structured_edit_protocol as edits
from scripts import structured_prompt_codec as codec


def fixture():
    catalog = edits.build_catalog([{'expression':'x0 * x0'},{'expression':'x0 + x1'}], 2, 'bank', 0)
    context = {'bank_identity':'bank'}
    parents, lookup = codec.edit_addresses(catalog)
    parent = parents[0]
    node_ids = [node for node,path in parent['sites'] if path in ([0],[1])]
    return catalog,context,parent,node_ids,lookup


def test_node_occurrences_and_wrong_parent():
    catalog,context,parent,nodes,lookup = fixture()
    row = dict(parent_identity=parent['parent_identity'],node_id=nodes[0],
               materials=[],operation='replace',rationale='test')
    assert nodes[0] != nodes[1]
    assert edits.resolve_node_plan(row,lookup)['site_path'] == [0]
    assert edits.resolve_node_plan({**row,'node_id':nodes[1]},lookup)['site_path'] == [1]
    with pytest.raises(ValueError,match='frozen parent'):
        edits.resolve_node_plan({**row,'parent_identity':'stale'},lookup)
    with pytest.raises(ValueError):
        edits.resolve_node_plan({**row,'site_expression':'x0'},lookup)


@pytest.mark.parametrize('op,expected', [('replace','x1 * x0'),('add','(x0 + x1) * x0'),
                                          ('multiply','x0 * x1 * x0')])
def test_deterministic_uses_same_materialize_and_target_checks(tmp_path,op,expected):
    catalog,context,parent,nodes,lookup = fixture()
    row = dict(parent_identity=parent['parent_identity'],node_id=nodes[0],
               materials=[],operation=op,rationale='test')
    plan = edits.parse_plan(edits.resolve_node_plan(row,lookup),catalog,context)
    target = edits._subtree_request(plan,catalog,'x1')
    output = tmp_path/'execute'
    formula,audit = edits.execute(None,plan,catalog,context,output,[plan.identity],
                                  subtree_contract=target,deterministic_explicit=True)
    assert formula['expression'] == expected
    assert audit['provider_attempts']==0
    assert (output/'DETERMINISTIC_EXECUTION.json').exists()
    with pytest.raises(ValueError,match='commitment'):
        edits.execute(None,plan,catalog,context,tmp_path/'stale',[plan.identity],
                      subtree_contract={**target,'target_subtree':'x0'},deterministic_explicit=True)


def test_open_target_still_uses_execution_runtime(tmp_path,monkeypatch):
    catalog,context,parent,nodes,lookup = fixture()
    plan = edits.parse_plan(edits.resolve_node_plan(dict(parent_identity=parent['parent_identity'],
        node_id=nodes[0],materials=[],operation='replace',rationale='test'),lookup),catalog,context)
    calls = []
    def reply(runtime,system,payload,path):
        path.mkdir()
        calls.append(payload)
        return {'plan_id':plan.identity,'replacement':'x1'}, {'logical_calls':1}
    monkeypatch.setattr(edits,'_request',reply)
    candidate,_ = edits.execute(None,plan,catalog,context,tmp_path/'open',[plan.identity],
        subtree_contract=edits._subtree_request(plan,catalog,None),deterministic_explicit=True)
    assert len(calls)==1 and candidate['expression']=='x1 * x0'


def test_deterministic_rejects_unregistered_variable(tmp_path):
    catalog,context,parent,nodes,lookup = fixture()
    plan = edits.parse_plan(edits.resolve_node_plan(dict(parent_identity=parent['parent_identity'],
        node_id=nodes[0],materials=[],operation='replace',rationale='test'),lookup),catalog,context)
    candidate,audit = edits.execute(None,plan,catalog,context,tmp_path/'invalid',[plan.identity],
        subtree_contract=edits._subtree_request(plan,catalog,'x99'),deterministic_explicit=True)
    assert candidate is None and audit['status']=='invalid_execution_contract'


def test_addressed_provider_reply_preserves_plan_and_material_contract(tmp_path,monkeypatch):
    catalog,context,parent,nodes,lookup = fixture()
    def reply(runtime,system,payload,path):
        path.mkdir()
        wire, aliases = codec.encode(payload)
        assert 'site_expression' not in system
        assert nodes[0]+':0' in wire['catalog']['parents'][0]['sites']
        material = next(k for k,v in aliases.items()
                        if any(m['material_id']==v and m['expression']=='x1' for m in catalog['materials']))
        return {'plans':[{'parent_identity':parent['parent_identity'],'node_id':nodes[0],
             'materials':[material],'material_expressions':['x1'],'operation':'replace',
             'rationale':'use x1','target_subtree':'x1'}]}, {'logical_calls':1}
    monkeypatch.setattr(edits,'_request',reply)
    plans,audit = edits.propose(None,catalog,context,tmp_path/'proposal',count=1,use_node_identity=True,
                                require_target_subtree=True,plan_contract=edits.s2_plan_contract.SCHEMA)
    plan, = plans
    output,usage = edits.execute(None,plan,catalog,context,tmp_path/'execution',[plan.identity],
        material_contract=audit['material_contracts'][plan.identity],
        subtree_contract=audit['subtree_contracts'][plan.identity],deterministic_explicit=True)
    assert output['expression']=='x1 * x0' and usage['provider_attempts']==0
