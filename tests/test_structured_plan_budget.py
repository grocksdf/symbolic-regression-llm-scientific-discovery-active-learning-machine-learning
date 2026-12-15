"""Response-only budget handling; no provider, benchmark data, or efficacy."""
import json
import pytest
from scripts import structured_edit_protocol as protocol


def run(tmp_path, raw):
    class Provider:
        calls = 0
        def complete_json(self, **kwargs):
            self.calls += 1
            return raw, {'provider_outcomes': [{'provider_http_status': 200}]}
    provider = Provider()
    catalog = protocol.build_catalog([{'expression': 'x0+x1'}], 2, 'fixture', 0)
    plans, audit = protocol.propose(provider, catalog, {}, tmp_path/'proposal', count=4)
    assert provider.calls == 1
    assert json.loads((tmp_path/'proposal'/'RESPONSE.json').read_bytes())['raw'] == raw
    return plans, audit


def rows():
    return [{'parent_index': 0, 'site_path': [], 'materials': [],
             'operation': op, 'rationale': 'synthetic'} for op in protocol.OPERATIONS]


def test_optional_echo_is_verified_not_authoritative():
    catalog=protocol.build_catalog([{'expression':'x0+x1'}],2,'fixture',0)
    row=rows()[0];site=catalog['parents'][0]['sites'][0]
    original=protocol.parse_plan(row,catalog,{})
    echoed={**row,'site_size':site['ast_size'],'site_expression':site['expression']}
    assert protocol.parse_plan(echoed,catalog,{})==original
    for bad in ({**echoed,'site_size':999},{**echoed,'site_expression':'x0*x1'},
                {**echoed,'score':100},{**echoed,'site_expression':"__import__('os')"}):
        with pytest.raises(ValueError):protocol.parse_plan(bad,catalog,{})


@pytest.mark.parametrize('count', [0, 1, 2, 3, 4, 5])
def test_only_original_prefix_is_eligible(tmp_path, count):
    response = (rows()+[dict(rows()[0], site_path=[0])])[:count]
    plans, audit = run(tmp_path, {'plans': response})
    assert len(plans) == min(count, 4)
    assert audit['received_count'] == count
    assert audit['excess_count'] == max(0, count-4)
    assert [p.operation for p in plans] == list(protocol.OPERATIONS[:min(count, 4)])


def test_invalid_prefix_cannot_be_refilled_from_extra_plans(tmp_path):
    response = rows()
    response[0]['parent_index'] = 999
    response.append(rows()[0])  # Good fifth plan must not replace invalid first.
    plans, audit = run(tmp_path, {'plans': response})
    assert len(plans) == 3
    assert {r['index'] for r in audit['rejections']} == {0, 4}
    assert 'replace' not in [p.operation for p in plans]


def test_duplicate_and_invalid_material_still_rejected(tmp_path):
    response = rows()
    response[1] = dict(response[0], rationale='different text only')
    response[2]['materials'] = ['unknown-material']
    plans, audit = run(tmp_path, {'plans': response})
    assert len(plans) == 2
    assert {r['index'] for r in audit['rejections']} == {1, 2}


@pytest.mark.parametrize('raw', [{'plans': {},}, {'plans': rows(), 'score': 1}, []])
def test_malformed_envelope_still_rejected(tmp_path, raw):
    plans, audit = run(tmp_path, raw)
    assert not plans and audit['received_count'] is None
