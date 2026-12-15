"""Test destination commitments and the prescribed destination independently."""
import ast

from scripts.probe_s2_material_binding import probe


class Provider:
    def __init__(self):
        self.calls = 0

    def complete_json(self, *, system_message, payload):
        assert payload['require_site_expression'] is True
        assert 'destination and material origins are independent' in system_message
        index = self.calls
        self.calls += 1
        task = payload['context']['task']
        target = task.split('subtree ')[1].split('**')[0]
        destination = ast.literal_eval(task.split('site_path ')[1].split(', and')[0])
        catalog = payload['catalog']
        nodes = catalog['nodes']
        root = catalog['parents'][0]['root']
        children = nodes[root][1:]
        expressions = {key: nodes[nodes[key][1]][1] + '**2' for key in children}
        material = next(key for key, value in expressions.items() if value == target + '**2')
        site_expression = (expressions[children[destination[0]]] if destination else
                           ' + '.join(expressions[key] for key in children))
        # Both erroneous paths are valid. Only one contradicts its expression echo.
        if index in (1, 3):
            destination = [children.index(material)]
        if index == 3:
            site_expression = expressions[material]
        plan = dict(parent_index=0, site_path=destination, operation='replace',
                    rationale='fixture', materials=[material], material_expressions=[target+'**2'])
        if index != 4:
            plan['site_expression'] = site_expression
        return {'plans': [plan]}, {'provider_outcomes': [{'provider_http_status': 200}]}


def test_site_echo_rejections_and_self_consistent_wrong_destination(tmp_path):
    provider = Provider()
    result = probe(tmp_path / 'probe', provider, site_probe=True, require_site_expression=True)
    assert provider.calls == 8
    assert result['binding_counts'] == {'verified': 6, 'invalid_plan': 2}
    assert result['site_expression_rejections'] == {
        'missing required site_expression': 1,
        'echoed site expression disagrees with frozen catalog': 1,
    }
    assert result['correct_requested_bindings'] == 5
    assert result['material_site_confusions'] == 1
    wrong = result['cases'][3]
    assert wrong['target_selected'] and not wrong['edit_matches']
