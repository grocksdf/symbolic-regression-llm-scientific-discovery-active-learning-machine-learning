"""Two-stage LLM structure edits: propose a bound plan, then execute selection.

No dataset readers, scoring, posterior updates or provider configuration live
here. The caller supplies a training-only context and an already configured
ProposalRuntime. Material/site identities and the frozen selection constrain
execution; LLM text never grants admission authority.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass
from pathlib import Path

from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from hypothesis_mvp.hypotheses.expression_limits import AST_NODE_BUDGET
from scripts.diagnostic_evidence import audit_claim
from scripts.run_regional_structural_matrix import write
from scripts import structured_prompt_codec as codec
from scripts import s2_plan_contract

CONTRACT = 'bound-structured-edit-plan-v1'
PLAN_BUDGET_POLICY = 'response-order-prefix-no-refill-v1'
PLAN_FAILURE_POLICY = 'verified-site-echo-or-reject-insufficient-pair-keeps-bank-v1'
OPERATIONS = ('replace', 'add', 'multiply', 'new_skeleton')
MATERIAL_POLICIES = ('required', 'advisory')
PLAN_FIELDS = {'parent_index', 'site_path', 'materials', 'operation', 'rationale'}


def _children(node):
    if isinstance(node, ast.BinOp): return (node.left, node.right)
    if isinstance(node, ast.UnaryOp): return (node.operand,)
    if isinstance(node, ast.Call): return tuple(node.args)
    return ()


def _sites(node, path=()):
    yield path, node
    for i, child in enumerate(_children(node)):
        yield from _sites(child, (*path, i))


def _replace(node, path, replacement):
    if not path: return copy.deepcopy(replacement)
    result = copy.deepcopy(node)
    index = path[0]
    children = _children(result)
    if index >= len(children): raise ValueError('edit site outside expression')
    value = _replace(children[index], path[1:], replacement)
    if isinstance(result, ast.BinOp):
        if index == 0: result.left = value
        else: result.right = value
    elif isinstance(result, ast.UnaryOp): result.operand = value
    elif isinstance(result, ast.Call): result.args[index] = value
    return result


def _valid_identity(value):
    return isinstance(value, str) and bool(value.strip())


def _check_catalog(catalog):
    if (not isinstance(catalog, dict) or catalog.get('schema') != CONTRACT
            or catalog.get('identity') != digest({k:v for k,v in catalog.items() if k != 'identity'})):
        raise ValueError('frozen edit catalog identity mismatch')


def build_catalog(rows, n_features, bank_identity, cycle):
    if (not rows or type(n_features) is not int or n_features < 1
            or not _valid_identity(bank_identity) or type(cycle) is not int or cycle < 0):
        raise ValueError('registered bank, cycle and dimensions required')
    parents, materials = [], {}
    for index, row in enumerate(rows):
        expression = row['expression']
        compile_fixed_formula_support(expression, n_features)
        root = ast.parse(expression, mode='eval').body
        sites = []
        for path, node in _sites(root):
            text = ast.unparse(node)
            size = len(list(ast.walk(node)))
            sites.append({'path':list(path), 'expression':text, 'ast_size':size})
            material_id = digest({'expression_ast':ast.dump(node, include_attributes=False)})
            materials.setdefault(material_id, {'material_id':material_id, 'expression':text, 'ast_size':size})
        parents.append({'parent_index':index, 'expression':expression,
                        'ast_size':len(list(ast.walk(root))), 'sites':sites})
    value = {'schema':CONTRACT, 'n_features':n_features, 'bank_identity':bank_identity,
             'cycle':cycle, 'parents':parents,
             'materials':[materials[k] for k in sorted(materials)],
             'operations':list(OPERATIONS),
             'path_rule':'expression children: binary left/right=0/1; unary operand=0; call argument=0',
             'new_skeleton_quota':'shared total plan and execution budget; no operation-specific quota'}
    return {**value, 'identity':digest(value)}


@dataclass(frozen=True)
class EditPlan:
    parent_index: int
    site_path: tuple[int, ...]
    materials: tuple[str, ...]
    operation: str
    rationale: str
    catalog_identity: str
    context_identity: str
    cycle: int
    bank_identity: str

    def __post_init__(self):
        if (type(self.parent_index) is not int or self.parent_index < 0
                or type(self.site_path) is not tuple
                or any(type(i) is not int or i < 0 for i in self.site_path)
                or type(self.materials) is not tuple or len(set(self.materials)) != len(self.materials)
                or any(not _valid_identity(m) for m in self.materials)
                or self.operation not in OPERATIONS or not _valid_identity(self.rationale)
                or type(self.cycle) is not int or self.cycle < 0
                or not all(_valid_identity(v) for v in
                           (self.catalog_identity, self.context_identity, self.bank_identity))):
            raise ValueError('invalid typed pre-execution plan')

    @property
    def identity(self):
        return digest(asdict(self))


def validate_plan(plan, catalog, *, context_identity=None):
    _check_catalog(catalog)
    if (not isinstance(plan, EditPlan) or plan.catalog_identity != catalog['identity']
            or plan.cycle != catalog['cycle'] or plan.bank_identity != catalog['bank_identity']
            or (context_identity is not None and plan.context_identity != context_identity)
            or plan.parent_index >= len(catalog['parents'])):
        raise ValueError('stale or crossed plan/bank/cycle/context')
    parent = catalog['parents'][plan.parent_index]
    if (list(plan.site_path) not in [s['path'] for s in parent['sites']]
            or not set(plan.materials).issubset(m['material_id'] for m in catalog['materials'])
            or (plan.operation == 'new_skeleton' and plan.site_path)):
        raise ValueError('unknown plan site/material or non-root new skeleton')


def parse_plan(raw, catalog, context, *, require_site_expression=False):
    if (not isinstance(raw, dict) or not PLAN_FIELDS.issubset(raw)
            or set(raw)-PLAN_FIELDS-{'site_expression','site_size'}
            or not isinstance(raw['site_path'], list) or not isinstance(raw['materials'], list)):
        raise ValueError('plan must contain only parent, site, material, operation and rationale')
    plan = EditPlan(**{**{k:raw[k] for k in PLAN_FIELDS}, 'site_path':tuple(raw['site_path']), 'materials':tuple(raw['materials']),
                     'catalog_identity':catalog['identity'], 'context_identity':digest(context),
                     'cycle':catalog['cycle'], 'bank_identity':catalog['bank_identity']})
    validate_plan(plan, catalog, context_identity=digest(context))
    site=next(s for s in catalog['parents'][plan.parent_index]['sites'] if s['path']==list(plan.site_path))
    if 'site_size' in raw and (type(raw['site_size']) is not int or raw['site_size']!=site['ast_size']):
        raise ValueError('echoed site size disagrees with frozen catalog')
    if require_site_expression and 'site_expression' not in raw:
        raise ValueError('missing required site_expression')
    if require_site_expression:
        try:
            matching_site = s2_plan_contract.expression_identity(raw['site_expression']) == (
                s2_plan_contract.expression_identity(site['expression']))
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            matching_site = False
        if not matching_site:
            raise ValueError('echoed site expression disagrees with frozen catalog')
    elif 'site_expression' in raw:
        try:
            equal=(isinstance(raw['site_expression'],str) and
                ast.dump(ast.parse(raw['site_expression'],mode='eval'))==ast.dump(ast.parse(site['expression'],mode='eval')))
        except (SyntaxError,ValueError,TypeError): equal=False
        if not equal: raise ValueError('echoed site expression disagrees with frozen catalog')
    return plan


def _cost(telemetry):
    requests = telemetry.get('provider_requests', [telemetry])
    attempts = [o for request in requests for o in request.get('provider_outcomes', [])]
    fields = ('provider_http_status', 'provider_error', 'provider_prompt_tokens',
              'provider_completion_tokens', 'provider_elapsed_s','provider_finish_reason',
              'provider_reasoning_chars','provider_content_chars')
    outcomes = [{k:o.get(k) for k in fields} for o in attempts]
    audit = {'logical_calls':1, 'provider_requests':len(requests), 'provider_attempts':len(attempts),
             'provider_outcomes':outcomes}
    for key in ('prompt_tokens','completion_tokens','elapsed_s'):
        values = [o.get('provider_'+key) for o in attempts]
        audit[key] = sum(values) if values and all(type(v) in (int,float) and v >= 0 for v in values) else None
    return audit


def empty_length_termination(outcome):
    return (outcome.get('provider_http_status') == 200
            and outcome.get('provider_finish_reason') == 'length'
            and outcome.get('provider_content_chars') == 0
            and outcome.get('provider_error') == "ProtocolError('provider_content_missing')")


def _request(runtime, system, payload, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    request = {'system':system, 'payload':copy.deepcopy(payload)}
    write(output/'REQUEST.json', request)
    wire,aliases=codec.encode(payload)
    size=codec.budget(system,wire)
    write(output/'PROVIDER_REQUEST.json',{'system':system,'payload':wire})
    write(output/'PROMPT_BUDGET.json',size)
    if aliases:write(output/'MATERIAL_ALIAS_MAP.json',aliases)
    if not size['within_limit']:
        write(output/'FAILURE.json',{'stage':'input_budget','provider_calls':0,**size})
        raise ValueError('compact request exceeds frozen input byte budget')
    # Guard real transport again, including runtime-owned JSON format repairs.
    transport=getattr(runtime,'_request',None);transport_count=0
    def bounded_transport(messages,prompt_hash):
        nonlocal transport_count
        transport_count+=1
        actual=sum(len(m['content'].encode('utf-8')) for m in messages)
        write(output/f'TRANSPORT_INPUT_{transport_count:02d}.json',
              {'message_content_utf8_bytes':actual,'limit':size['maximum_message_content_utf8_bytes']})
        if actual>size['maximum_message_content_utf8_bytes']:
            raise ValueError('transport/format-repair input exceeds frozen byte budget')
        run_budget=getattr(runtime,'structured_input_budget',None)
        if run_budget is not None:
            run_budget.reserve(actual,runtime.settings.attempts,prompt_hash)
        return transport(messages,prompt_hash)
    if transport is not None:runtime._request=bounded_transport
    telemetry_start=len(getattr(runtime,'telemetry',[]))
    try:
        raw, telemetry = runtime.complete_json(system_message=system, payload=wire)
    except Exception as error:
        logs=getattr(runtime,'telemetry',[])
        safe=_cost(logs[-1]) if len(logs)>telemetry_start else None
        write(output/'FAILURE.json', {'stage':'transport_or_provider', 'error_type':type(error).__name__,
                                     'transport':safe,'provider_failure_is_abstention':False})
        raise
    finally:
        if transport is not None:runtime._request=transport
    audit = _cost(telemetry)
    if 'invalid_output' in telemetry:
        audit['invalid_output'] = telemetry['invalid_output']
    if 'replayed_request' in telemetry:
        audit['replayed_request'] = telemetry['replayed_request']
    write(output/'RESPONSE.json', {'raw':raw, 'transport':audit})
    outcomes = audit['provider_outcomes']
    recovered=lambda o:(o['provider_http_status']==200 and o['provider_error']=="ProtocolError('provider_content_missing')"
                       and o['provider_finish_reason'] in {'stop','unknown'})
    recovered_timeout=lambda o:(o['provider_http_status'] is None and
        isinstance(o['provider_error'],str) and o['provider_error'].startswith('ReadTimeout('))
    empty_truncation = (raw is None and audit.get('invalid_output', {}).get('reason') == 'empty_output_at_length_limit')
    if (not outcomes or any(type(o['provider_http_status']) is not int
                           or not 200 <= o['provider_http_status'] < 300
                           or (o['provider_error'] and not (
                               (i<len(outcomes)-1 and recovered(o)) or
                               (i==len(outcomes)-1 and empty_truncation and empty_length_termination(o))))
                           for i,o in enumerate(outcomes)
                           if not (i<len(outcomes)-1 and recovered_timeout(o)))):
        write(output/'FAILURE.json', {'stage':'transport', 'provider_failure_is_abstention':False})
        raise ValueError('provider failure cannot become plan abstention')
    return raw, {**audit,'input_budget':size, 'prompt_hash':digest({'system':system,'payload':wire}),
                 'local_request_hash':digest(request),'response_hash':digest(raw)}


PROPOSE_SYSTEM = (
    'Return JSON with plans: an array of the requested count. Each plan has exactly '
    'parent_index (integer), site_path (integer array following catalog path_rule), materials (array of node IDs such as n0), '
    'operation (replace/add/multiply/new_skeleton), rationale (nonempty string). '
    'Jointly choose parent, site, material and operation using the supplied training-only context. '
    'Do not generate an equation or replacement subtree yet. No score or admission claims. '
    'new_skeleton requires root site_path=[] and shares the same total budget as other operations. '
    'materials may be empty; selected material aliases must actually be used during execution. '
    'Return exactly count plans, not count plus an extra new_skeleton. Only the first count '
    'array entries are eligible; invalid entries consume slots and are never replaced. '
    'Read fitting_contract before choosing an edit: changing only an outer fitted coefficient '
    'does not make a new structure, and repeated additive basis terms are rejected. '
    'Do not interpret a regional residual score as the utility of a particular subtree.')


def proposal_request(catalog, context, count=4, *, target_probes=None, evidence_catalog=None,
                     plan_contract=None, require_site_expression=False, require_target_subtree=False,
                     use_node_identity=False):
    _check_catalog(catalog)
    if type(count) is not int or count < 1: raise ValueError('positive frozen plan budget required')
    context_id = digest(context)
    payload = {'contract':CONTRACT, 'stage':'propose', 'count':count,
               'catalog':catalog, 'context':context, 'context_identity':context_id}
    system=PROPOSE_SYSTEM
    if use_node_identity:
        if require_site_expression:
            raise ValueError('Node identities replace manual site echoes')
        payload['use_node_identity'] = True
        system = system.replace(
            'parent_index (integer), site_path (integer array following catalog path_rule)',
            'parent_identity and node_id (exact strings from the same frozen parent entry)')
        system = system.replace('root site_path=[]','the root node with an empty path')
        system = system.replace('Do not generate an equation or replacement subtree yet.',
                                'Do not return a full equation or repeat the original site expression.')
        system += ' A site entry is node_id:path, for example s12:01. Return only the ID s12.'
    if plan_contract is not None:
        if plan_contract != s2_plan_contract.SCHEMA:
            raise ValueError('unknown S2 plan contract')
        payload['plan_contract'] = plan_contract
        system += s2_plan_contract.PROPOSAL_INSTRUCTION
    if require_site_expression:
        payload['require_site_expression'] = True
        system += (
            ' This version also requires site_expression, the fully expanded original '
            'subtree at site_path in the chosen parent before editing. '
            'site_path identifies where the edit goes. materials identify which subtrees '
            'are available for use there. The destination and material origins are independent.'
        )
    if evidence_catalog is not None:
        audit_claim(evidence_catalog,'exploratory',[])
        payload['diagnostic_evidence_catalog']=evidence_catalog
        system+=(' Each plan MUST also contain diagnostic_claim: one of diagnostic_evidence_catalog.claims, '
            'and evidence_ids: an array of exact IDs from that catalogue. Use exploratory and [] '
            'when the edit is an unverified exploration. One-axis regions do not prove interactions. '
            'No summary proves missing topology. These fields record provenance, not admission authority.')
    if target_probes is not None:
        if (type(target_probes) is not tuple or len(set(target_probes))!=len(target_probes)
                or any(not isinstance(v,str) or not v for v in target_probes)):
            raise ValueError('frozen target probe tuple required')
        payload['target_probe_choices']=list(target_probes)
        system+=(' Additionally each plan MUST contain target_probe: one exact string from '
            'target_probe_choices, or JSON null when no listed target motivates the edit. '
            'Choose the target before execution; do not invent a probe or infer proof of repair.')
    if require_target_subtree:
        payload['require_target_subtree'] = True
        system += (' Each plan must supply target_subtree: the exact expanded RHS subtree to generate '
                   'as the replacement or added/multiplied operand, without material aliases, '
                   'or JSON null for an open edit.')
    return system, payload


def _subtree_request(plan, catalog, target):
    from scripts import s2_target_subtree_contract as contract

    parent = catalog['parents'][plan.parent_index]['expression']
    path = list(plan.site_path)
    if plan.operation in ('add', 'multiply'):
        path.append(1)
    return contract.preflight({
        'plan_id':plan.identity, 'parent_hash':contract.expression_hash(parent),
        'action':plan.operation, 'site_path':list(plan.site_path), 'material_id':None,
        'target_status':'unspecified' if target is None else 'explicit',
        'target_subtree':target, 'result_path':None if target is None else path,
    }, parent_expression=parent, material_catalog={}, allowed_actions=catalog['operations'])


def propose(runtime, catalog, context, output, count=4, *, target_probes=None, evidence_catalog=None,
            plan_contract=None, require_site_expression=False, require_target_subtree=False,
            use_node_identity=False):
    system, payload = proposal_request(catalog, context, count, target_probes=target_probes,
        evidence_catalog=evidence_catalog, plan_contract=plan_contract,
        require_site_expression=require_site_expression, require_target_subtree=require_target_subtree,
        use_node_identity=use_node_identity)
    context_id = payload['context_identity']
    _, aliases = codec.compact_catalog(catalog)
    node_lookup = codec.edit_addresses(catalog)[1] if use_node_identity else None
    raw, cost = _request(runtime, system, payload, output)
    plans, rejections, plan_targets, plan_evidence = [], [], {}, {}
    material_contracts = {}
    subtree_contracts = {}
    received_count = None
    if not isinstance(raw, dict) or set(raw) != {'plans'} or not isinstance(raw['plans'],list):
        if 'invalid_output' in cost:
            rejections.append({'stage':'model_output','reason':cost['invalid_output']['reason']})
        else:
            rejections.append({'stage':'typed_plan', 'reason':'plans-only object with array required'})
    else:
        received_count = len(raw['plans'])
        # Fix eligibility before parsing or scoring. An invalid prefix entry
        # never permits a later entry to consume its slot.
        for i in range(count, received_count):
            rejections.append({'index':i, 'stage':'proposal_budget', 'reason':'outside fixed response-order prefix'})
        for i in range(received_count, count):
            rejections.append({'index':i, 'stage':'typed_plan', 'reason':'missing registered plan slot'})
        seen = set()
        for i, row in enumerate(raw['plans'][:count]):
            try:
                target=None
                evidence=None
                if evidence_catalog is not None:
                    if not isinstance(row,dict) or not {'diagnostic_claim','evidence_ids'}<=set(row):
                        raise ValueError('explicit diagnostic claim and evidence references required')
                    row=dict(row)
                    evidence=audit_claim(evidence_catalog,row.pop('diagnostic_claim'),row.pop('evidence_ids'))
                if target_probes is not None:
                    if not isinstance(row,dict) or 'target_probe' not in row:
                        raise ValueError('explicit target_probe or null required')
                    row=dict(row);target=row.pop('target_probe')
                    if target is not None and (not isinstance(target,str) or target not in target_probes):
                        raise ValueError('unknown diagnostic target probe')
                expressions = None
                if require_target_subtree:
                    if not isinstance(row, dict) or 'target_subtree' not in row:
                        raise ValueError('explicit target_subtree or null required')
                    row = dict(row)
                    subtree = row.pop('target_subtree')
                if plan_contract is not None and isinstance(row, dict):
                    row = dict(row)
                    expressions = row.pop('material_expressions', None)
                if node_lookup is not None:
                    row = resolve_node_plan(row, node_lookup)
                plan = parse_plan(codec.decode_plan(row,aliases), catalog, context,
                                  require_site_expression=require_site_expression)
                if require_target_subtree:
                    subtree_request = _subtree_request(plan, catalog, subtree)
                # Rationale wording cannot manufacture a distinct intervention.
                semantic_id = digest([plan.parent_index,plan.site_path,plan.materials,plan.operation])
                if semantic_id in seen: raise ValueError('duplicate edit intervention')
            except (ValueError, TypeError, KeyError, SyntaxError, RecursionError) as error:
                rejections.append({'index':i, 'stage':'typed_plan', 'reason':str(error)})
            else:
                # Preserve the existing random draw. A selected invalid commitment
                # consumes its slot in both arms; a later plan cannot fill it.
                if plan_contract is not None:
                    material_contracts[plan.identity] = s2_plan_contract.audit_material_claims(
                        plan, catalog, row['materials'], expressions, aliases)
                seen.add(semantic_id);plans.append(plan)
                if require_target_subtree:
                    subtree_contracts[plan.identity] = subtree_request
                if target_probes is not None:plan_targets[plan.identity]=target
                if evidence_catalog is not None:plan_evidence[plan.identity]=evidence
    audit = {**cost, 'catalog_identity':catalog['identity'], 'context_identity':context_id,
             'plan_budget_policy':PLAN_BUDGET_POLICY, 'received_count':received_count,
             'excess_count':max(0,received_count-count) if received_count is not None else 0,
             'requested_count':count, 'valid_count':len(plans), 'rejections':rejections,
             'plan_ids':[p.identity for p in plans], 'final_formulas_generated':False}
    if target_probes is not None:
        audit['plan_targets']=plan_targets
        audit['target_selection_policy']='LLM_explicit_preexecution_target_or_null_v1'
    if evidence_catalog is not None:
        audit['plan_evidence']=plan_evidence
        audit['evidence_catalog_identity']=evidence_catalog['identity']
    if plan_contract is not None:
        audit.update(plan_contract=plan_contract, material_contracts=material_contracts)
    if require_target_subtree:
        audit['subtree_contracts'] = subtree_contracts
    if require_site_expression:
        audit['require_site_expression'] = True
    write(Path(output)/'PLANS_FROZEN.json', {'plans':[asdict(p) for p in plans], 'audit':audit})
    return tuple(plans), audit


def resolve_node_plan(row, lookup):
    if (not isinstance(row, dict)
            or set(row) != (PLAN_FIELDS - {'parent_index','site_path'}) | {'parent_identity','node_id'}
            or not isinstance(row['node_id'], str) or row['node_id'] not in lookup):
        raise ValueError('Expected a registered AST node ID with its frozen parent identity')
    parent, index, path = lookup[row['node_id']]
    if row['parent_identity'] != parent:
        raise ValueError('AST node does not belong to frozen parent identity')
    return {**{k:v for k,v in row.items() if k not in ('parent_identity','node_id')},
            'parent_index':index,'site_path':path}


def _check_material_policy(policy):
    if type(policy) is not str or policy not in MATERIAL_POLICIES:
        raise ValueError('explicit required/advisory material policy required')


def materialize(plan, catalog, context, raw, *, material_policy='required'):
    """A selected local edit cannot silently overwrite an unselected subtree."""
    _check_material_policy(material_policy)
    validate_plan(plan, catalog, context_identity=digest(context))
    if (not isinstance(raw, dict) or set(raw) != {'plan_id','replacement'}
            or raw['plan_id'] != plan.identity or not isinstance(raw['replacement'],str)
            or not 0 < len(raw['replacement']) <= 4096):
        raise ValueError('execution response must bind selected plan and replacement only')
    by_id = {m['material_id']:m for m in catalog['materials']}
    aliases = {f'm{i}':ast.parse(by_id[mid]['expression'],mode='eval').body for i,mid in enumerate(plan.materials)}
    replacement = ast.parse(raw['replacement'],mode='eval').body
    if len(list(ast.walk(replacement))) > AST_NODE_BUDGET:
        raise ValueError('replacement AST exceeds finite budget')
    names = {n.id for n in ast.walk(replacement) if isinstance(n,ast.Name)}
    # A provider may inline the exact catalog subtree instead of its alias.
    # Accept only identical ASTs; no symbolic simplification or fuzzy matching.
    subtrees={ast.dump(n,include_attributes=False) for n in ast.walk(replacement)}
    used = {alias for alias,node in aliases.items()
            if alias in names or ast.dump(node,include_attributes=False) in subtrees}
    if material_policy == 'required' and len(used) != len(aliases):
        raise ValueError('selected materials were not used')
    class Expand(ast.NodeTransformer):
        def visit_Name(self,node): return copy.deepcopy(aliases.get(node.id,node))
    replacement = Expand().visit(replacement)
    root = ast.parse(catalog['parents'][plan.parent_index]['expression'],mode='eval').body
    site = next(node for path,node in _sites(root) if path == plan.site_path)
    if plan.operation == 'add': replacement = ast.BinOp(left=copy.deepcopy(site),op=ast.Add(),right=replacement)
    elif plan.operation == 'multiply': replacement = ast.BinOp(left=copy.deepcopy(site),op=ast.Mult(),right=replacement)
    final = _replace(root,plan.site_path,replacement)
    if len(list(ast.walk(final))) + 1 > AST_NODE_BUDGET:
        raise ValueError('materialized AST exceeds finite budget')
    expression = ast.unparse(ast.fix_missing_locations(final))
    support = compile_fixed_formula_support(expression,catalog['n_features'])
    result = {'expression':expression, 'source':'llm_structured_edit', 'lineage_id':plan.identity,
            'plan_id':plan.identity, 'parent_expression':catalog['parents'][plan.parent_index]['expression'],
            'site_path':list(plan.site_path), 'site_expression_before':ast.unparse(site),
            'site_expression_after':ast.unparse(replacement), 'operation':plan.operation,
            'material_ids':list(plan.materials), 'support_id':digest(support),
            'catalog_identity':catalog['identity'], 'context_identity':digest(context),
            'cycle':plan.cycle, 'bank_identity':plan.bank_identity}
    if material_policy == 'advisory':
        result.update(material_policy=material_policy,
            material_use_semantics='syntactic_occurrence_before_alias_expansion_not_predictive_contribution',
            used_material_ids=[mid for i,mid in enumerate(plan.materials) if f'm{i}' in used],
            omitted_material_ids=[mid for i,mid in enumerate(plan.materials) if f'm{i}' not in used])
    return result


EXECUTE_SYSTEM = (
    'Execute exactly the selected structural edit. Return JSON with only plan_id and replacement '
    '(one RHS subtree). For replace/new_skeleton this replaces the selected site. For add/multiply '
    'the system combines the old site with this subtree; do not repeat the old site yourself. '
    'Use every supplied material alias m0,m1,... at least once. Aliases are expanded by the system. '
    'Use x0,x1,...,finite numbers,+,-,*,/,constant powers with absolute exponent <=4, '
    'sin,cos,tanh,exp,log,sqrt,Abs. No assignments, statements, attributes or imports. '
    'Do not change parent, site, operation, selected materials or plan_id. '
    'Respect fitting_contract: outer amplitudes are refitted, inner nonlinear constants stay fixed, '
    'and duplicate additive terms are rejected. Do not use a coefficient-only edit as structural repair.')


def execution_request(plan, catalog, context, selected, *, execution_target=None,
                      material_policy='required', plan_contract=None):
    by_id = {m['material_id']:m for m in catalog['materials']}
    payload = {'contract':CONTRACT, 'stage':'execute', 'plan_id':plan.identity, 'plan':asdict(plan),
               'parent':catalog['parents'][plan.parent_index], 'context':context,
               'materials':{f'm{i}':by_id[mid]['expression'] for i,mid in enumerate(plan.materials)},
               'n_features':catalog['n_features'], 'selected_plan_ids':list(selected)}
    if plan_contract is not None:
        # The raw prose remains in RESPONSE and PLANS_FROZEN. The executor sees
        # only the operation, site and ordered bindings resolved by the program.
        del payload['plan']['rationale']
        payload['plan_contract'] = plan_contract
    if execution_target is not None:
        payload['frozen_diagnostic_target']=execution_target
    system = EXECUTE_SYSTEM
    if material_policy == 'advisory':
        payload['execution_material_policy'] = 'advisory'
        system = system.replace('Use every supplied material alias m0,m1,... at least once. ',
            'Supplied material aliases m0,m1,... are optional suggestions; you may omit any or all. ')
    return system, payload


def execute(runtime, plan, catalog, context, output, selected_plan_ids, *, execution_target=None,
            material_policy='required', material_contract=None, subtree_contract=None,
            r2_proposal_only=False, factorial_proposal_only=False, deterministic_explicit=False):
    _check_material_policy(material_policy)
    validate_plan(plan, catalog, context_identity=digest(context))
    selected = tuple(selected_plan_ids)
    if (not selected or len(set(selected)) != len(selected) or plan.identity not in selected):
        raise ValueError('execution requires a frozen selected plan identity')
    if material_contract is not None:
        s2_plan_contract.verify_record(material_contract, plan, catalog)
        if material_contract['status'] != 'verified':
            audit = {'status':'material_contract_rejected', 'stage':'plan_contract',
                     'reason':material_contract['reason'], 'plan_id':plan.identity,
                     'selected_plan_ids':list(selected), 'material_policy':material_policy,
                     'material_contract_identity':material_contract['identity'], 'candidate_identity':None,
                     'logical_calls':0, 'provider_requests':0, 'provider_attempts':0,
                     'provider_outcomes':[], 'elapsed_s':0, 'prompt_tokens':0, 'completion_tokens':0}
            Path(output).mkdir(parents=True, exist_ok=False)
            write(Path(output)/'PLAN_CONTRACT_REJECTED.json', audit)
            return None, audit
    system, payload = execution_request(plan, catalog, context, selected, execution_target=execution_target,
        material_policy=material_policy, plan_contract=None if material_contract is None else material_contract['schema'])
    if subtree_contract is not None:
        from scripts import s2_target_subtree_contract as contract

        if subtree_contract != _subtree_request(plan, catalog, subtree_contract['target_subtree']):
            raise ValueError('target subtree commitment differs from selected plan')
        payload['target_subtree_contract'] = subtree_contract
    if factorial_proposal_only:
        projected = {k:v for k,v in context.items() if k not in ('identity', 'r1_multiview', 'r2_evidence', 'r2_evidence_sha256')}
        payload['context'] = {**projected, 'identity':digest(projected)}
    if r2_proposal_only:
        evidence = context.get('r2_evidence')
        if evidence is None or digest(evidence) != context.get('r2_evidence_sha256'):
            raise ValueError('Invalid frozen R2 proposal evidence')
        projected = {k: v for k, v in context.items()
                     if k not in ('identity', 'r2_evidence', 'r2_evidence_sha256')}
        payload['context'] = {**projected, 'identity': digest(projected)}
    # Selection is represented in the immutable request before any execution response.
    if deterministic_explicit and subtree_contract is not None and subtree_contract['target_status']=='explicit':
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=False)
        raw = {'plan_id':plan.identity,'replacement':subtree_contract['target_subtree']}
        cost = dict(execution_mode='deterministic_explicit', logical_calls=0, provider_requests=0,
                    provider_attempts=0, provider_outcomes=[], prompt_tokens=0, completion_tokens=0)
        write(folder/'DETERMINISTIC_EXECUTION.json', {'request':payload,'replacement':raw})
    else:
        raw, cost = _request(runtime, system, payload, output)
    if material_contract is not None:
        cost = {**cost, 'material_contract_identity':material_contract['identity']}
    if material_policy == 'advisory':
        cost = {**cost, 'material_policy':material_policy}
    try:
        candidate = materialize(plan,catalog,context,raw,material_policy=material_policy)
        if subtree_contract is not None:
            verdict = contract.verify_execution(subtree_contract, candidate['expression'])
            cost = {**cost, 'subtree_verdict':verdict}
            contract.enforce_postflight(verdict)
    except (ValueError, SyntaxError, TypeError, KeyError) as error:
        rejected={**cost,'plan_id':plan.identity,
                  'stage':'model_output' if 'invalid_output' in cost else 'materialization',
                  'reason':cost['invalid_output']['reason'] if 'invalid_output' in cost else str(error),
                  'status':'invalid_execution_contract','candidate_identity':None}
        write(Path(output)/'EXECUTION_REJECTED.json',rejected)
        return None,rejected
    audit = {**cost, 'plan_id':plan.identity, 'selected_plan_ids':list(selected),
             'catalog_identity':catalog['identity'], 'context_identity':digest(context),
             'candidate_identity':digest(candidate), 'independent_admission_performed':False}
    write(Path(output)/'CANDIDATE_MATERIALIZED.json', {'candidate':candidate,'audit':audit})
    return candidate,audit
