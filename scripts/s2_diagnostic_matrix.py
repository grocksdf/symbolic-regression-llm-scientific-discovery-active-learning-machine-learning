"""One-cycle matched comparisons of diagnostic prompts and generation interfaces."""
import ast
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.structural_plan_pool import candidate_domain_status
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from hypothesis_mvp.hypotheses.expression_limits import AST_NODE_BUDGET
from scripts import structured_edit_protocol as edits, structured_prompt_codec as codec
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.formula_discovery_selection import evaluate_top1
from scripts.predictive_deficit_diagnostics import DeficitConfig
from scripts.reference_regression_predictive import UnsupportedReferenceRegression
from scripts.run_formula_discovery_evaluation_matrix import aggregate
from scripts.run_regional_structural_matrix import hash_file, write
from scripts.s2_diagnostic_context_pair import build_context_pair
from scripts.s2_material_matrix import assess_component, components, formula_selection
from scripts.s2_plan_contract import SCHEMA as PLAN_CONTRACT
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND


ARMS = ('local', 'bank')
R2_ARMS = ('local', 'local_r2')
FACTORIAL_ARMS = ('local', 'local_r1', 'local_r2', 'local_r1_r2')
FACTORIAL_CONTRASTS = (('local_r2','local'), ('local_r1_r2','local_r1'),
                       ('local_r1','local'), ('local_r1_r2','local_r2'))
INTERFACE_ARMS = ('edit', 'direct')
MULTIVIEW_ARMS = ('bank', 'r1')
ROLES = ('fit', 'diagnosis', 'left', 'right', 'formula_selection', 'reporting')
PLAN_OPTIONS = {'plan_contract':PLAN_CONTRACT, 'require_site_expression':True}
PLAN_COUNT = 4
EXECUTION_SLOTS = 2
BOOTSTRAP = {'bootstrap_seed':20261123, 'bootstrap_resamples':10000}

DIRECT_SYSTEM = (
    'Propose one complete formula for the target using the supplied training-only context and parent. '
    'Return JSON with exactly one key expression, whose value is a complete right-hand-side expression. '
    'The parent and its catalog are optional ingredients. Write the entire formula using x0,x1,..., '
    'finite numbers,+,-,*,/,constant powers with absolute exponent <=4, sin,cos,tanh,exp,log,sqrt,Abs. '
    'Expand any catalog aliases into their expressions. No assignments, statements, attributes or imports. '
    'Respect fitting_contract. Produce a distinct structure and avoid coefficient-only edits. '
    'Do not treat diagnostic evidence as proof of a specific edit or of admission.'
)


def direct_request(catalog, context, slot):
    compact, _ = codec.compact_catalog(catalog)
    return DIRECT_SYSTEM, {'stage':'direct_formula', 'slot':slot, 'slot_count':EXECUTION_SLOTS,
        'context':context, 'catalog':compact, 'parent_expression':catalog['parents'][0]['expression'],
        'fitting_contract':codec.fitting_contract()}


def direct_candidate(runtime, catalog, context, slot, path):
    system, payload = direct_request(catalog, context, slot)
    raw, audit = edits._request(runtime, system, payload, path)
    identity = digest({'request':audit['prompt_hash'], 'response':audit['response_hash']})
    try:
        if (not isinstance(raw, dict) or set(raw) != {'expression'} or not isinstance(raw['expression'], str)
                or not 0 < len(raw['expression']) <= 4096):
            raise ValueError('direct response must contain one expression only')
        node = ast.parse(raw['expression'], mode='eval')
        if sum(1 for _ in ast.walk(node)) > AST_NODE_BUDGET:
            raise ValueError('materialized AST exceeds finite budget')
        expression = ast.unparse(node.body)
        support = compile_fixed_formula_support(expression, catalog['n_features'])
    except (ValueError, SyntaxError, RecursionError) as error:
        reason = audit.get('invalid_output', {}).get('reason', str(error))
        write(path/'EXECUTION_REJECTED.json', {'status':'invalid_execution_contract', 'reason':reason, 'audit':audit})
        return None, {**audit, 'status':'invalid_execution_contract', 'reason':reason}
    candidate = {'expression':expression, 'source':'llm_direct_formula', 'lineage_id':identity,
        'support_id':digest(support), 'parent_expression':payload['parent_expression'],
        'catalog_identity':catalog['identity'], 'context_identity':digest(context), 'slot':slot}
    write(path/'CANDIDATE_MATERIALIZED.json', {'candidate':candidate, 'audit':audit})
    return candidate, audit


def interface_preflight(catalog, context, edit_request):
    requests = [direct_request(catalog, context, slot) for slot in range(EXECUTION_SLOTS)]
    wire_requests = []
    for system, payload in requests:
        wire, _ = codec.encode(payload)
        if not codec.budget(system, wire)['within_limit']:
            raise ValueError('direct formula preview exceeds registered byte budget')
        if wire['context'] != edit_request['payload']['context'] or wire['catalog'] != edit_request['payload']['catalog']:
            raise ValueError('paired interface evidence differs')
        wire_requests.append(digest({'system':system, 'payload':wire}))
    return {'shared_context_identity':digest(context), 'shared_catalog_identity':catalog['identity'],
            'edit_proposal_identity':digest(edit_request), 'direct_slot_identities':wire_requests}


def proposal_pair(catalog, contexts, *, multiview=False, r2=False):
    requests, normalized = {}, {}
    arms = R2_ARMS if r2 else MULTIVIEW_ARMS if multiview else ARMS
    for arm in arms:
        system, payload = edits.proposal_request(catalog, contexts[arm], PLAN_COUNT, **PLAN_OPTIONS)
        wire, _ = codec.encode(payload)
        if not codec.budget(system, wire)['within_limit']:
            raise ValueError(f'{arm} proposal exceeds registered byte budget')
        requests[arm] = {'system':system, 'payload':wire}
        common = deepcopy(wire)
        del common['context_identity']
        del common['context']['identity']
        if multiview:
            targets = common['context']['diagnostic_targets']
            if ('r1_multiview' in targets) != (arm == 'r1'):
                raise ValueError('R1 brief required only in the treatment arm')
            targets.pop('r1_multiview', None)
        elif r2:
            context = common['context']
            evidence = context.pop('r2_evidence', None)
            evidence_hash = context.pop('r2_evidence_sha256', None)
            if arm == 'local_r2':
                if evidence is None or digest(evidence) != evidence_hash:
                    raise ValueError('R2 evidence changed during request encoding')
            elif evidence is not None or evidence_hash is not None:
                raise ValueError('Local control received R2 evidence')
        else:
            del common['context']['diagnostic_targets']
        normalized[arm] = {'system':system, 'payload':common}
    if normalized[arms[0]] != normalized[arms[1]]:
        raise ValueError('proposal requests differ outside the diagnostic intervention')
    return requests, digest(normalized[arms[0]])


def prepare_pair(block, bank, fit, diagnosis, *, multiview=False, evidence_sink=None):
    fit_ids, diagnosis_ids = (tuple(block['data'][role]['row_ids']) for role in ('fit','diagnosis'))
    if bank.fit_identity != digest({'data':fit.fingerprint,'row_ids':fit_ids}):
        raise ValueError('frozen Bank differs from declared fitting rows')
    parent = block['parent']
    if parent not in bank.rows:
        raise ValueError('parent is absent from the frozen Bank')
    catalog = edits.build_catalog([parent], fit.X.shape[1], bank.identity, 0)
    if multiview:
        from scripts.s2_diagnostic_context_pair import build_multiview_pair
        contexts, report = build_multiview_pair(bank, fit, fit_ids, diagnosis, diagnosis_ids,
                                               config=DeficitConfig())
        report_id = digest({key:value for key,value in report.items() if key != 'identity'})
        if (report.get('identity') != report_id
                or contexts['r1']['diagnostic_targets']['r1_multiview'].get('report_identity') != report_id):
            raise ValueError('R1 brief and full evidence differ')
        if evidence_sink is not None:
            evidence_sink.update(deepcopy(report))
    else:
        contexts = build_context_pair(bank, fit, fit_ids, diagnosis, diagnosis_ids, config=DeficitConfig())
    requests, common_identity = proposal_pair(catalog, contexts, multiview=multiview)
    commitment = {'parent':parent, 'bank_identity':bank.identity, 'catalog_identity':catalog['identity'],
                  'common_request_identity':common_identity,
                  'request_identities':{arm:digest(r) for arm,r in requests.items()},
                  'request_bytes':{arm:codec.message_bytes(r['system'],r['payload'])
                                   for arm,r in requests.items()}}
    if multiview:
        commitment['r1_evidence_identity'] = report_id
    return catalog, contexts, requests, commitment


def prepare_r2_requests(catalog, local, evidence):
    if evidence.get('bank_id') != catalog['bank_identity']:
        raise ValueError('R2 evidence belongs to a different frozen Bank')
    if {'r2_evidence', 'r2_evidence_sha256'} & local.keys():
        raise ValueError('Local control already contains R2 evidence')
    treated = {k: deepcopy(v) for k, v in local.items() if k != 'identity'}
    treated.update(r2_evidence=evidence, r2_evidence_sha256=digest(evidence))
    treated['identity'] = digest(treated)
    contexts = {'local':local, 'local_r2':treated}
    requests, common = proposal_pair(catalog, contexts, r2=True)
    return contexts, requests, {'common':common, 'requests':{k:digest(v) for k,v in requests.items()},
        'execution_bytes':check_execute_envelopes(catalog, {'local':local})['local']}


def prepare_factorial_requests(block, bank, fit, diagnosis, catalog, local):
    from scripts.s2_diagnostic_context_pair import build_multiview_pair
    from scripts.s2_multiview_evidence import compact_contrast_brief

    contexts, report = build_multiview_pair(bank, fit, tuple(block['data']['fit']['row_ids']),
        diagnosis, tuple(block['data']['diagnosis']['row_ids']))
    r1 = contexts['r1']['diagnostic_targets']['r1_multiview']
    r2 = block['r2_evidence']
    report_id = digest({k:v for k,v in report.items() if k != 'identity'})
    if report['identity'] != report_id or r1['report_identity'] != report_id or r2['bank_id'] != bank.identity:
        raise ValueError('Factorial evidence provenance mismatch')
    r1 = compact_contrast_brief(r1, report, fit.X)
    request_contexts, requests, normalized = {}, {}, []
    for arm in FACTORIAL_ARMS:
        ctx = deepcopy(local)
        ctx.pop('identity')
        if arm in ('local_r1','local_r1_r2'):
            ctx['r1_multiview'] = r1
        if arm in ('local_r2','local_r1_r2'):
            ctx.update(r2_evidence=r2, r2_evidence_sha256=digest(r2))
        ctx['identity'] = digest(ctx)
        system, payload = edits.proposal_request(catalog, ctx, PLAN_COUNT, **PLAN_OPTIONS,
                                                  require_target_subtree=True)
        wire, _ = codec.encode(payload)
        if not codec.budget(system, wire)['within_limit']:
            raise ValueError(f'{arm} factorial proposal exceeds registered byte budget')
        cleaned = deepcopy(wire)
        cleaned.pop('context_identity')
        cleaned['context'].pop('identity')
        for key in ('r1_multiview','r2_evidence','r2_evidence_sha256'):
            if cleaned['context'].pop(key, None) != ctx.get(key):
                raise ValueError('Factorial evidence changed during encoding')
        normalized.append((system, cleaned))
        request_contexts[arm] = ctx
        requests[arm] = {'system':system, 'payload':wire}
    if any(item != normalized[0] for item in normalized[1:]):
        raise ValueError('Factorial requests differ outside registered evidence')
    commitment = {'r1_report':report_id, 'r2_evidence':digest(r2),
                  'r1_compact_evidence':digest(r1),
                  'request_bytes':{arm:codec.message_bytes(req['system'],req['payload']) for arm,req in requests.items()},
                  'request_identities':{arm:digest(req) for arm,req in requests.items()}}
    return request_contexts, requests, commitment, report


def _component_logpdf(component, data):
    from hypothesis_mvp.pcpi.reference.basis import design_matrix
    from scripts.s2_frozen_recovery import _restore_predictor

    predictor = _restore_predictor(component['predictor'], REFERENCE_BACKEND)
    return predictor.logpdf(design_matrix(data.X, component['support']), data.y)


def _freeze_bank_expansion(top1, core, bank, calibration):
    from hypothesis_mvp.discovery.r2_structural_analysis import calibrate_alpha

    selected = top1['selected_id']
    if selected is None or selected in core:
        return {'alpha':0., 'selected_novel_id':None}
    try:
        score = _component_logpdf(top1['selected_component'], calibration)
        alpha = calibrate_alpha(bank.logpdf(calibration), score, .5)
    except (ValueError, FloatingPointError, OverflowError) as error:
        return {'alpha':None, 'selected_novel_id':selected, 'error':str(error)}
    return {'alpha':alpha, 'selected_novel_id':selected}


def _bank_gain(state, bank, reporting):
    from hypothesis_mvp.discovery.r2_structural_analysis import mixture

    alpha = state['expansion']['alpha']
    if alpha is None or alpha == 0:
        return alpha
    logb = bank.logpdf(reporting)
    logg = _component_logpdf(state['top1']['selected_component'], reporting)
    return float(np.mean(mixture(logb, logg, alpha)-logb))


def check_execute_envelopes(catalog, contexts, *, multiview=False):
    """Exercise the executor with every site and the complete material list."""
    materials = tuple(row['material_id'] for row in catalog['materials'])
    sizes = {}
    paired = {}
    for arm, context in contexts.items():
        maximum = 0
        for site in catalog['parents'][0]['sites']:
            path = tuple(site['path'])
            operation = 'multiply' if path else 'new_skeleton'
            plan = edits.EditPlan(0, path, materials, operation, 'byte preflight', catalog['identity'],
                                  digest(context), 0, catalog['bank_identity'])
            system, payload = edits.execution_request(plan, catalog, context, (plan.identity,'0'*64),
                                                       material_policy='advisory', plan_contract=PLAN_CONTRACT)
            wire, _ = codec.encode(payload)
            budget = codec.budget(system, wire)
            if not budget['within_limit']:
                raise ValueError(f'{arm} all-material execution preview exceeds registered byte budget')
            if multiview:
                # Normalize only lossless wire packing and context-derived hashes for a shared plan.
                common = codec.unpack_row_tables(wire)
                common.pop('row_table_encoding', None)
                if common['plan_id'] != plan.identity or common['selected_plan_ids'] != [plan.identity, '0'*64]:
                    raise ValueError('execution preview differs from the shared selected plan')
                del common['plan_id'], common['selected_plan_ids'], common['plan']['context_identity']
                del common['context']['identity']
                targets = common['context']['diagnostic_targets']
                if ('r1_multiview' in targets) != (arm == 'r1'):
                    raise ValueError('execution R1 brief exposure mismatch')
                targets.pop('r1_multiview', None)
                identity = digest({'system':system, 'payload':common})
                if path in paired and identity != paired[path]:
                    raise ValueError('execution requests differ outside the diagnostic intervention')
                paired[path] = identity
            maximum = max(maximum, budget['message_content_utf8_bytes'])
        sizes[arm] = maximum
    return sizes


def _any_pass(values):
    return True if True in values else None if None in values else False


def _new_pass(core_pass, new_pass):
    if core_pass is True or new_pass is False:
        return False
    return True if core_pass is False and new_pass is True else None


def _usage(audits):
    attempts = [attempt for audit in audits for attempt in audit['provider_outcomes']]
    usage = {'logical_calls':sum(a['logical_calls'] for a in audits),
             'replayed_logical_calls':sum('replayed_request' in a for a in audits),
             'provider_attempts':len(attempts),
             'empty_length_terminations':sum(edits.empty_length_termination(a) for a in attempts),
             'failed_attempts':sum(bool(a['provider_error']) or
                 a['provider_http_status'] not in range(200,300) for a in attempts)}
    for field in ('prompt_tokens','completion_tokens'):
        values = [a['provider_'+field] for a in attempts]
        usage['known_'+field] = sum(value for value in values if value is not None)
        usage['attempts_with_unknown_'+field] = values.count(None)
    return usage


def _assess(component, truth, report):
    symbolic, numeric, joint = assess_component(component, truth, report)
    return {'symbolic':symbolic, 'numeric':numeric, 'joint':joint}


def _raw_topology(expression, truth):
    return assess_symbolic(
        expression, truth['expression'], tuple(truth['input_symbols']),
        parameter_bindings=truth.get('parameter_bindings'),
    )['topology_match']


def run_matrix(*, blocks, read_role, read_truth, load_bank, runtime_factory, output_root, registration,
               compare_interfaces=False, multiview=False, r2=False, factorial=False):
    if sum((compare_interfaces, multiview, r2, factorial)) > 1:
        raise ValueError('one paired intervention per matrix')
    arms = INTERFACE_ARMS if compare_interfaces else ARMS
    if multiview:
        arms = MULTIVIEW_ARMS
    if r2:
        arms = R2_ARMS
    if factorial:
        arms = FACTORIAL_ARMS
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=False)
    write(root/'FREEZE.json', registration)
    pending, costs = [], {arm:[] for arm in arms}
    phase, coordinate = 'generation', None
    try:
        for index, block in enumerate(blocks):
            coordinate = {'task':block['task'], 'seed':block['seed']}
            folder = root/f'block_{index:02d}'
            ids = {role:tuple(block['data'][role]['row_ids']) for role in ROLES}
            flat = sum(ids.values(), ())
            if len(flat) != len(set(flat)):
                raise ValueError('registered roles overlap')
            opened = set()

            def read(role):
                row_ids, data = read_role(index, role)
                expected = DataRole.DEVELOPMENT if role == 'fit' else DataRole.VALIDATION
                if (tuple(row_ids) != ids[role] or len(row_ids) != len(data.X)
                        or data.role is not expected or opened & data.row_fingerprints):
                    raise ValueError('role data identity or isolation failure')
                opened.update(data.row_fingerprints)
                return data

            fit, diagnosis = (read(role) for role in ('fit','diagnosis'))
            if not multiview:
                left, right = (read(role) for role in ('left','right'))
            bank = load_bank(index)
            report = {}
            catalog, contexts, requests, commitment = prepare_pair(
                block, bank, fit, diagnosis, multiview=multiview, evidence_sink=report)
            if (multiview or 'prompt_preflight' in block) and block.get('prompt_preflight') != commitment:
                raise ValueError('paired prompt preflight changed')
            if multiview:
                preview = check_execute_envelopes(catalog, contexts, multiview=True)
                if preview != block.get('all_material_execute_preview_bytes'):
                    raise ValueError('R1 execution envelope changed')
                write(folder/'R1_EVIDENCE.json', report)
            if r2:
                contexts, requests, r2_commitment = prepare_r2_requests(
                    catalog, contexts['local'], block['r2_evidence'])
                if block['r2_preflight'] != r2_commitment:
                    raise ValueError('R2 proposal-only preflight changed')
                commitment['r2_proposal_only'] = r2_commitment
            if factorial:
                contexts, requests, factorial_commitment, r1_report = prepare_factorial_requests(
                    block, bank, fit, diagnosis, catalog, contexts['local'])
                if block['factorial_preflight'] != factorial_commitment:
                    raise ValueError('Factorial proposal preflight changed')
                commitment['factorial'] = factorial_commitment
                write(folder/'R1_EVIDENCE.json', r1_report)
            if compare_interfaces:
                intervention = interface_preflight(catalog, contexts['local'], requests['local'])
                if block.get('interface_preflight') != intervention:
                    raise ValueError('paired interface preflight changed')
                commitment['interfaces'] = intervention
            write(folder/'PAIR_FROZEN.json', {'coordinate':coordinate, **commitment})
            if multiview:
                left, right = (read(role) for role in ('left','right'))
            core = components(bank)
            states = {}
            runtimes = {arm:runtime_factory(index, arm) for arm in arms}
            if len({id(runtime) for runtime in runtimes.values()}) != len(arms):
                raise ValueError('paired runtimes must be isolated')
            order = arms if block['seed'] % 2 else arms[::-1]
            if factorial:
                shift = index//2 % len(arms)
                order = order[shift:] + order[:shift]
            for arm in order:
                source_arm = 'local' if compare_interfaces else arm
                runtime, context = runtimes[arm], contexts[source_arm]
                path = folder/arm
                if arm != 'direct':
                    plans, proposal = edits.propose(runtime, catalog, context, path/'propose',
                                                    PLAN_COUNT, **PLAN_OPTIONS, require_target_subtree=factorial)
                    if json.loads((path/'propose/PROVIDER_REQUEST.json').read_bytes()) != requests[source_arm]:
                        raise ValueError('actual provider request differs from matched preview')
                    costs[arm].append(proposal)
                    if factorial:
                        eligible, rejected = [], []
                        for plan in plans:
                            system, preview = edits.execution_request(
                                plan, catalog, contexts['local'], (plan.identity, '0'*64),
                                material_policy='advisory', plan_contract=PLAN_CONTRACT)
                            preview['target_subtree_contract'] = proposal['subtree_contracts'][plan.identity]
                            wire, _ = codec.encode(preview)
                            if codec.budget(system, wire)['within_limit']:
                                eligible.append(plan)
                            else:
                                rejected.append(plan.identity)
                        write(path/'EXECUTION_BUDGET_SCREEN.json', {'rejected_plan_ids':rejected})
                        plans = tuple(eligible)
                    indices = np.random.default_rng(block['seed']).permutation(len(plans))[:EXECUTION_SLOTS]
                    selected = tuple(plans[int(i)].identity for i in indices)
                pool = dict(core)
                supports = {tuple(value['support']) for value in pool.values()}
                events = []
                for slot in range(EXECUTION_SLOTS):
                    event = {'slot':slot}
                    if arm == 'direct':
                        candidate, audit = direct_candidate(runtime, catalog, context, slot, path/f'execute_{slot}')
                        if audit['prompt_hash'] != intervention['direct_slot_identities'][slot]:
                            raise ValueError('direct provider request differs from matched preview')
                    else:
                        if slot >= len(indices):
                            events.append({**event, 'status':'no_valid_plan'})
                            continue
                        plan = plans[int(indices[slot])]
                        event['plan_id'] = plan.identity
                        candidate, audit = edits.execute(runtime, plan, catalog, context, path/f'execute_{slot}',
                            selected, material_policy='advisory',
                            material_contract=proposal['material_contracts'][plan.identity],
                            r2_proposal_only=r2 and arm == 'local_r2',
                            factorial_proposal_only=factorial,
                            subtree_contract=proposal['subtree_contracts'][plan.identity] if factorial else None)
                    costs[arm].append(audit)
                    if candidate is None:
                        events.append({**event, 'status':audit['status'], 'reason':audit['reason']})
                        continue
                    expression = candidate['expression']
                    if multiview or r2 or factorial:
                        event['materialized_expression'] = expression
                    support = tuple(compile_fixed_formula_support(expression, fit.X.shape[1]))
                    valid, reason = candidate_domain_status(expression, n_features=fit.X.shape[1],
                                                            domains=(fit.X, diagnosis.X, left.X, right.X))
                    if support in supports:
                        event['status'] = 'duplicate_support'
                    elif not valid:
                        event.update(status='undefined', reason=reason)
                    else:
                        try:
                            fitted = Law([candidate], fit, ids['fit'], backend=REFERENCE_BACKEND)
                        except UnsupportedReferenceRegression as error:
                            event.update(status='reference_unsupported', reason=error.reason)
                        else:
                            additions = components(fitted)
                            pool.update(additions)
                            supports.add(support)
                            event.update(status='fitted', component_ids=list(additions))
                    events.append(event)
                states[arm] = {'pool':pool, 'events':events}
            selection = read('formula_selection')
            generation_ids = sum((ids[r] for r in ('fit','diagnosis','left','right')), ())
            for arm, state in states.items():
                state['top1'] = formula_selection(state['pool'], fit, selection, ids, generation_ids)
                if factorial:
                    state['expansion'] = _freeze_bank_expansion(state['top1'], core, bank, left)
                saved = folder/arm/'POOL_AND_TOP1_FROZEN.json'
                write(saved, state)
                state['sha256'] = hash_file(saved)
            raw_core = tuple(row['expression'] for row in bank.rows) if multiview or r2 or factorial else ()
            pending.append((coordinate, folder, core, states, ids, opened, raw_core))
        write(root/'ALL_POOLS_FROZEN.json', [
            {**c, 'arms':{arm:s['sha256'] for arm,s in states.items()}}
            for c,_,_,states,_,_,_ in pending])
        for _, folder, _, states, _, _, _ in pending:
            for arm, state in states.items():
                if hash_file(folder/arm/'POOL_AND_TOP1_FROZEN.json') != state['sha256']:
                    raise ValueError('frozen pool or Top1 changed')

        phase = 'reporting'
        rows = []
        for index, (coordinate, folder, core, states, ids, opened, raw_core) in enumerate(pending):
            row_ids, report = read_role(index, 'reporting')
            if (tuple(row_ids) != ids['reporting'] or len(row_ids) != len(report.X)
                    or report.role is not DataRole.VALIDATION or opened & report.row_fingerprints):
                raise ValueError('reporting role identity or isolation failure')
            truth = read_truth(index)
            if factorial:
                bank = load_bank(index)
            cache = {cid:_assess(component, truth, report) for cid,component in core.items()}
            core_pass = _any_pass([value['joint'] for value in cache.values()])
            core_topology = _any_pass([value['symbolic']['topology_match'] for value in cache.values()])
            if multiview or r2 or factorial:
                raw_core_topology = _any_pass([_raw_topology(expression, truth) for expression in raw_core])
            for arm, state in states.items():
                outcomes = {}
                for cid, component in state['pool'].items():
                    if cid not in core:
                        if cid not in cache:
                            cache[cid] = _assess(component, truth, report)
                        outcomes[cid] = cache[cid]
                top1 = state['top1']
                rows.append({**coordinate, 'arm':arm, 'e0_joint':core_pass, 'novel_components':outcomes,
                    'execution_statuses':[event['status'] for event in state['events']],
                    'result':{'primary_endpoint':_new_pass(core_pass, _any_pass(
                        [value['joint'] for value in outcomes.values()]))},
                    'topology_endpoint':_new_pass(core_topology, _any_pass(
                        [value['symbolic']['topology_match'] for value in outcomes.values()])),
                    'top1':evaluate_top1(top1, frozen_selection_identity=top1['identity'],
                         truth=truth['expression'], input_symbols=tuple(truth['input_symbols']),
                         parameter_bindings=truth.get('parameter_bindings'),
                         read_evaluation=lambda _:(row_ids, report))})
                if multiview or r2 or factorial:
                    slots = []
                    for event in state['events']:
                        expression = event.get('materialized_expression')
                        value = _raw_topology(expression, truth) if expression is not None else None
                        slots.append({**event, 'prefit_topology_match':value})
                    raw_hit = _any_pass([slot['prefit_topology_match'] for slot in slots
                                         if 'materialized_expression' in slot])
                    rows[-1].update(prefit_slots=slots, raw_e0_topology=raw_core_topology,
                                    prefit_topology_endpoint=_new_pass(raw_core_topology, raw_hit))
                if factorial:
                    try:
                        rows[-1]['bank_conditional_logscore_gain'] = _bank_gain(state, bank, report)
                    except (ValueError, FloatingPointError, OverflowError) as error:
                        rows[-1].update(bank_conditional_logscore_gain=None, bank_scoring_error=str(error))
                    rows[-1]['bank_expansion'] = state['expansion']
        statistics = {'arms':list(arms), 'primary_compare':list(arms[::-1]), **BOOTSTRAP}
        analysis = None if factorial else aggregate(statistics, rows)
        topology = None if factorial else aggregate(statistics, [{**row, 'result':{'primary_endpoint':row['topology_endpoint']}}
                                                                  for row in rows])
        result = {'protocol_complete':True, 'primary':analysis, 'rows':rows,
                  'topology_only':topology, 'provider_usage':{arm:_usage(costs[arm]) for arm in arms},
                  'retrospective_development':True, 'confirmation_accessed':False,
                  'test_ood_accessed':False}
        if multiview or r2:
            result['prefit_topology_only'] = aggregate(statistics, [
                {**row, 'result':{'primary_endpoint':row['prefit_topology_endpoint']}} for row in rows
            ])
        if factorial:
            result['primary'] = {}
            result['factorial_secondary'] = {}
            for treated, control in FACTORIAL_CONTRASTS:
                pair = [row for row in rows if row['arm'] in (control, treated)]
                spec = {**BOOTSTRAP, 'arms':[control,treated], 'primary_compare':[treated,control]}
                name = f'{treated}_minus_{control}'
                result['primary'][name] = aggregate(spec, [
                    {**row, 'result':{'primary_endpoint':row['topology_endpoint']}} for row in pair])
                result['factorial_secondary'][name] = {
                    'joint':aggregate(spec, pair),
                    'prefit':aggregate(spec, [{**row, 'result':{'primary_endpoint':row['prefit_topology_endpoint']}}
                                              for row in pair])}
            result.pop('topology_only')
        if 'continuation' in registration:
            result.update(post_interruption_development=True, original_uninterrupted_run=False)
        write(root/'RESULT.json', result)
        return result
    except Exception as error:
        write(root/'FAILURE.json', {'phase':phase, 'coordinate':coordinate, 'error_type':type(error).__name__,
                                    'protocol_complete':False, 'partial_primary_authorized':False})
        raise
