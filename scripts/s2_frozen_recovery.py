"""Restore identified reference laws without refitting or executing saved code."""
from dataclasses import fields
import copy
import json
from pathlib import Path
import shutil
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.reference_regression_predictive import ReferenceRegression, RankReducedReferenceRegression
from scripts.structured_feedback_loop import Law, REFERENCE_BACKENDS, RANK_REDUCED_BACKEND
from scripts.run_regional_structural_matrix import hash_file


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def _restore_predictor(state, backend):
    if state.get('contract') == RANK_REDUCED_BACKEND and backend == RANK_REDUCED_BACKEND:
        nested = _restore_predictor(state['regression'], None)
        model = RankReducedReferenceRegression(tuple(state['column_scales']),
            tuple(map(tuple, state['basis'])), nested, state['fitting_identity'])
    else:
        model = ReferenceRegression(**{f.name:state[f.name] for f in fields(ReferenceRegression)})
    if digest(model.snapshot()) != digest(state):
        raise ValueError('predictor snapshot contract mismatch')
    return model


def restore_law(snapshot):
    if 'children' in snapshot:
        law=Law(children=[restore_law(c) for c in snapshot['children']],weights=snapshot['weights'])
    else:
        if snapshot.get('backend') not in REFERENCE_BACKENDS:raise ValueError('unsupported saved predictive backend')
        law=object.__new__(Law)
        law.backend=snapshot['backend'];law.rows=copy.deepcopy(snapshot['rows'])
        law.fit_identity=snapshot['fit_identity'];law.children=None
        components=[]
        for c in snapshot['components']:
            model = _restore_predictor(c['predictor'], law.backend)
            components.append((tuple(c['support']),model))
        law.reference_components=tuple(components);law.identity=snapshot['identity']
    law._check_identity()
    if digest(law.snapshot())!=digest(snapshot):raise ValueError('saved law identity mismatch')
    return law


def validate_saved_block(folder,block):
    folder=Path(folder)
    base=restore_law(read(folder/'E0_FROZEN.json')['law'])
    from scripts.deficit_repair_protocol import _validate
    context=read(folder/'CONTEXT_FROZEN.json')
    _validate(context['catalog'],context['context'])
    if context['context']['bank_identity']!=base.identity:raise ValueError('saved context/E0 mismatch')
    generation=sum((tuple(block['data'][r]['row_ids']) for r in
                    ('fit','diagnosis','left','right','calibration','admission')),())
    arms={}
    for arm in ('required','advisory'):
        af=folder/arm;g=read(af/'GENERATION_FROZEN.json');selection=read(af/'TOP1_FROZEN.json')
        if selection['identity']!=digest({k:v for k,v in selection.items() if k!='identity'}):raise ValueError('selection identity mismatch')
        if selection['pool_identities']!={k:digest(v) for k,v in g['pool'].items()}:raise ValueError('saved pool changed')
        if (tuple(selection['generation_ids'])!=generation or
            selection['selection_ids']!=block['data']['formula_selection']['row_ids'] or
            selection['evaluation_ids']!={'ID':block['data']['reporting']['row_ids']}):raise ValueError('saved role scope mismatch')
        cid=selection['selected_id']
        if cid is not None and digest(selection['selected_component'])!=digest(g['pool'][cid]):raise ValueError('selected component differs from pool')
        deployed=restore_law(read(af/'FINAL_BANK_FROZEN.json'))
        unavailable = af/'BANK_UNAVAILABLE.json'
        if unavailable.is_file():
            status = read(unavailable)
            if (status.get('stage') not in ('calibration', 'admission')
                    or not (status.get('reason') == 'undefined_fixed_formula'
                            or (status.get('reason') == 'stacking_numerical_failure' and status.get('stage') == 'calibration'))
                    or status.get('mixture_component_ids') != g['mixture_component_ids']
                    or (af/'ADMISSION_FROZEN.json').exists() or deployed.identity != base.identity):
                raise ValueError('invalid saved unavailable Bank')
            arms[arm] = {'pool':g['pool'], 'base':base, 'deployed':deployed,
                         'events':g['events'], 'selection':selection, 'selection_path':af/'TOP1_FROZEN.json',
                         'selection_sha256':hash_file(af/'TOP1_FROZEN.json'), 'bank_unavailable':status}
            continue
        calibration=read(af/'CALIBRATION_FROZEN.json');admission=read(af/'ADMISSION_FROZEN.json')
        if calibration['mixture_identity']!=admission['mixture_identity']:raise ValueError('calibration/admission crossed')
        mixture=calibration['mixture']
        if digest(mixture)!=calibration['mixture_identity'] or mixture['component_ids']!=g['mixture_component_ids']:
            raise ValueError('frozen calibration mixture changed')
        if (not admission['passed'] or not g['selected']) and deployed.identity!=base.identity:
            raise ValueError('rejected expansion changed deployed bank')
        if admission['passed'] and g['selected']:
            active=[(cid,w) for cid,w in zip(mixture['component_ids'],mixture['weights']) if w>0]
            if (deployed.children is None or [c.identity for c in deployed.children]!=[v[0] for v in active]
                or list(deployed.weights)!=[v[1] for v in active]):raise ValueError('deployed/calibrated mixture mismatch')
        arms[arm]={'pool':g['pool'],'base':base,'deployed':deployed,
                   'events':g['events'],'selection':selection,'selection_path':af/'TOP1_FROZEN.json',
                   'selection_sha256':hash_file(af/'TOP1_FROZEN.json')}
    pair=read(folder/'pair/PAIR_RESULT.json') if (folder/'pair/PAIR_RESULT.json').exists() else None
    if pair is not None and pair.get('execution_complete') is not True:raise ValueError('incomplete paired execution')
    if pair is None and not (folder/'NO_EXECUTION.json').exists():raise ValueError('missing paired execution provenance')
    return arms,read(folder/'propose/REPAIR_PROPOSALS.json'),pair['rows'] if pair else []


def verify_training_fit(arms,fit):
    from scripts.predictive_scale_calibration import array_identity
    from hypothesis_mvp.pcpi.reference.basis import design_matrix
    targets=array_identity(fit.y)
    for state in arms.values():
        for component in state['pool'].values():
            saved=component['predictor']
            model=ReferenceRegression(**{f.name:saved[f.name] for f in fields(ReferenceRegression)})
            if digest(model.snapshot())!=digest(saved):raise ValueError('pool predictor identity changed')
            expected=digest({'design':array_identity(design_matrix(fit.X,component['support'])),'targets':targets})
            if model.fitting_identity!=expected:raise ValueError('saved candidate fit source differs')


def initial_checkpoint(folder,block):
    """Only accept an input-budget stop with zero execution requests sent."""
    folder=Path(folder)
    needed=['E0_FROZEN.json','CONTEXT_FROZEN.json','propose/PLANS_FROZEN.json','propose/REPAIR_PROPOSALS.json']
    if not all((folder/p).is_file() for p in needed):return None
    failure=folder/'pair/PAIR_FAILURE.json'
    if not failure.exists() or read(failure).get('completed_slots')!=0:return None
    failures=list((folder/'pair').rglob('FAILURE.json'))
    if (not failures or any(read(p).get('stage')!='input_budget' or read(p).get('provider_calls')!=0 for p in failures)
        or list((folder/'pair').rglob('RESPONSE.json')) or list((folder/'pair').rglob('TRANSPORT_INPUT_*.json'))):return None
    load_initial_checkpoint(folder)
    files={}
    for p in folder.rglob('*'):
        if p.is_file() and (p.relative_to(folder).parts[0] in {'engine_workspace','propose'} or p.name in needed[:2] or p.name=='ENGINE_RUN.json'):
            files[p.relative_to(folder).as_posix()]=hash_file(p)
    return {'source':str(folder),'files':files,'reason':'E0 and shared plan frozen; zero execution requests before input-budget stop',
            'selected_plan_ids':read(folder/'pair/PAIR_EXECUTION_FROZEN.json')['selected_plan_ids'],
            'failure_sha256':hash_file(failure),'zero_transport_evidence':{str(p.relative_to(folder)):hash_file(p) for p in failures}}


def load_initial_context(folder):
    from scripts.deficit_repair_protocol import _validate
    folder=Path(folder);base=restore_law(read(folder/'E0_FROZEN.json')['law'])
    saved=read(folder/'CONTEXT_FROZEN.json');context,catalog=saved['context'],saved['catalog']
    _validate(catalog,context)
    if context['bank_identity']!=base.identity:raise ValueError('initial checkpoint Bank/context mismatch')
    return base, context, catalog


def load_initial_checkpoint(folder):
    from scripts.structured_edit_protocol import EditPlan,validate_plan
    folder = Path(folder)
    base, context, catalog = load_initial_context(folder)
    plans=[]
    for raw in read(folder/'propose/PLANS_FROZEN.json')['plans']:
        p=EditPlan(**{**raw,'site_path':tuple(raw['site_path']),'materials':tuple(raw['materials'])})
        validate_plan(p,catalog,context_identity=digest(context));plans.append(p)
    return base,context,catalog,tuple(plans),read(folder/'propose/REPAIR_PROPOSALS.json')


def verified_pair_rows(folder, plans, catalog, context, selected):
    from scripts.structured_edit_protocol import materialize

    folder = Path(folder)
    pair = folder/'pair'
    commitment = read(pair/'PAIR_EXECUTION_FROZEN.json')
    result = read(pair/'PAIR_RESULT.json')
    by_id = {p.identity:p for p in plans}
    if (commitment['selected_plan_ids'] != list(selected)
            or commitment['catalog_context_identity'] != digest({'catalog':catalog,'context':context})
            or commitment['shared_plans'] != read(folder/'propose/PLANS_FROZEN.json')['plans']
            or result.get('execution_complete') is not True):
        raise ValueError('completed pair differs from frozen inputs')
    expected = [(slot,pid,arm) for slot,pid in enumerate(selected) for arm in commitment['arm_orders'][pid]]
    if (len(expected) != 2*len(selected)
            or {(slot,arm) for slot,_,arm in expected} != {(i,a) for i in range(len(selected)) for a in ('required','advisory')}
            or expected != [(r['slot'],r['plan_id'],r['arm']) for r in result['rows']]):
        raise ValueError('completed pair has missing or crossed slots')
    for row in result['rows']:
        slot, pid, arm = row['slot'], row['plan_id'], row['arm']
        path = pair/f'slot_{slot:02d}'/arm
        stored = read(path/'REPAIR_EXECUTION.json')
        if (stored != {'candidate':row['candidate'], 'audit':row['audit']}
                or row['audit']['plan_id'] != pid):
            raise ValueError('completed pair differs from arm record')
        if row['audit'].get('status') == 'material_contract_rejected':
            if row['candidate'] is not None or row['audit']['provider_attempts'] != 0 or (path/'RESPONSE.json').exists():
                raise ValueError('invalid skipped execution evidence')
            continue
        raw = read(path/'RESPONSE.json')['raw']
        if digest(raw) != row['audit']['response_hash']:
            raise ValueError('saved execution response changed')
        try:
            candidate = materialize(by_id[pid],catalog,context,raw,material_policy=arm)
        except (ValueError, SyntaxError, TypeError, KeyError) as error:
            reason = (row['audit']['invalid_output']['reason'] if raw is None and 'invalid_output' in row['audit']
                      else str(error))
            if row['candidate'] is not None or reason != row['audit']['reason']:
                raise ValueError('saved execution rejection changed') from error
        else:
            if (digest(candidate) != row['audit']['materialized_edit_identity']
                    or row['candidate'] is None
                    or digest(row['candidate']) != row['audit']['candidate_identity']
                    or any(row['candidate'].get(k) != v for k,v in candidate.items())):
                raise ValueError('saved materialized candidate changed')
    return result['rows']


def completed_pair_checkpoint(folder):
    _, context, catalog, plans, _ = load_initial_checkpoint(folder)
    selected = read(folder/'pair/PAIR_EXECUTION_FROZEN.json')['selected_plan_ids']
    verified_pair_rows(folder, plans, catalog, context, selected)
    files = {p.relative_to(folder).as_posix():hash_file(p) for p in folder.rglob('*')
             if p.is_file() and (p.relative_to(folder).parts[0] in ('engine_workspace','propose','pair')
                                 or p.name in ('E0_FROZEN.json','CONTEXT_FROZEN.json','ENGINE_RUN.json'))}
    return {'source':str(folder),'files':files,'selected_plan_ids':selected,'completed_pair':True,
            'reason':'Fitted E0, shared proposal and both arms already generated'}


def truncated_proposal_audit(folder, context, catalog):
    proposal = folder/'propose'
    failure = read(proposal/'FAILURE.json')
    cost = failure.get('transport') or {}
    outcomes = cost.get('provider_outcomes', [])
    request = read(proposal/'REQUEST.json')
    wire = read(proposal/'PROVIDER_REQUEST.json')
    payload = request['payload']
    if (failure.get('stage') != 'transport_or_provider' or failure.get('error_type') != 'ProtocolError'
            or cost.get('logical_calls') != 1 or not outcomes
            or outcomes[-1]['provider_http_status'] != 200 or outcomes[-1]['provider_error']
            or outcomes[-1]['provider_finish_reason'] != 'length'
            or not outcomes[-1]['provider_content_chars']
            or payload.get('stage') != 'propose' or payload.get('count') != 4
            or payload.get('catalog') != catalog or payload.get('context') != context
            or (proposal/'RESPONSE.json').exists()):
        raise ValueError('incomplete evidence of a truncated proposal')
    return {**cost, 'plan_contract':payload['plan_contract'],
            'require_site_expression':payload.get('require_site_expression', False),
            'catalog_identity':catalog['identity'], 'context_identity':digest(context),
            'local_request_hash':digest(request), 'prompt_hash':digest(wire), 'requested_count':4,
            'valid_count':0, 'plan_ids':[], 'material_contracts':{}, 'plan_search_actions':{},
            'invalid_output':{'reason':'invalid_model_json','finish_reason':'length',
                              'failure_record_sha256':hash_file(proposal/'FAILURE.json')},
            'rejections':[{'stage':'model_output','reason':'invalid_model_json'}]}


def copy_initial_checkpoint(record,destination):
    source=Path(record['source']);destination=Path(destination)
    for name,expected in record['files'].items():
        if hash_file(source/name)!=expected:raise ValueError('initial checkpoint changed')
        p=destination/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,p)
        if hash_file(p)!=expected:raise ValueError('initial checkpoint copy changed')
    if record.get('truncated_proposal'):
        from scripts.run_regional_structural_matrix import write
        base, context, catalog = load_initial_context(destination)
        audit = truncated_proposal_audit(destination, context, catalog)
        write(destination/'propose/PLANS_FROZEN.json', {'plans':[], 'audit':audit})
        write(destination/'propose/REPAIR_PROPOSALS.json', audit)
        return base,context,catalog,(),audit
    return load_initial_checkpoint(destination)


def make_reuse_plan(source,blocks,algorithm):
    source=Path(source).resolve();freeze_path=source/'FREEZE.json';old=read(freeze_path)
    if (source/'ALL_GENERATIONS_AND_TOP1_FROZEN.json').exists() or (source/'RESULT.json').exists():
        raise ValueError('this recovery path requires interruption before global reporting release')
    failure=read(source/'MATRIX_FAILURE.json')
    if failure.get('phase')!='generation':
        raise ValueError('only pre-reporting generation interruption supported')
    if old['algorithm']!=algorithm or len(old['blocks'])!=len(blocks):raise ValueError('method/budget changed beyond source repair')
    reused={};regenerate=[];initial={}
    for i,(a,b) in enumerate(zip(old['blocks'],blocks)):
        if any(a[k]!=b[k] for k in ('task','seed','data','truth')):raise ValueError('task/roles/endpoint source changed')
        folder=source/f'block_{i:02d}'
        required=['E0_FROZEN.json','CONTEXT_FROZEN.json','propose/REPAIR_PROPOSALS.json']
        required += [arm+'/'+name for arm in ('required','advisory') for name in
            ('GENERATION_FROZEN.json','FINAL_BANK_FROZEN.json','TOP1_FROZEN.json')]
        for arm in ('required','advisory'):
            if algorithm.get('engine_comparison') and (folder/arm/'BANK_UNAVAILABLE.json').is_file():
                continue
            required.extend((arm+'/CALIBRATION_FROZEN.json',arm+'/ADMISSION_FROZEN.json'))
        if algorithm.get('engine_comparison'):
            required.append('engine_only/TOP1_FROZEN.json')
        if not all((folder/name).is_file() for name in required):
            checkpoint=initial_checkpoint(folder,b)
            if (algorithm.get('engine_comparison') and (folder/'pair/PAIR_RESULT.json').is_file()
                    and failure.get('coordinate') == {'task':b['task'],'seed':b['seed']}):
                checkpoint=completed_pair_checkpoint(folder)
            if (algorithm.get('engine_comparison') and failure.get('error_type') == 'ProtocolError'
                    and failure.get('coordinate') == {'task':b['task'],'seed':b['seed']}
                    and (folder/'propose/FAILURE.json').is_file()):
                cost = read(folder/'propose/FAILURE.json').get('transport') or {}
                if (cost.get('provider_outcomes') or [{}])[-1].get('provider_finish_reason') == 'length':
                    _, context, catalog = load_initial_context(folder)
                    truncated_proposal_audit(folder, context, catalog)
                    files = {p.relative_to(folder).as_posix():hash_file(p)
                             for p in folder.rglob('*') if p.is_file()}
                    checkpoint = {'source':str(folder), 'files':files, 'selected_plan_ids':[],
                                  'truncated_proposal':True,'reason':'HTTP 200 truncated shared proposal'}
            if checkpoint is not None:initial[str(i)]=checkpoint
            reason = checkpoint['reason'] if checkpoint else 'incomplete paired block; regenerate whole coordinate'
            regenerate.append({'index':i,'task':b['task'],'seed':b['seed'],'reason':reason})
            continue
        validate_saved_block(folder,b)  # Corrupt completed records stop, never silently selected out.
        files={p.relative_to(folder).as_posix():hash_file(p) for p in sorted(folder.rglob('*')) if p.is_file()}
        reused[str(i)]={'source':str(folder),'files':files,'task':b['task'],'seed':b['seed']}
    ledger={};reserved=old.get('continuation', {}).get('inherited_input_reserved_bytes', 0)
    for p in sorted((source/'INPUT_BUDGET_LEDGER').glob('*.json')):
        row=read(p);ledger[p.name]=hash_file(p)
        reserved=max(reserved,int(row['reserved_total_bytes']))
    return {'source_root':str(source),'source_freeze_sha256':hash_file(freeze_path),
            'source_failure_sha256':hash_file(source/'MATRIX_FAILURE.json'),'reused':reused,
            'reused_initial':initial,
            'regenerate':regenerate,'exploratory_mixed_source':True,
            'original_preregistered_pass_authorized':False,
            'new_logical_call_ceiling':5*len(regenerate)-sum(
                5 if v.get('completed_pair') or v.get('truncated_proposal') else 1 for v in initial.values()),
            'inherited_input_reserved_bytes':reserved,'input_ledger_hashes':ledger}


def copy_verified_block(record,destination,block):
    source=Path(record['source'])
    for relative,expected in record['files'].items():
        if hash_file(source/relative)!=expected:raise ValueError('reused source file changed: '+relative)
    validate_saved_block(source,block)
    shutil.copytree(source,destination,dirs_exist_ok=True)
    for relative,expected in record['files'].items():
        if hash_file(Path(destination)/relative)!=expected:raise ValueError('copied source file changed')
    return validate_saved_block(destination,block)
