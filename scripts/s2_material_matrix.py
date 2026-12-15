"""One-cycle shared-E0/material-policy experiment composition, no data discovery."""
import json
from pathlib import Path
import time
import numpy as np
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.predictive_bank_expansion import ExpansionDesign,PredictiveExpansionSession
from hypothesis_mvp.discovery.structural_plan_pool import candidate_domain_status
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.structured_feedback_loop import Law,REFERENCE_BACKEND,local_context
from scripts.predictive_deficit_diagnostics import build_deficit_context
from scripts.deficit_repair_protocol import build_repair_context,propose_repairs
from scripts import structured_edit_protocol as edits
from scripts.s2_material_pair import check_material_contracts,execute_material_pair
from scripts.s2_plan_contract import SCHEMA as PLAN_CONTRACT_V1
from scripts.conditional_repair_search import select_candidates
from scripts.stacking_diagnostics import StackingNumericalError,fit_stacking_weights
from scripts.reference_regression_predictive import UnsupportedReferenceRegression
from scripts.formula_discovery_selection import select_top1,evaluate_top1
from scripts.formula_discovery_evaluator import EvaluationPolicy,assess_symbolic,predict_component,numeric_fidelity
from scripts.run_formula_discovery_evaluation_matrix import aggregate
from scripts.run_regional_structural_matrix import write,hash_file

ARMS=('required','advisory')
ENGINE_ONLY='engine_only'
ROLES=('fit','diagnosis','left','right','calibration','admission','formula_selection','reporting')


def components(law):
    if law.children is not None:raise ValueError('leaf components expected')
    return {digest({'support':s,'predictor':m.snapshot()}):{'support':s,'predictor':m.snapshot()}
            for s,m in law.reference_components}


def formula_selection(pool, fit, selection, ids, generation_ids):
    return select_top1(components=pool, fit=fit, fit_ids=ids['fit'], generation_ids=generation_ids,
                       selection=selection, selection_ids=ids['formula_selection'],
                       evaluation_ids={'ID':ids['reporting']}, policy=EvaluationPolicy())


def add_engine_control(arms, base, fit, selection, ids, folder, *, reused=False):
    pool = components(base)
    record = formula_selection(pool, fit, selection, ids, ids['fit'])
    path = folder / ENGINE_ONLY / 'TOP1_FROZEN.json'
    if reused:
        saved = json.loads(path.read_bytes())
        if digest(saved) != digest(record):
            raise ValueError('reused Engine-only selection differs from frozen E0 ranking')
    else:
        write(path, record)
    arms[ENGINE_ONLY] = {'pool':pool, 'selection':record, 'selection_path':path,
                         'selection_sha256':hash_file(path)}


def assess_component(component, truth, report):
    symbolic = assess_symbolic(component, truth['expression'], tuple(truth['input_symbols']),
                               parameter_bindings=truth.get('parameter_bindings'))
    try:
        numeric = numeric_fidelity(predict_component(component, report.X), report.y)
    except (ValueError, FloatingPointError) as error:
        numeric = {'status':'prediction_failure', 'all_point_accuracy':0, 'error_type':type(error).__name__}
    accuracy, topology = numeric.get('all_point_accuracy'), symbolic.get('topology_match')
    joint = False if accuracy == 0 or topology is False else True if accuracy == 1 and topology is True else None
    return symbolic, numeric, joint


def undefined_formula(error):
    return (str(error) == 'fixed formula undefined on registered domain'
            and isinstance(error.__cause__, FloatingPointError))


def paired_discovery(rows, *, endpoint):
    grouped = {}
    for row in rows:
        key = row['task'], row['seed']
        arms = grouped.setdefault(key, {})
        if row['arm'] in arms:
            raise ValueError('duplicate paired formula result')
        arms[row['arm']] = row[endpoint]
    comparisons = {}
    for arm in ARMS:
        pairs = []
        for (task, seed), values in sorted(grouped.items()):
            llm, engine = values[arm], values[ENGINE_ONLY]
            if llm is True and engine is False:
                status = 'llm_only'
            elif llm is False and engine is True:
                status = 'engine_only'
            elif llm is None or engine is None:
                status = 'unresolved'
            else:
                status = 'both_pass' if llm else 'both_fail'
            pairs.append({'task':task, 'seed':seed, 'llm':llm, 'engine':engine, 'status':status})
        comparisons[arm] = {'pairs':pairs, 'pair_count':len(pairs),
                            'counts':{status:sum(p['status'] == status for p in pairs)
                                      for status in ('llm_only','engine_only','both_pass','both_fail','unresolved')}}
    return comparisons


def _proposal_contracts(plan_contract, proposal, plan_ids, *, require_site_expression=False):
    if proposal.get('plan_contract') != plan_contract:
        raise ValueError('proposal contract differs from registration')
    if proposal.get('require_site_expression', False) is not require_site_expression:
        raise ValueError('proposal site expression requirement differs from registration')
    if plan_contract is None:
        if 'material_contracts' in proposal:
            raise ValueError('contracted proposal cannot be reused in legacy protocol')
        return None
    records = proposal.get('material_contracts')
    check_material_contracts(plan_ids, records)
    return records


def run_matrix(*,blocks,read_role,read_truth,build_e0,runtime_factory,output_root,registration=None,reuse=None,initial_reuse=None):
    """Callbacks are capabilities: E0 receives fit only; truth/report deferred."""
    algorithm = (registration or {}).get('algorithm', {})
    engine_comparison = algorithm.get('engine_comparison', False)
    if type(engine_comparison) is not bool:
        raise ValueError('typed Engine-only comparison option required')
    plan_contract = algorithm.get('plan_contract')
    require_site_expression = algorithm.get('require_site_expression', False)
    if plan_contract not in (None, PLAN_CONTRACT_V1):
        raise ValueError('unknown S2 plan contract')
    if type(require_site_expression) is not bool or (require_site_expression and plan_contract is None):
        raise ValueError('site expression verification requires the registered material contract')
    root=Path(output_root);root.mkdir(parents=True,exist_ok=False)
    if registration is not None:write(root/'FREEZE.json',registration)
    pending=[];runtimes=[];coordinate=None;phase='generation'
    started=time.perf_counter()
    def runtime(index,stage):
        r=runtime_factory(index,stage)
        if any(r is old for old in runtimes):raise ValueError('shared provider runtime')
        runtimes.append(r);return r
    try:
        for index,block in enumerate(blocks):
            coordinate={'task':block['task'],'seed':block['seed']};folder=root/f'block_{index:02d}'
            folder.mkdir();ids={r:tuple(block['data'][r]['row_ids']) for r in ROLES}
            flat=sum(ids.values(),())
            if len(flat)!=len(set(flat)):raise ValueError('source row role overlap')
            data={};opened=[]
            def read(role):
                if role in data:return data[role]
                got,value=read_role(index,role)
                if (tuple(got)!=ids[role] or len(got)!=len(value.X) or
                    value.role is not (DataRole.DEVELOPMENT if role=='fit' else DataRole.VALIDATION) or
                    any(value.row_fingerprints & old.row_fingerprints for old in opened)):
                    raise ValueError('physical/data role identity overlap')
                data[role]=value;opened.append(value);return value
            if reuse is not None and index in reuse:
                from scripts.s2_frozen_recovery import copy_verified_block,verify_training_fit
                armstate,proposal,executions=copy_verified_block(reuse[index],folder,block)
                records = _proposal_contracts(plan_contract, proposal, proposal['plan_search_actions'],
                                              require_site_expression=require_site_expression)
                if records is not None and executions:
                    pair_freeze = json.loads((folder/'pair/PAIR_EXECUTION_FROZEN.json').read_bytes())
                    if pair_freeze.get('plan_contract') != plan_contract or pair_freeze.get('material_contracts') != records:
                        raise ValueError('inherited execution and proposal material contracts differ')
                for role in ROLES:
                    if role!='reporting':read(role)
                expected_fit=digest({'data':data['fit'].fingerprint,'row_ids':ids['fit']})
                verify_training_fit(armstate,data['fit'])
                for state in armstate.values():
                    if (state['base'].fit_identity!=expected_fit or
                        state['selection']['fit_data_identity']!=data['fit'].fingerprint or
                        state['selection']['selection_data_identity']!=data['formula_selection'].fingerprint):
                        raise ValueError('reused predictor/selection data identity mismatch')
                if engine_comparison:
                    add_engine_control(armstate, armstate['required']['base'], data['fit'],
                                       data['formula_selection'], ids, folder, reused=True)
                pending.append({'block':block,'index':index,'arms':armstate,'opened':opened,'ids':ids,
                    'proposal':proposal,'executions':executions,'source_epoch':'inherited_pre_repair'})
                continue
            fit=read('fit');fit_before=fit.fingerprint
            initial_record=initial_reuse.get(index) if initial_reuse else None
            if initial_record is not None:
                from scripts.s2_frozen_recovery import copy_initial_checkpoint,verify_training_fit
                base,context,catalog,plans,proposal=copy_initial_checkpoint(initial_record,folder)
                if base.fit_identity!=digest({'data':fit.fingerprint,'row_ids':ids['fit']}):raise ValueError('initial fit identity changed')
                verify_training_fit({'base':{'pool':components(base)}},fit)
            else:
                rows,e0audit=build_e0(index,fit,ids['fit'],folder)
                if fit.fingerprint!=fit_before:raise ValueError('engine mutated fitting data')
                base=Law(rows,fit,ids['fit'],backend=REFERENCE_BACKEND)
                write(folder/'E0_FROZEN.json',{'law':base.snapshot(),'engine_audit':e0audit})
            diagnosis,left,right=[read(r) for r in ('diagnosis','left','right')]
            if initial_record is None:
                diagnostic=build_deficit_context(base,diagnosis,ids['diagnosis'],fit=fit,fit_ids=ids['fit'])
                context=build_repair_context(local_context(base,fit,ids['fit']),diagnostic)
                catalog=edits.build_catalog(base.rows,fit.X.shape[1],base.identity,0)
                write(folder/'CONTEXT_FROZEN.json',{'context':context,'catalog':catalog,'diagnostic':diagnostic})
                options = {'plan_contract': plan_contract} if plan_contract is not None else {}
                if require_site_expression:
                    options['require_site_expression'] = True
                plans,proposal=propose_repairs(runtime(index,'shared_plan'),catalog,context,folder/'propose',4,**options)
            records = _proposal_contracts(plan_contract, proposal, [p.identity for p in plans],
                                          require_site_expression=require_site_expression)
            rng=np.random.default_rng(block['seed'])
            selected=tuple(plans[int(i)].identity for i in rng.permutation(len(plans))[:2])
            if initial_record is not None and list(selected)!=initial_record['selected_plan_ids']:
                raise ValueError('initial checkpoint execution slots changed')
            # Empty plan set is an explicit no-proposal outcome, not a replacement request.
            if initial_record is not None and initial_record.get('completed_pair'):
                from scripts.s2_frozen_recovery import verified_pair_rows
                executions = verified_pair_rows(folder, plans, catalog, context, selected)
            elif selected:
                pair=execute_material_pair(plans=plans,selected_plan_ids=selected,catalog=catalog,context=context,
                    runtime_factory=lambda arm:runtime(index,arm),output_root=folder/'pair',order_seed=block['seed'],
                    material_contracts=records)
                executions=pair['rows']
            else:
                executions=[];write(folder/'NO_EXECUTION.json',{'valid_plans':len(plans),'refill_authorized':False})
            armstate={}
            used=sum((ids[r] for r in ('fit','diagnosis','left','right')),())
            for arm in ARMS:
                af=folder/arm;af.mkdir();laws={};events=[];seen={tuple(v['support']) for v in components(base).values()}
                for row in (r for r in executions if r['arm']==arm):
                    candidate=row['candidate'];event={'plan_id':row['plan_id'],'status':'materialization_rejected','audit':row['audit']}
                    if row['audit'].get('status') == 'material_contract_rejected':
                        if records is None or candidate is not None:
                            raise ValueError('inconsistent plan contract rejection')
                        event['status'] = 'material_contract_rejected'
                    if candidate is not None:
                        support=tuple(compile_fixed_formula_support(candidate['expression'],fit.X.shape[1]))
                        valid,reason=candidate_domain_status(candidate['expression'],n_features=fit.X.shape[1],domains=(fit.X,diagnosis.X,left.X,right.X))
                        if support in seen:event.update(status='duplicate')
                        elif not valid:event.update(status='undefined',reason=reason)
                        else:
                            seen.add(support)
                            try:laws[row['plan_id']]=Law([candidate],fit,ids['fit'],backend=REFERENCE_BACKEND)
                            except UnsupportedReferenceRegression as error:event.update(status='reference_unsupported',reason=error.reason)
                            else:event.update(status='scored',expression=candidate['expression'],
                                              component_ids=list(components(laws[row['plan_id']])),
                                              omitted_material_ids=candidate.get('omitted_material_ids',[]))
                    events.append(event)
                chosen,search=select_candidates(base=base,candidates=laws,fit=fit,left=left,right=right,
                    row_ids={r:ids[r] for r in ('fit','left','right')},slots=1,mode='bank_conditional',seed=block['seed'],max_evaluations=2)
                pool=components(base)
                for law in laws.values():pool.update(components(law))
                mixture=[base]+[laws[k] for k in chosen]
                design=ExpansionDesign(used,ids['calibration'],ids['admission'],ids['reporting'],
                    (0,)*len(ids['admission']),(0,),alpha=.05,tested_mixture_count=2*len(blocks))
                session=PredictiveExpansionSession(design,tuple(l.identity for l in mixture))
                write(af/'GENERATION_FROZEN.json',{'pool':pool,'events':events,'search':search,'selected':chosen,
                      'mixture_component_ids':[l.identity for l in mixture]})
                stage = 'calibration'
                law_ids = tuple(l.identity for l in mixture)
                unavailable = None
                try:
                    calibration = read(stage)
                    density = np.column_stack([l.logpdf(calibration) for l in mixture])
                    weights = np.ones(1) if len(mixture)==1 else fit_stacking_weights(density,seed=block['seed'],random_starts=4)[0]
                    frozen = session.freeze(density,weights,row_ids=ids[stage],component_ids=law_ids)
                    write(af/'CALIBRATION_FROZEN.json',frozen)
                    stage = 'admission'
                    admission = read(stage)
                    decision = session.admit(np.column_stack([l.logpdf(admission) for l in mixture]),
                                             row_ids=ids[stage],component_ids=law_ids)
                except (ValueError, StackingNumericalError) as error:
                    stacking_failed = isinstance(error, StackingNumericalError)
                    if not engine_comparison or not (stacking_failed or undefined_formula(error)):
                        raise
                    unavailable = {'stage':stage,
                                   'reason':'stacking_numerical_failure' if stacking_failed else 'undefined_fixed_formula',
                                   'mixture_component_ids':list(law_ids)}
                    if stacking_failed:
                        unavailable['detail'] = str(error)
                    write(af/'BANK_UNAVAILABLE.json', unavailable)
                    deployed = base
                else:
                    deployed = Law(children=mixture,weights=weights) if decision['passed'] and chosen else base
                    write(af/'ADMISSION_FROZEN.json',decision)
                write(af/'FINAL_BANK_FROZEN.json',deployed.snapshot())
                armstate[arm]={'pool':pool,'deployed':deployed,'base':base,'events':events,
                               'bank_unavailable':unavailable}
            selection=read('formula_selection')
            for arm,state in armstate.items():
                # Conservatively list all adaptation rows, including the separate bank branch.
                generation=used+ids['calibration']+ids['admission']
                record=formula_selection(state['pool'],fit,selection,ids,generation)
                path=folder/arm/'TOP1_FROZEN.json';write(path,record)
                state.update(selection=record,selection_path=path,selection_sha256=hash_file(path))
            if engine_comparison:
                add_engine_control(armstate, base, fit, selection, ids, folder)
            pending.append({'block':block,'index':index,'arms':armstate,'opened':opened,'ids':ids,'proposal':proposal,
                            'executions':executions,'proposal_reused':initial_record is not None,
                            'executions_reused':bool(initial_record and initial_record.get('completed_pair')),
                            'source_epoch':('inherited_truncated_proposal'
                                            if initial_record and initial_record.get('truncated_proposal')
                                            else 'inherited_generation_post_repair_evaluation'
                                            if initial_record and initial_record.get('completed_pair')
                                            else 'generated_post_repair' if reuse is not None else 'registered_source')})
        write(root/'ALL_GENERATIONS_AND_TOP1_FROZEN.json',{'coordinates':[{'task':v['block']['task'],'seed':v['block']['seed'],
              'top1':{a:s['selection_sha256'] for a,s in v['arms'].items()}} for v in pending]})
        phase='reporting';formula=[];bank=[];candidate_diagnostics=[];pool_rows=[]
        for p in pending:
            index=p['index'];block=p['block'];coordinate={'task':block['task'],'seed':block['seed']}
            got,report=read_role(index,'reporting')
            if (tuple(got)!=p['ids']['reporting'] or report.role is not DataRole.VALIDATION or
                any(report.row_fingerprints & old.row_fingerprints for old in p['opened'])):raise ValueError('reporting role overlap')
            truth=read_truth(index)
            scored_components = {}
            for arm,state in p['arms'].items():
                if hash_file(state['selection_path'])!=state['selection_sha256']:raise ValueError('Top1 commitment changed')
                result=evaluate_top1(state['selection'],frozen_selection_identity=state['selection']['identity'],
                    truth=truth['expression'],input_symbols=tuple(truth['input_symbols']),
                    parameter_bindings=truth.get('parameter_bindings'),read_evaluation=lambda split:(got,report))
                formula.append({**coordinate,'arm':arm,'result':result})
                if engine_comparison:
                    for cid, component in state['pool'].items():
                        if cid not in scored_components:
                            scored_components[cid] = assess_component(component, truth, report)
                    values = [scored_components[cid][2] for cid in state['pool']]
                    pool_rows.append({**coordinate, 'arm':arm, 'pool_size':len(values),
                                      'passing_ids':[cid for cid in state['pool'] if scored_components[cid][2] is True],
                                      'any_success':True if True in values else None if None in values else False})
                if arm == ENGINE_ONLY:
                    write(root/f'block_{index:02d}'/arm/'EVALUATION.json',{'formula':result})
                    continue
                for event in state['events']:
                    for cid in event.get('component_ids',[]):
                        component=state['pool'][cid]
                        symbolic,numeric,joint = (scored_components[cid] if engine_comparison else
                                                  assess_component(component, truth, report))
                        candidate_diagnostics.append({**coordinate,'arm':arm,'plan_id':event['plan_id'],
                            'component_id':cid,'omitted_material_ids':event['omitted_material_ids'],
                            'joint_discovery':joint,'symbolic':symbolic,'numeric':numeric,
                            'postfreeze_oracle_diagnostic_only':True})
                unavailable = state.get('bank_unavailable')
                gain = None
                if unavailable is None:
                    try:
                        gain = float(np.mean(state['deployed'].logpdf(report)-state['base'].logpdf(report)))
                    except ValueError as error:
                        if not engine_comparison or not undefined_formula(error):
                            raise
                        unavailable = {'stage':'reporting', 'reason':'undefined_fixed_formula'}
                bank_row = {**coordinate, 'arm':arm, 'gain':gain}
                if unavailable is not None:
                    bank_row['unavailable'] = unavailable
                bank.append(bank_row)
                write(root/f'block_{index:02d}'/arm/'EVALUATION.json',{'formula':result,'bank_gain':bank[-1]})
        analysis=aggregate({'arms':list(ARMS),'primary_compare':['advisory','required'],'bootstrap_seed':20261118,'bootstrap_resamples':10000},formula)
        audits=[a for p in pending for a in [p['proposal'],*[v['audit'] for v in p['executions']]]]
        compute={k:sum(a.get(k,0) for a in audits) for k in ('logical_calls','provider_requests','provider_attempts')}
        for k in ('prompt_tokens','completion_tokens','elapsed_s'):
            compute[k]=sum(a[k] for a in audits) if all(a.get(k) is not None for a in audits) else None
        omitted=sum(bool(v['candidate'] and v['candidate'].get('omitted_material_ids'))
                    for p in pending for v in p['executions'] if v['arm']=='advisory')
        ci=analysis['task_bootstrap_ci95'];point=analysis['task_mean_contrast']
        useful=sum(v['arm']=='advisory' and bool(v['omitted_material_ids']) and v['joint_discovery'] is True for v in candidate_diagnostics)
        uncertain=any(v['joint_discovery'] is None for v in candidate_diagnostics if v['arm']=='advisory' and v['omitted_material_ids'])
        decision=('GO_EXPLORATORY_ONLY' if ci and ci[0]>0 and omitted>0 else
                  'NO_GO' if (ci and ci[1]<0) or (point is not None and point<=0 and useful==0 and not uncertain) else 'INCONCLUSIVE')
        result={'schema':'s2-material-matrix-result-v1','protocol_complete':True,'primary':analysis,'formula_rows':formula,
                'bank_rows':bank,'blocks':len(blocks),'wall_seconds':time.perf_counter()-started,
                'compute':compute,'advisory_candidates_omitting_material':omitted,
                'candidate_diagnostics':candidate_diagnostics,'useful_material_independent_candidates':useful,
                'registered_development_decision':decision,
                'retrospective_development':True,'confirmation_accessed':False,'efficacy_demonstrated':False}
        if engine_comparison:
            top1 = [{**r, 'passed':r['result']['topology_and_ID_accuracy']} for r in formula]
            result.update(
                primary=aggregate({'arms':[ENGINE_ONLY,*ARMS], 'primary_compare':['advisory',ENGINE_ONLY],
                                   'bootstrap_seed':20261118,'bootstrap_resamples':10000},formula),
                material_policy_analysis=analysis,
                paired_top1=paired_discovery(top1, endpoint='passed'),
                paired_pool_oracle=paired_discovery(pool_rows, endpoint='any_success'),
                pool_oracle_rows=pool_rows,
                pool_oracle_used_for_selection=False,
                registered_development_decision='DESCRIPTIVE_ENGINE_COMPARISON',
            )
        if require_site_expression:
            result['require_site_expression'] = True
        if plan_contract is not None:
            result['plan_contract'] = plan_contract
            result['material_contract_rejected_execution_slots'] = sum(
                row['audit'].get('status') == 'material_contract_rejected'
                for block in pending for row in block['executions']
            )
        if reuse is not None:
            strata={}
            for epoch in sorted({v['source_epoch'] for v in pending}):
                coords={(v['block']['task'],v['block']['seed']) for v in pending if v['source_epoch']==epoch}
                subset=[v for v in formula if (v['task'],v['seed']) in coords]
                strata[epoch]=aggregate({'arms':list(ARMS),'primary_compare':['advisory','required'],
                    'bootstrap_seed':20261118,'bootstrap_resamples':10000},subset)
            fresh=[a for p in pending if p['source_epoch']=='generated_post_repair'
                   for a in ([p['proposal']] if not p.get('proposal_reused') else [])+
                   ([] if p.get('executions_reused') else [v['audit'] for v in p['executions']])]
            result.update(exploratory_post_interruption=True,mixed_source_development=True,
                original_preregistered_pass_authorized=False,source_strata=strata,
                source_coordinates=[{'task':p['block']['task'],'seed':p['block']['seed'],'source_epoch':p['source_epoch']} for p in pending],
                registered_development_decision='NOT_AUTHORIZED_MIXED_SOURCE_EXPLORATION',
                new_logical_calls=sum(v.get('logical_calls',0) for v in fresh),
                compute_scope='compute includes inherited plus new provider costs; wall_seconds is continuation only')
        write(root/'RESULT.json',result);return result
    except Exception as error:
        write(root/'MATRIX_FAILURE.json',{'phase':phase,'coordinate':coordinate,'error_type':type(error).__name__,
            'protocol_complete':False,'partial_primary_authorized':False,'retry_authorized':False})
        raise
