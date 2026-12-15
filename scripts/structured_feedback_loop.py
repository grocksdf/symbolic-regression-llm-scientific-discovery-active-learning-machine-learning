"""Plan -> select -> execute -> independent admission -> next-cycle context.

Development adapter only. No dataset/provider creation on import. Each cycle
spends fresh calibration/admission rows; all arms freeze before reporting.
Predictive stacking weights are not Bayesian posterior model probabilities.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.bank_search_feedback import mixture_location_feedback
from hypothesis_mvp.discovery.pcpi_adapter import freeze_expanded_formula_model, EXPANDED_FORMULA_POLICY
from hypothesis_mvp.discovery.predictive_bank_expansion import ExpansionDesign, PredictiveExpansionSession
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.structural_plan_pool import candidate_domain_status
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.frozen_predictive_expansion import _publish, _posterior_id
from scripts.stacking_diagnostics import fit_stacking_weights, mixture_log_density
from scripts.reference_regression_predictive import (
    CONTRACT as REFERENCE_BACKEND, RANK_REDUCED_CONTRACT as RANK_REDUCED_BACKEND,
    UnsupportedReferenceRegression, fit_reference_regression, fit_rank_reduced_reference_regression,
)
from hypothesis_mvp.pcpi.reference.basis import design_matrix

SCHEMA='structured-plan-feedback-loop-v1'
ARMS=('blind_static_random','local_static_random','local_feedback_random','local_feedback_thompson')
CONJUGATE_BACKEND='conjugate-nig-structure-mixture-v1'
REFERENCE_BACKENDS = (REFERENCE_BACKEND, RANK_REDUCED_BACKEND)
BACKENDS=(CONJUGATE_BACKEND,*REFERENCE_BACKENDS)


class Law:
    """Immutable-by-identity tree of fitted predictive laws and frozen mixtures."""
    def __init__(self, rows=None, fit=None, fit_ids=None, *, children=None, weights=None,backend=CONJUGATE_BACKEND):
        if backend not in BACKENDS:raise ValueError('unknown predictive backend')
        self.backend=backend
        if children is None:
            self.rows=json.loads(json.dumps(rows,allow_nan=False))
            if backend in REFERENCE_BACKENDS:
                if fit.role is not DataRole.DEVELOPMENT or not fit_ids or len(fit_ids)!=len(fit.X) or len(set(fit_ids))!=len(fit_ids):
                    raise ValueError('reference leaf requires identified development fitting rows')
                supports=sorted({tuple(compile_fixed_formula_support(r['expression'],fit.X.shape[1])) for r in self.rows})
                if not supports:raise ValueError('reference leaf needs nonempty protected supports')
                fitter = (fit_reference_regression if backend == REFERENCE_BACKEND
                          else fit_rank_reduced_reference_regression)
                self.reference_components=tuple((s,fitter(design_matrix(fit.X,s),fit.y)) for s in supports)
                self.fit_identity=digest({'data':fit.fingerprint,'row_ids':fit_ids})
                self.children=None;self.identity=digest(self._reference_payload())
                return
            self.model=freeze_expanded_formula_model(self.rows,n_features=fit.X.shape[1],
                prior=NormalInverseGammaPrior(),exploration_identity=digest(self.rows),
                coefficient_policy=EXPANDED_FORMULA_POLICY,minimum_supports=1)
            self.engine=self.model.engine(self.model.stable_hash)
            self.posterior=self.engine.fit_batch(fit.X,fit.y)
            self.fit_identity=digest({'data':fit.fingerprint,'row_ids':fit_ids})
            self.identity=_posterior_id(self.model,self.posterior,self.fit_identity)
            self.children=None
        else:
            if not children or len({c.backend for c in children})!=1:raise ValueError('same-backend predictive children required')
            self.backend=children[0].backend
            weights=np.asarray(weights,dtype=float)
            if (len(children)!=len(weights) or np.any(weights<0) or not np.all(np.isfinite(weights))
                    or abs(float(np.sum(weights))-1)>1e-12):
                raise ValueError('invalid frozen mixture weights')
            active=[(child,float(w)) for child,w in zip(children,weights) if w>0]
            self.children=tuple(c for c,w in active);self.weights=tuple(w for c,w in active)
            self.rows=list({digest(r):r for c in self.children for r in c.rows}.values())
            self.identity=digest({'children':[c.identity for c in self.children],'weights':self.weights})

    def _reference_payload(self):
        return {'backend':self.backend,'rows':self.rows,'fit_identity':self.fit_identity,
            'component_weight_rule':'equal_unique_fixed_supports_no_structure_evidence',
            'components':[{'support':s,'predictor':m.snapshot()} for s,m in self.reference_components]}

    def _check_identity(self):
        if self.children is not None:
            actual=digest({'children':[c.identity for c in self.children],'weights':self.weights})
        elif self.backend in REFERENCE_BACKENDS:actual=digest(self._reference_payload())
        else:actual=_posterior_id(self.model,self.posterior,self.fit_identity)
        if actual!=self.identity:raise ValueError('fitted law changed')

    def logpdf(self,data):
        self._check_identity()
        if self.children is None:
            if self.backend in REFERENCE_BACKENDS:
                values=logsumexp(np.column_stack([m.logpdf(design_matrix(data.X,s),data.y) for s,m in self.reference_components]),axis=1)-np.log(len(self.reference_components))
            else:values=self.engine.predictive_logpdf(self.posterior,data.X,data.y)
        else:
            values=mixture_log_density(np.column_stack([c.logpdf(data) for c in self.children]),self.weights)
        if not np.all(np.isfinite(values)): raise FloatingPointError('nonfinite predictive law')
        return np.asarray(values)

    def atoms(self,x,log_mass=0.):
        self._check_identity()
        if self.children is not None:
            return [v for c,w in zip(self.children,self.weights) for v in c.atoms(x,log_mass+np.log(w))]
        values=[]
        if self.backend in REFERENCE_BACKENDS:
            for support,model in self.reference_components:
                loc,scale,df=model.location_scale(design_matrix(x,support))
                values.append((loc,scale,df,float(log_mass-np.log(len(self.reference_components)))))
            return values
        for member,w in zip(self.posterior.members,self.posterior.log_probabilities):
            loc,squared_scale,df=self.engine.predictive_location_scale(member,x)
            values.append((loc,np.sqrt(squared_scale),df,float(w+log_mass)))
        return values

    def snapshot(self):
        self._check_identity()
        if self.children is not None:
            return {'identity':self.identity,'weights':self.weights,'children':[c.snapshot() for c in self.children]}
        if self.backend in REFERENCE_BACKENDS:return {'identity':self.identity,**self._reference_payload()}
        return {'identity':self.identity,'rows':self.rows,'fit_identity':self.fit_identity,
                'model_identity':self.model.stable_hash,
                'posterior':json.loads(json.dumps(asdict(self.posterior),default=lambda x:x.tolist()))}


def local_context(law,fit,fit_ids,*,blind=False):
    atoms=law.atoms(fit.X)
    loc=np.column_stack([a[0] for a in atoms]);scale=np.column_stack([a[1] for a in atoms])
    logw=np.array([a[3] for a in atoms]);logw-=logsumexp(logw)
    lpd,direction,residual=mixture_location_feedback(loc,scale,[a[2] for a in atoms],logw,fit.y)
    regions=[]
    if not blind:
        for axis in range(fit.X.shape[1]):
            cut=float(np.median(fit.X[:,axis]))
            for side,mask in [('le',fit.X[:,axis]<=cut),('gt',fit.X[:,axis]>cut)]:
                if np.any(mask):
                    regions.append({'axis':axis,'side':side,'cut':cut,'count':int(np.sum(mask)),
                        'mean_location_score':float(np.mean(direction[mask])),
                        'mean_log_density':float(np.mean(lpd[mask]))})
    sample=np.linspace(0,len(fit.X)-1,min(32,len(fit.X)),dtype=int)
    payload={'schema':'structured-loop-fitting-context-v1','bank_identity':law.identity,
        'fit_identity':fit.fingerprint,'fit_row_ids':list(fit_ids),'regions':regions,
        'training_examples':[{'x':fit.X[i].tolist(),'y':float(fit.y[i])} for i in sample],
        'signal_interpretation':'Common-location derivative, not AST utility or admission evidence.'}
    return {**payload,'identity':digest(payload)}


def crossfit_gain(base,candidate,left,right,seed):
    densities=[np.column_stack([base.logpdf(d),candidate.logpdf(d)]) for d in (left,right)]
    gains=[]
    for i in (0,1):
        w,_=fit_stacking_weights(densities[i],seed=seed,random_starts=4)
        gains.append(float(np.mean(mixture_log_density(densities[1-i],w)-densities[1-i][:,0])))
    return tuple(gains)


def _validate_roles(fit,left,right,row_ids,cycles):
    if fit.role is not DataRole.DEVELOPMENT or left.role is not DataRole.VALIDATION or right.role is not DataRole.VALIDATION:
        raise ValueError('typed fitting/search roles required')
    groups=[tuple(row_ids[k]) for k in ('fit','left','right')]
    for role in ('calibration','admission'):
        if len(row_ids[role])!=cycles: raise ValueError('one fresh role shard per cycle required')
        groups.extend(tuple(ids) for ids in row_ids[role])
    groups.append(tuple(row_ids['reporting']))
    if any(not g or any(not isinstance(i,str) or not i for i in g) for g in groups):
        raise ValueError('nonempty opaque role identities required')
    flat=[i for g in groups for i in g]
    if len(flat)!=len(set(flat)): raise ValueError('cycles or roles overlap')
    for role,data in zip(('fit','left','right'),(fit,left,right)):
        if len(row_ids[role])!=len(data.X): raise ValueError('source row count mismatch')
    for a,b in ((fit,left),(fit,right),(left,right)):
        if a.row_fingerprints & b.row_fingerprints: raise ValueError('search data overlap')


def run_loop_matrix(*,E0,fit,left,right,row_ids,read_cycle,read_reporting,runtimes,
                    output_root,seed,cycles=2,plans_per_cycle=4,predictive_backend=CONJUGATE_BACKEND):
    from scripts import structured_edit_protocol as protocol
    from scripts.structured_plan_selector import PreExecutionSelector, ExecutionOutcome
    if (type(cycles) is not int or cycles<2 or type(plans_per_cycle) is not int or plans_per_cycle<2
            or type(seed) is not int or seed<0 or set(runtimes)!=set(ARMS)
            or len({id(v) for v in runtimes.values()})!=len(ARMS)):
        raise ValueError('explicit cycles, budget, seed and isolated arm runtimes required')
    _validate_roles(fit,left,right,row_ids,cycles)
    if predictive_backend not in BACKENDS:raise ValueError('unknown predictive backend')
    def leaf(rows):return Law(rows,fit,row_ids['fit'],backend=predictive_backend)
    root=Path(output_root);root.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();stage='initial_bank'
    try:
        initial=leaf(E0)
        _publish(root/'PLAN.json',{'schema':SCHEMA,'arms':ARMS,'row_ids':row_ids,'cycles':cycles,
            'plans_per_cycle':plans_per_cycle,'execution_slots_per_cycle':2,
            'max_provider_calls_per_arm':cycles*3,'seed':seed,'initial_bank':initial.snapshot(),
            'predictive_backend':predictive_backend,
            'reference_core_weights':'equal_unique_fixed_supports' if predictive_backend==REFERENCE_BACKEND else None,
            'reference_unsupported_candidate_policy':'KEEP_BANK_no_retry' if predictive_backend==REFERENCE_BACKEND else None,
            'reporting_metric':'mean pointwise log score relative to identical initial E0',
            'tested_mixture_count':len(ARMS)*cycles,'new_skeleton_subquota':None,
            'claim_boundary':'Retrospective development adapter; no Run0007 numerical equivalence or efficacy claim.'})
        scoring_identity=digest({'schema':SCHEMA,'row_ids':row_ids,'initial':initial.identity,'seed':seed})
        states={arm:{'law':initial,'selector':PreExecutionSelector(seed=seed,task_identity=scoring_identity,
                     scoring_identity=scoring_identity), 'history':[], 'candidates':[],
                     'provider_audits':[],'search_scores':[], 'generation_wall_seconds':0.,
                     'candidate_model_fits':0,'admitted_cycles':0,'valid_plan_count':0} for arm in ARMS}
        opened=[fit,left,right]
        used_ids=list(row_ids['fit'])+list(row_ids['left'])+list(row_ids['right'])
        def read(role,cycle=None):
            ids,data=(read_reporting() if role=='reporting' else read_cycle(cycle,role))
            expected=row_ids[role] if role=='reporting' else row_ids[role][cycle]
            if (tuple(ids)!=tuple(expected) or data.role is not DataRole.VALIDATION or len(ids)!=len(data.X)
                    or any(data.row_fingerprints & d.row_fingerprints for d in opened)):
                raise ValueError('independent source role mismatch or overlap')
            opened.append(data)
            return data
        for cycle in range(cycles):
            prepared={};stage=f'cycle{cycle}:generation'
            for arm,state in states.items():
                arm_started=time.perf_counter()
                folder=root/arm/f'cycle_{cycle:02d}';folder.mkdir(parents=True)
                base=state['law'] if 'feedback' in arm else initial
                context=local_context(base,fit,row_ids['fit'],blind=arm.startswith('blind'))
                context['previous_executions']=list(state['history'])
                context['identity']=digest({k:v for k,v in context.items() if k!='identity'})
                catalog=protocol.build_catalog(base.rows,n_features=fit.X.shape[1],bank_identity=base.identity,cycle=cycle)
                _publish(folder/'CONTEXT_FROZEN.json',{'context':context,'catalog':catalog,'base_identity':base.identity})
                plans,audit=protocol.propose(runtimes[arm],catalog,context,folder/'propose',count=plans_per_cycle)
                state['provider_audits'].append(audit)
                state['valid_plan_count']+=len(plans)
                if len(plans)<2:
                    state['selector'].skip_pair(cycle,catalog=catalog,context_identity=digest(context),valid_plan_count=len(plans))
                    pair=()
                    _publish(folder/'GENERATION_REJECTED.json',{'reason':'insufficient_valid_plans',
                        'valid_plan_count':len(plans),'execution_calls':0,'replacement_calls':0,
                        'selector_updated':False,'plan_failure_policy':protocol.PLAN_FAILURE_POLICY})
                else:
                    pair=state['selector'].choose_pair(cycle,plans,catalog,context_identity=digest(context),
                              mode='thompson' if arm.endswith('thompson') else 'random')
                    if pair is None: raise ValueError('unexpected unavailable typed plan pair')
                _publish(folder/'SELECTED_PLANS.json',{'plan_ids':[p.identity for p in pair],
                    'selector_before':state['selector'].audit(),'pool_ids':[p.identity for p in plans]})
                candidates=[];outcomes=[];events=[]
                seen={tuple(compile_fixed_formula_support(r['expression'],fit.X.shape[1])) for r in base.rows}
                for role,plan in zip(('primary','control'),pair):
                    candidate,execution=protocol.execute(runtimes[arm],plan,catalog,context,folder/role,
                                                        selected_plan_ids=[p.identity for p in pair])
                    state['provider_audits'].append(execution)
                    if candidate is None:
                        outcomes.append(ExecutionOutcome(plan.identity,'invalid',reason='invalid_execution_contract'))
                        events.append({'plan_id':plan.identity,'slot_role':role,'candidate':None,
                            'status':'materialization_rejected','fold_gains':(0.,0.),'eligible_for_bank':role=='primary',
                            'reason':execution['reason']})
                        state['history'].append({'plan_id':plan.identity,'search_status':'materialization_rejected'})
                        continue
                    expression=candidate['expression'];support=tuple(compile_fixed_formula_support(expression,fit.X.shape[1]))
                    valid,reason=candidate_domain_status(expression,n_features=fit.X.shape[1],domains=(fit.X,left.X,right.X))
                    status='scored';gains=(0.,0.)
                    if not valid: status='undefined'
                    elif support in seen: status='duplicate'
                    else:
                        state['candidate_model_fits']+=1
                        try:law=leaf([candidate])
                        except UnsupportedReferenceRegression as error:
                            status='reference_unsupported';reason=error.reason
                        else:
                            gains=crossfit_gain(base,law,left,right,seed)
                            if role=='primary': candidates.append(candidate)
                    outcomes.append(ExecutionOutcome(plan.identity,'scored',gains) if status=='scored' else
                        ExecutionOutcome(plan.identity,'duplicate' if status=='duplicate' else 'invalid',
                          reason='duplicate_support' if status=='duplicate' else reason if status=='reference_unsupported' else
                            {'fixed formula undefined on registered domain':'formula_undefined_on_registered_domain',
                             'nonfinite fixed formula design column':'nonfinite_formula_design'}[reason]))
                    event={'plan_id':plan.identity,'slot_role':role,'candidate':candidate,'status':status,
                           'fold_gains':gains,'eligible_for_bank':role=='primary','reason':reason}
                    events.append(event)
                    state['history'].append({'plan_id':plan.identity,'expression':expression,'search_status':status})
                if pair:
                    state['selector'].observe_pair(cycle,primary_outcome=outcomes[0],control_outcome=outcomes[1],
                        evidence_id=digest([cycle,arm,events]),scoring_identity=scoring_identity)
                state['search_scores'].append(events)
                # Static-context arms accumulate primary proposals, while feedback
                # arms extend the actually deployed law. Rejected candidates cannot
                # silently become parents in feedback arms.
                state['candidates'].extend(candidates)
                proposed=candidates if 'feedback' in arm else state['candidates']
                if not pair:
                    base=state['law']
                    proposed=[]
                unique={tuple(compile_fixed_formula_support(r['expression'],fit.X.shape[1])):r for r in proposed
                        if tuple(compile_fixed_formula_support(r['expression'],fit.X.shape[1])) not in seen}
                laws=[base]+[leaf([r]) for r in unique.values()]
                state['candidate_model_fits']+=len(unique)
                design=ExpansionDesign(tuple(used_ids),tuple(row_ids['calibration'][cycle]),
                    tuple(row_ids['admission'][cycle]),tuple(row_ids['reporting']),
                    (0,)*len(row_ids['admission'][cycle]),(0,),tested_mixture_count=len(ARMS)*cycles)
                session=PredictiveExpansionSession(design,tuple(l.identity for l in laws))
                prepared[arm]=(folder,base,laws,session)
                _publish(folder/'EXECUTION_FROZEN.json',{'events':events,'selector_after':state['selector'].audit(),
                          'component_identities':[l.identity for l in laws]})
                state['generation_wall_seconds']+=time.perf_counter()-arm_started
            _publish(root/f'CYCLE_{cycle:02d}_GENERATIONS_FROZEN.json',
                     {arm:[l.identity for l in info[2]] for arm,info in prepared.items()})
            stage=f'cycle{cycle}:calibration';cal=read('calibration',cycle)
            frozen={}
            for arm,(folder,base,laws,session) in prepared.items():
                density=np.column_stack([l.logpdf(cal) for l in laws])
                weights,optimizer=fit_stacking_weights(density,seed=seed,random_starts=4)
                record=session.freeze(density,weights,row_ids=row_ids['calibration'][cycle],component_ids=tuple(l.identity for l in laws))
                frozen[arm]=weights
                _publish(folder/'CALIBRATION_FROZEN.json',{**record,'optimizer':optimizer})
            stage=f'cycle{cycle}:admission';admission=read('admission',cycle)
            for arm,(folder,base,laws,session) in prepared.items():
                decision=session.admit(np.column_stack([l.logpdf(admission) for l in laws]),
                    row_ids=row_ids['admission'][cycle],component_ids=tuple(l.identity for l in laws))
                changed=decision['passed'] and len(laws)>1
                law=Law(children=laws,weights=frozen[arm]) if changed else base
                states[arm]['law']=law
                states[arm]['admitted_cycles']+=int(changed)
                _publish(folder/'ADMISSION_FROZEN.json',decision)
                _publish(folder/'DEPLOYED_BANK.json',{'law':law.snapshot(),'previous_identity':base.identity,
                    'next_context_uses_deployed_bank':'feedback' in arm,'admitted':changed})
            used_ids.extend(row_ids['calibration'][cycle]);used_ids.extend(row_ids['admission'][cycle])
        _publish(root/'ALL_ARMS_FROZEN.json',{arm:state['law'].snapshot() for arm,state in states.items()})
        stage='reporting';report=read('reporting');baseline=initial.logpdf(report)
        scores={arm:float(np.mean(state['law'].logpdf(report)-baseline)) for arm,state in states.items()}
        compute={}
        for arm,state in states.items():
            audits=state['provider_audits'];events=[e for cycle_events in state['search_scores'] for e in cycle_events]
            compute[arm]={k:sum(a.get(k,0) for a in audits) for k in ('logical_calls','provider_requests','provider_attempts')}
            for k in ('prompt_tokens','completion_tokens','elapsed_s'):
                compute[arm][k]=sum(a[k] for a in audits) if all(a.get(k) is not None for a in audits) else None
            compute[arm].update(valid_plans=state['valid_plan_count'],executed_slots=len(events),
                materialized_candidates=sum(e['candidate'] is not None for e in events),
                scored_candidates=sum(e['status']=='scored' for e in events),
                candidate_model_fits=state['candidate_model_fits'],admitted_cycles=state['admitted_cycles'],
                generation_wall_seconds=state['generation_wall_seconds'],
                final_predictive_atom_count=len(state['law'].atoms(fit.X)),
                final_bank_structure_rows=len(state['law'].rows))
        result={'schema':SCHEMA,'protocol_complete':True,'initial_bank_identity':initial.identity,
            'predictive_backend':predictive_backend,
            'scores_relative_to_E0':scores,'contrasts':{
                'local_generation':scores['local_static_random']-scores['blind_static_random'],
                'feedback':scores['local_feedback_random']-scores['local_static_random'],
                'selector':scores['local_feedback_thompson']-scores['local_feedback_random']},
            'provider_audits':{arm:s['provider_audits'] for arm,s in states.items()},
            'compute_and_funnel':compute,
            'reporting_identity':report.fingerprint,'wall_seconds':time.perf_counter()-started,
            'test_ood_accessed':False,'confirmation_accessed':False,
            'claim_boundary':'Same-initial-bank retrospective mechanism comparison; not a rerun of Run0007.'}
        _publish(root/'RESULT.json',result);return result
    except Exception as error:
        _publish(root/'FAILURE.json',{'stage':stage,'error_type':type(error).__name__,'message':str(error),
                                    'protocol_complete':False,'retry_authorized':False})
        raise
