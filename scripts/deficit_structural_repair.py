"""Opt-in deficit-conditioned generation, adaptive search and protected expansion.

This module is a research mechanism, not a novelty/efficacy claim. It reuses
the existing safe compiler, fixed-inner/refitted-outer reference predictors,
stacking optimizer, and independent expansion transaction without changing
their statistical rules. No task names, benchmark readers or credentials live
here. Fresh role shards are required each cycle; reporting is delayed.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.predictive_bank_expansion import ExpansionDesign, PredictiveExpansionSession
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.structural_plan_pool import candidate_domain_status
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts import structured_edit_protocol as edits
from scripts.conditional_repair_search import select_candidates, MODES
from scripts.deficit_repair_protocol import build_repair_context, propose_repairs, execute_repair
from scripts.frozen_predictive_expansion import _publish
from scripts.predictive_deficit_diagnostics import DeficitConfig, build_deficit_context
from scripts.reference_regression_predictive import UnsupportedReferenceRegression
from scripts.stacking_diagnostics import fit_stacking_weights
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND, local_context

CONTRACT = "deficit-conditioned-structural-repair-v1"
ROLES = ("diagnosis", "left", "right", "calibration", "admission")


@dataclass(frozen=True)
class RepairLoopConfig:
    cycles: int = 2
    plans_per_cycle: int = 4
    execution_slots: int = 2
    selection_slots: int = 1
    context_mode: str = "deficit"
    feedback: bool = True
    bind_diagnostic_targets: bool = False
    track_diagnostic_evidence: bool = False
    search_mode: str = "bank_conditional"
    seed: int = 0
    alpha: float = .05
    tested_mixture_count: int = 2
    max_history: int = 8
    diagnostic_config: DeficitConfig = field(default_factory=DeficitConfig)

    def __post_init__(self):
        counts = (self.cycles, self.plans_per_cycle, self.execution_slots,
                  self.selection_slots, self.tested_mixture_count, self.max_history)
        if (any(type(v) is not int or v < 1 for v in counts)
                or self.selection_slots > self.execution_slots
                or self.execution_slots > self.plans_per_cycle
                or self.tested_mixture_count < self.cycles
                or type(self.seed) is not int or self.seed < 0
                or type(self.feedback) is not bool
                or type(self.bind_diagnostic_targets) is not bool
                or type(self.track_diagnostic_evidence) is not bool
                or self.context_mode not in ("blind", "local", "deficit")
                or self.search_mode not in MODES
                or not np.isfinite(self.alpha) or not 0 < self.alpha < 1
                or not isinstance(self.diagnostic_config, DeficitConfig)):
            raise ValueError("invalid frozen repair-loop configuration")

    @property
    def search_evaluations_per_cycle(self):
        return sum(self.execution_slots-i for i in range(self.selection_slots))


def _validate_allocation(fit, fit_ids, row_ids, config):
    if set(row_ids) != {"fit", "reporting", *ROLES}:
        raise ValueError("exact fitting, per-cycle search/independent, reporting roles required")
    if (fit.role is not DataRole.DEVELOPMENT or tuple(fit_ids) != tuple(row_ids["fit"])
            or len(fit_ids) != len(fit.X)):
        raise ValueError("fitting source identity mismatch")
    groups = [tuple(fit_ids), tuple(row_ids["reporting"])]
    for role in ROLES:
        if len(row_ids[role]) != config.cycles:
            raise ValueError("one fresh role shard per cycle required")
        groups.extend(tuple(ids) for ids in row_ids[role])
    flat = sum(groups, ())
    if (any(not ids for ids in groups) or any(not isinstance(v, str) or not v for v in flat)
            or len(set(flat)) != len(flat)):
        raise ValueError("roles/cycles overlap or missing opaque row IDs")


def run_repair_loop(*, E0, fit, fit_ids, row_ids, read_cycle, read_reporting,
                    runtime, output_root, config=RepairLoopConfig(), defer_reporting=False,
                    stop_after_first=False, checkpoint=None):
    """Execute one frozen arm. Use identical E0/allocations in comparisons.

    read_cycle(cycle, role) and read_reporting return (row_ids, RoleDataset).
    Diagnosis/search responses are adaptive development resources. Every
    calibration/admission shard is fresh. No unbounded reusable holdout claim.
    Context-off disables updated-bank/history exposure, not protected deploy.
    """
    if not isinstance(config, RepairLoopConfig) or type(defer_reporting) is not bool:
        raise ValueError("typed repair configuration required")
    _validate_allocation(fit, fit_ids, row_ids, config)
    if type(stop_after_first) is not bool or (stop_after_first and config.cycles<2):
        raise ValueError('shared-prefix mode requires at least two cycles')
    if checkpoint is not None:
        if stop_after_first or not isinstance(checkpoint,RepairCheckpoint):
            raise ValueError('typed checkpoint and continuation required')
        checkpoint.validate(fit,fit_ids,row_ids,config,E0)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    stage = "initial_bank"
    opened = [fit]
    used_ids = list(fit_ids)
    events_all, providers, history, bank_chain = [], [], [], []
    counts = {"materialized": 0, "scored": 0, "candidate_fits": 0,
              "search_evaluations": 0, "search_optimizer_fits": 0,
              "selected": 0, "admitted_cycles": 0}

    def read(role, cycle=None):
        ids, data = read_reporting() if role == "reporting" else read_cycle(cycle, role)
        expected = row_ids[role] if role == "reporting" else row_ids[role][cycle]
        if (tuple(ids) != tuple(expected) or len(ids) != len(data.X)
                or data.role is not DataRole.VALIDATION or data.X.shape[1] != fit.X.shape[1]
                or any(data.row_fingerprints & old.row_fingerprints for old in opened)):
            raise ValueError("independent source role/order/row overlap")
        opened.append(data)
        return data

    def leaf(rows):
        return Law(rows, fit, fit_ids, backend=REFERENCE_BACKEND)

    try:
        if checkpoint is None:
            initial = leaf(E0)
            deployed = initial
            bank_chain.append(initial.identity)
            start_cycle=0
        else:
            initial,deployed=copy.deepcopy((checkpoint.initial,checkpoint.deployed))
            opened=list(checkpoint.opened)
            used_ids=list(checkpoint.used_ids)
            # Branch generation history is identically masked to isolate the
            # diagnostic representation. Protected Bank and catalog are shared.
            history=[]
            bank_chain=list(checkpoint.bank_chain)
            start_cycle=1
        plan = {"schema": CONTRACT, "config": asdict(config), "row_ids": row_ids,
                "initial_bank": initial.snapshot(), "fitting_identity": fit.fingerprint,
                "predictive_backend": REFERENCE_BACKEND,
                "max_logical_calls": config.cycles*(1+config.execution_slots),
                "max_candidate_fits": config.cycles*config.execution_slots,
                "max_search_evaluations": config.cycles*config.search_evaluations_per_cycle,
                "search_scores_are_independent_evidence": False,
                "calibration_admission_shards_reused": False,
                "unsupported_candidate_policy": "keep_bank_no_refill",
                "transport_numerical_failure_policy": "terminal_preserve_artifacts",
                "diagnostic_classification_changes_budget_or_admission": False}
        if checkpoint is not None:
            plan['shared_checkpoint_identity']=checkpoint.identity
            plan['max_logical_calls']=(config.cycles-1)*(1+config.execution_slots)
        _publish(root/"PLAN.json", plan)
        for cycle in range(start_cycle,config.cycles):
            folder = root/f"cycle_{cycle:02d}"
            folder.mkdir()
            stage = f"cycle{cycle}:diagnosis_search"
            diagnosis = read("diagnosis", cycle)
            left, right = read("left", cycle), read("right", cycle)
            for role in ("diagnosis", "left", "right"):
                used_ids.extend(row_ids[role][cycle])
            context_bank = deployed if config.feedback else initial
            diagnostic = build_deficit_context(context_bank, diagnosis, row_ids["diagnosis"][cycle],
                fit=fit, fit_ids=fit_ids, config=config.diagnostic_config)
            # Diagnostics are computed/audited equally, but masked from blind/local providers.
            _publish(folder/"DIAGNOSTIC.json", diagnostic)
            context = local_context(context_bank, fit, fit_ids, blind=config.context_mode != "local")
            if config.context_mode == "local":
                # Same diagnostic response permission as the deficit arm; only
                # the diagnostic representation differs. Training examples
                # continue to come exclusively from the fitting role.
                local = local_context(context_bank, diagnosis, row_ids["diagnosis"][cycle])
                context["regions"] = local["regions"]
                context["local_diagnosis_identity"] = diagnosis.fingerprint
                context["local_diagnosis_rows_commitment"] = digest(row_ids["diagnosis"][cycle])
            visible_history = history if config.feedback else []
            if config.context_mode == "deficit":
                context = build_repair_context(context, diagnostic, history=visible_history,
                    max_history=config.max_history, authorized_history_bank_ids=tuple(bank_chain))
            else:
                context["previous_search_outcomes"] = visible_history[-config.max_history:]
                context["identity"] = digest({k:v for k,v in context.items() if k != "identity"})
            catalog = edits.build_catalog(context_bank.rows, n_features=fit.X.shape[1],
                                          bank_identity=context_bank.identity, cycle=cycle)
            _publish(folder/"CONTEXT_FROZEN.json", {"context": context, "catalog": catalog,
                "context_bank_identity": context_bank.identity, "deployed_bank_identity": deployed.identity,
                "diagnostic_identity": diagnostic["identity"]})
            stage = f"cycle{cycle}:propose_execute"
            propose = propose_repairs if config.context_mode == "deficit" else edits.propose
            execute = execute_repair if config.context_mode == "deficit" else edits.execute
            target_kwargs=({'diagnostic':diagnostic} if config.context_mode=='deficit' and
                (config.bind_diagnostic_targets or config.track_diagnostic_evidence) else {})
            if config.context_mode=='deficit' and config.track_diagnostic_evidence:
                target_kwargs['evidence_tracking']=True
                target_kwargs['bind_targets']=config.bind_diagnostic_targets
            plans, audit = propose(runtime, catalog, context, folder/"propose", count=config.plans_per_cycle,**target_kwargs)
            bindings=audit.get('target_bindings',{})
            evidence_records=audit.get('plan_evidence',{})
            providers.append(audit)
            rng = np.random.default_rng(np.random.SeedSequence([config.seed, cycle]))
            chosen = tuple(plans[int(i)] for i in rng.permutation(len(plans))[:config.execution_slots])
            chosen_ids = [p.identity for p in chosen]
            _publish(folder/"EXECUTION_PLAN_FROZEN.json", {"plan_ids": chosen_ids,
                "available_plan_ids": [p.identity for p in plans], "refill_authorized": False})
            laws, candidate_rows, cycle_events = {}, {}, []
            seen = {tuple(compile_fixed_formula_support(r["expression"], fit.X.shape[1])) for r in deployed.rows}
            core_terms = {term for s in seen for term in s}
            for slot, p in enumerate(chosen):
                event = {"cycle": cycle, "bank_identity": deployed.identity, "plan_id": p.identity,
                         "expression": None, "status": "materialization_rejected", "fold_gains": [0., 0.]}
                if p.identity in evidence_records:event['diagnostic_evidence']=evidence_records[p.identity]
                execution_kwargs={}
                if bindings.get(p.identity) is not None:
                    from scripts.diagnostic_edit_alignment import TargetBinding
                    execution_kwargs={'target_binding':TargetBinding(**bindings[p.identity]),'diagnostic':diagnostic}
                candidate, audit = execute(runtime, p, catalog, context, folder/f"slot_{slot:02d}",
                                           selected_plan_ids=chosen_ids,**execution_kwargs)
                if config.context_mode=='deficit' and config.bind_diagnostic_targets:
                    event['target_binding']=bindings.get(p.identity)
                    event['target_alignment']=audit.get('target_alignment',{'status':'no_target_selected',
                        'admission_authority':False,'predictive_repair_proven':False})
                providers.append(audit)
                if candidate is not None:
                    counts["materialized"] += 1
                    expression = candidate["expression"]
                    event["expression"] = expression
                    support = tuple(compile_fixed_formula_support(expression, fit.X.shape[1]))
                    event["search_action"] = "full_new_expert" if p.operation == "new_skeleton" else "parent_structural_repair"
                    event["new_basis_terms"] = sorted(set(support)-core_terms)
                    event["ast_nodes"] = len(list(ast.walk(ast.parse(expression, mode="eval"))))
                    valid, reason = candidate_domain_status(expression, n_features=fit.X.shape[1],
                                                           domains=(fit.X, diagnosis.X, left.X, right.X))
                    if support in seen:
                        event.update(status="duplicate", reason="exact_existing_fixed_support")
                    elif not valid:
                        event.update(status="undefined", reason=reason)
                    else:
                        seen.add(support)
                        counts["candidate_fits"] += 1
                        try:
                            laws[p.identity] = leaf([candidate])
                        except UnsupportedReferenceRegression as error:
                            event.update(status="reference_unsupported", reason=error.reason)
                        else:
                            candidate_rows[p.identity] = candidate
                            event.update(status="scored", candidate_identity=laws[p.identity].identity)
                            counts["scored"] += 1
                cycle_events.append(event)
            _publish(folder/"CANDIDATES_FROZEN.json", {"events": cycle_events,
                "candidates": candidate_rows, "fitted_laws": {k:l.snapshot() for k,l in laws.items()}})
            stage = f"cycle{cycle}:conditional_search"
            selected, search = select_candidates(base=deployed, candidates=laws, fit=fit, left=left, right=right,
                row_ids={"fit": tuple(fit_ids), "left": tuple(row_ids["left"][cycle]), "right": tuple(row_ids["right"][cycle])},
                slots=config.selection_slots, mode=config.search_mode, seed=config.seed,
                max_evaluations=config.search_evaluations_per_cycle,
                publish=lambda state: _publish(folder/f"SEARCH_AUDIT_{len(state['steps']):02d}_{int(state['complete'])}_{int('wall_seconds' in state)}.json", state))
            counts["search_evaluations"] += search["score_attempts"]
            counts["search_optimizer_fits"] += search["optimizer_fits"]
            counts["selected"] += len(selected)
            singleton = {o["candidate_id"]: o for o in search["steps"][0]["observations"]} if search["steps"] else {}
            for event in cycle_events:
                if event["plan_id"] in singleton:
                    event["fold_gains"] = singleton[event["plan_id"]]["fold_gains"]
                history.append({k:event[k] for k in ("cycle", "bank_identity", "plan_id", "expression", "status", "fold_gains")})
            components = [deployed]+[laws[k] for k in selected]
            design = ExpansionDesign(tuple(used_ids), tuple(row_ids["calibration"][cycle]),
                tuple(row_ids["admission"][cycle]), tuple(row_ids["reporting"]),
                (0,)*len(row_ids["admission"][cycle]), (0,), alpha=config.alpha,
                tested_mixture_count=config.tested_mixture_count)
            session = PredictiveExpansionSession(design, tuple(l.identity for l in components))
            _publish(folder/"GENERATION_FROZEN.json", {"selected_ids": selected, "events": cycle_events,
                "components": [l.snapshot() for l in components], "design": asdict(design)})
            stage = f"cycle{cycle}:calibration"
            calibration = read("calibration", cycle)
            density = np.column_stack([l.logpdf(calibration) for l in components])
            if len(components) == 1:
                weights, optimizer = np.ones(1), {"optimizer": "singleton"}
            else:
                weights, optimizer = fit_stacking_weights(density, seed=config.seed, random_starts=4)
            frozen = session.freeze(density, weights, row_ids=row_ids["calibration"][cycle],
                                    component_ids=tuple(l.identity for l in components))
            _publish(folder/"CALIBRATION_FROZEN.json", {**frozen, "optimizer": optimizer})
            stage = f"cycle{cycle}:admission"
            admission = read("admission", cycle)
            decision = session.admit(np.column_stack([l.logpdf(admission) for l in components]),
                row_ids=row_ids["admission"][cycle], component_ids=tuple(l.identity for l in components))
            previous = deployed.identity
            accepted = bool(decision["passed"] and selected)
            if accepted:
                deployed = Law(children=components, weights=weights)
            changed = deployed.identity != previous
            counts["admitted_cycles"] += int(accepted)
            _publish(folder/"ADMISSION_FROZEN.json", decision)
            _publish(folder/"DEPLOYED_BANK.json", {"law": deployed.snapshot(), "previous_identity": previous,
                "admitted": accepted, "identity_changed": changed, "selected_ids": selected})
            bank_chain.append(deployed.identity)
            # Search-side descriptive repair evidence, never used to override admission.
            before = (diagnostic if context_bank.identity == previous else
                build_deficit_context(components[0], diagnosis, row_ids["diagnosis"][cycle],
                    fit=fit, fit_ids=fit_ids, config=config.diagnostic_config))
            after = build_deficit_context(deployed, diagnosis, row_ids["diagnosis"][cycle],
                fit=fit, fit_ids=fit_ids, config=config.diagnostic_config)
            _publish(folder/"REPAIR_EVIDENCE.json", {"before": before, "after": after,
                "same_base_for_comparison": True,
                "independent_confirmation": False, "admission_override": False})
            used_ids.extend(row_ids["calibration"][cycle])
            used_ids.extend(row_ids["admission"][cycle])
            events_all.extend(cycle_events)
            if stop_after_first:
                saved=RepairCheckpoint(initial,deployed,opened,used_ids,bank_chain,
                    fit,fit_ids,row_ids,config,E0,counts,providers,events_all)
                _publish(root/'FIRST_CYCLE_CHECKPOINT.json',saved.payload())
                return saved
        _publish(root/"FINAL_BANK_FROZEN.json", {"law": deployed.snapshot(), "initial_identity": initial.identity,
            "bank_chain": bank_chain, "config": asdict(config)})
        if defer_reporting:
            # Matrix owner retains fitted objects in memory; no reconstruction
            # from equations, refit, or response access after generation freeze.
            return DeferredRepairReport(initial, deployed, read, root, config,
                counts, providers, events_all, started)
        stage = "reporting"
        report = read("reporting")
        gain = float(np.mean(deployed.logpdf(report)-initial.logpdf(report)))
        compute = {k: sum(p.get(k, 0) for p in providers)
                   for k in ("logical_calls", "provider_requests", "provider_attempts")}
        for key in ("prompt_tokens", "completion_tokens", "elapsed_s"):
            compute[key] = sum(p[key] for p in providers) if all(p.get(key) is not None for p in providers) else None
        result = {"schema": CONTRACT, "protocol_complete": True, "config": asdict(config),
            "initial_bank_identity": initial.identity, "final_bank_identity": deployed.identity,
            "reporting_identity": report.fingerprint, "reporting_log_score_gain": gain,
            "compute": {**compute, **counts, "wall_seconds": time.perf_counter()-started},
            "events": events_all, "provider_audits": providers,
            "test_ood_accessed": False, "confirmation_accessed": False,
            "efficacy_demonstrated": False,
            "claim_boundary": "Single development arm, adaptive search diagnostics and independently screened predictive expansion; no formula-truth, causal novelty or efficacy claim."}
        _publish(root/"RESULT.json", result)
        return result
    except Exception as error:
        _publish(root/"FAILURE.json", {"schema": CONTRACT, "stage": stage,
            "error_type": type(error).__name__, "message": str(error), "protocol_complete": False,
            "counts": counts, "provider_audits": providers, "retry_authorized": False})
        raise


class RepairCheckpoint:
    """In-memory, identity-checked common prefix; not a pickle/retry mechanism."""
    def __init__(self,initial,deployed,opened,used_ids,bank_chain,fit,fit_ids,row_ids,
                 config,E0,counts,providers,events):
        self.initial,self.deployed=copy.deepcopy((initial,deployed))
        self.opened=tuple(opened);self.used_ids=tuple(used_ids);self.bank_chain=tuple(bank_chain)
        self.fit_identity=fit.fingerprint;self.fit_ids=tuple(fit_ids)
        self.row_ids=copy.deepcopy(row_ids);self.config=config;self.E0=copy.deepcopy(E0)
        self.counts=copy.deepcopy(counts);self.providers=copy.deepcopy(providers);self.events=copy.deepcopy(events)
        self.identity=digest(self.payload())

    def payload(self):
        return {'schema':'shared-first-cycle-repair-checkpoint-v1',
            'initial':self.initial.snapshot(),'deployed':self.deployed.snapshot(),
            'opened_fingerprints':[d.fingerprint for d in self.opened],
            'used_ids':self.used_ids,'bank_chain':self.bank_chain,
            'fit_identity':self.fit_identity,'fit_ids':self.fit_ids,'row_ids':self.row_ids,
            'config':asdict(self.config),'E0':self.E0,'counts':self.counts,
            'provider_audits':self.providers,'events':self.events}

    def validate(self,fit,fit_ids,row_ids,config,E0):
        if digest(self.payload())!=self.identity:
            raise ValueError('shared checkpoint changed')
        expected=asdict(self.config);actual=asdict(config)
        # Only diagnostic visibility may vary. Both branches use the same
        # deployed catalog, no generation history, and the original budgets.
        expected.pop('context_mode');actual.pop('context_mode')
        expected.pop('track_diagnostic_evidence');actual.pop('track_diagnostic_evidence')
        if (expected!=actual or not config.feedback or config.cycles!=2
                or config.bind_diagnostic_targets or fit.fingerprint!=self.fit_identity
                or tuple(fit_ids)!=self.fit_ids or row_ids!=self.row_ids or E0!=self.E0):
            raise ValueError('checkpoint allocation/configuration mismatch')


class DeferredRepairReport:
    """One-shot reporting capability, released only after a matrix barrier.

    The owning matrix is responsible for proving all registered generations
    finished. This object provides no dataset paths or automatic response read.
    """
    def __init__(self, initial, deployed, read, root, config, counts, providers, events, started):
        self.initial, self.deployed, self._read, self.root = initial, deployed, read, root
        self.config, self.counts, self.providers, self.events = config, counts, providers, events
        self.started, self.used = started, False
        self.frozen = (initial.identity, deployed.identity)

    def finalize(self):
        if self.used:
            raise ValueError("reporting capability already consumed")
        self.used = True
        try:
            self.initial._check_identity(); self.deployed._check_identity()
            if (self.initial.identity, self.deployed.identity) != self.frozen:
                raise ValueError("frozen predictor identity changed")
            report = self._read("reporting")
            gain = float(np.mean(self.deployed.logpdf(report)-self.initial.logpdf(report)))
            compute = {k:sum(p.get(k, 0) for p in self.providers)
                for k in ("logical_calls", "provider_requests", "provider_attempts")}
            for key in ("prompt_tokens", "completion_tokens", "elapsed_s"):
                compute[key] = (sum(p[key] for p in self.providers)
                    if all(p.get(key) is not None for p in self.providers) else None)
            result = {"schema":CONTRACT, "protocol_complete":True, "config":asdict(self.config),
                "initial_bank_identity":self.frozen[0], "final_bank_identity":self.frozen[1],
                "reporting_identity":report.fingerprint, "reporting_log_score_gain":gain,
                "compute":{**compute, **self.counts, "wall_seconds":time.perf_counter()-self.started},
                "events":self.events, "provider_audits":self.providers,
                "test_ood_accessed":False, "confirmation_accessed":False,
                "efficacy_demonstrated":False,
                "claim_boundary":"Matrix-barrier development reporting; no formula-truth or superiority claim."}
            _publish(self.root/"RESULT.json", result)
            return result
        except Exception as error:
            _publish(self.root/"REPORTING_FAILURE.json", {"error_type":type(error).__name__,
                "protocol_complete":False,"retry_authorized":False})
            raise
