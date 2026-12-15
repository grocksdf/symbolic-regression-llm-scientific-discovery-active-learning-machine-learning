"""Paired diagnostic exposure after ONE common first-cycle execution.

This intervention compares fresh diagnostic exposure versus masking it, with
identical deployed Bank and parent catalog. It does not compare fresh versus
stale diagnostics, full feedback bundles, or LLM versus non-LLM generation.
No shared provider runtime, mutable branch state or reporting during generation.
"""
import copy
from dataclasses import replace
from pathlib import Path

from scripts.deficit_structural_repair import run_repair_loop,RepairLoopConfig
from scripts.frozen_predictive_expansion import _publish
from scripts.run_regional_structural_matrix import hash_file
from scripts.run_deficit_repair_matrix import summarize

BRANCHES={'diagnostic_exposed':'deficit','diagnostic_masked':'blind'}


def run_shared_matrix(*,blocks,runtime_factory,output_root,config:RepairLoopConfig,
                      intervention='diagnostic_exposure'):
    """Blocks supply E0/fit/fit_ids/row_ids and isolated read callbacks.

    Runtime factory signature (block_index, stage_name) returns fresh runtime.
    Budget ledger is supplied by the owner and may be shared by all runtimes.
    read_cycle(cycle,role) may be called independently by both branches for
    cycle1. Its owner must enforce exact source identities, not globally prohibit
    paired access. All post-branch roles share values within a paired block.
    """
    if intervention not in ('diagnostic_exposure','evidence_tracking'):
        raise ValueError('registered intervention required')
    branches=(BRANCHES if intervention=='diagnostic_exposure' else
        {'evidence_tracking':'deficit','original_diagnostic':'deficit'})
    branch_names=tuple(branches)
    effect_key=('exposed_minus_masked' if intervention=='diagnostic_exposure'
        else 'evidence_tracking_minus_original')
    if (not isinstance(config,RepairLoopConfig) or config.cycles!=2 or not config.feedback
            or config.context_mode!='deficit' or config.bind_diagnostic_targets
            or config.track_diagnostic_evidence
            or not blocks or config.tested_mixture_count<3*len(blocks)):
        raise ValueError('two-cycle shared-prefix diagnostic pilot with total attempt ceiling required')
    required={'task','seed','E0','fit','fit_ids','row_ids','read_cycle','read_reporting'}
    if (any(set(b)!=required for b in blocks)
            or len({(b['task'],b['seed']) for b in blocks})!=len(blocks)):
        raise ValueError('unique explicit paired block identities required')
    root=Path(output_root);root.mkdir(parents=True,exist_ok=False)
    pending=[];checkpoints=[];runtime_objects=[];rows=[];coordinate=None
    def runtime(index,name):
        instance=runtime_factory(index,name)
        if any(instance is old for old in runtime_objects):
            raise ValueError('each prefix/branch requires an isolated provider runtime')
        runtime_objects.append(instance);return instance
    try:
        for index,b in enumerate(blocks):
            coordinate={'task':b['task'],'seed':b['seed'],'stage':'shared_prefix'}
            cfg=replace(config,seed=b['seed'])
            common={k:b[k] for k in ('E0','fit','fit_ids','row_ids','read_cycle')}
            # Prefix cannot open reporting even if the underlying loop changes.
            def forbidden_report():raise ValueError('shared prefix cannot report')
            checkpoint=run_repair_loop(**common,read_reporting=forbidden_report,
                runtime=runtime(index,'shared_prefix'),output_root=root/f'block_{index:02d}'/'shared_prefix',
                config=cfg,stop_after_first=True)
            checkpoints.append({'task':b['task'],'seed':b['seed'],'identity':checkpoint.identity,
                'counts':checkpoint.counts,'provider_audits':checkpoint.providers})
            for name,mode in branches.items():
                coordinate={'task':b['task'],'seed':b['seed'],'stage':name}
                folder=root/f'block_{index:02d}'/name
                def report(reader=b['read_reporting']):
                    if not (root/'ALL_BRANCHES_FROZEN.json').exists():
                        raise ValueError('global branch reporting barrier not reached')
                    return reader()
                capability=run_repair_loop(**common,read_reporting=report,
                    runtime=runtime(index,name),output_root=folder,
                    config=replace(cfg,context_mode=mode,
                        track_diagnostic_evidence=name=='evidence_tracking'),checkpoint=checkpoint,defer_reporting=True)
                pending.append((dict(coordinate),capability,folder))
                checkpoint.validate(b['fit'],b['fit_ids'],b['row_ids'],cfg,b['E0'])
        _publish(root/'ALL_BRANCHES_FROZEN.json',{'shared_prefixes':checkpoints,
            'branches':[{**c,'final_bank_sha256':hash_file(p/'FINAL_BANK_FROZEN.json')}
                for c,_,p in pending]})
        for coordinate,capability,_ in pending:
            result=capability.finalize();rows.append({**coordinate,**result})
        # Seed aggregation is deliberately explicit and does not silently
        # assume two seeds if the caller supplies a different design.
        paired=[]
        for b in blocks:
            scores={r['stage']:r['reporting_log_score_gain'] for r in rows
                if r['task']==b['task'] and r['seed']==b['seed']}
            paired.append({'task':b['task'],'seed':b['seed'],
                effect_key:scores[branch_names[0]]-scores[branch_names[1]]})
        import numpy as np
        task_means={t:float(np.mean([p[effect_key] for p in paired if p['task']==t]))
            for t in sorted({b['task'] for b in blocks})}
        result={'schema':'shared-first-cycle-diagnostic-exposure-v1','protocol_complete':True,
            'intervention':intervention,'contrast':branch_names[0]+'_minus_'+branch_names[1],
            'rows':rows,'paired_effects':paired,'task_means':task_means,
            'task_mean':float(np.mean(list(task_means.values()))),'shared_prefixes':checkpoints,
            'initial_generation_shared':True,'branch_history_masked':True,
            'efficacy_demonstrated':False,'confirmation_accessed':False,'test_ood_accessed':False,
            'claim_boundary':'Registered prompt intervention after shared first cycle, development only; no confirmation or full feedback efficacy claim.'}
        _publish(root/'RESULT.json',result);return result
    except Exception as error:
        _publish(root/'FAILURE.json',{'coordinate':coordinate,'error_type':type(error).__name__,
            'completed_branches':len(pending),'reporting_completed':len(rows),
            'protocol_complete':False,'aggregate_primary':None,'retry_authorized':False})
        raise
