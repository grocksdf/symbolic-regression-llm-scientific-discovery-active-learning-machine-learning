"""User-run artificial provider contract probe followed by metadata registration."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent/'hypothesis_mvp')).resolve()
sys.path[:0]=[str(ROOT),str(MAIN)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',required=True,type=Path)
    p.add_argument('--provider-env',required=True,type=Path)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--max-total-input-bytes',type=int,default=67108864)
    from scripts.structured_feedback_loop import BACKENDS,CONJUGATE_BACKEND
    p.add_argument('--predictive-backend',choices=BACKENDS,default=CONJUGATE_BACKEND)
    a=p.parse_args()
    import yaml
    from scripts.run_bank_calibration_factorial import outside_worktrees
    from scripts.run_regional_structural_matrix import write,hash_file
    from scripts import structured_edit_protocol as protocol
    from scripts.run_structured_feedback_matrix import prepare
    from scripts.provider_transport_preflight import _key
    from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
    from hypothesis_mvp.discovery.proposal_runtime import ProposalRuntime,ProviderSettings,ProviderRoute
    root=outside_worktrees(a.output_root);root.mkdir(parents=True,exist_ok=False)
    config=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    gate=root/'TRANSPORT_GATE.json'
    try:
        command=[sys.executable,'-B',str(ROOT/'scripts/provider_transport_preflight.py'),
            '--base-url',config['llm_api_url'],'--model',config['llm_model'],
            '--provider-env',str(a.provider_env.resolve()),'--output',str(gate),
            '--reasoning-effort',config.get('llm_reasoning_effort',''),
            '--thinking-type',config.get('llm_thinking_type','')]
        subprocess.run(command,check=True)
        settings=ProviderSettings(routes=(ProviderRoute(base_url=config['llm_api_url'],
            model=config['llm_model'],api_key=_key(a.provider_env)),),attempts=2,retry_empty_content=True,max_tokens=16384,
            thinking_type=config.get('llm_thinking_type',''),reasoning_effort=config.get('llm_reasoning_effort',''))
        runtime=ProposalRuntime(EquationRuntime(5,refit_policy='pcpi-expanded-fixed-inner-v1'),5,settings,4)
        runtime.structured_input_budget=protocol.codec.RunInputBudget(1048576,root/'PREFLIGHT_INPUT_BUDGET')
        catalog=protocol.build_catalog([{'expression':e,'source':'artificial'} for e in (
            'x0+x1','x0*x2+x3','sin(x1)+x4','x0/(1+x1**2)','exp(-x2)+x3',
            'x4**2+x1','cos(x0*x3)','log(1+x2**2)')],5,'artificial-provider-fixture',0)
        context={'source':'artificial contract fixture; no scientific data',
                 'training_examples':[{'x':[(i+j+1)/40 for j in range(5)],'y':((i+1)/40)**2+(i+2)/40} for i in range(32)],
                 'regions':[{'axis':j,'side':s,'cut':.4,'count':16,'mean_location_score':.1 if s=='gt' else -.1}
                            for j in range(5) for s in ('le','gt')]}
        context_audits={}
        for mode in ('blind','local'):
            view={**context,'regions':[] if mode=='blind' else context['regions']}
            plans,audit=protocol.propose(runtime,catalog,view,root/f'{mode}_propose',count=4)
            if len(plans)<2:
                raise ValueError(f'{mode}: {len(plans)} valid artificial plans; see {root / (mode+"_propose") / "PLANS_FROZEN.json"}')
            selected=tuple(sorted(plans,key=lambda v:v.identity)[:2])
            write(root/f'{mode}_SELECTED.json',{'plan_ids':[v.identity for v in selected]})
            executions=[]
            for i,plan in enumerate(selected):
                candidate,cost=protocol.execute(runtime,plan,catalog,view,root/f'{mode}_execute_{i}',[v.identity for v in selected])
                # A bounded candidate rejection is a normal tested outcome.
                # Complete the original slots; never replace or resample it.
                executions.append({**cost,'materialized':candidate is not None})
            materialized=sum(v['materialized'] for v in executions)
            context_audits[mode]={'proposal_audit':audit,'execution_audits':executions,
                'materialized_count':materialized,'rejected_count':len(executions)-materialized}
            write(root/f'{mode}_EXECUTION_SUMMARY.json',context_audits[mode])
            if materialized==0:
                raise ValueError(f'{mode}: zero materialized artificial candidates in fixed execution slots')
        write(root/'CONTRACT_GATE.json',{'passed':True,'scientific_data_accessed':False,
            'plan_budget_policy':protocol.PLAN_BUDGET_POLICY,
            'plan_failure_policy':protocol.PLAN_FAILURE_POLICY,
            'prompt_codec':protocol.codec.CODEC,'input_byte_limits':protocol.codec.INPUT_BYTE_LIMITS,
            'fitting_interface':protocol.codec.FITTING_INTERFACE,
            'predictive_backend':a.predictive_backend,
            'provider_env_sha256':hash_file(a.provider_env),'config_sha256':hash_file(a.config),
            'context_audits':context_audits,'both_contexts_validated':True,
            'claim_boundary':'Live transport/typed execution compatibility only; no efficacy.'})
        prepare(ROOT.parent/'outputs/gap_retrospective_53_v1_run_20261028',
            ROOT.parent/'outputs/gain_localization_run0007_final_audit_20261020/REPLAY_318_ARM_SCORES.jsonl',
            gate,root/'STRUCTURED_LOOP_FREEZE.json',max_total_input_bytes=a.max_total_input_bytes,predictive_backend=a.predictive_backend)
        print('Registration ready:',root/'STRUCTURED_LOOP_FREEZE.json')
        return 0
    except Exception as error:
        write(root/'PREPARATION_FAILURE.json',{'type':type(error).__name__,
            'passed':False,'scientific_experiment_started':False})
        raise

if __name__=='__main__':raise SystemExit(main())
