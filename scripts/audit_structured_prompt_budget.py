"""Read-only size audit of already-opened request artifacts. No API/data readers."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),os.environ.get('HYPOTHESIS_MVP_ROOT',str(ROOT.parent/'hypothesis_mvp'))]
from scripts import structured_prompt_codec as codec
from scripts import structured_edit_protocol as protocol
from scripts.run_regional_structural_matrix import write,hash_file
from scripts.run_bank_calibration_factorial import outside_worktrees


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-output',required=True,type=Path)
    p.add_argument('--output-root',required=True,type=Path)
    a=p.parse_args();source=outside_worktrees(a.source_output)
    root=outside_worktrees(a.output_root);root.mkdir(parents=True,exist_ok=False)
    rows=[]
    for path in sorted(source.glob('coordinate_*/**/REQUEST.json')):
        old=json.loads(path.read_bytes());payload,aliases=codec.encode(old['payload'])
        stage=payload['stage'];system=protocol.PROPOSE_SYSTEM if stage=='propose' else protocol.EXECUTE_SYSTEM
        measured=codec.budget(system,payload)
        rows.append({'request':str(path),'sha256':hash_file(path),'stage':stage,
                     'original_message_bytes':codec.message_bytes(old['system'],old['payload']),
                     'all_materials_retained':len(aliases)==len(old['payload']['catalog']['materials']) if stage=='propose' else None,
                     **measured})
    if not rows:raise ValueError('no saved structured requests')
    stats={}
    for stage in ('propose','execute'):
        selected=[r for r in rows if r['stage']==stage]
        old=sum(r['original_message_bytes'] for r in selected)
        new=sum(r['message_content_utf8_bytes'] for r in selected)
        stats[stage]={'count':len(selected),'old_total_bytes':old,'new_total_bytes':new,
            'reduction_fraction':1-new/old if old else None,
            'mean_new_bytes':new/len(selected) if selected else None,
            'maximum_new_bytes':max((r['message_content_utf8_bytes'] for r in selected),default=0),
            'over_limit_count':sum(not r['within_limit'] for r in selected)}
    calls={'propose':106*4*2,'execute':106*4*2*2}
    extrapolated=sum(calls[k]*(stats[k]['mean_new_bytes'] or 0) for k in calls)
    summary={'schema':'structured-prompt-offline-budget-audit-v1','codec':codec.CODEC,'source_output':str(source),
        'provider_calls':0,'reporting_scores_read':False,'stats':stats,
        'projected_message_bytes_at_observed_stage_means':extrapolated,
        'projected_input_tokens_at_3_bytes_per_token':extrapolated/3,
        'projection_includes_retries_or_format_repairs':False,
        'projection_representativeness':'Early saved coordinates only; later banks may differ. Not a quote or tokenizer count.',
        'registered_default_total_reserved_input_bytes':codec.DEFAULT_RUN_INPUT_BYTES,
        'retry_reservation':'Each transport request reserves bytes times maximum attempts; unused reservations are not refunded.',
        'output_tokens':'Separate provider usage; generation output cap remains 16384 tokens per attempt.'}
    write(root/'REQUESTS.json',rows);write(root/'SUMMARY.json',summary)
    print(json.dumps(summary,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
