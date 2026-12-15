"""Summarize frozen R2 development artifacts without opening any data roles."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from hypothesis_mvp.discovery.r2_structural_analysis import digest, validate_freeze
from scripts.run_r2_structural_analysis import file_hash, write


def read(path):
    return json.loads(path.read_bytes())


def summarize(root):
    design = read(root/'DESIGN.json')
    result = read(root/'RESULT.json')
    hashes = read(root/'ALL_SELECTIONS_FROZEN.json')
    if len(hashes) != len(result['rows']):
        raise ValueError('missing evaluation coordinates')
    arms = {name:Counter() for name in design['arms']}
    metrics = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    reasons = {name:Counter() for name in arms}
    preview_bytes = []
    preview_eligible = 0
    for i, (checksum, row) in enumerate(zip(hashes,result['rows'],strict=True)):
        path = root/f'coordinate_{i:04d}'
        if file_hash(path/'SELECTIONS_FROZEN.json') != checksum:
            raise ValueError('frozen selection hash mismatch')
        frozen = read(path/'SELECTIONS_FROZEN.json')
        validate_freeze(frozen)
        if row['diagnosis']['freeze_hash'] != frozen['freeze_hash']:
            raise ValueError('diagnosis uses different freeze')
        preview = read(path/'S2_REQUEST_PREVIEW.json')
        context = json.loads(preview['messages'][1]['content'])['context']
        if (context['r2_evidence']['freeze_hash'] != frozen['freeze_hash']
                or digest(context['r2_evidence']) != preview['evidence_sha256']
                or preview['provider_sent'] is not False):
            raise ValueError('incomplete request preview')
        preview_bytes.append(preview['budget']['message_content_utf8_bytes'])
        preview_eligible += bool(preview['budget']['within_limit'])
        for name, arm in frozen['arms'].items():
            summary = arms[name]
            summary.update(coordinates=1, offered=arm['raw_count'], scored=arm['scored_candidate_count'],
                           backend_failed=arm['status']=='backend_failed')
            summary['arm_wall_seconds'] += arm['elapsed_seconds']
            summary['upstream_trees'] += sum(t.get('upstream_tree_count',0) for t in arm['backend_trace'])
            summary['raw_exports_verified'] += sum('max_abs_export_difference' in r['proposal_metadata']
                                                    for r in arm['records'])
            for r in arm['records']:
                summary[f"candidate_{r['status']}"] += 1
                reason = r.get('reason')
                if reason:
                    reasons[name][reason] += 1
                    if any(term in reason.lower() for term in ('undefined', 'invalid value', 'divide by zero', 'nonfinite')):
                        summary['numeric_or_domain_rejection'] += 1
            evaluation = row['diagnosis']['arms'][name]
            summary['diagnosis_evaluated'] += evaluation['status']=='evaluated'
            hint = evaluation['analysis_hint']
            summary['hints_evaluated'] += hint['status']=='evaluated'
            for metric, value in (
                ('candidate_mse', evaluation.get('candidate_mse')),
                ('bank_conditional_logscore_gain', evaluation.get('fixed_bank_mixture_logscore_gain')),
                ('hint_relative_mse_gain', hint.get('relative_mse_gain')),
            ):
                if value is not None:
                    metrics[name][metric][row['task']].append(value)
            matches = row['topology'][name]
            summary['coordinates_with_pool_match'] += any(
                m['topology_match'] is True and m['status']=='scored' for m in matches)
            summary['coordinates_with_winner_match'] += any(
                m['topology_match'] is True and m['selected'] for m in matches)
            summary['topology_unknown_candidates'] += sum(m['topology_match'] is None for m in matches)
    return {'coordinate_count':len(hashes), 'llm_calls':0, 'arm_counts':arms, 'rejection_reasons':reasons,
            'task_equal_available_case':{
                arm:{metric:{'matched_coordinates':sum(map(len, tasks.values())),
                             'mean':float(np.mean([np.mean(v) for v in tasks.values()]))}
                     for metric,tasks in values.items()}
                for arm,values in metrics.items()
            },'s2_verified_previews':len(preview_bytes),'s2_previews_within_limit':preview_eligible,
            's2_max_preview_bytes':max(preview_bytes),'elapsed_seconds':result['elapsed_seconds']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    arguments = parser.parse_args()
    write(arguments.root/'AUDIT_SUMMARY.json',summarize(arguments.root))
