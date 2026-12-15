"""Replay plans whose location and target were committed before execution."""
import argparse
from collections import Counter
from pathlib import Path

from scripts import structured_edit_protocol as edits, structured_prompt_codec as codec
from scripts.run_r2_structural_analysis import write
from scripts.run_r2_run0007_matrix import read


def replay(source, output):
    output.mkdir(exist_ok=False)
    rows = []
    for record in sorted(source.glob('coordinate_*/*_requests/propose/PLANS_FROZEN.json')):
        request = read(record.parent/'REQUEST.json')['payload']
        catalog, context = request['catalog'], request['context']
        audit = read(record)['audit']
        raw = read(record.parent/'RESPONSE.json')['raw']['plans']
        parent_info, lookup = codec.edit_addresses(catalog)
        aliases = codec.compact_catalog(catalog)[1]
        for slot, item in enumerate(raw[:audit['requested_count']]):
            row = {'event':str(record.parent.parent.relative_to(source)), 'slot':slot}
            rows.append(row)
            try:
                path = item['site_path']
                parent = parent_info[item['parent_index']]
                node = next(n for n,p in parent['sites'] if p==path)
                old = {k:item[k] for k in edits.PLAN_FIELDS|{'site_expression'}}
                plan = edits.parse_plan(codec.decode_plan(old,aliases),catalog,context,require_site_expression=True)
                if plan.identity not in audit['plan_ids']:
                    raise ValueError('No frozen valid plan for this slot')
                addressed = {k:item[k] for k in edits.PLAN_FIELDS-{'parent_index','site_path'}}
                addressed.update(parent_identity=parent['parent_identity'],node_id=node)
                migrated = edits.parse_plan(codec.decode_plan(edits.resolve_node_plan(addressed,lookup),aliases),
                                            catalog,context)
                if plan != migrated:
                    raise RuntimeError('Node migration changed committed edit')
            except (StopIteration,IndexError,KeyError,TypeError,ValueError,SyntaxError) as error:
                row.update(status='unknown_or_invalid_original_plan',reason=str(error))
                continue
            target = audit['subtree_contracts'][plan.identity]
            if target['target_status']!='explicit':
                row.update(status='open_target_no_deterministic_replay')
                continue
            path_out = output/f'replay_{len(rows):03d}'
            candidate,cost = edits.execute(None,migrated,catalog,context,path_out,[plan.identity],
                material_policy='advisory', material_contract=audit['material_contracts'][plan.identity],
                subtree_contract=target,deterministic_explicit=True)
            assert cost['provider_attempts']==0
            index = audit['plan_ids'].index(plan.identity)
            previous = record.parent.parent/f'execute_{index}'/'CANDIDATE_MATERIALIZED.json'
            row.update(status='constructed' if candidate else 'rejected_by_unchanged_contract',
                       previous_delivered=previous.exists(),reason=cost.get('reason'))
            if candidate:
                row['formula']=candidate['expression']
    if len(rows)!=80:
        raise ValueError('Archived run must cover all 80 plan slots')
    summary = {'counts':dict(Counter(r['status'] for r in rows)), 'api_calls':0,
               'new_local_constructions':sum(r['status']=='constructed' and not r['previous_delivered'] for r in rows),
               'rows':rows,'predictive_effect_assessed':False}
    write(output/'SUMMARY.json',summary)
    print(summary['counts'],summary['new_local_constructions'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    a=p.parse_args()
    replay(a.source,a.output_root)
