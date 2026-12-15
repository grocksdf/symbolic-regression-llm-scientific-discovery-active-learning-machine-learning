"""Recover only the post-freeze evaluator, keeping resource failures unknown."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

from scripts.bcsc_historical_inputs import source_blocks
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.run_formula_discovery_evaluation_matrix import read_truth
from scripts.score_bcsc_solver_topology import prepare, score
from scripts.run_r2_structural_analysis import write


def assess(expression, truth):
    try:
        return assess_symbolic(expression, truth['expression'], truth['input_symbols'],
                               parameter_bindings=truth.get('parameter_bindings'))
    except MemoryError:
        return {'reason':'symbolic evaluator memory exhausted'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run/'RUN_MANIFEST.json').read_bytes())['manifest']
    args.output.mkdir(parents=True, exist_ok=False)
    request_path = args.output/'TOPOLOGY_REQUEST.json'
    request = prepare(args.run, request_path)
    if request != json.loads((args.run/'TOPOLOGY_REQUEST.json').read_bytes()):
        raise ValueError('regenerated request differs from original freeze')
    refs = {c['id']: read_truth(b['truth']) for c,b in
            zip(manifest['coordinates'], source_blocks(manifest, args.run), strict=True)}
    cache, labels, details = {}, [], []
    pool = mp.get_context('spawn').Pool(1)
    try:
        for item in request['items']:
            key = item['coordinate'], item['expression']
            if key not in cache:
                pending = pool.apply_async(assess, (item['expression'], refs[item['coordinate']]))
                try:
                    cache[key] = pending.get(timeout=15)
                except mp.TimeoutError:
                    pool.terminate()
                    pool.join()
                    pool = mp.get_context('spawn').Pool(1)
                    cache[key] = {'reason':'symbolic evaluator timed out or worker exited'}
            value = cache[key]
            labels.append({'label_id':item['label_id'], 'hit':value.get('topology_match')})
            details.append({'label_id':item['label_id'], **value})
    finally:
        pool.terminate()
        pool.join()
    label_path = args.output/'TOPOLOGY_LABELS.json'
    write(label_path, {'request_hash': request['request_hash'], 'evaluator_identity':'project_assess_symbolic_resource_isolated',
                       'reference_applicability':dict.fromkeys(refs, True), 'labels':labels})
    write(args.output/'ASSESSMENTS.json', details)
    score(request_path, label_path, args.output/'STRUCTURAL_RESULT.json')


if __name__ == '__main__':
    main()
