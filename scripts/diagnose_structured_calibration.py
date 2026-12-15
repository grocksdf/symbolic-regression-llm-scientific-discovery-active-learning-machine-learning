"""Hash-bound retrospective calibration diagnostics, never an experiment runner.

Preparation reads historical JSON and source files only. Execution receives a
reader restricted to fitting and calibration rows; it never calls a provider,
changes candidates/weights, or opens admission, reporting, test or OOD arrays.
Only feedback arms are supported. Static arms have a different accumulated
component construction and are rejected rather than reconstructed incorrectly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent / 'hypothesis_mvp')).resolve()
sys.path[:0] = [str(ROOT), str(MAIN)]

import numpy as np

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.predictive_bank_expansion import ExpansionDesign, FrozenPredictiveMixture
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.frozen_predictive_expansion import _publish
from scripts.predictive_support_diagnostics import calibration_diagnostics, design_geometry, prediction_similarity
from scripts.structured_feedback_loop import Law, SCHEMA as LOOP_SCHEMA
from scripts.run_bank_calibration_factorial import runtime_identity

SCHEMA = 'structured-calibration-reconstruction-v1'
FEEDBACK_ARMS = ('local_feedback_random', 'local_feedback_thompson')


def read_json(path):
    return json.loads(Path(path).read_bytes())


def sha256_file(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def _record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256_file(path)}


def source_code_records():
    """Bind the full inference package plus the diagnostic's script dependencies."""
    paths = sorted((MAIN / 'hypothesis_mvp').rglob('*.py'))
    paths += sorted((ROOT / 'scripts').rglob('*.py'))
    return [_record(path) for path in paths]


def _targets(arms, cycles):
    if (not arms or len(set(arms)) != len(arms) or not set(arms) <= set(FEEDBACK_ARMS)
            or not cycles or len(set(cycles)) != len(cycles)
            or any(type(c) is not int or c < 0 for c in cycles)):
        raise ValueError('unique feedback arms and nonnegative cycles required')
    return [{'arm': arm, 'cycle': cycle} for arm in arms for cycle in cycles]


def required_artifacts(targets):
    names = {'PLAN.json'}
    for target in targets:
        arm, cycle = target['arm'], target['cycle']
        folder = f'{arm}/cycle_{cycle:02d}'
        names.update(f'{folder}/{name}.json' for name in (
            'CONTEXT_FROZEN', 'EXECUTION_FROZEN', 'CALIBRATION_FROZEN'))
        names.add(f'CYCLE_{cycle:02d}_GENERATIONS_FROZEN.json')
        if cycle:
            names.add(f'{arm}/cycle_{cycle-1:02d}/DEPLOYED_BANK.json')
    return sorted(names)


def prepare_manifest(source_root, output, *, source_freeze, coordinate_index,
                     arms=FEEDBACK_ARMS, cycles=(1,)):
    """Freeze retrospective copies; this is not proof of original file authenticity."""
    source_root = Path(source_root).resolve()
    freeze = read_json(source_freeze)
    if (type(coordinate_index) is not int or coordinate_index < 0
            or coordinate_index >= len(freeze['coordinates'])
            or source_root.name != f'coordinate_{coordinate_index:03d}'
            or Path(source_freeze).resolve() != source_root.parent / 'FREEZE.json'):
        raise ValueError('source coordinate/index mismatch')
    targets = _targets(tuple(arms), tuple(cycles))
    manifest = {'schema': SCHEMA, 'source_root': str(source_root),
        'source_freeze': _record(source_freeze), 'coordinate_index': coordinate_index,
        'coordinate': freeze['coordinates'][coordinate_index],
        'dataset': {'path': freeze['hdf5'], 'sha256': freeze['hdf5_sha256']},
        'targets': targets,
        'artifacts': {name: _record(source_root / name) for name in required_artifacts(targets)},
        'diagnostic_sources': source_code_records(),
        'runtime':runtime_identity(),
        'provenance_scope': 'Retrospective copy commitments; original execution source is recorded by source_freeze, not claimed identical to current diagnostic source.',
        'provider_calls': 0, 'real_arrays_opened_during_preparation': False}
    manifest['identity'] = digest(manifest)
    _publish(Path(output), manifest)
    return manifest


def verify_manifest(manifest):
    if (manifest.get('schema') != SCHEMA
            or manifest.get('identity') != digest({k:v for k,v in manifest.items() if k != 'identity'})):
        raise ValueError('diagnostic manifest identity mismatch')
    targets = manifest['targets']
    if (not targets or len({(t['arm'], t['cycle']) for t in targets}) != len(targets)):
        raise ValueError('nonempty unique targets required')
    for target in targets:
        _targets((target['arm'],), (target['cycle'],))
    expected = required_artifacts(targets)
    if sorted(manifest['artifacts']) != expected:
        raise ValueError('incomplete artifact commitments')
    source_root = Path(manifest['source_root']).resolve()
    if (Path(manifest['source_freeze']['path']).resolve() != source_root.parent / 'FREEZE.json'
            or source_root.name != f"coordinate_{manifest['coordinate_index']:03d}"):
        raise ValueError('source freeze/coordinate path mismatch')
    for name, record in manifest['artifacts'].items():
        if Path(record['path']).resolve() != source_root / name:
            raise ValueError('artifact path mismatch')
    for record in [manifest['source_freeze'], *manifest['artifacts'].values(), *manifest['diagnostic_sources']]:
        if sha256_file(record['path']) != record['sha256']:
            raise ValueError('source hash mismatch: ' + record['path'])
    if manifest['diagnostic_sources'] != source_code_records():
        raise ValueError('diagnostic code source set changed')
    if manifest.get('runtime') != runtime_identity():
        raise ValueError('diagnostic runtime changed')
    freeze = read_json(manifest['source_freeze']['path'])
    if (freeze['coordinates'][manifest['coordinate_index']] != manifest['coordinate']
            or {'path':freeze['hdf5'], 'sha256':freeze['hdf5_sha256']} != manifest['dataset']):
        raise ValueError('freeze coordinate/dataset mismatch')
    return {name: read_json(record['path']) for name, record in manifest['artifacts'].items()}


def validate_roles(plan):
    ids, cycles = plan['row_ids'], plan['cycles']
    if plan.get('schema') != LOOP_SCHEMA or type(cycles) is not int or cycles < 2:
        raise ValueError('unsupported historical loop plan')
    if set(ids) != {'fit', 'left', 'right', 'calibration', 'admission', 'reporting'}:
        raise ValueError('complete registered role IDs required')
    groups = [ids[name] for name in ('fit', 'left', 'right', 'reporting')]
    for name in ('calibration', 'admission'):
        if len(ids[name]) != cycles:
            raise ValueError('fresh cycle role shards required')
        groups.extend(ids[name])
    if any(not group or any(not isinstance(i,str) or not i for i in group) for group in groups):
        raise ValueError('nonempty opaque role identities required')
    flat = [i for group in groups for i in group]
    if len(flat) != len(set(flat)):
        raise ValueError('registered roles overlap')


def restore_law(snapshot, fit, ids):
    """Refit for diagnosis, then require the complete historical snapshot to match."""
    if 'children' in snapshot:
        law = Law(children=[restore_law(c, fit, ids) for c in snapshot['children']], weights=snapshot['weights'])
    else:
        law = Law(snapshot['rows'], fit, ids)
    # Checking only identity ignores tampered redundant posterior/model/fit metadata.
    if digest(law.snapshot()) != digest(snapshot):
        raise ValueError('historical fitted-law snapshot mismatch')
    return law


def _metadata(artifacts, target):
    plan = artifacts['PLAN.json']
    validate_roles(plan)
    arm, cycle = target['arm'], target['cycle']
    if cycle >= plan['cycles'] or arm not in plan['arms']:
        raise ValueError('target outside historical plan')
    prefix = f'{arm}/cycle_{cycle:02d}/'
    context_record = artifacts[prefix + 'CONTEXT_FROZEN.json']
    context, catalog = context_record['context'], context_record['catalog']
    execution = artifacts[prefix + 'EXECUTION_FROZEN.json']
    calibration = artifacts[prefix + 'CALIBRATION_FROZEN.json']
    row_ids = plan['row_ids']
    if (context.get('identity') != digest({k:v for k,v in context.items() if k != 'identity'})
            or catalog.get('identity') != digest({k:v for k,v in catalog.items() if k != 'identity'})
            or context['fit_row_ids'] != row_ids['fit'] or catalog['cycle'] != cycle):
        raise ValueError('context/catalog identity or role mismatch')
    design = ExpansionDesign(**calibration['design'])
    training = [*row_ids['fit'], *row_ids['left'], *row_ids['right']]
    for previous in range(cycle):
        training.extend(row_ids['calibration'][previous]); training.extend(row_ids['admission'][previous])
    expected = ExpansionDesign(tuple(training), tuple(row_ids['calibration'][cycle]),
        tuple(row_ids['admission'][cycle]), tuple(row_ids['reporting']),
        (0,)*len(row_ids['admission'][cycle]), (0,), tested_mixture_count=len(plan['arms'])*plan['cycles'])
    mixture = FrozenPredictiveMixture(**calibration['mixture'])
    if (design.identity != expected.identity or mixture.design_identity != design.identity
            or calibration['mixture_identity'] != mixture.identity
            or list(mixture.component_ids) != execution['component_identities']
            or list(mixture.component_ids) != artifacts[f'CYCLE_{cycle:02d}_GENERATIONS_FROZEN.json'][arm]):
        raise ValueError('calibration role/design/component identity mismatch')
    snapshot = (plan['initial_bank'] if cycle == 0 else
        artifacts[f'{arm}/cycle_{cycle-1:02d}/DEPLOYED_BANK.json']['law'])
    if any(value != snapshot['identity'] for value in (
            context_record['base_identity'], context['bank_identity'], catalog['bank_identity'], mixture.component_ids[0])):
        raise ValueError('feedback base identity mismatch')
    primaries = [e for e in execution['events'] if e['slot_role'] == 'primary']
    if len(primaries) > 1:
        raise ValueError('multiple primary execution events')
    event = primaries[0] if primaries else None
    candidate = event['candidate'] if event and event['status'] == 'scored' else None
    if candidate is not None and (not event['eligible_for_bank']
            or candidate['plan_id'] != event['plan_id'] or candidate['cycle'] != cycle
            or candidate['bank_identity'] != snapshot['identity']
            or candidate['catalog_identity'] != catalog['identity']
            or candidate['context_identity'] != digest(context)):
        raise ValueError('candidate metadata identity mismatch')
    return context, snapshot, candidate, mixture


def _location(law, x):
    atoms = law.atoms(x)
    weights = np.exp([a[3] for a in atoms])
    weights /= weights.sum()
    return np.column_stack([a[0] for a in atoms]) @ weights


def run_diagnostic(manifest_path, output_root, *, read_rows):
    """read_rows(role, ids) may open only fit or calibration, in exact ID order."""
    manifest = read_json(manifest_path)
    artifacts = verify_manifest(manifest)
    # Reject all source/metadata/role problems before invoking any array reader.
    prepared = [(target, _metadata(artifacts,target)) for target in manifest['targets']]
    root = Path(output_root); root.mkdir(parents=True, exist_ok=False)
    _publish(root / 'MANIFEST.json',manifest)
    fit_ids = tuple(artifacts['PLAN.json']['row_ids']['fit'])
    try:
        fit = read_rows('fit',fit_ids)
        if fit.role is not DataRole.DEVELOPMENT or len(fit.X) != len(fit_ids):
            raise ValueError('fitting source role/count mismatch')
    except Exception as error:
        failure={'schema':SCHEMA,'manifest_identity':manifest['identity'],
            'stage':'fitting_read','error_type':type(error).__name__,'error':str(error),
            'count':len(prepared),'verified':0,'provider_calls':0,
            'reporting_opened':False,'admission_opened':False,'test_ood_opened':False,
            'rows':[{**t,'status':'failed','error_type':type(error).__name__,'error':str(error)} for t,_ in prepared]}
        _publish(root / 'FAILURE.json',failure)
        _publish(root / 'DIAGNOSTIC.json',failure)
        return failure
    results = []
    for target, (context,snapshot,candidate,mixture) in prepared:
        row = {**target, 'status':'failed'}
        try:
            if context['fit_identity'] != fit.fingerprint:
                raise ValueError('historical fitting fingerprint mismatch')
            base = restore_law(snapshot,fit,fit_ids)
            laws = [base] + ([Law([candidate],fit,fit_ids)] if candidate is not None else [])
            if tuple(l.identity for l in laws) != mixture.component_ids:
                raise ValueError('reconstructed component identities differ')
            ids = tuple(artifacts['PLAN.json']['row_ids']['calibration'][target['cycle']])
            calibration = read_rows('calibration',ids)
            if (calibration.role is not DataRole.VALIDATION or len(calibration.X) != len(ids)
                    or calibration.X.shape[1] != fit.X.shape[1]
                    or fit.row_fingerprints & calibration.row_fingerprints):
                raise ValueError('calibration source role/count mismatch or overlap')
            densities = np.column_stack([law.logpdf(calibration) for law in laws])
            if digest(densities.tolist()) != mixture.calibration_digest:
                raise ValueError('calibration density hash mismatch')
            row.update(status='verified',component_ids=list(mixture.component_ids),
                calibration_digest=mixture.calibration_digest, candidate_present=candidate is not None)
            if candidate is not None:
                design = design_matrix(fit.X,compile_fixed_formula_support(candidate['expression'],fit.X.shape[1]))
                row.update(candidate_weight=mixture.weights[1],
                    calibration=calibration_diagnostics(densities[:,0],densities[:,1],mixture.weights[1]),
                    fitting_design=design_geometry(design),
                    fitting_prediction_similarity=prediction_similarity(
                        np.column_stack([a[0] for a in base.atoms(fit.X)]), _location(laws[1],fit.X)))
        except Exception as error:
            row.update(status='failed',error_type=type(error).__name__,error=str(error))
        results.append(row)
        _publish(root / f"{target['arm']}_cycle_{target['cycle']:02d}.json",row)
    summary = {'schema':SCHEMA,'manifest_identity':manifest['identity'],
        'provider_calls':0, 'reporting_opened':False,'admission_opened':False,'test_ood_opened':False,
        'inner_parameters_optimized':False,'historical_results_changed':False,
        'automatic_rejection_authorized':False, 'count':len(results),
        'verified':sum(r['status']=='verified' for r in results),'rows':results,
        'claim_boundary':'Historical calibration reconstruction and finite-sample diagnostics only; no efficacy, symbolic-equivalence or new admission claim.'}
    _publish(root / 'DIAGNOSTIC.json',summary)
    return summary


def hdf5_reader(manifest):
    """Construct a train-only reader; no dataset access occurs on import/prepare."""
    import h5py
    from scripts.run_gap_candidate_marginal_value import DATASET_GROUPS, three_arm_role_indices
    coordinate = manifest['coordinate']
    if any(Path(str(coordinate[k])).name != str(coordinate[k]) for k in ('family','task')):
        raise ValueError('coordinate path traversal')
    # Byte hashing verifies the registered file; it does not parse/open held-out arrays.
    if sha256_file(manifest['dataset']['path']) != manifest['dataset']['sha256']:
        raise ValueError('dataset hash mismatch')
    plan = read_json(manifest['artifacts']['PLAN.json']['path'])
    validate_roles(plan)
    key = f"{DATASET_GROUPS[coordinate['family']]}/{coordinate['task']}/train"
    allowed = {'fit':tuple(plan['row_ids']['fit']),
        'calibration':{tuple(plan['row_ids']['calibration'][t['cycle']]) for t in manifest['targets']}}
    def reader(role,ids):
        ids = tuple(ids)
        if role not in allowed or (ids != allowed[role] if role == 'fit' else ids not in allowed[role]):
            raise ValueError('unregistered diagnostic array read')
        with h5py.File(manifest['dataset']['path'],'r') as handle:
            ds = handle[key]
            registered = three_arm_role_indices(len(ds),task_name=coordinate['task'],seed=coordinate['seed'])
            stringify = lambda values: [str(int(v)) for v in values]
            validation = registered['discovery_validation']; half = len(validation)//2
            expected = {'fit':stringify(registered['discovery_development']),
                'left':stringify(validation[:half]),'right':stringify(validation[half:]),
                'reporting':stringify(registered['reporting'])}
            for name,key_role in (('calibration','gap_audit'),('admission','gap_admission')):
                expected[name] = [stringify(a) for a in np.array_split(registered[key_role],plan['cycles'])]
            if expected != plan['row_ids']:
                raise ValueError('historical role IDs disagree with registered splitter')
            indices = [int(i) for i in ids]
            values = np.asarray(ds[sorted(indices),:],dtype=float)[np.argsort(np.argsort(indices))]
        return RoleDataset(DataRole.DEVELOPMENT if role == 'fit' else DataRole.VALIDATION,
            values[:,1:],values[:,0])
    return reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',type=Path)
    parser.add_argument('--source-root',type=Path)
    parser.add_argument('--source-freeze',type=Path)
    parser.add_argument('--coordinate-index',type=int)
    parser.add_argument('--arm',action='append',choices=FEEDBACK_ARMS)
    parser.add_argument('--cycle',action='append',type=int)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--output-root',type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.source_root is None or args.source_freeze is None or args.coordinate_index is None:
            parser.error('prepare requires source-root, source-freeze and coordinate-index')
        prepare_manifest(args.source_root,args.prepare,source_freeze=args.source_freeze,
            coordinate_index=args.coordinate_index,arms=args.arm or FEEDBACK_ARMS,cycles=args.cycle or (1,))
        return 0
    if args.manifest is None or args.output_root is None:
        parser.error('execution requires manifest and a fresh output-root')
    manifest = read_json(args.manifest)
    artifacts = verify_manifest(manifest)
    for target in manifest['targets']:
        _metadata(artifacts,target)
    result = run_diagnostic(args.manifest,args.output_root,read_rows=hdf5_reader(manifest))
    return int(result['verified'] != result['count'])


if __name__ == '__main__':
    raise SystemExit(main())
