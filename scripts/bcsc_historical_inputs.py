"""Adapt the registered historical R2 roles to BCSC without a new data split."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery import bcsc_semantic_completion as bcsc
from hypothesis_mvp.discovery import r2_structural_analysis as r2
from hypothesis_mvp.discovery.region_site_attribution import digest as law_digest
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.audit_r2_residual_offset import prediction_parts
from scripts.fitted_formula_export import export_component
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_r2_historical import ROLES, read
from scripts.run_r2_structural_analysis import file_hash
from scripts.s2_frozen_recovery import restore_law


def source_blocks(spec, root):
    source = spec['historical_source']
    path = (Path(root) / source['path']).resolve()
    if file_hash(path) != source['sha256']:
        raise ValueError('historical allocation changed')
    archive = read(path)
    if (archive.get('retrospective_development') is not True
            or archive.get('confirmation_access_authorized') is not False
            or archive.get('test_ood_access_authorized') is not False
            or archive.get('identity') != law_digest({k: v for k, v in archive.items() if k != 'identity'})):
        raise ValueError('historical development allocation required')
    blocks = archive['blocks']
    expected = [{'task': b['task'], 'seed': b['seed'], 'id': f"{b['task']}@{b['seed']}"}
                for b in blocks]
    if not blocks or spec['coordinates'] != expected or len({r['id'] for r in expected}) != len(blocks):
        raise ValueError('registered cohort or order differs from original allocation')
    return blocks


@dataclass
class HistoricalCoordinate:
    allocation: dict

    def __post_init__(self):
        # Validate row identities from metadata. No role response is read here.
        roles = self.allocation['data']
        seen = set()
        origin = roles['fit']
        task = self.allocation['task']
        truth = self.allocation['truth']
        if (truth['task'] != task.rsplit('/', 1)[-1]
                or truth['input_symbols'] != self.allocation['input_symbols']):
            raise ValueError('reference identity differs from coordinate')
        for key in dict.fromkeys([*ROLES.values(), *(k for k in ('formula_selection', 'reporting') if k in roles)]):
            entry = roles[key]
            indices = entry['indices']
            dataset = entry['dataset']
            ids = [f'{dataset}:{i}' for i in indices]
            if (not ('/' + dataset).endswith('/' + task + '/train')
                    or any(entry[k] != origin[k] for k in ('path', 'sha256', 'dataset'))
                    or any(type(i) is not int or i < 0 for i in indices)
                    or not ids or ids != entry['row_ids']):
                raise ValueError(f'invalid registered row mapping in {key}')
            if len(set(ids)) != len(ids) or seen.intersection(ids):
                raise ValueError(f'overlapping registered rows in {key}')
            seen.update(ids)

    @cached_property
    def law(self):
        path = self.allocation['bank_path']
        if file_hash(path) != self.allocation['bank_sha256']:
            raise ValueError('historical Bank snapshot changed')
        return restore_law(read(path)['law'])

    @cached_property
    def parent(self):
        support = tuple(compile_fixed_formula_support(
            self.allocation['parent']['expression'], len(self.allocation['input_symbols'])))
        matches = [model for terms, model in self.law.reference_components if tuple(terms) == support]
        if len(matches) != 1:
            raise ValueError('registered parent does not identify one frozen component')
        return support, matches[0]

    @cached_property
    def parent_expression(self):
        support, model = self.parent
        return export_component({'support': support, 'predictor': model.snapshot()},
                                n_features=len(self.allocation['input_symbols']))['expression']

    def load(self, role):
        if role not in ROLES:
            raise ValueError('unexpected BCSC data role')
        kind = DataRole.DEVELOPMENT if role == 'fit' else DataRole.VALIDATION
        ids, data = _load_role(self.allocation['data'][ROLES[role]], kind)
        if role == 'fit' and self.law.fit_identity != law_digest({'data': data.fingerprint, 'row_ids': ids}):
            raise ValueError('registered fitting rows differ from frozen Bank')
        mean, log_density = prediction_parts(self.law, data)
        terms, model = self.parent
        parent_prediction = model.location_scale(design_matrix(data.X, terms))[0]
        return r2.Block(data.X, data.y, mean, ids, role, self.law.identity, parent_prediction, log_density)


def historical_coordinates(spec, root):
    return {c['id']: HistoricalCoordinate(b)
            for c, b in zip(spec['coordinates'], source_blocks(spec, root), strict=True)}


def _verified_pools(spec, out, expected_commit_sha256):
    commit_bytes = (out / 'ALL_SELECTIONS_FROZEN.json').read_bytes()
    if sha256(commit_bytes).hexdigest() != expected_commit_sha256:
        raise ValueError('global commitment changed before reference access')
    commit = json.loads(commit_bytes)
    run = read(out / 'RUN_MANIFEST.json')
    if run['manifest'] != spec or commit['manifest_sha256'] != run['manifest_sha256']:
        raise ValueError('structure evaluation manifest mismatch')
    ids = [c['id'] for c in spec['coordinates']]
    if (commit['coordinate_ids'] != ids or len(commit['artifacts']) != len(ids)
            or len(commit['freeze_hashes']) != len(ids)):
        raise ValueError('incomplete structural cohort commitment')
    verified = []
    files = ('SELECTIONS_FROZEN.json', 'CANDIDATE_POOL.json', 'ATTEMPTED_CONSTRUCTIONS.json')
    for i, (coordinate_id, identity, stamp) in enumerate(zip(ids, commit['freeze_hashes'], commit['artifacts'], strict=True)):
        if (stamp['coordinate_id'] != coordinate_id or stamp['freeze_hash'] != identity
                or set(stamp['files']) != set(files)):
            raise ValueError('misaligned structural coordinate commitment')
        contents = []
        for name in files:
            payload = (out / f'coordinate_{i:04d}' / name).read_bytes()
            if sha256(payload).hexdigest() != stamp['files'][name]:
                raise ValueError('committed structure artifact changed: ' + name)
            record = json.loads(payload)
            if record['freeze_hash'] != identity:
                raise ValueError('inconsistent structural artifact freeze hash')
            contents.append(record)
        frozen, pool, attempts = contents
        if bcsc.candidate_pool(frozen) != pool['candidates'] or bcsc.attempted_constructions(frozen) != attempts['attempts']:
            raise ValueError('structure projections differ from frozen selection')
        verified.append((frozen, pool['candidates'], attempts['attempts']))
    return verified


def _counts(matches):
    return {'eligible': len(matches), 'hit': matches.count(True),
            'miss': matches.count(False), 'unresolved': matches.count(None)}


def _assess_arm(arm, entries, attempts, assess):
    from scripts.run_bcsc_matrix import FAILURES

    judged = []
    for entry in entries:
        stages = {k: assess(entry[k]) for k in ('raw_completed_expression', 'materialized_expression', 'fitted_expression')
                  if entry.get(k)}
        judged.append({'rank': entry['rank'], 'status': entry['status'], 'stages': stages})
    by_rank = {r['rank']: r for r in judged if r['status'] == 'scored'}
    hits = [r['stages']['fitted_expression']['topology_match'] for r in by_rank.values()]
    incomplete = arm['status'] in FAILURES
    # A failed or degraded backend has no observation under the registered full treatment.
    observed_hit = True if True in hits else (None if None in hits else False)
    winners = {}
    for path, rank in arm['winners'].items():
        winners[path] = (None if incomplete else False if rank is None
                         else by_rank[rank]['stages']['fitted_expression']['topology_match'])
    stage_counts = {
        stage: _counts([r['stages'][stage]['topology_match'] for r in judged if stage in r['stages']])
        for stage in ('raw_completed_expression', 'materialized_expression', 'fitted_expression')}
    # R2's augmented hints have no comparable x-only pre-promotion pool.
    raw_attempts = None if attempts is None else [
        {**r, 'topology_match': assess(r['raw_completed_expression'])['topology_match']} for r in attempts]
    return {'candidates': judged, 'attempted_constructions': raw_attempts,
            'attempted_construction_counts': None if raw_attempts is None else _counts([r['topology_match'] for r in raw_attempts]),
            'stage_counts': stage_counts, 'scored_pool_counts': _counts(hits),
            'observed_scored_pool_hit': observed_hit, 'scored_pool_topology_hit': None if incomplete else observed_hit,
            'winner_topology_hit': winners, 'search_status': arm['status']}


def _comparisons(results, spec):
    from scripts.run_bcsc_matrix import registered_comparisons
    from scripts.run_formula_discovery_evaluation_matrix import aggregate

    out = {}
    for hi, lo in registered_comparisons(spec):
        rows, pairs = [], []
        for coord in results:
            pair = {a: coord['arms'][a]['scored_pool_topology_hit'] for a in (hi, lo)}
            pairs.append({'task': coord['task'], 'seed': coord['seed'], **pair})
            for arm, hit in pair.items():
                rows.append({'task': coord['task'], 'arm': arm, 'result': {'primary_endpoint': hit}})
        measure = aggregate({'arms': [hi, lo], 'primary_compare': [hi, lo],
                             'bootstrap_seed': 4401, 'bootstrap_resamples': 10000}, rows)
        measure['pairs'] = pairs
        out[f'{hi}_minus_{lo}/structural/scored_pool_topology_hit'] = measure
    return out


def assess_frozen_structure(spec, root, out, *, expected_commit_sha256):
    """Verify the entire cohort before the first historical reference is read."""
    from scripts.formula_discovery_evaluator import assess_symbolic
    from scripts.run_formula_discovery_evaluation_matrix import read_truth

    if spec.get('structural_evaluation') != 'postfreeze_topology_v1':
        raise ValueError('post-freeze historical reference evaluation not registered')
    blocks = source_blocks(spec, root)
    verified = _verified_pools(spec, Path(out), expected_commit_sha256)
    results = []
    for (frozen, pool, attempts), alloc in zip(verified, blocks, strict=True):
        truth = read_truth(alloc['truth'])
        if tuple(truth['input_symbols']) != tuple(alloc['input_symbols']):
            raise ValueError('reference input symbol order differs')
        cache = {}

        def assess(expression):
            if expression not in cache:
                cache[expression] = assess_symbolic(expression, truth['expression'],
                    tuple(truth['input_symbols']), parameter_bindings=truth.get('parameter_bindings'))
            return cache[expression]

        arms = {name: _assess_arm(frozen['arms'][name], entries, attempts.get(name), assess)
                for name, entries in pool.items()}
        results.append({'task': alloc['task'], 'seed': alloc['seed'], 'freeze_hash': frozen['freeze_hash'], 'arms': arms})
    return {'coordinates': results, 'comparisons': _comparisons(results, spec),
            'comparison': 'paired historical topology, scored candidate pool and both frozen winners',
            'exact_recovery_claimed': False, 'reference_role': 'historical post-freeze structure evaluation only'}
