"""Run R2 on the historical S2 development split, without provider access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.r2_structural_analysis import (
    Block, Config, bank_mean_expression, digest, evaluate, evaluate_frozen,
    evidence_report, run_search, validate_freeze,
)
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts import structured_edit_protocol as edits, structured_prompt_codec as codec
from scripts.fitted_formula_export import export_component
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_formula_discovery_evaluation_matrix import read_truth
from scripts.run_r2_structural_analysis import file_hash, make_e2e, write
from scripts.s2_frozen_recovery import restore_law


ARMS = ('legacy_parent', 'grammar_parent', 'grammar_bank', 'e2e_direct',
        'e2e_parent', 'e2e_bank', 'e2e_residual', 'grammar_integer', 'grammar_fractional', 'grammar_mixed')
CONTRASTS = (('grammar_bank','grammar_parent'), ('e2e_parent','e2e_direct'),
             ('e2e_bank','e2e_parent'), ('e2e_residual','e2e_bank'),
             ('grammar_mixed','grammar_integer'), ('grammar_mixed','grammar_fractional'))
CHECKPOINT = '169569a0648ae1a4f1ac2bbb376fa5ebb70ebce4bfcf23d6666323596990ff91'
ROLES = {'fit':'fit', 'calibration':'left', 'selection':'right', 'diagnosis':'diagnosis'}
CONFIG = Config(proposal_cap=10, top_k=2, family_policy='integer')


def read(path):
    return json.loads(Path(path).read_bytes())


def s2_preview(frozen, parent):
    validate_freeze(frozen)
    # Fixed projection: one selected x-only candidate and, when available,
    # one augmented hint per arm. Full traces stay in S2_EVIDENCE.json.
    arms = {}
    for name, arm in frozen['arms'].items():
        keep = {arm['winner_rank'], arm['analysis_hint_rank']} - {None}
        keys = ('rank','status','raw_expression','fitted_expression','analysis_only_selection_mse',
                'selection_mse','selection_bank_logscore_gain')
        arms[name] = {
            'mode':arm['mode'], 'status':arm['status'], 'ambiguity':arm['ambiguity'],
            'winner_rank':arm['winner_rank'], 'analysis_hint_rank':arm['analysis_hint_rank'],
            'near_tie_ranks':arm['near_tie_ranks'], 'scored':arm['scored_candidate_count'],
            'offered':arm['raw_count'],
            'hints':[{key:r[key] for key in keys if key in r}
                     for r in arm['records'] if r['rank'] in keep],
        }
    evidence = {'freeze_hash':frozen['freeze_hash'], 'bank_id':frozen['bank_id'], 'arms':arms,
                'extra_feature':f"x{frozen['n_features']}: parent or Bank prediction as indicated by mode",
                'interpretation':'Development hypotheses only. Augmented expressions are hints; use verified x-only formulas for execution.'}
    width = frozen['n_features']
    catalog = edits.build_catalog([{'expression':parent}], width, frozen['bank_id'], 0)
    context = {'r2_evidence':evidence, 'r2_evidence_sha256':digest(evidence)}
    system, payload = edits.proposal_request(catalog, context)
    wire, _ = codec.encode(payload)
    messages = [{'role':'system','content':system},
                {'role':'user','content':json.dumps(wire, ensure_ascii=False, sort_keys=True,
                                                    separators=(',', ':'), allow_nan=False)}]
    decoded = json.loads(messages[1]['content'])['context']
    if decoded['r2_evidence'] != evidence or decoded['r2_evidence_sha256'] != digest(decoded['r2_evidence']):
        raise ValueError('incomplete prepared S2 evidence')
    return {'messages':messages, 'budget':codec.budget(system, wire), 'evidence_sha256':digest(evidence),
            'projection':'one frozen x-only winner and one frozen augmented hint per arm', 'provider_sent':False}


def prepare_coordinate(index, spec, output, e2e, *, arms=ARMS):
    folder = output/f'coordinate_{index:04d}'
    folder.mkdir()
    bank_path = Path(spec['bank_path'])
    if file_hash(bank_path) != spec['bank_sha256']:
        raise ValueError('frozen Bank file differs')
    law = restore_law(read(bank_path)['law'])
    width = len(spec['input_symbols'])
    parent = spec['parent']['expression']
    parent_support = tuple(compile_fixed_formula_support(parent, width))
    components = {tuple(s):m for s,m in law.reference_components}
    parent_model = components[parent_support]
    expressions = [
        export_component({'support':s,'predictor':m.snapshot()}, n_features=width)['expression']
        for s,m in law.reference_components
    ]
    parent_expr = export_component({'support':parent_support,'predictor':parent_model.snapshot()},
                                   n_features=width)['expression']
    weights = np.full(len(expressions), 1/len(expressions))
    try:
        bank_expr = bank_mean_expression(expressions, weights, width)
        unavailable = None
    except (ValueError, SyntaxError) as error:
        bank_expr, unavailable = None, str(error)

    def load(role):
        ids, data = _load_role(spec['data'][ROLES[role]], DataRole.DEVELOPMENT if role=='fit' else DataRole.VALIDATION)
        if role=='fit' and law.fit_identity != digest({'data':data.fingerprint,'row_ids':ids}):
            raise ValueError('Bank fit identity differs from frozen development rows')
        atoms = law.atoms(data.X)
        means = np.column_stack([atom[0] for atom in atoms])
        mass = np.exp([atom[3] for atom in atoms])
        if not np.allclose(weights, mass):
            raise ValueError('unexpected frozen Bank masses')
        parent_pred = parent_model.location_scale(design_matrix(data.X, parent_support))[0]
        return Block(data.X, data.y, means @ mass, ids, role, law.identity, parent_pred, law.logpdf(data))

    dev = tuple(load(role) for role in ('fit','calibration','selection'))
    if bank_expr is not None:
        if not all(np.allclose(evaluate(bank_expr, b.X), b.bank, rtol=1e-7, atol=1e-9) for b in dev):
            raise ValueError('exported Bank mean diverges')
    frozen = run_search(*dev, config=Config(**{**asdict(CONFIG),'seed':spec['seed']}),
                        arms=arms, parent_expr=parent_expr, bank_expr=bank_expr, e2e=e2e)
    write(folder/'SELECTIONS_FROZEN.json',frozen)
    write(folder/'S2_EVIDENCE.json',evidence_report(frozen))
    write(folder/'S2_REQUEST_PREVIEW.json',s2_preview(frozen,parent))
    write(folder/'BANK_PROVENANCE.json',{'identity':law.identity,'fit_identity':law.fit_identity,
        'parent_model_identity':parent_model.identity,'mean_export_limitation':unavailable})
    return folder, dev, load


def topology(frozen, truth):
    out = {}
    for name, arm in frozen['arms'].items():
        rows = []
        for row in arm['records']:
            expr = row.get('materialized_expression')
            if expr is None:
                continue
            outcome = assess_symbolic(expr, truth['expression'], tuple(truth['input_symbols']),
                                      parameter_bindings=truth.get('parameter_bindings'))
            rows.append({'rank':row['rank'], 'status':row['status'],
                         'selected':row['rank']==arm['winner_rank'], 'topology_match':outcome.get('topology_match')})
        out[name] = rows
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--e2e-python', type=Path, required=True)
    parser.add_argument('--external-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    source = read(args.source)
    if (source['confirmation_access_authorized'] or source['test_ood_access_authorized']
            or source['retrospective_development'] is not True or len(source['blocks']) != 8):
        raise ValueError('expected eight historical S2 development coordinates')
    if not 1 <= args.workers <= 4:
        raise ValueError('expected one to four local workers')
    external = args.external_root.resolve()
    settings = {'python':str(args.e2e_python.resolve()),'weights':str(external/'model1.pt'),
                'upstream_root':str(external/'symbolicregression-src'),'sympytorch_root':str(external/'sympytorch-src'),
                'trusted_checkpoint':True,'sha256':CHECKPOINT}
    if not all(Path(settings[k]).exists() for k in ('python','weights','upstream_root','sympytorch_root')):
        raise FileNotFoundError('missing frozen local E2E dependency')
    if file_hash(settings['weights']) != CHECKPOINT:
        raise ValueError('checkpoint differs')
    args.output.mkdir(exist_ok=False)
    write(args.output/'DESIGN.json',{'source_sha256':file_hash(args.source),'roles':ROLES,'arms':ARMS,
        'config':asdict(CONFIG),'comparisons':CONTRASTS,'settings':settings,
        'selection':'calibrate alpha on left; select on right; report on historical diagnosis after all freezes',
        'references':'after all selections freeze only','reporting_accessed':False,'llm_calls':0})
    start = monotonic()
    e2e = make_e2e(settings, external)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = list(pool.map(lambda pair:prepare_coordinate(*pair,args.output,e2e),enumerate(source['blocks'])))
    hashes = [file_hash(folder/'SELECTIONS_FROZEN.json') for folder,_,_ in pending]
    write(args.output/'ALL_SELECTIONS_FROZEN.json',hashes)
    rows = []
    for spec,(folder,dev,load),checksum in zip(source['blocks'],pending,hashes,strict=True):
        if file_hash(folder/'SELECTIONS_FROZEN.json') != checksum:
            raise ValueError('selection changed before diagnosis')
        frozen = read(folder/'SELECTIONS_FROZEN.json')
        diagnostic = evaluate_frozen(frozen,load('diagnosis'),development_blocks=dev)
        symbolic = topology(frozen,read_truth(spec['truth']))
        row = {'task':spec['task'],'seed':spec['seed'],'diagnosis':diagnostic,'topology':symbolic}
        write(folder/'DIAGNOSIS_AND_TOPOLOGY.json',row)
        rows.append(row)
    contrasts = {}
    for candidate, baseline in CONTRASTS:
        metrics = {}
        for metric in ('candidate_mse','fixed_bank_mixture_logscore_gain'):
            tasks = {}
            for row in rows:
                arms = row['diagnosis']['arms']
                a,b = arms[candidate].get(metric),arms[baseline].get(metric)
                if a is not None and b is not None:
                    tasks.setdefault(row['task'],[]).append(a-b)
            metrics[metric] = {'matched':sum(map(len,tasks.values())), 'task_means':{
                k:float(np.mean(v)) for k,v in tasks.items()},
                'task_equal_mean':float(np.mean([np.mean(v) for v in tasks.values()])) if tasks else None}
        contrasts[f'{candidate}_minus_{baseline}'] = metrics
    write(args.output/'RESULT.json',{'rows':rows,'contrasts':contrasts,
        'elapsed_seconds':monotonic()-start,'llm_calls':0,'reporting_accessed':False})


if __name__ == '__main__':
    main()
