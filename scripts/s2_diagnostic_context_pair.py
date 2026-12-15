"""Matched historical Local-region and current Bank-deficit prompt contexts."""
from copy import deepcopy

import numpy as np

from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.deficit_repair_protocol import build_repair_context
from scripts.predictive_deficit_diagnostics import DeficitConfig, build_deficit_context, diagnostic_halves
from scripts.structured_feedback_loop import local_context


def _context(fitting, summary):
    common = {key:deepcopy(value) for key, value in fitting.items() if key != 'identity'}
    payload = {**common, 'diagnostic_targets':deepcopy(summary)}
    return {**payload, 'identity':digest(payload)}


def build_context_pair(bank, fit, fit_ids, diagnosis, diagnosis_ids, *, config=DeficitConfig()):
    """Keep the common prompt fields identical, including fit-only examples."""
    diagnostic = build_deficit_context(bank, diagnosis, diagnosis_ids,
                                       fit=fit, fit_ids=fit_ids, config=config)
    fitting = local_context(bank, fit, fit_ids, blind=True)
    bank_summary = build_repair_context(fitting, diagnostic)['diagnostic_targets']
    local_regions = local_context(bank, diagnosis, diagnosis_ids)['regions']
    return {'local': _context(fitting, {'regions': local_regions}), 'bank': _context(fitting, bank_summary)}


def build_multiview_pair(bank, fit, fit_ids, diagnosis, diagnosis_ids, *, config=DeficitConfig()):
    """Bind the R1 brief to the same fitted Bank, role checks and examples as its control."""
    from scripts.s2_multiview_evidence import build_evidence

    diagnostic = build_deficit_context(bank, diagnosis, diagnosis_ids, fit=fit, fit_ids=fit_ids,
                                       config=config, include_competition=True, include_evaluated_probes=True)
    fitting = local_context(bank, fit, fit_ids, blind=True)
    # Retain the historical Bank payload, including its diagnostic identity.
    base = {k:v for k,v in diagnostic.items()
            if k not in ('identity', 'probe_competition', 'evaluated_probe_evidence')}
    baseline = build_repair_context(fitting, {**base, 'identity':digest(base)})['diagnostic_targets']

    atoms = bank.atoms(diagnosis.X)
    weights = np.exp([atom[3] for atom in atoms])
    locations = np.column_stack([atom[0] for atom in atoms])
    folds = np.empty(len(diagnosis_ids), dtype=int)
    train_first, test_first = diagnostic_halves(diagnosis_ids, config.split_seed)
    folds[test_first], folds[train_first] = 0, 1

    examples = fitting['training_examples']
    example_x = np.asarray([row['x'] for row in examples])
    example_atoms = bank.atoms(example_x)
    if not np.array_equal(weights, np.exp([atom[3] for atom in example_atoms])):
        raise ValueError('frozen Bank component masses changed across data roles')
    example_locations = np.column_stack([atom[0] for atom in example_atoms]) @ weights
    report, brief = build_evidence(
        X=diagnosis.X, y=diagnosis.y, component_locations=locations, weights=weights,
        row_ids=diagnosis_ids, fold_ids=folds, bank_identity=bank.identity,
        diagnosis_identity=diagnosis.fingerprint, fit_identity=fit.fingerprint, diagnostic=diagnostic,
        fit_examples=[{**row, 'bank_location':float(mu)} for row,mu in zip(examples, example_locations, strict=True)],
    )
    return {'bank':_context(fitting, baseline), 'r1':_context(fitting, {**baseline, 'r1_multiview':brief})}, report
