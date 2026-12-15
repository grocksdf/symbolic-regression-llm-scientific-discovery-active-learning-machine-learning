"""Check what actually crosses the fit/diagnosis boundary in the paired generator."""
from copy import deepcopy

import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from scripts.s2_diagnostic_context_pair import build_context_pair, build_multiview_pair
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND


def _snapshot():
    x = np.linspace(-2, 3, 96)
    X = np.column_stack((x, np.cos(11 * x)))
    other_X = X + .005
    fit = RoleDataset(DataRole.DEVELOPMENT, X, np.cos(x) + X[:, 0] * X[:, 1])
    diagnosis = RoleDataset(DataRole.VALIDATION, other_X, 83 + other_X[:, 0] * other_X[:, 1])
    fit_ids = tuple(f'f-{i}' for i in range(len(x)))
    diag_ids = tuple(f'd-{i}' for i in range(len(x)))
    bank = Law([{'source':'engine:a', 'expression':'x0'}, {'source':'engine:b', 'expression':'x1'}],
               fit, fit_ids, backend=REFERENCE_BACKEND)
    return bank, fit, fit_ids, diagnosis, diag_ids


def test_same_control_and_example_alignment_without_diagnosis_row_disclosure():
    bank, fit, fit_ids, diagnosis, diag_ids = _snapshot()
    historical = build_context_pair(bank, fit, fit_ids, diagnosis, diag_ids)['bank']
    contexts, report = build_multiview_pair(bank, fit, fit_ids, diagnosis, diag_ids)
    assert contexts['bank'] == historical
    treatment = deepcopy(contexts['r1'])
    brief = treatment['diagnostic_targets'].pop('r1_multiview')
    assert brief['report_identity'] == report['identity']
    assert treatment.pop('identity') != historical['identity']
    assert treatment == {k:v for k,v in historical.items() if k != 'identity'}
    public = historical['training_examples']
    examples = brief['views']['V1']['in_sample_fit_x_y_location_residual']
    for (x, y, mu, r), j in zip(examples, [0, len(public)//2, len(public)-1], strict=True):
        original = public[j]
        np.testing.assert_allclose(x, original['x'], rtol=.00051)
        atoms = bank.atoms(np.array([original['x']]))
        wanted = sum(float(a[0][0])*np.exp(a[3]) for a in atoms)
        np.testing.assert_allclose([y, mu, r], [original['y'], wanted, original['y']-wanted], rtol=.00051)
    assert report['n'] == len(diagnosis.X)
    assert set(diag_ids).isdisjoint(_string_leaves(brief))
    assert set(diagnosis.y.tolist()).isdisjoint(_number_leaves(brief))


def _leaves(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)
    else:
        yield obj


def _string_leaves(obj):
    return {v for v in _leaves(obj) if isinstance(v, str)}


def _number_leaves(obj):
    return {v for v in _leaves(obj) if type(v) in (int, float)}


def test_wrong_role_overlapping_or_stale_bank_inputs_rejected_before_building_evidence():
    bank, fit, fit_ids, diagnosis, diag_ids = _snapshot()
    with pytest.raises(ValueError, match='validation roles required'):
        build_multiview_pair(bank, fit, fit_ids,
                             RoleDataset(DataRole.DEVELOPMENT, diagnosis.X, diagnosis.y), diag_ids)
    with pytest.raises(ValueError, match='overlap'):
        build_multiview_pair(bank, fit, fit_ids, diagnosis, fit_ids)
    with pytest.raises(ValueError, match='fitted on the declared'):
        build_multiview_pair(bank, fit, fit_ids[::-1], diagnosis, diag_ids)
