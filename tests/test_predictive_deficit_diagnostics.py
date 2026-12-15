"""Synthetic mathematical/role checks, not efficacy experiments."""
import json

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import t

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.predictive_deficit_diagnostics import (
    DeficitConfig, build_deficit_context, mixture_score_signals,
)


def test_student_mixture_derivatives_match_full_density_finite_differences():
    y = np.array([-4., -.2, 1.2, 7.])
    atoms = [(np.full(4, -.5), np.full(4, .8), 3., np.log(.3)),
             (np.full(4, 2.), np.full(4, 2.5), 12., np.log(.7))]
    signal = mixture_score_signals(atoms, y)
    def density(location_shift=0., log_scale=0.):
        return logsumexp(np.column_stack([
            t.logpdf(y, df=df, loc=mu + location_shift, scale=s * np.exp(log_scale)) + w
            for mu, s, df, w in atoms]), axis=1)
    h = 1e-5
    np.testing.assert_allclose(signal['log_density'], density(), atol=2e-14)
    np.testing.assert_allclose(signal['location_score'], (density(h)-density(-h))/(2*h), rtol=2e-8, atol=2e-9)
    np.testing.assert_allclose(signal['log_scale_score'], (density(log_scale=h)-density(log_scale=-h))/(2*h), rtol=2e-8, atol=2e-9)
    np.testing.assert_allclose(signal['responsibilities'].sum(axis=1), 1., atol=1e-15)
    # A moment-matched Gaussian derivative differs substantially at this y.
    moment_mean = .3 * -.5 + .7 * 2.
    assert not np.allclose(signal['location_score'], y-moment_mean)


def test_zero_and_extreme_residuals_remain_finite_without_squaring_overflow():
    y = np.array([0., 1e200, -1e200])
    signal = mixture_score_signals([(np.zeros(3), np.ones(3), 4., 0.)], y)
    assert signal['location_score'][0] == 0
    assert signal['log_scale_score'][0] == -1
    np.testing.assert_allclose(signal['location_score'][1:], [5e-200, -5e-200], rtol=1e-12, atol=0)
    np.testing.assert_allclose(signal['log_scale_score'][1:], 4.)
    assert np.all(np.isfinite(signal['log_density']))


@pytest.mark.parametrize('atom', [
    (np.zeros(2), np.zeros(2), 4., 0.),
    (np.zeros(2), np.ones(2), 0., 0.),
    (np.zeros(2), np.ones(2), 4., np.log(.7)),
    (np.zeros(3), np.ones(3), 4., 0.),
    (np.zeros(2), np.ones(2), float('nan'), 0.),
])
def test_invalid_atom_contract_rejected(atom):
    with pytest.raises(ValueError):
        mixture_score_signals([atom], np.zeros(2))


class KnownLaw:
    """Explicit synthetic predictive distribution, unrelated to benchmark truth."""
    identity = 'synthetic-fixed-law'
    rows = [{'expression': 'x0+x1'}]
    children = None
    def __init__(self, scale=1.):
        self.scale = scale
    def _check_identity(self):
        pass
    def atoms(self, x):
        return [(np.zeros(len(x)), np.full(len(x), self.scale), 20., 0.)]


def fixture(response=lambda x: .4*x[:, 0]*x[:, 1], count=320):
    rng = np.random.default_rng(1729)
    xfit, xd = rng.uniform(-1, 1, (160, 2)), rng.uniform(-1, 1, (count, 2))
    fit = RoleDataset(DataRole.DEVELOPMENT, xfit, np.sin(xfit[:, 0]))
    diagnosis = RoleDataset(DataRole.VALIDATION, xd, response(xd))
    fit_ids = tuple(f'fit:{i}' for i in range(len(fit.X)))
    diagnosis_ids = tuple(f'diag:{i}' for i in range(len(diagnosis.X)))
    return fit, diagnosis, fit_ids, diagnosis_ids


def context(fixture_values, law=None, config=DeficitConfig()):
    fit, diagnosis, fit_ids, diagnosis_ids = fixture_values
    law = law or KnownLaw()
    law.fit_identity = digest({'data': fit.fingerprint, 'row_ids': fit_ids})
    return build_deficit_context(law, diagnosis, diagnosis_ids,
        fit=fit, fit_ids=fit_ids, config=config)


def test_missing_interaction_probe_detects_signal_without_topology_or_admission_claim():
    result = context(fixture())
    interaction = next(r for r in result['probe_evidence'] if r['probe']=='x0*x1')
    assert interaction['direction_consistent']
    assert interaction['out_of_fold_relative_gain'] > .9
    assert interaction['advisory_location_signal']
    assert result['classification'] in ('mixed_location_and_scale_signal', 'location_pattern_signal')
    assert result['structural_deficiency_proven'] is False
    assert result['hard_generation_gate'] is False
    assert 'targets' not in result and 'training_examples' not in result
    json.dumps(result, allow_nan=False)


def test_scale_only_mismatch_is_not_called_missing_structure():
    result = context(fixture(lambda x: np.zeros(len(x))), KnownLaw(scale=4.))
    assert result['classification'] == 'scale_mismatch_signal'
    assert result['global_evidence']['log_scale_direction'] == 'decrease'
    assert not any(p['advisory_location_signal'] for p in result['probe_evidence'])


def test_existing_span_location_error_is_explained_by_nuisance_probe():
    result = context(fixture(lambda x: .04*x[:, 0]))
    assert result['nuisance_projection']['out_of_fold_relative_gain'] > .99
    assert not any(p['advisory_location_signal'] for p in result['probe_evidence'])


def test_saturated_and_short_diagnostic_folds_are_explicitly_unresolved():
    result = context(fixture(count=12))
    assert result['classification'] == 'unresolved'
    assert result['unresolved_reason'] == 'insufficient_diagnostic_half_rows'
    law = KnownLaw()
    law.rows = [{'expression': '+'.join(f'x{j}**{i}' for j in (0, 1) for i in range(1, 5))}]
    result = context(fixture(count=16), law)
    assert result['classification'] == 'unresolved'
    assert result['unresolved_reason'] == 'nuisance_projection_saturates_diagnostic_fold'


def test_role_and_row_identity_overlap_are_rejected_before_diagnostics():
    fit, diagnosis, fit_ids, ids = fixture()
    with pytest.raises(ValueError, match='roles'):
        build_deficit_context(KnownLaw(), fit, fit_ids, fit=fit, fit_ids=fit_ids)
    for bad in (ids[:-1], (ids[0],)*len(ids), (fit_ids[0],)+ids[1:]):
        with pytest.raises(ValueError):
            build_deficit_context(KnownLaw(), diagnosis, bad, fit=fit, fit_ids=fit_ids)
    same_rows = RoleDataset(DataRole.VALIDATION, fit.X, fit.y)
    with pytest.raises(ValueError, match='overlap'):
        build_deficit_context(KnownLaw(), same_rows, tuple(f'd:{i}' for i in range(len(fit.X))), fit=fit, fit_ids=fit_ids)


def test_id_hashed_splits_preserve_probe_evidence_under_input_row_permutation():
    fit, diagnosis, fit_ids, ids = fixture()
    initial = context((fit, diagnosis, fit_ids, ids))
    order = np.arange(len(ids))[::-1]
    reverse = RoleDataset(DataRole.VALIDATION, diagnosis.X[order], diagnosis.y[order])
    result = context((fit, reverse, fit_ids, tuple(ids[i] for i in order)))
    assert initial['classification'] == result['classification']
    assert initial['probe_evidence'] == result['probe_evidence']


def test_probe_and_payload_budgets_are_fixed_and_identity_bound():
    config = DeficitConfig(max_probe_count=2, max_reported_probes=1, max_region_axes=1)
    result = context(fixture(), config=config)
    assert len(result['probe_evidence']) == 1
    assert len(result['regions']) == 2
    assert result['probe_language']['truncated_by_fixed_budget']
    assert result['config_identity'] != context(fixture())['config_identity']
    for kwargs in ({'split_seed': -1}, {'min_relative_improvement': 0}, {'max_probe_count': True}):
        with pytest.raises(ValueError):
            DeficitConfig(**kwargs)


def test_bank_fit_identity_cannot_cover_other_or_diagnostic_responses():
    fit, diagnosis, fit_ids, ids = fixture()
    law = KnownLaw()
    law.fit_identity = digest({'data': diagnosis.fingerprint, 'row_ids': ids})
    with pytest.raises(ValueError, match='declared fitting role'):
        build_deficit_context(law, diagnosis, ids, fit=fit, fit_ids=fit_ids)


def test_actual_reference_bank_mixture_atoms_compose_with_deficit_context():
    from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND
    fit, diagnosis, fit_ids, ids = fixture()
    a = Law([{'expression': 'x0+x1'}], fit, fit_ids, backend=REFERENCE_BACKEND)
    b = Law([{'expression': 'x0**2+x1'}], fit, fit_ids, backend=REFERENCE_BACKEND)
    bank = Law(children=[a, b], weights=[.4, .6])
    result = build_deficit_context(bank, diagnosis, ids, fit=fit, fit_ids=fit_ids)
    assert result['bank_identity'] == bank.identity
    assert result['diagnostic_data_identity'] == diagnosis.fingerprint
    np.testing.assert_allclose(mixture_score_signals(bank.atoms(diagnosis.X), diagnosis.y)['log_density'], bank.logpdf(diagnosis), rtol=1e-12)
