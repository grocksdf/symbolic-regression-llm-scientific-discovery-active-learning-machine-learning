"""Advisory predictive-deficit probes, never an admission or topology test.

The derivatives perturb *all* mixture locations by the same additive amount
or multiply all component scales by exp(eta). They are not gradients of a
moment-matched Gaussian, individual ASTs, or posterior model probabilities.
Diagnostic rows may influence generation and must therefore be excluded from
independent admission/reporting by the caller. No held-out reader lives here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations

import numpy as np
from scipy.special import expit, gammaln, logsumexp

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support

SCHEMA = "advisory-mixture-score-deficit-diagnosis-v1"


@dataclass(frozen=True)
class DeficitConfig:
    """Frozen descriptive cutoffs; not statistical significance thresholds."""
    min_half_rows: int = 8
    max_probe_count: int = 32
    max_reported_probes: int = 4
    max_region_axes: int = 4
    min_relative_improvement: float = .05
    min_standardized_scale_score: float = .1
    split_seed: int = 0
    include_squares: bool = True
    include_interactions: bool = True

    def __post_init__(self):
        for name in ("min_half_rows", "max_probe_count", "max_reported_probes", "max_region_axes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError("positive finite diagnostic budgets required")
        if type(self.split_seed) is not int or self.split_seed < 0:
            raise ValueError("nonnegative fixed split seed required")
        for value in (self.min_relative_improvement, self.min_standardized_scale_score):
            if isinstance(value, bool) or not np.isfinite(value) or not 0 < value < 1:
                raise ValueError("descriptive relative thresholds must lie strictly between zero and one")
        if type(self.include_squares) is not bool or type(self.include_interactions) is not bool:
            raise ValueError("explicit boolean probe families required")


def mixture_score_signals(atoms, y):
    """Exact location/log-scale derivatives for normalized Student-t mixtures.

    atoms: sequence of (location[n], scale[n], positive scalar df, log_weight).
    Returns finite arrays, including n-by-k posterior responsibilities. Density
    calculations use log-domain squared residuals, avoiding overflow in z**2.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not len(y) or not np.all(np.isfinite(y)) or not atoms:
        raise ValueError("nonempty finite targets and predictive atoms required")
    densities, locations, scales, masses = [], [], [], []
    for atom in atoms:
        if len(atom) != 4:
            raise ValueError("four-field predictive atom required")
        mu, scale, nu, mass = atom
        mu, scale = np.asarray(mu, dtype=float), np.asarray(scale, dtype=float)
        if (mu.shape != y.shape or scale.shape != y.shape
                or not np.all(np.isfinite(mu)) or not np.all(np.isfinite(scale))
                or np.any(scale <= 0) or np.ndim(nu) or np.ndim(mass)
                or not np.isfinite(nu) or nu <= 0 or not np.isfinite(mass)):
            raise ValueError("finite aligned Student parameters with positive scale/df required")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            r = y - mu
            logs = np.log(scale)
            log_abs = np.full_like(r, -np.inf)
            nonzero = r != 0
            log_abs[nonzero] = np.log(np.abs(r[nonzero]))
            log_ratio = 2 * (log_abs - logs) - np.log(nu)
            log_density = (gammaln((nu + 1) / 2) - gammaln(nu / 2)
                           - .5 * (np.log(nu) + np.log(np.pi)) - logs
                           - .5 * (nu + 1) * np.logaddexp(0, log_ratio))
            denominator = np.logaddexp(np.log(nu) + 2 * logs, 2 * log_abs)
            location = np.sign(r) * np.exp(np.log(nu + 1) + log_abs - denominator)
            log_scale = -1 + (nu + 1) * expit(log_ratio)
        densities.append(log_density)
        locations.append(location)
        scales.append(log_scale)
        masses.append(float(mass))
    if abs(float(logsumexp(masses))) > 5e-12:
        raise ValueError("predictive mixture masses must already be normalized")
    joints = np.column_stack(densities) + np.asarray(masses)
    log_density = logsumexp(joints, axis=1)
    responsibilities = np.exp(joints - log_density[:, None])
    result = {"log_density": log_density, "responsibilities": responsibilities,
              "location_score": np.sum(responsibilities * np.column_stack(locations), axis=1),
              "log_scale_score": np.sum(responsibilities * np.column_stack(scales), axis=1)}
    if any(not np.all(np.isfinite(a)) for a in result.values()):
        raise FloatingPointError("nonfinite mixture diagnostic signal")
    return result


def _identified_rows(data, ids):
    ids = tuple(ids)
    if (len(ids) != len(data.X) or len(set(ids)) != len(ids)
            or any(not isinstance(i, str) or not i for i in ids)):
        raise ValueError("unique aligned opaque row identities required")
    return ids


def _validate_bank_fitting_scope(law, expected):
    law._check_identity()
    if law.children is None:
        if law.fit_identity != expected:
            raise ValueError("predictive Bank was not fitted on the declared fitting role")
    else:
        for child in law.children:
            _validate_bank_fitting_scope(child, expected)


def _scaled_lstsq(design, target, prediction_design):
    """SVD projection, admitting redundant nuisance columns without ridge."""
    scale = np.max(np.abs(design), axis=0)
    active = scale > 0
    if not np.any(active):
        return np.zeros_like(target), np.zeros(len(prediction_design)), 0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        z, test = design[:, active] / scale[active], prediction_design[:, active] / scale[active]
        beta, _, rank, _ = np.linalg.lstsq(z, target, rcond=None)
        train_values, test_values = z @ beta, test @ beta
    if not np.all(np.isfinite(train_values)) or not np.all(np.isfinite(test_values)):
        raise FloatingPointError("nonfinite nuisance projection")
    return train_values, test_values, int(rank)


def _relative_gain(baseline, candidate):
    if baseline <= 0:
        return None
    return float(1 - candidate / baseline)


def _standardized_mean(values):
    magnitude = float(np.max(np.abs(values)))
    if magnitude == 0:
        return 0.
    z = values / magnitude
    return float(np.mean(z) / np.sqrt(np.mean(z * z)))


def diagnostic_halves(diagnosis_ids, split_seed):
    """Reproduce the response-independent diagnostic folds in their scoring order."""
    order = sorted(range(len(diagnosis_ids)), key=lambda i: sha256(
        f"{split_seed}:{diagnosis_ids[i]}".encode("utf-8")).hexdigest())
    return np.asarray(order[::2], dtype=int), np.asarray(order[1::2], dtype=int)


def build_deficit_context(law, diagnosis, diagnosis_ids, *, fit, fit_ids, config=DeficitConfig(),
                          include_competition=False, extended_probe_language=False,
                          union_probe_audit=False, include_evaluated_probes=False):
    """Bounded JSON context from generation-only diagnostic responses.

    A cross-fitted probe tests whether simple covariate functions predict the
    common-location score beyond the union of current Bank support columns.
    This union is a *proxy* for coefficient refitting, not the full tangent
    space of mixture reweighting, nonlinear inner parameters, or variance.
    Probe choices use no truths or reporting scores. Config must be frozen
    before any efficacy comparison. Classifications are advice only.
    """
    if not isinstance(config, DeficitConfig):
        raise ValueError("frozen DeficitConfig required")
    if fit.role is not DataRole.DEVELOPMENT or diagnosis.role is not DataRole.VALIDATION:
        raise ValueError("development fitting and generation-diagnostic validation roles required")
    fit_ids, diagnosis_ids = _identified_rows(fit, fit_ids), _identified_rows(diagnosis, diagnosis_ids)
    if (set(fit_ids) & set(diagnosis_ids) or fit.row_fingerprints & diagnosis.row_fingerprints
            or fit.X.shape[1] != diagnosis.X.shape[1]):
        raise ValueError("fitting and diagnosis roles overlap or differ in dimension")
    _validate_bank_fitting_scope(law, digest({'data': fit.fingerprint, 'row_ids': fit_ids}))
    bank_identity = law.identity
    signals = mixture_score_signals(law.atoms(diagnosis.X), diagnosis.y)
    # Row-ID hashing makes the split independent of response values and stable
    # under input row permutations. It is not a claim of random iid sampling.
    halves = diagnostic_halves(diagnosis_ids, config.split_seed)
    location, scale_signal = signals["location_score"], signals["log_scale_score"]
    global_evidence = {
        "mean_log_density": float(np.mean(signals["log_density"])),
        "standardized_mean_location_score": _standardized_mean(location),
        "standardized_mean_log_scale_score": _standardized_mean(scale_signal),
        "log_scale_direction": "increase" if np.mean(scale_signal) > 0 else
                               "decrease" if np.mean(scale_signal) < 0 else "stationary",
    }
    config_payload = asdict(config)
    payload = {"schema": SCHEMA, "bank_identity": bank_identity,
               "diagnostic_data_identity": diagnosis.fingerprint,
               "diagnostic_row_ids": list(diagnosis_ids),
               "fit_identity": fit.fingerprint, "fit_row_identity": digest(fit_ids),
               "config": config_payload, "config_identity": digest(config_payload),
               "diagnostic_count": len(diagnosis_ids), "global_evidence": global_evidence,
               "classification": "unresolved", "probe_evidence": [], "regions": [],
               "structural_deficiency_proven": False, "hard_generation_gate": False,
               "claim_boundary": "Adaptive generation diagnostics only; no independent admission, calibrated test, or missing-topology proof.",
               "limitations": ["Common perturbations are not AST gradients.",
                   "Support-span projection does not remove all mixture-weight, inner-parameter, or scale errors.",
                   "Probe ranking is adaptive exploratory evidence; diagnostic rows cannot be reused as independent admission/reporting."]}
    if include_evaluated_probes:
        payload["evaluated_probe_evidence"] = []
    if min(map(len, halves)) < config.min_half_rows:
        payload["unresolved_reason"] = "insufficient_diagnostic_half_rows"
        return {**payload, "identity": digest(payload)}
    supports = sorted({term for row in law.rows for term in
                       compile_fixed_formula_support(row["expression"], fit.X.shape[1])})
    nuisance = np.column_stack((np.ones(len(diagnosis.X)), design_matrix(diagnosis.X, supports)))
    # Fit-only scaling: diagnosis covariates never define the probe language.
    center = np.mean(fit.X, axis=0)
    unit = np.max(np.abs(fit.X - center), axis=0)
    active = np.flatnonzero(unit > 0)
    z = np.zeros_like(diagnosis.X)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        z[:, active] = (diagnosis.X[:, active] - center[active]) / unit[active]
        probes = [(f"x{i}", z[:, i]) for i in active]
        if config.include_squares:
            probes.extend((f"x{i}^2", z[:, i] ** 2) for i in active)
        if config.include_interactions:
            probes.extend((f"x{i}*x{j}", z[:, i] * z[:, j]) for i, j in combinations(active, 2))
    total_probe_count = len(probes)
    if not union_probe_audit:
        probes = probes[:config.max_probe_count]
    original_probes = list(probes)
    replaced = []
    alternatives = []
    if (extended_probe_language or union_probe_audit) and probes:
        # Eligibility comes from fit covariates and must also hold across the
        # diagnosis domain. Keep an equal number of scored probes per block.
        positive = [i for i in active if np.all(fit.X[:, i] > 0) and np.all(diagnosis.X[:, i] > 0)]
        for i in positive:
            for op, transform in [('log',np.log), ('sqrt',np.sqrt), ('reciprocal',np.reciprocal)]:
                with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
                    values = transform(diagnosis.X[:, i])
                    fitting_values = transform(fit.X[:, i])
                if np.isfinite(values).all() and np.isfinite(fitting_values).all():
                    alternatives.append((f'{op}(x{i})',values))
        count = min(len(alternatives),max(1,len(probes)//4),len(probes)-1)
        if union_probe_audit:
            probes = probes+alternatives
        elif count:
            replaced = [name for name,_ in probes[-count:]]
            probes = probes[:-count]+alternatives[:count]
    payload["probe_language"] = {"fitting_covariate_scaling": "center and maximum absolute deviation",
        "ordered_family": "linear then squares then distinct pair products", "available_count": total_probe_count,
        "evaluated_count": len(probes), "truncated_by_fixed_budget": total_probe_count > len(probes)}
    if extended_probe_language:
        payload['probe_language'].update(equal_budget_replaced=replaced,
            evaluated_names=[name for name,_ in probes], extended_positive_domain_only=True)
    if union_probe_audit:
        payload['probe_language'].update(available_count=len(probes),truncated_by_fixed_budget=False)
    # Normalize target before all squared sums; relative gains are unit invariant.
    magnitude = float(np.max(np.abs(location)))
    target = location / magnitude if magnitude else location.copy()
    projections, nuisance_sse, zero_sse, ranks = [], [], [], []
    for train, test in (halves, halves[::-1]):
        fitted, predicted, rank = _scaled_lstsq(nuisance[train], target[train], nuisance[test])
        projections.append((train, test, target[train] - fitted, target[test] - predicted))
        ranks.append(rank)
        nuisance_sse.append(float(np.sum((target[test] - predicted) ** 2)))
        zero_sse.append(float(np.sum(target[test] ** 2)))
    payload["nuisance_projection"] = {"rank_by_fold": ranks, "columns": nuisance.shape[1],
        "out_of_fold_relative_gain": _relative_gain(sum(zero_sse), sum(nuisance_sse)),
        "interpretation": "Existing-support location-score projection; coefficient-refit proxy only."}
    if any(rank >= len(halves[i]) - 1 for i, rank in enumerate(ranks)):
        payload["unresolved_reason"] = "nuisance_projection_saturates_diagnostic_fold"
        return {**payload, "identity": digest(payload)}
    records = []
    for name, probe in probes:
        folds, signs, augmented_sse = [], [], []
        for i, (train, test, train_r, test_r) in enumerate(projections):
            fitted, predicted, _ = _scaled_lstsq(nuisance[train], probe[train], nuisance[test])
            p, q = probe[train] - fitted, probe[test] - predicted
            norm = float(np.linalg.norm(p))
            resolution = np.finfo(float).eps * max(nuisance[train].shape) * max(1., float(np.linalg.norm(probe[train])))
            if norm <= resolution:
                signs.append(0)
                error = nuisance_sse[i]
            else:
                direction = p / norm
                coefficient = float(direction @ train_r)
                correction = (q / norm) * coefficient
                error = float(np.sum((test_r - correction) ** 2))
                signs.append(int(np.sign(coefficient)))
            if not np.isfinite(error):
                raise FloatingPointError("nonfinite deficit probe error")
            augmented_sse.append(error)
            folds.append(_relative_gain(nuisance_sse[i], error))
        gain = _relative_gain(sum(nuisance_sse), sum(augmented_sse))
        stable = signs[0] != 0 and signs[0] == signs[1] and all(g is not None and g > 0 for g in folds)
        records.append({"probe": name, "fold_relative_gains": folds,
            "out_of_fold_relative_gain": gain, "coefficient_signs": signs,
            "direction_consistent": stable,
            "advisory_location_signal": bool(stable and gain is not None and gain > config.min_relative_improvement)})
    records.sort(key=lambda r: (-(r["out_of_fold_relative_gain"] if r["out_of_fold_relative_gain"] is not None else -np.inf), r["probe"]))
    payload["probe_evidence"] = records[:config.max_reported_probes]
    if include_evaluated_probes:
        payload["evaluated_probe_evidence"] = records
    if union_probe_audit:
        from scripts.s2_probe_evidence_summary import summarize_probe_comparison
        original_names = {name for name,_ in original_probes}
        original = [row for row in records if row['probe'] in original_names]
        base = np.column_stack([nuisance, *[values for _,values in original_probes]])
        splits = (halves, halves[::-1])
        baseline = [_scaled_lstsq(base[tr],target[tr],base[te])[1:] for tr,te in splits]
        base_errors = [float(np.sum((target[te]-prediction)**2))
                       for (_,te),(prediction,_) in zip(splits,baseline,strict=True)]
        additions = [(name,[values]) for name,values in alternatives]
        if alternatives:
            additions.append(('all_extensions',[values for _,values in alternatives]))
        incremental = []
        for name, columns in additions:
            augmented = np.column_stack([base,*columns])
            errors, ranks, overlaps = [], [], []
            for tr,te in splits:
                _,predicted,rank = _scaled_lstsq(augmented[tr],target[tr],augmented[te])
                errors.append(float(np.sum((target[te]-predicted)**2)))
                ranks.append(rank)
                if len(columns)==1:
                    col = columns[0]
                    _, projected, _ = _scaled_lstsq(base[tr],col[tr],base[te])
                    overlaps.append(_relative_gain(float(np.sum((col[te]-col[tr].mean())**2)),
                                                     float(np.sum((col[te]-projected)**2))))
            gains = [_relative_gain(a,b) for a,b in zip(base_errors,errors,strict=True)]
            gain = _relative_gain(sum(base_errors),sum(errors))
            incremental.append(dict(probe=name,fold_relative_gains=gains,relative_gain=gain,
                fold_overlap_r2=overlaps,rank_by_fold=ranks,stable_increment=bool(
                    gain is not None and gain>config.min_relative_improvement and
                    all(v is not None and v>0 for v in gains) and
                    all(r>b[1] for r,b in zip(ranks,baseline,strict=True)))))
        payload['union_probe_audit'] = dict(original=summarize_probe_comparison({
            'probe_evidence':original,'probe_language':{'available_count':len(original),'evaluated_count':len(original)}}),
            original_records=original,extension_records=[r for r in records if r['probe'] not in original_names],
            baseline_rank_by_fold=[rank for _,rank in baseline],
            baseline_error_share_of_location_sse=[
                error/total if total>0 else None for error,total in zip(base_errors,zero_sse,strict=True)],
            incremental=incremental)
    if include_competition:
        from scripts.s2_probe_evidence_summary import summarize_probe_comparison
        comparison = summarize_probe_comparison({**payload, 'probe_evidence':records})
        comparison['scope'] = 'all_evaluated_probes_before_display_truncation'
        comparison['compared_probe_count'] = comparison.pop('reported_probe_count')
        payload['probe_competition'] = comparison
    half_scale = [_standardized_mean(scale_signal[h]) for h in halves]
    global_evidence["fold_standardized_log_scale_scores"] = half_scale
    scale_present = (half_scale[0] * half_scale[1] > 0 and
        all(abs(v) > config.min_standardized_scale_score for v in half_scale))
    location_present = any(r["advisory_location_signal"] for r in records)
    nuisance_gain = payload["nuisance_projection"]["out_of_fold_relative_gain"]
    payload["classification"] = ("mixed_location_and_scale_signal" if location_present and scale_present else
        "location_pattern_signal" if location_present else "scale_mismatch_signal" if scale_present else
        "existing_span_location_signal" if nuisance_gain is not None and nuisance_gain > config.min_relative_improvement else
        "unresolved")
    for axis in range(min(fit.X.shape[1], config.max_region_axes)):
        cut = float(np.median(fit.X[:, axis]))
        for side, mask in (("le", diagnosis.X[:, axis] <= cut), ("gt", diagnosis.X[:, axis] > cut)):
            if np.any(mask):
                payload["regions"].append({"axis": axis, "side": side, "cut": cut, "count": int(np.sum(mask)),
                    "standardized_mean_location_score": _standardized_mean(location[mask]),
                    "standardized_mean_log_scale_score": _standardized_mean(scale_signal[mask])})
    law._check_identity()
    if law.identity != bank_identity:
        raise ValueError("predictive Bank identity changed during diagnosis")
    return {**payload, "identity": digest(payload)}
