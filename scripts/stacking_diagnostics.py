"""Numerically audited predictive-stacking helpers."""
from __future__ import annotations

from hashlib import sha256
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


class StackingNumericalError(RuntimeError):
    """No numerical stacking solution could be verified."""


class _GradientOverflow(FloatingPointError):
    """A trial gradient cannot be represented in float64."""


def mixture_log_density(
    pointwise_log_density: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    values = np.asarray(pointwise_log_density, dtype=float)
    weight = np.asarray(weights, dtype=float).reshape(-1)
    if (values.ndim != 2 or values.shape[1] != len(weight)
            or not len(values) or not len(weight)
            or np.any(np.isnan(values)) or np.any(values == np.inf)
            or not np.all(np.isfinite(weight))
            or np.any(weight < 0)
            or not np.isclose(np.sum(weight), 1.0, atol=1e-9)):
        raise ValueError("invalid stacking density or simplex weights")
    log_weight = np.full_like(weight, -np.inf)
    positive = weight > 0
    log_weight[positive] = np.log(weight[positive])
    result = logsumexp(values + log_weight[None, :], axis=1)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("stacking mixture density is nonfinite")
    return result


def fit_stacking_weights(
    pointwise_log_density: np.ndarray,
    *, seed: int = 20261031,
    random_starts: int = 4,
) -> tuple[np.ndarray, dict]:
    values = np.asarray(pointwise_log_density, dtype=float)
    if (values.ndim != 2 or not len(values) or values.shape[1] < 1
            or np.any(np.isnan(values)) or np.any(values == np.inf)):
        raise ValueError("stacking requires finite-or-minus-infinity matrix")
    count = values.shape[1]
    if np.any(~np.any(np.isfinite(values),axis=1)):
        raise ValueError('every scoring row needs finite predictive mass')
    if count == 1:
        return np.ones(1), {
            "schema": "predictive-stacking-optimizer-audit-v1",
            "converged": True, "component_count": 1,
            "initialization_count": 1, "objective_range": 0.0,
            "simplex_error": 0.0, "minimum_weight": 1.0,
            "near_zero_weight_count": 0}

    # Row shifts and mean scaling preserve the optimizer while avoiding large
    # constant NLL offsets and sample-count-dependent finite differences.
    offsets=np.max(values,axis=1)
    centered=values-offsets[:,None]

    def trial_mixture(weight):
        # SLSQP differentiates at trial points off the equality constraint.
        # Extend the log objective homogeneously to nonnegative mass there.
        with np.errstate(divide='ignore'):
            log_weight = np.log(weight)
        return logsumexp(centered + log_weight[None, :], axis=1)

    def objective(weight):
        if np.any(np.asarray(weight) < 0):
            return 1e300
        density = trial_mixture(weight)
        return -float(np.mean(density)) if np.all(np.isfinite(density)) else 1e300

    def log_gradient_magnitude(weight):
        mixture = trial_mixture(weight)
        if not np.all(np.isfinite(mixture)):
            raise _GradientOverflow("stacking trial has an uncovered scoring row")
        return logsumexp(centered-mixture[:,None],axis=0)-np.log(len(values))

    def gradient(weight):
        log_magnitude = log_gradient_magnitude(weight)
        with np.errstate(over='raise',invalid='raise'):
            try:
                return -np.exp(log_magnitude)
            except FloatingPointError as error:
                raise _GradientOverflow("stacking trial gradient overflow") from error

    starts = [np.full(count, 1.0 / count)]
    for index in range(count):
        point = np.full(count, 1e-6 / max(1, count - 1))
        point[index] = 1.0 - np.sum(point) + point[index]
        starts.append(point)
        if len(starts) >= 3:
            break
    rng = np.random.default_rng(seed)
    for _ in range(random_starts):
        starts.append(rng.dirichlet(np.ones(count)))
    records = []
    for start in starts:
        try:
            result = minimize(
                objective, start, jac=gradient, method="SLSQP",
                bounds=[(0.0, 1.0)] * count,
                constraints=[{
                    "type": "eq",
                    "fun": lambda weight: float(np.sum(weight) - 1.0)}],
                options={"ftol": 1e-12, "maxiter": 2000})
        except _GradientOverflow as error:
            records.append({"solver":"SLSQP", "success":False, "objective":np.inf,
                            "weights":start, "message":str(error), "iterations":0})
            continue
        records.append({
            "solver": "SLSQP",
            "success": bool(result.success),
            "objective": float(result.fun),
            "weights": np.asarray(result.x, dtype=float),
            "message": str(result.message),
            "iterations": int(result.nit)})
    slsqp_valid = [
        row for row in records
        if row["success"] and np.isfinite(row["objective"]) and row['objective'] < 1e299
        and np.all(row["weights"] >= -1e-10)
        and np.isclose(np.sum(row["weights"]), 1.0, atol=1e-8)]
    if not slsqp_valid:
        em_starts = [
            np.full(count, 1.0 / count),
            np.random.default_rng(seed + 7919).dirichlet(
                np.ones(count))]
        for start in em_starts:
            weight = np.maximum(np.asarray(start, dtype=float), 1e-300)
            weight /= np.sum(weight)
            previous = objective(weight)
            converged = False
            iterations = 0
            for iterations in range(1, 1001):
                log_weight = np.log(np.maximum(weight, 1e-300))
                log_joint = centered + log_weight[None, :]
                responsibilities = np.exp(
                    log_joint - logsumexp(log_joint, axis=1)[:, None])
                updated = np.mean(responsibilities, axis=0)
                updated = np.maximum(updated, 0.0)
                updated /= np.sum(updated)
                current = objective(updated)
                if current > previous + 1e-9:
                    raise StackingNumericalError("stacking EM objective increased")
                if (np.max(np.abs(updated - weight)) < 1e-10
                        or abs(previous - current) < 1e-10):
                    weight = updated
                    previous = current
                    converged = True
                    break
                weight, previous = updated, current
            records.append({
                "solver": "EM",
                "success": converged,
                "objective": float(previous),
                "weights": weight,
                "message": (
                    "fixed-point convergence" if converged
                    else "fixed-budget finite iterate"),
                "iterations": int(iterations)})
    valid = [
        row for row in records
        if row["success"] and np.isfinite(row["objective"]) and row['objective'] < 1e299
        and np.all(row["weights"] >= -1e-10)
        and np.isclose(np.sum(row["weights"]), 1.0, atol=1e-8)]
    # Feasible vertices are necessary objective lower-bound checks. A solver's
    # success flag must never permit a result worse than an available component.
    for index in range(count):
        point=np.eye(1,count,index).reshape(-1)
        score=objective(point)
        if score < 1e299:
            valid.append({'solver':'vertex','success':True,'objective':score,'weights':point,
                          'message':'feasible single-component objective check','iterations':0})
    if not valid:
        raise StackingNumericalError("all predictive-stacking optimizations failed")
    best = min(valid, key=lambda row: (
        row["objective"],
        sha256(json.dumps(
            row["weights"].tolist()).encode()).hexdigest()))
    weight = np.maximum(best["weights"], 0.0)
    weight /= np.sum(weight)
    # For concave mean log score on the simplex, max_j gradient_j - 1 is
    # the Frank-Wolfe/KKT upper bound on remaining objective improvement.
    # This is a floating-point diagnostic, not a rigorous interval certificate.
    tolerance = np.log1p(1e-5)
    log_max_gradient = float(np.max(log_gradient_magnitude(weight)))
    if log_max_gradient > tolerance:
        # Transfer mass from the least useful active expert to the best
        # direction. The derivative along this segment is monotone because
        # the log-score is concave. Compare derivatives in log space to avoid
        # overflow near simplex faces.
        for iteration in range(1, 2001):
            gradient_logs = log_gradient_magnitude(weight)
            receiver = int(np.argmax(gradient_logs))
            if gradient_logs[receiver] <= tolerance:
                break
            active = np.flatnonzero(weight > 0)
            donor = int(active[np.argmin(gradient_logs[active])])
            if donor == receiver:
                break
            available = weight[donor]

            def transfer(fraction):
                trial = weight.copy()
                amount = fraction * available
                trial[donor] -= amount
                trial[receiver] += amount
                return trial

            endpoint = transfer(1.)
            try:
                endpoint_gradient = log_gradient_magnitude(endpoint)
                take_all = endpoint_gradient[receiver] >= endpoint_gradient[donor]
            except FloatingPointError:
                take_all = False
            if take_all:
                weight = endpoint
                continue
            low, high = 0., 1.
            for _ in range(48):
                mid = (low + high) / 2
                trial_gradient = log_gradient_magnitude(transfer(mid))
                if trial_gradient[receiver] >= trial_gradient[donor]:
                    low = mid
                else:
                    high = mid
            weight = transfer(low)
        weight /= np.sum(weight)
        log_max_gradient = float(np.max(log_gradient_magnitude(weight)))
        polished_objective = objective(weight)
        if polished_objective > best["objective"] + 1e-9:
            raise StackingNumericalError("stacking polishing worsened the objective")
        best = {"solver": "pairwise", "objective": polished_objective}
        records.append({"solver": "pairwise", "message": f"pairwise polishing iterations: {iteration}"})
    if not np.isfinite(log_max_gradient) or log_max_gradient > np.log1p(1e-5):
        raise StackingNumericalError('stacking solution lacks simplex stationarity; numerical failure')
    stationarity_gap = max(0., float(np.expm1(log_max_gradient)))
    objectives = [row["objective"] for row in valid if row['solver']!='vertex'] or [best['objective']]
    audit = {
        "schema": "predictive-stacking-optimizer-audit-v1",
        "converged": True,
        "component_count": count,
        "initialization_count": len(records),
        "successful_initialization_count": sum(row['solver']!='vertex' for row in valid),
        "best_objective": -float(np.sum(mixture_log_density(values,weight))),
        "objective_range": float((max(objectives) - min(objectives))*len(values)),
        'objective_scaling':'row-centered-mean-analytic-gradient-v1',
        'stationarity_gap_mean_logscore':stationarity_gap,
        'stationarity_tolerance':1e-5,
        'numerical_interval_certificate':False,
        'vertex_checks':count,
        "simplex_error": float(abs(np.sum(weight) - 1.0)),
        "minimum_weight": float(np.min(weight)),
        "maximum_weight": float(np.max(weight)),
        "near_zero_weight_count": int(np.sum(weight < 1e-8)),
        "effective_component_count":
            float(1.0 / np.sum(np.square(weight))),
        "messages": [row["message"] for row in records],
        "selected_solver": best["solver"],
        "solver_counts": {
            "SLSQP": sum(row["solver"] == "SLSQP" for row in records),
            "EM": sum(row["solver"] == "EM" for row in records),
            "pairwise": sum(row["solver"] == "pairwise" for row in records),
        },
    }
    return weight, audit
