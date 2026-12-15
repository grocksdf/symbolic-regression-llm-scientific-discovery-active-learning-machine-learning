"""R1: Bank-conditioned multi-view evidence representation (statistical v1).

This module is deliberately training-free and opt-in. It consumes one frozen,
row-aligned search/development snapshot and emits five independently auditable
views plus a provenance-preserving report. It does not generate probes, fit a
symbolic model, choose a formula, or modify the production feedback path.

Important interpretation limits:
* probe gains are cross-fold predictive diagnostics, not proof of true structure;
* functional-shape summaries describe observed behavior, not a function family;
* component weights are stacking weights, never posterior probabilities;
* component disagreement is not automatically a Bank knowledge gap.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Mapping

import numpy as np

SCHEMA = "bank-conditioned-multiview-evidence-v1"
VIEWS = ("V1_pointwise", "V2_variable_interaction", "V3_local_conditional",
         "V4_functional_shape", "V5_bank_uncertainty")


def _json_hash(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def _finite_array(value, name: str, ndim: int):
    arr = np.asarray(value, dtype=float)
    if arr.ndim != ndim or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite {ndim}D array")
    return arr


def _safe_mean(values) -> float:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float("nan")
    return float(math.fsum(float(v) / len(values) for v in values))


def _rmse(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(values * values)))


def _corr(a, b) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.std(a) <= 1e-14 or np.std(b) <= 1e-14:
        return None
    value = float(np.corrcoef(a, b)[0, 1])
    return value if math.isfinite(value) else None


def _fold_labels(fold_ids):
    labels = list(dict.fromkeys(np.asarray(fold_ids).tolist()))
    if len(labels) < 2:
        raise ValueError("at least two folds are required")
    return labels


@dataclass(frozen=True)
class MultiViewInput:
    """Frozen input contract for R1.

    `source_role` must be an explicitly allowed search-side role. Reporting,
    admission, truth, and test roles are rejected. `probe_features` must come
    from the already-frozen original probe registry; this module never creates
    or expands the probe language.
    """
    X: np.ndarray
    y: np.ndarray
    bank_prediction: np.ndarray
    residual: np.ndarray
    fold_ids: np.ndarray
    sample_ids: tuple[str, ...]
    bank_identity: str
    source_role: str
    component_predictions: np.ndarray | None = None  # rows x components
    stacking_weights: np.ndarray | None = None
    probe_features: Mapping[str, np.ndarray] | None = None
    min_region_count: int = 8
    top_point_count: int = 20
    # Opt-in strict protocol; legacy v1 callers retain their existing behavior.
    strict_experiment: bool = False
    expected_probe_ids: tuple[str, ...] | None = None
    # Optional, pre-computed paired search-side OOF *Bank* log predictive densities.
    # They MUST be computed by the same frozen calibrated Bank protocol; R1 does
    # not fit or recalibrate the Bank (nor does a ridge residual score become a log score).
    baseline_bank_logpdf_oof: np.ndarray | None = None
    candidate_bank_logpdf_oof: Mapping[str, np.ndarray] | None = None
    bank_logscore_protocol_id: str | None = None

    def validated(self) -> "MultiViewInput":
        X = _finite_array(self.X, "X", 2)
        y = _finite_array(self.y, "y", 1)
        pred = _finite_array(self.bank_prediction, "bank_prediction", 1)
        residual = _finite_array(self.residual, "residual", 1)
        folds = np.asarray(self.fold_ids)
        n = len(X)
        if X.shape[1] < 1 or any(v.shape != (n,) for v in (y, pred, residual)) or folds.shape != (n,):
            raise ValueError("X, y, Bank predictions, residuals, and folds must be row-aligned")
        if len(self.sample_ids) != n or len(set(self.sample_ids)) != n or any(not str(v) for v in self.sample_ids):
            raise ValueError("sample_ids must be unique, non-empty, and row-aligned")
        if not isinstance(self.bank_identity, str) or not self.bank_identity:
            raise ValueError("a frozen bank_identity is required")
        if self.source_role not in {"development_search", "validation_search"}:
            raise ValueError("R1 accepts search-side development/validation roles only")
        if type(self.min_region_count) is not int or self.min_region_count < 2:
            raise ValueError("min_region_count must be an integer >= 2")
        if type(self.top_point_count) is not int or self.top_point_count < 1:
            raise ValueError("top_point_count must be a positive integer")
        _fold_labels(folds)
        if type(self.strict_experiment) is not bool:
            raise ValueError("strict_experiment must be boolean")
        if self.strict_experiment:
            if not np.allclose(y - pred, residual, rtol=1e-8, atol=1e-10):
                raise ValueError("strict R1 residual is inconsistent with y - bank_prediction")
            if self.component_predictions is None or self.stacking_weights is None:
                raise ValueError("strict R1 requires Bank component predictions and stacking weights")
            if self.probe_features is None or not self.probe_features:
                raise ValueError("strict R1 requires the full frozen original probe registry")
            if not self.expected_probe_ids:
                raise ValueError("strict R1 requires expected_probe_ids to check probe coverage")
        if self.expected_probe_ids is not None:
            ids = tuple(self.expected_probe_ids)
            if (not ids or len(ids) != len(set(ids)) or
                    any(not isinstance(v, str) or not v for v in ids)):
                raise ValueError("expected_probe_ids must be unique non-empty strings")
            if set(self.probe_features or {}) != set(ids):
                raise ValueError("probe registry mismatch: missing or unexpected frozen probes")
        if self.component_predictions is not None:
            cp = _finite_array(self.component_predictions, "component_predictions", 2)
            if cp.shape[0] != n or cp.shape[1] < 1:
                raise ValueError("component_predictions must be rows x components")
            if self.stacking_weights is None:
                raise ValueError("component_predictions require stacking_weights")
            w = _finite_array(self.stacking_weights, "stacking_weights", 1)
            if w.shape != (cp.shape[1],) or np.any(w < 0) or not np.isclose(w.sum(), 1.0, atol=1e-8):
                raise ValueError("stacking_weights must be nonnegative and sum to one")
            if self.strict_experiment and not np.allclose(cp @ w, pred, rtol=1e-8, atol=1e-10):
                raise ValueError("strict R1 Bank mean is inconsistent with component_predictions @ stacking_weights")
        elif self.stacking_weights is not None:
            raise ValueError("stacking_weights cannot be supplied without component_predictions")
        if self.probe_features is not None:
            for name, values in self.probe_features.items():
                if not isinstance(name, str) or not name:
                    raise ValueError("probe names must be non-empty strings")
                arr = _finite_array(values, f"probe_features[{name}]", 1)
                if arr.shape != (n,):
                    raise ValueError(f"probe {name} is not row-aligned")
        paired_base = self.baseline_bank_logpdf_oof
        paired_candidates = self.candidate_bank_logpdf_oof
        if (paired_base is None) != (paired_candidates is None):
            raise ValueError("paired Bank log-score arrays must be provided together")
        if paired_base is not None:
            base_lp = _finite_array(paired_base, "baseline_bank_logpdf_oof", 1)
            if base_lp.shape != (n,):
                raise ValueError("baseline_bank_logpdf_oof must be row-aligned")
            if not isinstance(paired_candidates, Mapping) or not paired_candidates:
                raise ValueError("candidate_bank_logpdf_oof must be a nonempty mapping")
            if not isinstance(self.bank_logscore_protocol_id, str) or not self.bank_logscore_protocol_id.strip():
                raise ValueError("paired Bank log-score requires a frozen protocol identifier")
            for probe_id, values in paired_candidates.items():
                if probe_id not in (self.probe_features or {}):
                    raise ValueError(f"unregistered score candidate: {probe_id}")
                if _finite_array(values, f"candidate_bank_logpdf_oof[{probe_id}]", 1).shape != (n,):
                    raise ValueError(f"candidate Bank logscore not row-aligned: {probe_id}")
        elif self.bank_logscore_protocol_id is not None:
            raise ValueError("bank_logscore_protocol_id requires paired score arrays")
        # Return normalized immutable-style copy; arrays are not mutated below.
        return MultiViewInput(X.copy(), y.copy(), pred.copy(), residual.copy(), folds.copy(),
                              tuple(map(str, self.sample_ids)), self.bank_identity, self.source_role,
                              None if self.component_predictions is None else np.asarray(self.component_predictions, float).copy(),
                              None if self.stacking_weights is None else np.asarray(self.stacking_weights, float).copy(),
                              None if self.probe_features is None else {k: np.asarray(v, float).copy() for k, v in self.probe_features.items()},
                              self.min_region_count, self.top_point_count,
                              self.strict_experiment,
                              None if self.expected_probe_ids is None else tuple(self.expected_probe_ids),
                              None if paired_base is None else np.asarray(paired_base, float).copy(),
                              None if paired_candidates is None else {k: np.asarray(v, float).copy() for k, v in paired_candidates.items()},
                              self.bank_logscore_protocol_id)


def _v1(data: MultiViewInput) -> dict:
    r = data.residual
    absr = np.abs(r)
    order = np.argsort(-absr, kind="stable")[:min(data.top_point_count, len(r))]
    rows = [{"sample_id": data.sample_ids[int(i)], "fold_id": str(data.fold_ids[i]),
             "x": [float(v) for v in data.X[i]], "y": float(data.y[i]),
             "bank_prediction": float(data.bank_prediction[i]), "residual": float(r[i]),
             "absolute_residual": float(absr[i])} for i in order]
    fold_summaries = []
    for fold in _fold_labels(data.fold_ids):
        mask = data.fold_ids == fold
        fold_r = r[mask]
        fold_summaries.append({"fold_id": str(fold), "count": int(np.sum(mask)),
            "residual_mean": _safe_mean(fold_r), "residual_rmse": _rmse(fold_r),
            "residual_mae": float(np.mean(np.abs(fold_r)))})
    return {"view": "V1_pointwise", "n": len(r),
            "summary": {"residual_mean": _safe_mean(r), "residual_rmse": _rmse(r),
                        "residual_mae": float(np.mean(absr)),
                        "positive_fraction": float(np.mean(r > 0)),
                        "negative_fraction": float(np.mean(r < 0)),
                        "zero_fraction": float(np.mean(r == 0)),
                        "residual_q05": float(np.quantile(r, .05)),
                        "residual_median": float(np.median(r)),
                        "residual_q95": float(np.quantile(r, .95))},
            "fold_summaries": fold_summaries,
            "largest_absolute_residual_rows": rows,
            "note": "Top rows are a prompt-facing sample; full row alignment remains in the frozen input, not this compact list."}


def _fit_predict_ridge(train_x, train_y, test_x, ridge=1e-8):
    """Fixed tiny-ridge linear fit with train-only standardization."""
    tx, vx = np.asarray(train_x, float), np.asarray(test_x, float)
    ty = np.asarray(train_y, float)
    mean = np.mean(tx, axis=0)
    scale = np.std(tx, axis=0)
    scale[scale <= 1e-12] = 1.0
    a = (tx - mean) / scale
    b = (vx - mean) / scale
    a = np.column_stack([np.ones(len(a)), a])
    b = np.column_stack([np.ones(len(b)), b])
    penalty = np.eye(a.shape[1]) * ridge
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(a.T @ a + penalty, a.T @ ty)
    return b @ coef


def _v2(data: MultiViewInput) -> dict:
    probes = data.probe_features or {}
    folds = data.fold_ids
    labels = _fold_labels(folds)
    results = []
    # One probe at a time, evaluated strictly out of fold. No probe is added here.
    for name in sorted(probes):
        feature = probes[name]
        fold_rows = []
        for fold in labels:
            test = folds == fold
            train = ~test
            if np.sum(train) < 3 or np.sum(test) < 2:
                raise ValueError(f"insufficient train/test rows for fold {fold!r}")
            baseline = np.full(np.sum(test), _safe_mean(data.residual[train]))
            pred = _fit_predict_ridge(feature[train, None], data.residual[train], feature[test, None])
            base_sse = float(np.sum((data.residual[test] - baseline) ** 2))
            probe_sse = float(np.sum((data.residual[test] - pred) ** 2))
            fold_rows.append({"fold_id": str(fold), "baseline_sse": base_sse,
                              "probe_sse": probe_sse, "incremental_sse_gain": base_sse - probe_sse,
                              "relative_gain": (base_sse - probe_sse) / max(base_sse, 1e-15)})
        gains = [row["incremental_sse_gain"] for row in fold_rows]
        results.append({"probe_id": name, "fold_results": fold_rows,
                        "all_folds_positive": bool(all(g > 0 for g in gains)),
                        "mean_incremental_sse_gain": _safe_mean(gains),
                        "interpretation": "predictive residual association only; not proof of the true symbolic mechanism"})
    # Redundancy matrix for supplied frozen probes.
    overlap = []
    names = sorted(probes)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap.append({"probe_a": left, "probe_b": right,
                            "correlation": _corr(probes[left], probes[right])})
    paired_scores = []
    if data.baseline_bank_logpdf_oof is not None:
        base = data.baseline_bank_logpdf_oof
        for probe_id in sorted(data.candidate_bank_logpdf_oof):
            delta = data.candidate_bank_logpdf_oof[probe_id] - base
            by_fold = [{"fold_id": str(fold), "n": int(np.sum(folds == fold)),
                        "mean_logscore_delta_nats_per_row": float(np.mean(delta[folds == fold]))}
                       for fold in labels]
            paired_scores.append({"probe_id": probe_id,
                                  "mean_logscore_delta_nats_per_row": float(np.mean(delta)),
                                  "all_folds_positive": all(r["mean_logscore_delta_nats_per_row"] > 0 for r in by_fold),
                                  "fold_results": by_fold})
    return {"view": "V2_variable_interaction", "probe_registry": "caller-supplied-frozen-registry",
            "coverage_verified": data.expected_probe_ids is not None,
            "expected_probe_count": None if data.expected_probe_ids is None else len(data.expected_probe_ids),
            "bank_conditional_logscore": {
                "available": data.baseline_bank_logpdf_oof is not None,
                "protocol_id": data.bank_logscore_protocol_id,
                "definition": "paired precomputed OOF log density for augmented Bank minus frozen baseline Bank; same scoring contract required",
                "fold_results_by_candidate": paired_scores,
                "warning": "Input provenance is asserted by caller, not mathematically verifiable from arrays. This does not prove symbolic correctness."},
            "probe_count": len(results), "probe_results": results, "pairwise_probe_overlap": overlap,
            "note": "No new operators or probe candidates are generated by R1."}


def _partition_summary(data, mask, descriptor):
    r = data.residual[mask]
    fold_summaries = []
    for fold in _fold_labels(data.fold_ids):
        fold_mask = mask & (data.fold_ids == fold)
        fold_r = data.residual[fold_mask]
        fold_summaries.append({"fold_id": str(fold), "count": int(np.sum(fold_mask)),
            "residual_mean": None if not len(fold_r) else _safe_mean(fold_r),
            "residual_rmse": None if not len(fold_r) else _rmse(fold_r)})
    return {**descriptor, "count": int(np.sum(mask)), "residual_mean": _safe_mean(r),
            "residual_rmse": _rmse(r), "residual_mae": float(np.mean(np.abs(r))),
            "positive_fraction": float(np.mean(r > 0)), "negative_fraction": float(np.mean(r < 0)),
            "fold_summaries": fold_summaries}


def _v3(data: MultiViewInput) -> dict:
    n, p = data.X.shape
    regions = []
    for axis in range(p):
        cut = float(np.median(data.X[:, axis]))
        for side, mask in (("le", data.X[:, axis] <= cut), ("gt", data.X[:, axis] > cut)):
            count = int(np.sum(mask))
            if count >= data.min_region_count:
                regions.append(_partition_summary(data, mask, {"kind": "single_axis_median", "axis": axis,
                                                                "side": side, "cut": cut}))
    # Pairwise 2x2 median partitions, bounded to one partition per axis pair.
    for a in range(p):
        for b in range(a + 1, p):
            ca, cb = float(np.median(data.X[:, a])), float(np.median(data.X[:, b]))
            ma = data.X[:, a] > ca
            mb = data.X[:, b] > cb
            for sa, xa in (("le", ~ma), ("gt", ma)):
                for sb, xb in (("le", ~mb), ("gt", mb)):
                    mask = xa & xb
                    count = int(np.sum(mask))
                    if count >= data.min_region_count:
                        regions.append(_partition_summary(data, mask, {"kind": "pairwise_median_quadrant",
                            "axis_a": a, "axis_b": b, "side_a": sa, "side_b": sb,
                            "cut_a": ca, "cut_b": cb}))
    return {"view": "V3_local_conditional", "minimum_region_count": data.min_region_count,
            "region_count": len(regions), "regions": regions,
            "warning": "Partitions overlap across axes and are descriptive; small or selected regions are not independent evidence."}


def _v4(data: MultiViewInput) -> dict:
    records = []
    r = data.residual
    for axis in range(data.X.shape[1]):
        x = data.X[:, axis]
        centered = x - np.mean(x)
        scale = float(np.std(centered))
        if scale <= 1e-12:
            records.append({"axis": axis, "status": "constant_input"})
            continue
        z = centered / scale
        design1 = np.column_stack([np.ones(len(z)), z])
        design2 = np.column_stack([design1, z * z])
        c1 = np.linalg.lstsq(design1, r, rcond=None)[0]
        c2 = np.linalg.lstsq(design2, r, rcond=None)[0]
        sse1 = float(np.sum((r - design1 @ c1) ** 2))
        sse2 = float(np.sum((r - design2 @ c2) ** 2))
        order = np.argsort(x, kind="stable")
        chunks = np.array_split(order, min(5, len(order)))
        bin_means = [float(np.mean(r[idx])) for idx in chunks if len(idx)]
        diffs = np.diff(bin_means)
        nonzero = diffs[np.abs(diffs) > 1e-12]
        monotone_fraction = (max(np.mean(nonzero > 0), np.mean(nonzero < 0)) if len(nonzero) else None)
        fold_shapes = []
        for fold in _fold_labels(data.fold_ids):
            active = data.fold_ids == fold
            xf, rf = x[active], r[active]
            if len(xf) < 4 or np.std(xf) <= 1e-12:
                fold_shapes.append({"fold_id": str(fold), "status": "insufficient_or_constant"})
                continue
            zf = (xf - np.mean(xf)) / np.std(xf)
            d1 = np.column_stack([np.ones(len(zf)), zf])
            d2 = np.column_stack([d1, zf * zf])
            b1 = np.linalg.lstsq(d1, rf, rcond=None)[0]
            b2 = np.linalg.lstsq(d2, rf, rcond=None)[0]
            e1 = float(np.sum((rf - d1 @ b1) ** 2))
            e2 = float(np.sum((rf - d2 @ b2) ** 2))
            fold_shapes.append({"fold_id": str(fold), "status": "ok",
                "linear_slope_standardized": float(b1[1]),
                "quadratic_coefficient_standardized": float(b2[2]),
                "quadratic_incremental_sse_gain": e1 - e2})
        records.append({"axis": axis, "status": "ok", "linear_slope_standardized": float(c1[1]),
                        "quadratic_coefficient_standardized": float(c2[2]),
                        "quadratic_incremental_sse_gain": sse1 - sse2,
                        "linear_sse": sse1, "quadratic_sse": sse2,
                        "residual_bin_means_low_to_high": bin_means,
                        "binned_monotone_fraction": None if monotone_fraction is None else float(monotone_fraction),
                        "input_residual_correlation": _corr(x, r), "fold_shapes": fold_shapes,
                        "interpretation": "descriptive shape summary; polynomial fit is not a symbolic discovery"})
    return {"view": "V4_functional_shape", "axis_summaries": records,
            "warning": "Shape statistics can be unstable under narrow domains, sparse support, or correlated inputs."}


def _v5(data: MultiViewInput) -> dict:
    if data.component_predictions is None:
        return {"view": "V5_bank_uncertainty", "available": False,
                "reason": "component_predictions_and_stacking_weights_not_supplied"}
    cp = data.component_predictions
    w = data.stacking_weights
    mean = cp @ w
    centered = cp - mean[:, None]
    disagreement = np.sqrt(np.sum(centered * centered * w[None, :], axis=1))
    correlations = []
    for i in range(cp.shape[1]):
        for j in range(i + 1, cp.shape[1]):
            correlations.append({"component_a": i, "component_b": j, "prediction_correlation": _corr(cp[:, i], cp[:, j])})
    loo = []
    for i in range(cp.shape[1]):
        keep = np.arange(cp.shape[1]) != i
        remaining = float(np.sum(w[keep]))
        if remaining <= 1e-14:
            loo.append({"component": i, "available": False, "reason": "component_has_all_stacking_mass"})
            continue
        renorm = w[keep] / remaining
        without = cp[:, keep] @ renorm
        delta = mean - without
        loo.append({"component": i, "available": True,
                    "mean_absolute_prediction_change": float(np.mean(np.abs(delta))),
                    "rmse_prediction_change": _rmse(delta)})
    fold_disagreement = []
    for fold in _fold_labels(data.fold_ids):
        active = data.fold_ids == fold
        fold_disagreement.append({"fold_id": str(fold), "count": int(np.sum(active)),
            "mean_weighted_disagreement": float(np.mean(disagreement[active])),
            "q95_weighted_disagreement": float(np.quantile(disagreement[active], .95))})
    return {"view": "V5_bank_uncertainty", "available": True,
            "scope": "existing component predictive behavior only; novel candidate conditional gain is in V2 only when paired Bank log scores supplied",
            "component_count": int(cp.shape[1]), "fold_disagreement": fold_disagreement,
            "stacking_weights": [float(v) for v in w],
            "weight_semantics": "predictive stacking weights, not Bayesian posterior probabilities",
            "weighted_disagreement": {"mean": float(np.mean(disagreement)),
                                       "median": float(np.median(disagreement)),
                                       "q95": float(np.quantile(disagreement, .95))},
            "pairwise_component_prediction_correlations": correlations,
            "leave_one_component_out_mean_change": loo,
            "bank_prediction_vs_weighted_component_mean_rmse": _rmse(data.bank_prediction - mean),
            "warning": "Component disagreement is not automatically a structural deficit; leave-one-out changes are descriptive, not causal attribution."}


def _reliability(views: dict) -> dict:
    v2 = views["V2_variable_interaction"]
    probe_rows = v2["probe_results"]
    return {"V1_pointwise": {"sample_support": views["V1_pointwise"]["n"],
                              "reliability_note": "row-aligned observations; no inferential confidence claim"},
            "V2_variable_interaction": {"sample_support": None,
                "all_fold_positive_probe_count": sum(row["all_folds_positive"] for row in probe_rows),
                "probe_count": len(probe_rows), "reliability_note": "fold consistency is reported per probe"},
            "V3_local_conditional": {"sample_support": min((r["count"] for r in views["V3_local_conditional"]["regions"]), default=0),
                "region_count": views["V3_local_conditional"]["region_count"],
                "reliability_note": "minimum support is enforced; overlapping partitions remain dependent"},
            "V4_functional_shape": {"sample_support": views["V1_pointwise"]["n"],
                "reliability_note": "descriptive shape diagnostics; no structure identity claim"},
            "V5_bank_uncertainty": {"sample_support": views["V1_pointwise"]["n"],
                "available": views["V5_bank_uncertainty"]["available"],
                "reliability_note": "depends on supplied component predictions and frozen stacking weights"}}


def build_multiview_evidence(inputs: MultiViewInput) -> dict:
    """Build the full R1 report without fitting a learned representation."""
    data = inputs.validated()
    views = {"V1_pointwise": _v1(data),
             "V2_variable_interaction": _v2(data),
             "V3_local_conditional": _v3(data),
             "V4_functional_shape": _v4(data),
             "V5_bank_uncertainty": _v5(data)}
    report = {"schema": SCHEMA, "bank_identity": data.bank_identity,
              "strict_experiment": data.strict_experiment,
              "source_role": data.source_role, "row_count": int(len(data.X)),
              "feature_count": int(data.X.shape[1]), "fold_ids": [str(v) for v in _fold_labels(data.fold_ids)],
              "view_order": list(VIEWS), "views": views,
              "reliability": _reliability(views),
              "completeness_audit": {
                  "strict_experiment": data.strict_experiment,
                  "residual_identity_checked": data.strict_experiment,
                  "probe_registry_coverage_verified": data.expected_probe_ids is not None,
                  "all_original_probe_ids_known": None if data.expected_probe_ids is None else list(data.expected_probe_ids),
                  "bank_components_available": data.component_predictions is not None,
                  "bank_conditioned_scores_available": data.baseline_bank_logpdf_oof is not None,
                  "true_oof_generation_independently_verified": False,
                  "note": "Array alignment and declared registry can be validated; OOF lineage needs external frozen upstream provenance."},
              "global_warnings": [
                  "This report is search-side evidence, not a proof of the true equation.",
                  "No new probe operators are generated; V2 uses only the caller's frozen probe registry.",
                  "No reference formula, admission outcome, or reporting response is consumed.",
                  "A predictive residual pattern may be caused by noise, misspecification, or limited identifiability."]}
    report["report_identity"] = _json_hash(report)
    return report


def build_llm_evidence_brief(
    report: dict, *, max_probe_rows: int | None = 12,
    max_region_rows: int | None = 12, max_point_rows: int = 20,
) -> dict:
    """Build an auditable, deliberately bounded prompt view.

    Unlike v1, V1 point/input/residual correspondences are included; the FULL
    competitor index and omitted evidence are reported even when verbose fold
    details are limited by prompt budget. The model must not infer a unique
    mathematical mechanism from a truncated presentation.
    """
    if (report.get("schema") != SCHEMA or
            report.get("report_identity") != _json_hash({k: v for k, v in report.items() if k != "report_identity"})):
        raise ValueError("invalid or modified multi-view report")
    for value in (max_probe_rows, max_region_rows):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("brief row limits must be nonnegative or None")
    if type(max_point_rows) is not int or max_point_rows < 0:
        raise ValueError("max_point_rows must be a nonnegative integer")
    views = report["views"]
    v1 = views["V1_pointwise"]
    v2rows = views["V2_variable_interaction"]["probe_results"]
    v3rows = views["V3_local_conditional"]["regions"]
    all_points = v1["largest_absolute_residual_rows"]

    def limit(rows, n):
        return rows if n is None else rows[:n]

    ranked = sorted(v2rows, key=lambda r: (-r["mean_incremental_sse_gain"], r["probe_id"]))
    regions = sorted(v3rows, key=lambda r: -r["residual_rmse"])
    # All probe identities and fold-support outcomes remain visible, even if
    # verbose results are truncated. This is a *registry index*, not proof of
    # exhaustive exploration of the mathematical expression space.
    index = [{"rank": i + 1, "probe_id": r["probe_id"],
              "mean_incremental_sse_gain": r["mean_incremental_sse_gain"],
              "all_folds_positive": r["all_folds_positive"]}
             for i, r in enumerate(ranked)]
    chosen = limit(ranked, max_probe_rows)
    chosen_regions = limit(regions, max_region_rows)
    chosen_points = limit(all_points, max_point_rows)
    delivery = {
        "pointwise_rows_available": len(all_points),
        "pointwise_rows_delivered": len(chosen_points),
        "probe_rows_available": len(v2rows),
        "probe_details_delivered": len(chosen),
        "probe_registry_entries_delivered": len(index),
        "region_rows_available": len(v3rows),
        "region_rows_delivered": len(chosen_regions),
        "has_truncation": (len(chosen_points) < len(all_points) or
                           len(chosen) < len(v2rows) or len(chosen_regions) < len(v3rows)),
        "cannot_claim_unique_symbolic_mechanism": True,
        "full_report_identity": report["report_identity"],
    }
    return {
        "schema": "bank-multiview-llm-brief-v2",
        "report_identity": report["report_identity"],
        "bank_identity": report["bank_identity"],
        "source_role": report["source_role"],
        "strict_experiment": report.get("strict_experiment", False),
        "row_count": report["row_count"],
        "delivery_audit": delivery,
        "views": {
            "V1_pointwise": {"summary": v1["summary"], "fold_summaries": v1["fold_summaries"],
                              "point_input_residual_examples": chosen_points,
                              "note": "Examples are bounded; original frozen row-aligned data is required for full interpretation."},
            "V2_variable_interaction": {
                "probe_count": len(v2rows),
                "full_competitor_index": index,
                "top_predictive_residual_associations": chosen,
                "omitted_competitor_ids": [r["probe_id"] for r in ranked[len(chosen):]],
                "coverage_verified": views["V2_variable_interaction"].get("coverage_verified", False),
                "bank_conditional_logscore": views["V2_variable_interaction"].get("bank_conditional_logscore"),
                "note": "Ridge SSE is a proxy, NOT Bank logscore or structural truth; truncated details never imply no competition."},
            "V3_local_conditional": {
                "region_count": len(v3rows), "highest_error_regions": chosen_regions,
                "regions_omitted": len(v3rows) - len(chosen_regions),
                "note": "Overlapping regions and selection effects; no independent hypothesis test."},
            "V4_functional_shape": views["V4_functional_shape"],
            "V5_bank_uncertainty": views["V5_bank_uncertainty"],
        },
        "reliability": report["reliability"],
        "instruction": ("Treat every view as fallible evidence; do not infer a unique equation or "
                        "structural equivalence from prediction. Preserve competing explanations, "
                        "including untested families and omitted details. Generate testable plans "
                        "with explicit target subtree if known, or mark it unspecified."),
    }


def canonical_llm_evidence_payload(brief: dict) -> str:
    """Canonical exact evidence payload; embed verbatim in actual provider prompt.

    A report file on disk is NOT evidence that this text was delivered to the
    LLM. The outbound provider request should be audited separately.
    """
    if brief.get("schema") != "bank-multiview-llm-brief-v2" or not brief.get("report_identity"):
        raise ValueError("expected a complete v2 evidence brief")
    return json.dumps(brief, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def audit_llm_evidence_delivery(brief: dict, sent_prompt_text: str) -> dict:
    """Fail-closed audit on serialized sent prompt text (not network telemetry).

    If the provider SDK mutates the body, use the *serialized outbound body*
    for the highest-confidence local check. This never asserts provider receipt.
    """
    if not isinstance(sent_prompt_text, str):
        raise ValueError("sent_prompt_text must be a string")
    canonical = canonical_llm_evidence_payload(brief)
    included = canonical in sent_prompt_text
    return {"evidence_identity": brief["report_identity"],
            "payload_sha256": sha256(canonical.encode("utf-8")).hexdigest(),
            "full_payload_present_in_local_request": included,
            "delivery_confirmed_by_provider": False,
            "truncated_in_local_request": not included,
            "explanation": "Local request equality audit only; actual provider delivery needs provider telemetry."}


def write_report(report: dict, path: str) -> None:
    """Write JSON atomically; callers choose a new, isolated output path."""
    from pathlib import Path
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temp.replace(target)
