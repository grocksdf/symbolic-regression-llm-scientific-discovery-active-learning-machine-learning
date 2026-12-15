"""Five descriptive views of one opened diagnosis snapshot for the R1 experiment.

The adapter verifies role isolation before calling this module. Only the returned
brief is for transport. The full report contains local row-level responses.
"""
from copy import deepcopy
from itertools import combinations, product
import math
import re

import numpy as np

from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.s2_probe_evidence_summary import summarize_probe_comparison


BRIEF_SCHEMA = "s2-multiview-brief-v1"
REPORT_SCHEMA = "s2-multiview-report-v1"
MIN_DISPLAY_COUNT = 4


def _finite(value, ndim, name):
    arr = np.asarray(value, dtype=float)
    if arr.ndim != ndim or not arr.size or not np.isfinite(arr).all():
        raise ValueError(f"{name} needs a nonempty finite {ndim}D array")
    return arr


def _mean(values):
    magnitude = max(abs(float(v)) for v in values)
    if magnitude == 0:
        return 0.
    return magnitude * (math.fsum(float(v) / magnitude for v in values) / len(values))


def _rmse(values):
    scale = float(np.max(np.abs(values)))
    return scale * float(np.sqrt(np.mean((values / scale) ** 2))) if scale else 0.


def _summary(values):
    if not len(values):
        return {"n": 0, "mean": None, "rmse": None}
    return {"n": len(values), "mean": _mean(values), "rmse": _rmse(values)}


def _round(value):
    if value is None:
        return None
    rounded = float(format(value, ".4g"))
    return rounded if math.isfinite(rounded) else float(value)


def _median(values):
    ordered = np.sort(values)
    n = len(ordered)
    return _mean((ordered[(n - 1) // 2], ordered[n // 2]))


def _fold_summaries(values, masks):
    return [_summary(values[mask]) for mask in masks]


def _fold_display(rows):
    return [[r["n"], _round(r["mean"]), _round(r["rmse"])]
            if r["n"] >= MIN_DISPLAY_COUNT else [r["n"], None, None] for r in rows]


def _fit_rows(examples, p):
    rows = []
    for example in examples:
        if set(example) != {"x", "y", "bank_location"}:
            raise ValueError("fit examples require x, y and bank_location")
        x = _finite(example["x"], 1, "fit x")
        y = _finite(example["y"], 0, "fit y").item()
        mu = _finite(example["bank_location"], 0, "fit bank_location").item()
        if x.shape != (p,) or not math.isfinite(y - mu):
            raise ValueError("fit examples must match the feature dimension and have finite residuals")
        rows.append(dict(x=x.tolist(), y=y, bank_location=mu, residual=y - mu))
    if not rows or len(rows) > 32:
        raise ValueError("one to 32 already-visible fit examples required")
    return rows


def _pointwise(X, y, mu, residual, ids, folds, masks, fit_rows):
    table = [[i, f, x.tolist(), float(obs), float(loc), float(r)]
             for i, f, x, obs, loc, r in zip(ids, folds, X, y, mu, residual, strict=True)]
    order = sorted(range(len(ids)), key=lambda j: (residual[j], ids[j]))
    ranks = sorted({int(q * (len(ids) - 1) + .5) for q in (0., .25, .5, .75, 1.)})
    fold_rows = _fold_summaries(residual, masks)
    fit_indices = sorted({0, len(fit_rows) // 2, len(fit_rows) - 1})
    full = {"columns": ["row_id", "fold", "x", "y", "location", "residual"],
            "rows": table, "residual": _summary(residual), "by_fold": fold_rows,
            "signed_residual_order_quantiles": [table[order[i]] for i in ranks],
            "quantile_rule": "Nearest rank on [0,n-1] at 0,.25,.5,.75,1; row ID breaks ties.",
            "displayed_fit_indices": fit_indices}
    examples = []
    for j in fit_indices:
        row = fit_rows[j]
        examples.append([[_round(a) for a in row["x"]], _round(row["y"]),
                         _round(row["bank_location"]), _round(row["residual"])])
    brief = {"in_sample_fit_x_y_location_residual": examples,
             "diagnosis_fold_n_mean_r_rms_r": _fold_display(fold_rows)}
    return full, brief


def _probe_view(diagnostic, p):
    language = diagnostic.get("probe_language", {})
    if ("union_probe_audit" in diagnostic or language.get("extended_positive_domain_only")
            or "equal_budget_replaced" in language):
        raise ValueError("R1 requires the original registered probe language")
    records = diagnostic["probe_evidence"]
    all_records = diagnostic["evaluated_probe_evidence"]
    for row in all_records:
        match = re.fullmatch(r"x(0|[1-9]\d*)(?:\^2|\*x(0|[1-9]\d*))?", row["probe"])
        if (not match or int(match[1]) >= p or match[2] is not None
                and not int(match[1]) < int(match[2]) < p):
            raise ValueError("probe outside the original registered language")
    if (len({r["probe"] for r in all_records}) != len(all_records)
            or any(r not in all_records for r in records)
            or (not diagnostic.get("unresolved_reason")
                and len(all_records) != language.get("evaluated_count", 0))):
        raise ValueError("evaluated probe records must cover the frozen original scoring")
    comparison = diagnostic.get("probe_competition")
    if comparison is None:
        comparison = {**summarize_probe_comparison(diagnostic), "scope": "reported_probes_only"}
    full = {"target": "common mixture-location score conditional on existing Bank support",
            "probe_language": deepcopy(language), "reported_records": deepcopy(records),
            "all_evaluated_records": deepcopy(all_records),
            "fully_scored_count": len(all_records), "not_in_brief": len(all_records) - min(2, len(records)),
            "competition": deepcopy(comparison), "projection": deepcopy(diagnostic.get("nuisance_projection")),
            "unresolved_reason": diagnostic.get("unresolved_reason")}
    brief = {"score": "location score beyond Bank support", "scored": len(all_records),
             "available": language.get("available_count"), "reported": len(records),
             "probe_fold_gains": [[r["probe"], [_round(v) for v in r["fold_relative_gains"]]]
                                  for r in records[:2]],
             "competition": comparison["status"],
             "unseparated": comparison["unseparated_competitors"][:2],
             "unseparated_n": len(comparison["unseparated_competitors"])}
    if comparison["scope"] != "all_evaluated_probes_before_display_truncation":
        brief["competition_scope"] = comparison["scope"]
    if full["unresolved_reason"]:
        brief["unresolved"] = full["unresolved_reason"]
    return full, brief


def _regional(X, residual, masks):
    cuts = [_median(col) for col in X.T]
    active = [j for j, cut in enumerate(cuts) if np.any(X[:, j] > cut) and np.any(X[:, j] <= cut)]
    groups = list(combinations(active, 2)) if len(active) > 1 else [(j,) for j in active]
    regions = []
    global_mean = _mean(residual)
    for axes in groups:
        for above in product((False, True), repeat=len(axes)):
            mask = np.ones(len(X), dtype=bool)
            for j, high in zip(axes, above, strict=True):
                mask &= (X[:, j] > cuts[j]) == high
            summary = _summary(residual[mask])
            regions.append({"axes": list(axes), "above_median": list(above), **summary,
                            "by_fold": [_summary(residual[mask & fm]) for fm in masks]})
    eligible = [r for r in regions if all(f["n"] >= MIN_DISPLAY_COUNT for f in r["by_fold"])]
    eligible.sort(key=lambda r: -abs(r["mean"] - global_mean))
    display = []
    for row in eligible[:2]:
        bounds = [[j, ">" if h else "<=", _round(cuts[j])]
                  for j, h in zip(row["axes"], row["above_median"], strict=True)]
        display.append([bounds, _fold_display(row["by_fold"])])
    return ({"diagnosis_medians": cuts, "cells": regions, "eligible": len(eligible),
             "display": "Largest absolute cell mean residual minus pooled mean. Require four rows per fold."},
            {"eligible_total": [len(eligible), len(regions)],
             "cell_bounds_fold_n_mean_r_rms_r": display})


def _shape_cuts(x):
    # Place boundaries at observed support points; never split a tied group.
    unique, counts = np.unique(x, return_counts=True)
    if len(unique) == 1:
        return []
    edges = np.cumsum(counts)[:-1]
    n_bins = min(3, len(unique))
    indices = {int(np.argmin(np.abs(edges - len(x) * q / n_bins))) for q in range(1, n_bins)}
    return [float(unique[j]) for j in sorted(indices)]


def _shape(X, residual, masks):
    records, eligible = [], []
    for j, x in enumerate(X.T):
        cuts = _shape_cuts(x)
        index = np.searchsorted(cuts, x, side="left")
        bins = []
        for k in range(len(cuts) + 1):
            mask = index == k
            bins.append({**_summary(residual[mask]), "by_fold": [_summary(residual[mask & m]) for m in masks]})
        row = {"axis": j, "upper_cuts": cuts, "bins": bins}
        records.append(row)
        if cuts and all(f["n"] >= MIN_DISPLAY_COUNT for b in bins for f in b["by_fold"]):
            eligible.append(row)
    display = []
    for row in eligible[:2]:
        display.append([row["axis"], [_round(v) for v in row["upper_cuts"]],
                        [[_round(f["mean"]) for f in b["by_fold"]] for b in row["bins"]]])
    return ({"axes": records, "display": "First two supported axes in input order; tied x values stay together."},
            {"eligible_axes": len(eligible), "axis_upper_cuts_then_bin_fold_mean_r": display})


def _spread_relation(spread, residual):
    if len(spread) < MIN_DISPLAY_COUNT:
        return None
    a, b = spread.copy(), np.abs(residual)
    scales = [float(np.max(a)), float(np.max(b))]
    if not all(scales):
        return None
    a, b = a / scales[0], b / scales[1]
    a -= np.mean(a)
    b -= np.mean(b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip((a @ b) / norm, -1., 1.)) if norm else None


def _atom_spread(locations, masses):
    # Scaling bounds the weighted variance calculation even for large offsets.
    active = masses > 0
    cp, w = locations[:, active], masses[active]
    scale = np.max(np.abs(cp), axis=1)
    z = cp / np.where(scale > 0, scale, 1.)[:, None]
    zm = z @ w
    mu = scale * zm
    spread = scale * np.sqrt(((z - zm[:, None]) ** 2) @ w)
    # Identical atoms denote an exact zero-spread point even with rounded masses.
    equal = np.all(cp == cp[:, :1], axis=1)
    mu[equal], spread[equal] = cp[equal, 0], 0.
    return mu, spread


def _bank_view(spread, residual, masks, masses):
    folds = [{"n": int(np.sum(m)), "mean_spread": _mean(spread[m]),
              "corr_spread_abs_residual": _spread_relation(spread[m], residual[m])} for m in masks]
    return ({"mixture_atom_masses": masses.tolist(), "between_location_sd": spread.tolist(),
             "by_fold": folds, "scope": "Between atom locations only; within-atom scales and tails excluded."},
            {"atoms": len(masses), "fold_mean_between_location_sd": [
                _round(row["mean_spread"]) if row["n"] >= MIN_DISPLAY_COUNT else None for row in folds],
             "fold_corr_sd_abs_r": [_round(row["corr_spread_abs_residual"]) for row in folds],
             "scope": "between-location spread only"})


def build_evidence(*, X, y, component_locations, weights, row_ids, fold_ids, bank_identity,
                   diagnosis_identity, fit_identity, diagnostic, fit_examples):
    """Return a local audit report and its compact prompt projection from verified inputs.

    The columns of component_locations correspond to predictive atom masses. The
    resulting weighted location is defined even if an atom has no finite mean.
    """
    X = _finite(X, 2, "X")
    y = _finite(y, 1, "y")
    cp = _finite(component_locations, 2, "component_locations")
    w = _finite(weights, 1, "weights")
    n, p = X.shape
    if y.shape != (n,) or cp.shape != (n, len(w)):
        raise ValueError("targets and predictive atom locations must be row aligned")
    mass_sum = math.fsum(w.tolist())
    if np.any(w < 0) or abs(mass_sum - 1.) > 5e-12:
        raise ValueError("finite nonnegative normalized predictive mixture masses required")
    ids = list(row_ids)
    if len(ids) != n or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != n:
        raise ValueError("unique row-aligned diagnosis IDs required")
    folds = np.asarray(fold_ids, dtype=object)
    if folds.shape != (n,):
        raise ValueError("row-aligned fold IDs required")
    labels = folds.tolist()
    if all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_)) for i in labels):
        labels = list(map(int, labels))
    elif not all(isinstance(i, str) and i for i in labels):
        raise ValueError("fold IDs must be homogeneous integers or nonempty strings")
    levels = sorted(set(labels))
    masks = [folds == value for value in levels]
    binding = (bank_identity, diagnosis_identity, fit_identity)
    if (not all(isinstance(v, str) and v for v in binding)
            or binding != (diagnostic["bank_identity"], diagnostic["diagnostic_data_identity"], diagnostic["fit_identity"])
            or ids != list(diagnostic["diagnostic_row_ids"]) or n != diagnostic["diagnostic_count"]
            or diagnostic["identity"] != digest({k: v for k, v in diagnostic.items() if k != "identity"})):
        raise ValueError("diagnosis, Bank, fitting data or diagnostic identity mismatch")
    fit_rows = _fit_rows(fit_examples, p)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mu, spread = _atom_spread(cp, w / mass_sum)
        residual = y - mu
        pairs = [_pointwise(X, y, mu, residual, ids, labels, masks, fit_rows), _probe_view(diagnostic, p),
                 _regional(X, residual, masks), _shape(X, residual, masks), _bank_view(spread, residual, masks, w)]
    views = {f"V{j}": pair[0] for j, pair in enumerate(pairs, 1)}
    commitments = {"x": digest(X.tolist()), "y": digest(y.tolist()), "locations": digest(cp.tolist()),
                   "masses": digest(w.tolist()), "ordered_rows": digest(ids), "folds": digest(labels),
                   "fit_examples": digest(fit_rows)}
    report = {"schema": REPORT_SCHEMA, "bank_identity": bank_identity,
              "diagnosis_identity": diagnosis_identity, "fit_identity": fit_identity,
              "diagnostic_identity": diagnostic["identity"], "input_hashes": commitments,
              "fold_order": levels, "n": n, "p": p, "views": views,
              "fit_example_count": len(fit_rows), "minimum_display_cell_rows_per_fold": MIN_DISPLAY_COUNT}
    report["identity"] = digest(report)
    brief = {"schema": BRIEF_SCHEMA, "report_identity": report["identity"],
             "diagnosis_fold_order": levels,
             "views": {f"V{j}": pair[1] for j, pair in enumerate(pairs, 1)},
             "reading": "r=y-weighted atom location. Fit rows in-sample. Diagnosis cells overlap; shape is marginal. Probe gains concern the location score. Views share data."}
    return report, brief


def conditional_scores(records):
    return {r['probe']: [None if g is None else float(f'{g:.8g}') for g in r['fold_relative_gains']]
            for r in records}


def pair_contrasts(report):
    """Keep a complete 2x2 contrast rather than isolated high-error quadrants."""
    groups = {}
    for cell in report['views']['V3']['cells']:
        if len(cell['axes']) == 2:
            groups.setdefault(tuple(cell['axes']), {})[tuple(cell['above_median'])] = cell
    out = []
    for axes, cells in groups.items():
        counts = [[row['n'] for row in cells[key]['by_fold']] for key in sorted(cells)]
        if min(n for cell_counts in counts for n in cell_counts) < 4:
            continue
        gaps = [
            sum((1 if a == b else -1) * cell['by_fold'][k]['mean'] for (a, b), cell in cells.items())
            for k in range(2)
        ]
        if gaps[0] * gaps[1] > 0:
            out.append({'axes': list(axes), 'median_cuts': [report['views']['V3']['diagnosis_medians'][j] for j in axes],
                        'fold_difference_of_differences': [float(f'{g:.8g}') for g in gaps],
                        'cell_order': 'low-low, low-high, high-low, high-high', 'cell_fold_n': counts})
    return sorted(out, key=lambda row: -min(map(abs, row['fold_difference_of_differences'])))


def compact_contrast_brief(baseline, report, fit_x):
    """Preserve fold scores for every evaluated original probe and label unassessed probes."""
    midpoint = fit_x.mean(axis=0)
    axes = np.flatnonzero(np.max(np.abs(fit_x-midpoint), axis=0) > 0)
    registered = ([f'x{i}' for i in axes] + [f'x{i}^2' for i in axes]
                  + [f'x{i}*x{j}' for i,j in combinations(axes,2)])
    records = report['views']['V2']['all_evaluated_records']
    evaluated = conditional_scores(records)
    if set(evaluated) - set(registered):
        raise ValueError('R1 evidence contains an unregistered probe')
    brief = deepcopy(baseline)
    brief['views']['V2'] = {
        'score':'two held-out relative gains beyond original Bank support, rounded',
        'evaluated_fold_gains':evaluated,
        'unassessed':[name for name in registered if name not in evaluated],
        'competition':baseline['views']['V2']['competition'],
    }
    brief['views']['V3']['pair_contrasts'] = pair_contrasts(report)[:2]
    return brief
