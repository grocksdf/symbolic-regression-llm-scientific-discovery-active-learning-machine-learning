"""Sequential, re-evaluated Bank marginal search; never independent evidence.

All modes score the same remaining pool at each step. Random/diversity ignore
those scores for selection, so comparison budgets include those computations.
Selected sets are adaptive: these cross-fit scores are SEARCH objectives, not
unbiased estimates of final performance. No reporting/admission reader exists.
"""
from __future__ import annotations

import time
import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.stacking_diagnostics import fit_stacking_weights, mixture_log_density
from scripts.structured_feedback_loop import REFERENCE_BACKEND

MODES = ("random", "diversity", "bank_conditional")
CONTRACT = "adaptive-set-crossfit-marginal-search-v1"


def _weights(columns, seed):
    if columns.shape[1] == 1:
        return np.ones(1), 0
    w, _ = fit_stacking_weights(columns, seed=seed, random_starts=4)
    return w, 1


def _prediction(law, x):
    atoms = law.atoms(x)
    w = np.exp([a[3] for a in atoms])
    if not np.isclose(w.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError("normalized predictive mixture required")
    values = np.column_stack([a[0] for a in atoms]) @ w
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("nonfinite diversity fingerprint")
    scale = np.max(np.abs(values))
    if scale:
        values = values / scale
        values = values / np.linalg.norm(values)
    return values


def select_candidates(*, base, candidates, fit, left, right, row_ids,
                      slots, mode, seed, max_evaluations, publish=None):
    """candidates maps stable proposal IDs to training-fitted reference Laws.

    Refit mixture weights separately in each search fold for BOTH the selected
    set and its one-candidate expansion. Recompute remaining marginal values
    after each selection; never sum singleton gains or deploy search weights.
    """
    if (mode not in MODES or type(slots) is not int or slots < 1
            or type(seed) is not int or seed < 0
            or type(max_evaluations) is not int or max_evaluations < 0
            or fit.role is not DataRole.DEVELOPMENT
            or left.role is not DataRole.VALIDATION or right.role is not DataRole.VALIDATION):
        raise ValueError("fixed search configuration and typed roles required")
    groups = [tuple(row_ids[k]) for k in ("fit", "left", "right")]
    flat = sum(groups, ())
    if (any(not g for g in groups) or len(set(flat)) != len(flat)
            or any(not isinstance(v, str) or not v for v in flat)
            or any(len(g) != len(d.X) for g, d in zip(groups, (fit, left, right)))
            or any(a.row_fingerprints & b.row_fingerprints
                   for a, b in ((fit, left), (fit, right), (left, right)))):
        raise ValueError("search role identity/order overlap")
    ordered = sorted(candidates)
    if (any(not isinstance(k, str) or not k for k in ordered)
            or any(l.backend != REFERENCE_BACKEND for l in [base, *candidates.values()])):
        raise ValueError("identified reference predictive laws required")
    steps = min(slots, len(ordered))
    required = sum(len(ordered)-i for i in range(steps))
    if required > max_evaluations:
        raise ValueError("search budget insufficient before scoring")
    identities = {k: candidates[k].identity for k in ordered}
    expected_fit = digest({"data": fit.fingerprint, "row_ids": tuple(row_ids["fit"])})
    def check_fit(law):
        if law.children is None:
            if law.fit_identity != expected_fit:
                raise ValueError("search predictor fitted on undeclared rows")
        else:
            for child in law.children:
                check_fit(child)
    for law in [base, *candidates.values()]:
        check_fit(law)
    audit = {"schema": CONTRACT, "mode": mode, "base_identity": base.identity,
             "candidate_identities": identities, "row_ids": row_ids, "seed": seed,
             "max_evaluations": max_evaluations, "score_attempts": 0,
             "optimizer_fits": 0, "density_evaluations": 0, "steps": [],
             "selected_ids": [], "complete": False,
             "independent_evidence": False, "llm_calls": 0}
    def emit():
        if publish:
            import copy
            publish(copy.deepcopy(audit))
    start = time.perf_counter()
    try:
        all_laws = [base]+[candidates[k] for k in ordered]
        for law in all_laws:
            law._check_identity()
        matrices = []
        for d in (left, right):
            columns = []
            for law in all_laws:
                audit["density_evaluations"] += 1
                columns.append(law.logpdf(d))
            matrices.append(np.column_stack(columns))
        fingerprints = {k: _prediction(candidates[k], fit.X) for k in ordered}
        references = [_prediction(base, fit.X)]
        selected = []
        rng = np.random.default_rng(seed)
        for step in range(steps):
            current = [0]+[ordered.index(k)+1 for k in selected]
            base_scores = []
            for fold in (0, 1):
                w, cost = _weights(matrices[fold][:, current], seed)
                audit["optimizer_fits"] += cost
                base_scores.append(mixture_log_density(matrices[1-fold][:, current], w))
            observations = []
            for k in ordered:
                if k in selected:
                    continue
                audit["score_attempts"] += 1
                indices = current+[ordered.index(k)+1]
                gains = []
                for fold in (0, 1):
                    audit["optimizer_fits"] += 1
                    w, _ = _weights(matrices[fold][:, indices], seed)
                    gains.append(float(np.mean(mixture_log_density(matrices[1-fold][:, indices], w)-base_scores[fold])))
                if not np.all(np.isfinite(gains)):
                    raise FloatingPointError("nonfinite conditional search gain")
                observations.append({"candidate_id": k, "conditioned_on": list(selected),
                    "fold_gains": gains, "mean_gain": float(np.mean(gains)),
                    "prediction_distance": min(float(np.linalg.norm(fingerprints[k]-p)) for p in references)})
            if mode == "random":
                chosen = observations[int(rng.integers(len(observations)))]
            elif mode == "diversity":
                chosen = min(observations, key=lambda o: (-o["prediction_distance"], o["candidate_id"]))
            else:
                chosen = min(observations, key=lambda o: (-o["mean_gain"], o["candidate_id"]))
            selected.append(chosen["candidate_id"])
            references.append(fingerprints[chosen["candidate_id"]])
            audit["steps"].append({"step": step, "conditioning_component_ids":
                [all_laws[j].identity for j in current], "observations": observations,
                "selected_id": chosen["candidate_id"]})
            audit["selected_ids"] = list(selected)
            emit()
        for k in ordered:
            candidates[k]._check_identity()
            if candidates[k].identity != identities[k]:
                raise ValueError("candidate identity changed during search")
        base._check_identity()
        if base.identity != audit["base_identity"]:
            raise ValueError("base identity changed during search")
        audit["complete"] = True
        return tuple(selected), audit
    except Exception as error:
        audit["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        audit["wall_seconds"] = time.perf_counter()-start
        audit["identity"] = digest({k:v for k,v in audit.items() if k != "identity"})
        emit()
