"""Opt-in two-fidelity search adapter over a shared, frozen candidate pool.

This is a prospective development mechanism, not a registered experiment or an
efficacy claim. Existing runners/default policies are unchanged. The caller must
provide training-only fitted prediction fingerprints and a scoped scoring
oracle. No provider, reporting reader, admission reader, or stored full score
table is accepted here. Full-score eligibility is frozen before full scores.

BCDS uses a Pareto shortlist of cheap cross-fit gain and predictive diversity.
Its low-fidelity ranking validity must be measured before efficacy claims; it is
not a guarantee that early screening preserves the best complete-pool candidate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Callable

import numpy as np

from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support

SCHEMA = "bank-conditional-two-fidelity-search-v1"
MODES = ("random", "diversity", "bcds")


def _ids(values, name):
    result = tuple(values)
    if (not result or any(not isinstance(v, str) or not v for v in result)
            or len(set(result)) != len(result)):
        raise ValueError(f"nonempty unique {name} required")
    return result


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    expression: str
    support: tuple[str, ...]
    prediction: tuple[float, ...]


@dataclass(frozen=True)
class FrozenPool:
    bank_identity: str
    fitting_identity: str
    n_features: int
    candidates: tuple[Candidate, ...]
    bank_predictions: tuple[tuple[float, ...], ...]
    fingerprint_row_ids: tuple[str, ...]
    search_row_ids: tuple[str, ...]
    forbidden_row_ids: tuple[str, ...]
    shared_feature_cost_units: int
    rejected: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if (not isinstance(self.bank_identity,str) or not self.bank_identity
                or not isinstance(self.fitting_identity,str) or not self.fitting_identity
                or type(self.n_features) is not int or self.n_features < 1
                or type(self.shared_feature_cost_units) is not int or self.shared_feature_cost_units < 0):
            raise ValueError('invalid frozen pool identity or cost')
        for values in (self.fingerprint_row_ids,self.search_row_ids,self.forbidden_row_ids):
            if type(values) is not tuple:raise ValueError('immutable row identities required')
            _ids(values,'scope')
        if (set(self.fingerprint_row_ids)&set(self.search_row_ids)
                or (set(self.fingerprint_row_ids)|set(self.search_row_ids))&set(self.forbidden_row_ids)):
            raise ValueError('fitting/search/independent roles overlap')
        if type(self.candidates) is not tuple or not self.candidates:
            raise ValueError('immutable nonempty candidate pool required')
        _ids((c.candidate_id for c in self.candidates),'candidate IDs')
        supports=[]
        for candidate in self.candidates:
            if (not isinstance(candidate,Candidate) or type(candidate.support) is not tuple
                    or candidate.support!=compile_fixed_formula_support(candidate.expression,self.n_features)
                    or type(candidate.prediction) is not tuple
                    or len(candidate.prediction)!=len(self.fingerprint_row_ids)
                    or not np.all(np.isfinite(candidate.prediction))):
                raise ValueError('invalid immutable candidate support or fingerprint')
            supports.append(candidate.support)
        if len(set(supports))!=len(supports):raise ValueError('duplicate frozen support')
        if (type(self.bank_predictions) is not tuple or not self.bank_predictions
                or any(type(p) is not tuple or len(p)!=len(self.fingerprint_row_ids)
                       or not np.all(np.isfinite(p)) for p in self.bank_predictions)
                or type(self.rejected) is not tuple
                or any(type(r) is not tuple or len(r)!=2 for r in self.rejected)):
            raise ValueError('immutable aligned bank fingerprints and rejections required')

    @property
    def identity(self):
        return digest(asdict(self))


def freeze_pool(*, entries, n_features, core_expressions, bank_predictions,
                bank_identity, fitting_identity, fingerprint_row_ids,
                search_row_ids, forbidden_row_ids, shared_feature_cost_units):
    """Only exact compiler support duplicates are excluded, never correlations.

    All outer coefficients must obey the existing fixed-inner/refitted-outer
    parameterization. A fitted fingerprint may be predictively similar without
    denoting mathematical equivalence. Its construction cost is recorded once,
    and is a common input cost of every policy rather than free BCDS information.
    """
    fp = _ids(fingerprint_row_ids, "fingerprint IDs")
    search = _ids(search_row_ids, "search IDs")
    forbidden = _ids(forbidden_row_ids, "independent IDs")
    if (set(fp) & set(forbidden) or set(search) & set(forbidden)
            or not isinstance(bank_identity, str) or not bank_identity
            or not isinstance(fitting_identity, str) or not fitting_identity
            or type(n_features) is not int or n_features < 1
            or type(shared_feature_cost_units) is not int or shared_feature_cost_units < 0):
        raise ValueError("invalid scope, identity, or feature cost")
    bank = np.asarray(bank_predictions, dtype=float)
    if bank.ndim != 2 or bank.shape[1] != len(fp) or not len(bank) or not np.all(np.isfinite(bank)):
        raise ValueError("finite bank prediction fingerprints required")
    core = {compile_fixed_formula_support(e, n_features) for e in core_expressions}
    if not core:
        raise ValueError("nonempty protected core required")
    # Stable IDs break equivalent-support ties before any scores are visible.
    raw = [dict(e) for e in entries]
    if any(set(e) != {"candidate_id", "expression", "prediction"} for e in raw):
        raise ValueError("pool may contain only identity, expression, and training prediction")
    _ids((e["candidate_id"] for e in raw), "candidate IDs")
    candidates, rejected, seen = [], [], set(core)
    for e in sorted(raw, key=lambda e:e["candidate_id"]):
        support = compile_fixed_formula_support(e["expression"], n_features)
        pred = np.asarray(e["prediction"], dtype=float)
        if pred.shape != (len(fp),) or not np.all(np.isfinite(pred)):
            raise ValueError("finite aligned candidate fingerprint required")
        if support in seen:
            rejected.append((e["candidate_id"], "exact_existing_fixed_support"))
            continue
        seen.add(support)
        candidates.append(Candidate(e["candidate_id"], e["expression"], support, tuple(map(float, pred))))
    if not candidates:
        raise ValueError("no distinct candidates; do not refill or replace proposals")
    return FrozenPool(bank_identity, fitting_identity, n_features, tuple(candidates),
                      tuple(tuple(map(float, p)) for p in bank), fp, search, forbidden,
                      shared_feature_cost_units, tuple(rejected))


@dataclass(frozen=True)
class SearchBudget:
    low_slots: int
    full_slots: int
    low_cost_units: int
    full_cost_units: int

    def __post_init__(self):
        if (any(type(v) is not int or v <= 0 for v in asdict(self).values())
                or self.full_slots > self.low_slots
                or self.low_cost_units >= self.full_cost_units):
            raise ValueError("positive fixed two-fidelity budgets required")

    @property
    def total_units(self):
        return self.low_slots*self.low_cost_units + self.full_slots*self.full_cost_units


@dataclass(frozen=True)
class ScoreObservation:
    candidate_id: str
    pool_identity: str
    scoring_identity: str
    fidelity: str
    row_ids: tuple[str, ...]
    gain: float
    cost_units: int


class SearchFailure(RuntimeError):
    """Terminal callback/identity/numerical failure, with consumed-budget audit."""
    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def _unit_prediction(values):
    # Remove response scale only. Opposite signs and offsets remain distinguishable.
    values = np.asarray(values, dtype=float)
    scale = np.max(np.abs(values))
    if not scale:
        return values
    vector = values/scale
    return vector/np.linalg.norm(vector)


def _distance(candidate, references):
    q = _unit_prediction(candidate.prediction)
    return min(float(np.linalg.norm(q-_unit_prediction(r))) for r in references)


def run_search(pool: FrozenPool, *, mode: str, seed: int, budget: SearchBudget,
               low_scoring_identity: str, full_scoring_identity: str,
               low_row_ids, full_row_ids,
               score: Callable[[Candidate, str], ScoreObservation], publish=None):
    """Search only; returns full-scored primary candidates for later admission.

    Each policy pays the same low/full quotas on the same initial screened subset.
    Random ignores cheap gains; diversity uses only training fingerprints; BCDS
    uses gain/diversity Pareto fronts. Full gains never change current eligibility.
    Callback cost units must match the declared accounting convention exactly.
    Units are not a claim of equal wall-clock or model fitting counts.
    """
    if not isinstance(pool,FrozenPool) or not isinstance(budget,SearchBudget):
        raise ValueError('typed frozen pool and budget required')
    scoped_rows={'low':_ids(low_row_ids,'low-fidelity rows'),
                 'full':_ids(full_row_ids,'full-fidelity rows')}
    if (any(not set(ids).issubset(pool.search_row_ids) or set(ids)&set(pool.forbidden_row_ids)
            for ids in scoped_rows.values()) or not set(scoped_rows['low']) < set(scoped_rows['full'])):
        raise ValueError('fixed nested low/full search rows required')
    if (mode not in MODES or type(seed) is not int or seed < 0
            or not isinstance(low_scoring_identity, str) or not low_scoring_identity
            or not isinstance(full_scoring_identity, str) or not full_scoring_identity
            or low_scoring_identity == full_scoring_identity
            or budget.low_slots > len(pool.candidates)):
        raise ValueError("invalid mode, scoring identity, seed, or insufficient frozen pool")
    identity = pool.identity
    # Both streams are independent of callback values and policy execution order.
    screening_rng = np.random.default_rng(seed)
    ranking_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    ordered = sorted(pool.candidates, key=lambda c:c.candidate_id)
    screened = [ordered[int(i)] for i in screening_rng.permutation(len(ordered))[:budget.low_slots]]
    audit = {"schema":SCHEMA, "mode":mode, "seed":seed, "pool_identity":identity,
             "budget":asdict(budget), "shared_feature_cost_units":pool.shared_feature_cost_units,
             "scoring_identities":{"low":low_scoring_identity,"full":full_scoring_identity},
             "scoring_row_ids":scoped_rows,
             "charged_search_units":0,"score_attempts":[],"observations":[],
             "screened_ids":[c.candidate_id for c in screened],"selected_ids":[],
             "protocol_complete":False,"provider_calls":0,
             "claim_boundary":"Experimental search adapter only; independent admission is still required."}
    def emit(stage):
        if publish is not None:
            # Never expose mutable selection state to a sink.
            import copy
            publish(stage, copy.deepcopy(audit))
    def observe(candidate, fidelity):
        cost = budget.low_cost_units if fidelity == "low" else budget.full_cost_units
        expected = low_scoring_identity if fidelity == "low" else full_scoring_identity
        audit["charged_search_units"] += cost  # Failed attempts retain their reservation.
        audit["score_attempts"].append({"candidate_id":candidate.candidate_id,"fidelity":fidelity,"cost_units":cost})
        emit("before_score")
        started=time.perf_counter()
        try:
            observation = score(candidate, fidelity)
        finally:
            audit['score_attempts'][-1]['wall_time_seconds']=time.perf_counter()-started
        if (not isinstance(observation, ScoreObservation)
                or observation.candidate_id != candidate.candidate_id
                or observation.pool_identity != identity or observation.scoring_identity != expected
                or observation.fidelity != fidelity or type(observation.cost_units) is not int
                or observation.cost_units != cost or isinstance(observation.gain,(bool,np.bool_))
                or not math.isfinite(observation.gain)):
            raise ValueError("scoring observation identity, finite gain, or cost mismatch")
        ids = _ids(observation.row_ids, "scoring rows")
        if ids != scoped_rows[fidelity]:
            raise ValueError("score rows/order differ from frozen fidelity allocation")
        audit["observations"].append(asdict(observation))
        return observation.gain
    try:
        emit("pool_frozen")
        gains = {c.candidate_id:observe(c, "low") for c in screened}
        remaining = list(screened)
        chosen = []
        references = list(pool.bank_predictions)
        while len(chosen) < budget.full_slots:
            if mode == "random":
                eligible = remaining
            else:
                distances = {c.candidate_id:_distance(c, references) for c in remaining}
                if mode == "diversity":
                    best = max(distances.values())
                    eligible = [c for c in remaining if distances[c.candidate_id] == best]
                else:
                    eligible = [c for c in remaining if not any(
                        gains[o.candidate_id] >= gains[c.candidate_id]
                        and distances[o.candidate_id] >= distances[c.candidate_id]
                        and (gains[o.candidate_id] > gains[c.candidate_id]
                             or distances[o.candidate_id] > distances[c.candidate_id]) for o in remaining)]
            winner = eligible[int(ranking_rng.integers(len(eligible)))]
            chosen.append(winner);remaining.remove(winner);references.append(winner.prediction)
        audit["selected_ids"] = [c.candidate_id for c in chosen]
        audit["selection_identity"] = digest({"pool":identity,"mode":mode,"seed":seed,
            "budget":asdict(budget),"selected_ids":audit["selected_ids"],
            "scoring_identities":audit['scoring_identities'],"scoring_row_ids":scoped_rows,
            "low_observations":audit["observations"]})
        emit("selection_frozen")
        for candidate in chosen:
            observe(candidate, "full")
        assert audit["charged_search_units"] == budget.total_units
        audit["protocol_complete"] = True
        emit("search_complete")
        return audit
    except Exception as error:
        audit["failure"] = {"type":type(error).__name__,"message":str(error)}
        emit("search_failed")
        raise SearchFailure("terminal search failure; no retry, replacement, or zero imputation", audit) from error
