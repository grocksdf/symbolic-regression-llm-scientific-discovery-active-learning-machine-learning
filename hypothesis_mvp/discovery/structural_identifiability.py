"""IGASD H1 v1: finite-domain, fixed-support structural discrimination audit.

No candidate generation, query, admission, or posterior update authorization.
Exact expression identity, coefficient support identity and observational
resolution are different estimands. The Gaussian envelopes are conditional on
fixed independent designs, frozen supports, independent Gaussian observations
and externally known common noise; otherwise they are sensitivity diagnostics.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
from typing import Sequence

import numpy as np
from scipy.stats import chi2

from hypothesis_mvp.data.roles import (AcquisitionCovariates, DataRole,
                                       RoleDataset, covariate_fingerprint)
from hypothesis_mvp.pcpi.reference import (NormalInverseGammaPrior,
    budget_resolved_distance_threshold, design_matrix)
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support

SCHEMA = "igasd-h1-fixed-support-v1"
COEFFICIENT_POLICY = "discard-outer-amplitudes-freeze-inner-parameters-v1"
MAX_CANDIDATES = 32
MAX_ROWS = 10000
MAX_PAIR_ACTION_ROWS = 2_000_000


def _hash(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True,
                             allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    expression: str
    source: str
    origin: str = "deterministic"

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in
                   (self.candidate_id, self.expression, self.source, self.origin)):
            raise ValueError("candidate fields must be nonempty strings")
        if len(self.expression) > 4096 or len(self.candidate_id) > 256:
            raise ValueError("candidate text exceeds H1 budget")


@dataclass(frozen=True)
class H1Policy:
    measurement_budget: int
    noise_sd: float | None
    noise_provenance: str
    evidence_mode: str = "historical_descriptive"
    alpha: float = 0.05
    aggregate_separation: float = 1.0
    max_condition: float = 1e8

    def __post_init__(self):
        budget_resolved_distance_threshold(self.measurement_budget,
            aggregate_separation=self.aggregate_separation)
        if self.evidence_mode not in {"historical_descriptive", "fixed_design_known_noise"}:
            raise ValueError("unknown evidence mode")
        if not isinstance(self.noise_provenance, str) or not self.noise_provenance.strip():
            raise ValueError("explicit noise provenance required")
        if self.noise_sd is not None and (isinstance(self.noise_sd, bool) or
                not math.isfinite(self.noise_sd) or self.noise_sd <= 0):
            raise ValueError("noise scale must be positive finite, or None")
        if self.evidence_mode == "fixed_design_known_noise" and self.noise_sd is None:
            raise ValueError("known-noise mode needs externally known noise")
        if not (math.isfinite(self.alpha) and 0 < self.alpha < 1 and
                math.isfinite(self.max_condition) and self.max_condition > 1):
            raise ValueError("invalid H1 confidence or conditioning control")


@dataclass(frozen=True)
class H1Input:
    """The action surface intentionally exposes X only. Row IDs must come from
    a common source namespace; the caller must audit derived-data overlap.
    """
    refit: RoleDataset
    check: RoleDataset
    actions: AcquisitionCovariates | None
    refit_ids: tuple[str, ...]
    check_ids: tuple[str, ...]
    action_ids: tuple[str, ...]
    folds: tuple[int, ...]
    candidate_freeze_identity: str


def freeze_candidate_identity(candidates: Sequence[Candidate]) -> str:
    if not 2 <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError("H1 requires 2..32 registered candidates")
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate IDs")
    return _hash([asdict(c) for c in sorted(candidates, key=lambda c: c.candidate_id)])


def _validate(candidates, data, policy):
    if not isinstance(data.refit, RoleDataset) or data.refit.role is not DataRole.DEVELOPMENT:
        raise ValueError("refit requires DEVELOPMENT RoleDataset")
    if not isinstance(data.check, RoleDataset) or data.check.role is not DataRole.VALIDATION:
        raise ValueError("check requires VALIDATION RoleDataset")
    if data.actions is not None and not isinstance(data.actions, AcquisitionCovariates):
        raise ValueError("actions require response-free AcquisitionCovariates")
    if data.actions is None and (data.action_ids or policy.noise_sd is not None):
        raise ValueError("observation-only mode requires no action IDs and unknown noise")
    actions = data.actions.X if data.actions is not None else np.empty((0,data.refit.X.shape[1]))
    arrays = [data.refit.X, data.check.X, actions]
    if len({x.shape[1] for x in arrays}) != 1:
        raise ValueError("feature dimensions disagree")
    if any(len(x) > MAX_ROWS for x in arrays):
        raise ValueError("row budget exceeded; register a response-independent subset")
    if data.actions is not None and policy.measurement_budget > len(arrays[2]):
        raise ValueError("non-repeating measurement budget exceeds action pool")
    if math.comb(len(candidates), 2) * len(arrays[2]) > MAX_PAIR_ACTION_ROWS:
        raise ValueError("pair/action budget exceeded; register a smaller candidate pool")
    ids = (data.refit_ids, data.check_ids, data.action_ids)
    for x, row_ids in zip(arrays, ids, strict=True):
        if len(x) != len(row_ids) or any(not isinstance(v, str) or not v for v in row_ids):
            raise ValueError("row IDs must be aligned nonempty strings")
    flat = [v for group in ids for v in group]
    if len(set(flat)) != len(flat):
        raise ValueError("row ID overlap or duplicate action identity")
    if data.refit.row_fingerprints & data.check.row_fingerprints:
        raise ValueError("identical labelled rows overlap refit/check")
    if len(data.folds) != len(data.refit.X) or any(type(v) is not int for v in data.folds):
        raise ValueError("refit folds must be aligned integer labels")
    levels = sorted(set(data.folds))
    if not 2 <= len(levels) <= 5 or min(data.folds.count(v) for v in levels) < 2:
        raise ValueError("require 2..5 nonempty folds with at least two rows each")
    expected = freeze_candidate_identity(candidates)
    if data.candidate_freeze_identity != expected:
        raise ValueError("candidate identity does not match frozen list")
    return {"candidates": expected, "refit": data.refit.fingerprint,
            "check": data.check.fingerprint, "actions": data.actions.source_fingerprint if data.actions is not None else None,
            "row_ids": _hash(ids), "folds": _hash(data.folds),
            "policy": _hash(asdict(policy))}


# Deliberately bounded, exact rational polynomial proof. No eval, sympify,
# unrestricted expansion, or cancellation of variable denominators.
def _polynomial(expression, n_features):
    zero = (0,) * n_features
    def bounded(poly):
        poly = {k: v for k, v in poly.items() if v}
        if len(poly) > 128 or any(sum(k) > 12 or v.numerator.bit_length() > 256
                or v.denominator.bit_length() > 256 for k, v in poly.items()):
            raise ValueError("polynomial proof budget")
        return poly
    def add(a, b, sign=1):
        out = dict(a)
        for k, v in b.items(): out[k] = out.get(k, Fraction(0)) + sign * v
        return bounded(out)
    def mul(a, b):
        if len(a)*len(b) > 4096: raise ValueError("polynomial proof budget")
        out = {}
        for k, v in a.items():
            for l, w in b.items():
                p = tuple(i+j for i,j in zip(k,l,strict=True))
                out[p] = out.get(p, Fraction(0)) + v*w
        return bounded(out)
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return bounded({zero: Fraction(node.value)})
        if isinstance(node, ast.Name) and node.id in {f"x{i}" for i in range(n_features)}:
            return {tuple(int(node.id == f"x{i}") for i in range(n_features)): Fraction(1)}
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
            return {k: v*(-1 if isinstance(node.op,ast.USub) else 1) for k,v in walk(node.operand).items()}
        if isinstance(node, ast.BinOp):
            a = walk(node.left)
            if isinstance(node.op, ast.Pow):
                if not isinstance(node.right,ast.Constant) or type(node.right.value) is not int or not 1 <= node.right.value <= 4:
                    raise ValueError("unsupported proof exponent")
                out = {zero: Fraction(1)}
                for _ in range(node.right.value): out = mul(out,a)
                return out
            b = walk(node.right)
            if isinstance(node.op,ast.Add): return add(a,b)
            if isinstance(node.op,ast.Sub): return add(a,b,-1)
            if isinstance(node.op,ast.Mult): return mul(a,b)
            if isinstance(node.op,ast.Div) and set(b)=={zero} and b[zero]:
                return bounded({k:v/b[zero] for k,v in a.items()})
        raise ValueError("outside exact proof language")
    try:
        root = ast.parse(expression, mode="eval")
        if len(list(ast.walk(root))) > 512: return None
        return walk(root.body)
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return None


def fixed_formula_relation(left: Candidate, right: Candidate, n_features: int) -> str:
    a, b = _polynomial(left.expression, n_features), _polynomial(right.expression, n_features)
    if a is not None and b is not None:
        return "proved_equal_real_polynomials" if a == b else "different_real_polynomials"
    # Text identity does not claim nonempty domain or model-family identity.
    if left.expression == right.expression:
        return "identical_expression_text"
    return "symbolic_equivalence_unknown"


@dataclass
class _Fit:
    beta: np.ndarray
    pinv: np.ndarray
    check: np.ndarray
    action: np.ndarray
    scale: np.ndarray
    condition: float


def _fit(a, y, check, action, max_condition):
    # Pure column scaling (no unregistered intercept). Retain joint linear map
    # from the *same* observed y for pairwise uncertainty, not independent fits.
    scale = np.max(np.abs(a), axis=0)
    if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
        raise ValueError("zero or invalid design column")
    d = a/scale
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    if len(s) != d.shape[1] or s[-1] <= 0 or s[0]/s[-1] > max_condition:
        raise ValueError("rank-deficient or ill-conditioned refit")
    pinv = (vt.T / s) @ u.T
    beta = pinv @ y
    c, q = check/scale, action/scale
    if not all(np.all(np.isfinite(v)) for v in (pinv,beta,c,q,beta/scale)):
        raise FloatingPointError("nonfinite refit")
    return _Fit(beta,pinv,c,q,scale,float(s[0]/s[-1]))


def _adequacy(fit, y, sigma, alpha):
    # Under a fixed correctly specified linear family and known iid Gaussian
    # noise, z has covariance I+KK^T. Thin QR/SVD avoids dense row covariance.
    z = (y-fit.check@fit.beta)/sigma
    r = np.linalg.qr(fit.pinv.T,mode="reduced")[1]
    k = fit.check@r.T
    u,s,_ = np.linalg.svd(k,full_matrices=False)
    proj = u.T@z
    rem = z-u@proj
    stat = float(rem@rem+np.sum((proj/np.hypot(1.,s))**2))
    p = float(chi2.sf(stat,len(y)))
    if not math.isfinite(stat) or not math.isfinite(p):
        raise FloatingPointError("nonfinite adequacy statistic")
    return {"chi_square":stat,"df":len(y),"p_value":p,"alpha":alpha,
            "status":"rejected" if p < alpha else "not_rejected"}


def _gap(left, right, domain, sigma, alpha):
    # A joint linear Gaussian confidence ellipsoid covers all registered rows
    # simultaneously for this pair/refit. A union bound covers pairs/refits.
    a,b = getattr(left,domain),getattr(right,domain)
    r = np.linalg.qr(np.vstack((left.pinv,right.pinv)).T,mode="reduced")[1]
    factor = np.concatenate((a,-b),axis=1)@r.T
    delta = np.abs((a@left.beta-b@right.beta)/sigma)
    radius = math.sqrt(float(chi2.isf(alpha,r.shape[0])))*np.linalg.norm(factor,axis=1)
    lower,upper = np.maximum(0.,delta-radius),delta+radius
    if not all(np.all(np.isfinite(v)) for v in (delta,lower,upper)):
        raise FloatingPointError("nonfinite pair envelope")
    return delta,lower,upper


def _envelope(rows, budget=None):
    # Fold-specific projections may differ if a family is misspecified; use
    # the worst envelope rather than treating folds as independent replicates.
    point = rows[0][0]
    lower = np.min([r[1] for r in rows],axis=0)
    upper = np.max([r[2] for r in rows],axis=0)
    def rms(v): return float(np.linalg.norm(v)/math.sqrt(len(v)))
    report = {"full_fit_rms":rms(point),"lower_rms":rms(lower),"upper_rms":rms(upper)}
    if budget is not None:
        # Best non-repeating *static* batch separation in the finite pool.
        # This is not EIG or a claim about adaptive acquisition.
        report.update({"best_budget_point_estimate":float(np.linalg.norm(np.sort(point)[-budget:])),
                       "best_budget_lower":float(np.linalg.norm(np.sort(lower)[-budget:])),
                       "best_budget_upper":float(np.linalg.norm(np.sort(upper)[-budget:])),
                       "pointwise_lower":lower.tolist(),"pointwise_upper":upper.tolist()})
    if not all(math.isfinite(v) for v in report.values() if isinstance(v,float)):
        raise FloatingPointError("nonfinite aggregate envelope")
    return report


def _resolution(low,high,threshold):
    if low > threshold: return "above_resolution"
    if high < threshold: return "below_resolution"
    return "unresolved"


def analyze(candidates: Sequence[Candidate], data: H1Input, policy: H1Policy) -> dict:
    """Compare all registered candidates; unsupported/failed rows stay unknown.

    Candidates generated from the refit responses, unknown noise laws, clustered
    observations or adaptively chosen checks do not justify inferential claims.
    The evidence_mode is a caller declaration, not a certificate of independence.
    """
    candidates = tuple(sorted(candidates,key=lambda c:c.candidate_id))
    identity = _validate(candidates,data,policy)
    n_features = data.refit.X.shape[1]
    fold_labels = np.array(data.folds)
    masks = [np.ones(len(fold_labels),dtype=bool)]+[fold_labels!=v for v in sorted(set(data.folds))]
    alpha_fit = policy.alpha/2/len(candidates)
    alpha_pair = policy.alpha/2/(math.comb(len(candidates),2)*len(masks))
    threshold = budget_resolved_distance_threshold(policy.measurement_budget,
        aggregate_separation=policy.aggregate_separation)
    records, fits, supports = {},{},{}
    for c in candidates:
        row = records[c.candidate_id] = {**asdict(c),"status":"unresolved","support":None}
        try:
            terms = compile_fixed_formula_support(c.expression,n_features)
            supports[c.candidate_id]=terms
            row["support"]=list(terms)
            a,b = [design_matrix(x,terms) for x in (data.refit.X,data.check.X)]
            q = design_matrix(data.actions.X,terms) if data.actions is not None else np.empty((0,len(terms)))
            fitted = [_fit(a[m],data.refit.y[m],b,q,policy.max_condition) for m in masks]
            if policy.noise_sd is None:
                row["adequacy"]={"status":"unknown_noise"}
            else:
                row["adequacy"]=_adequacy(fitted[0],data.check.y,policy.noise_sd,alpha_fit)
            row.update(status="evaluated",max_condition=max(f.condition for f in fitted),
                       outer_coefficients=(fitted[0].beta/fitted[0].scale).tolist(),
                       check_mse=float(np.mean((data.check.y-b@(fitted[0].beta/fitted[0].scale))**2)))
            if not math.isfinite(row["check_mse"]): raise FloatingPointError("nonfinite MSE")
            fits[c.candidate_id]=fitted
        except (ValueError, SyntaxError, FloatingPointError, OverflowError, np.linalg.LinAlgError, RecursionError) as exc:
            row.update(status="unresolved",reason=str(exc)[:240])
            row.pop("check_mse",None)
            row.pop("outer_coefficients",None)
            row["adequacy"]={"status":"unknown"}
    pairs=[]
    for c,d in combinations(candidates,2):
        i,j=c.candidate_id,d.candidate_id
        p={"left":i,"right":j,"fixed_formula_relation":fixed_formula_relation(c,d,n_features),
           "refit_support_relation":("same_compiled_support" if i in supports and j in supports and supports[i]==supports[j]
               else "different_compiled_support" if i in supports and j in supports else "unknown"),
           "observed_resolution":"unknown","action_budget_resolution":"unknown","status":"unresolved"}
        pairs.append(p)
        if i not in fits or j not in fits:
            p["reason"]="candidate_not_evaluable"; continue
        if policy.noise_sd is None:
            # Raw distances remain useful without inventing an observation
            # scale. No calibrated resolution decision is issued.
            try:
                for domain in (("check","action") if data.actions is not None else ("check",)):
                    rms=[]
                    for l,r in zip(fits[i],fits[j],strict=True):
                        delta=getattr(l,domain)@l.beta-getattr(r,domain)@r.beta
                        rms.append(float(np.linalg.norm(delta)/math.sqrt(len(delta))))
                    if not all(math.isfinite(v) for v in rms):
                        raise FloatingPointError("nonfinite raw mean gap")
                    p[f"raw_{domain}_mean_gap"]={"full_fit_rms":rms[0],"refit_min_rms":min(rms),"refit_max_rms":max(rms)}
            except (FloatingPointError,OverflowError,ValueError) as exc:
                p["raw_gap_failure"]=str(exc)[:240]
            p["reason"]="unknown_observation_noise"; continue
        try:
            observed=_envelope([_gap(l,r,"check",policy.noise_sd,alpha_pair) for l,r in zip(fits[i],fits[j],strict=True)])
            action=_envelope([_gap(l,r,"action",policy.noise_sd,alpha_pair) for l,r in zip(fits[i],fits[j],strict=True)],policy.measurement_budget)
            p.update(observed=observed,action=action,
                observed_resolution=_resolution(observed["lower_rms"],observed["upper_rms"],threshold),
                action_budget_resolution=_resolution(action["best_budget_lower"],action["best_budget_upper"],policy.aggregate_separation),status="evaluated")
            p["both_not_rejected"]=all(records[k]["adequacy"]["status"]=="not_rejected" for k in (i,j))
            p["point_estimate_action_resolution"]=_resolution(action["best_budget_point_estimate"],action["best_budget_point_estimate"],policy.aggregate_separation)
            p["handoff_status"]=("potential_competing_pair" if p["both_not_rejected"]
                and p["refit_support_relation"]=="different_compiled_support"
                and p["action_budget_resolution"]=="above_resolution" else "no_supported_handoff")
        except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError) as exc:
            p["reason"]=str(exc)[:240]
    rejected=sum(r["adequacy"]["status"]=="rejected" for r in records.values())
    unknown=sum(r["adequacy"]["status"] not in {"rejected","not_rejected"} for r in records.values())
    if rejected==len(records): adequacy="all_tested_rejected"
    elif rejected and rejected+unknown==len(records): adequacy="all_evaluable_rejected_others_unknown"
    elif unknown==len(records): adequacy="unknown"
    else: adequacy="at_least_one_not_rejected"
    return {"schema":SCHEMA,"identities":identity,"policy":asdict(policy),
        "coefficient_policy":COEFFICIENT_POLICY,"evidence_mode":policy.evidence_mode,
        "conditional_assumptions":"Frozen supports independent of refit/check noise; fixed designs; independent known homoscedastic Gaussian noise. Caller must verify provenance. Otherwise descriptive only.",
        "interval_target":"Fold-specific least-squares projected mean gaps; conservative simultaneous envelope, not true-law posterior or proof of global identifiability.",
        "observed_rms_resolution":threshold if policy.noise_sd is not None else None,
        "action_batch_resolution":policy.aggregate_separation if data.actions is not None else None,
        "adequacy_status":adequacy,"candidate_count":len(candidates),"pair_count":len(pairs),
        "evaluated_candidates":len(fits),"rejected_candidates":rejected,"unknown_adequacy_candidates":unknown,
        "action_ids":list(data.action_ids),"candidates":list(records.values()),"pairs":pairs,
        "potential_competing_pairs":sum(p.get("handoff_status")=="potential_competing_pair" for p in pairs),
        "handoff_boundary":"Potential pairs are descriptive H1 outputs, not measurement authorization or proven structure discrimination; no automatic class merging.",
        "reference_formula_read":False,"query_authorized":False,"heldout_opened":False,
        "claim_boundary":"Nonrejection is not truth. Pairwise resolution is not a transitive mathematical equivalence relation. No automatic pruning, query, or admission. Historical adaptive candidates have no nominal coverage guarantee."}


def pcpi_reference_view(candidates, data: H1Input, policy: H1Policy,
                        prior: NormalInverseGammaPrior) -> dict:
    """Optional finite reference-PCPI bridge; separate estimand from H1.

    Reuse the repository's actual posterior and operational partition. Merge
    only identical *compiled supports* under the explicitly declared policy;
    preserve every alias/source. Uniform prior per unique support, not per
    proposal frequency. No posterior is manufactured from Stacking weights.
    """
    from hypothesis_mvp.discovery.pcpi_adapter import (freeze_expanded_formula_model,
                                                       freeze_discovery_target)
    identities = _validate(candidates,data,policy)
    if not isinstance(prior,NormalInverseGammaPrior): raise TypeError("explicit PCPI prior required")
    groups={}
    domain = data.actions.X if data.actions is not None else data.check.X
    for c in sorted(candidates,key=lambda c:c.candidate_id):
        terms=compile_fixed_formula_support(c.expression,data.refit.X.shape[1])
        # No silent dropping; an undefined member blocks this optional view.
        for x in (data.refit.X,data.check.X,domain): design_matrix(x,terms)
        groups.setdefault(terms,[]).append(c)
    reps=[{"expression":v[0].expression,"source":v[0].source,"origin":v[0].origin} for v in groups.values()]
    model=freeze_expanded_formula_model(reps,n_features=data.refit.X.shape[1],prior=prior,
        exploration_identity=identities["candidates"],coefficient_policy=COEFFICIENT_POLICY,minimum_supports=1)
    target=freeze_discovery_target(model,data.refit,domain,measurement_budget=policy.measurement_budget,
                                   expected_model_identity=model.stable_hash)
    posterior=target.initial_posterior
    rows=[]
    for idx,member in enumerate(posterior.members):
        s=member.structure
        rows.append({"structure_id":s.structure_id,"probability":member.probability,
                     "prior_probability":s.prior_probability,"class_id":target.partition.class_ids[target.partition.structure_to_class[idx]],
                     "aliases":[asdict(c) for c in groups[s.basis_terms]]})
    return {"schema":"igasd-h1-pcpi-reference-view-v1","model_identity":model.stable_hash,
            "bank_hash":model.bank.stable_hash,"refit_identity":data.refit.fingerprint,
            "action_identity":target.action_domain_identity if data.actions is not None else None,
            "partition_domain":"registered_actions" if data.actions is not None else "historical_check_covariates_only",
            "partition_identity":target.partition.stable_hash,
            "prior":prior.to_dict(),"probability_sum":posterior.probability_sum,"structures":rows,
            "operational_classes":[{"class_id":c,"probability":p} for c,p in zip(target.partition.class_ids,target.partition.class_probabilities,strict=True)],
            "claim_boundary":"Conditional finite candidate-support posterior under supplied PCPI prior; not a posterior over all true scientific laws; check responses excluded from fit; operational classes differ from H1 pair envelopes.","query_authorized":False}
