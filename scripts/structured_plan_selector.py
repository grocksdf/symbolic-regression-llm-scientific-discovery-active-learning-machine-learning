"""Select typed edit intentions before executing their replacement expressions.

This is a small paired conjugate working regression, not a scientific posterior
or calibrated utility certificate. Each primary/control pair contributes one
mean two-fold contrast. Independent admission/reporting outcomes are not inputs.
The parent, site, materials and operation are visible; executed formulas and LLM
self-rated scores are deliberately absent from the feature map.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np

from hypothesis_mvp.discovery.paired_edit_policy import _validated_state
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.structured_edit_protocol import EditPlan, validate_plan

SCHEMA = "preexecution-structured-plan-selector-v1"
FEATURE_NAMES = ("op_add", "op_multiply", "op_new_skeleton", "site_ast_fraction",
                 "normalized_site_depth", "material_catalog_fraction")
DIMENSION = len(FEATURE_NAMES)
FEATURE_IDENTITY = digest([SCHEMA, FEATURE_NAMES])
KEEP_REASONS = frozenset({"formula_undefined_on_registered_domain", "nonfinite_formula_design",
                         "duplicate_support", "invalid_execution_contract", "unsafe_expression",
                         "reference_rank_deficient","reference_degrees_of_freedom","reference_residual_unresolved"})


def plan_features(plan, catalog, *, context_identity):
    """Response-free plan descriptors; no realized-expression look-ahead."""
    validate_plan(plan, catalog, context_identity=context_identity)
    parent = next(p for p in catalog["parents"] if p["parent_index"] == plan.parent_index)
    site = next(s for s in parent["sites"] if tuple(s["path"]) == plan.site_path)
    depth = len(plan.site_path)
    features = tuple(float(plan.operation == op) for op in ("add", "multiply", "new_skeleton")) + (
        float(site["ast_size"] / parent["ast_size"]), depth / (1. + depth),
        len(plan.materials) / max(1, len(catalog["materials"])))
    if not np.all(np.isfinite(features)) or any(not 0 <= v <= 1 for v in features):
        raise ValueError("invalid preexecution feature geometry")
    return features


@dataclass(frozen=True)
class ExecutionOutcome:
    plan_id: str
    status: str
    fold_gains: tuple[float, ...] = ()
    reason: str | None = None

    def __post_init__(self):
        if not isinstance(self.plan_id, str) or not self.plan_id:
            raise ValueError("executed plan identity required")
        if self.status == "scored":
            if (type(self.fold_gains) is not tuple or len(self.fold_gains) != 2
                    or self.reason is not None
                    or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
                           for v in self.fold_gains)
                    or not np.all(np.isfinite(self.fold_gains))):
                raise ValueError("two finite search-fold gains required")
        elif (self.status not in {"invalid", "duplicate"} or self.fold_gains
                or self.reason not in KEEP_REASONS
                or (self.status == "duplicate") != (self.reason == "duplicate_support")):
            raise ValueError("only registered mathematical/protocol rejection executes KEEP_BANK")

    @property
    def executed_gains(self):
        return self.fold_gains if self.status == "scored" else (0., 0.)


class PreExecutionSelector:
    """One instance per task/seed/arm; state can persist across its own cycles.

    scoring_identity binds the registered search rule and row roles. Each
    decision additionally binds the actual cycle, Bank, catalog and context.
    A changed deployed Bank can define the next cycle's search reference;
    its values must be shared by the two members of that cycle's scored pair.
    """
    def __init__(self, *, seed, task_identity, scoring_identity):
        if (type(seed) is not int or seed < 0
                or any(not isinstance(v, str) or not v for v in (task_identity, scoring_identity))):
            raise ValueError("seed, task and scoring identities required")
        self.seed, self.task_identity, self.scoring_identity = seed, task_identity, scoring_identity
        self._state = (np.zeros(DIMENSION), np.eye(DIMENSION), 1., 1.)
        self._decisions, self._observations, self._used, self._evidence = [], [], set(), set()
        self._pending = None

    def skip_pair(self, step, *, catalog, context_identity, valid_plan_count):
        """Consume a failed generation cycle without inventing observations."""
        if (type(step) is not int or step != len(self._decisions) or self._pending is not None
                or type(valid_plan_count) is not int or not 0 <= valid_plan_count < 2):
            raise ValueError('ordered insufficient-plan cycle required')
        self._decisions.append({'step':step,'status':'insufficient_valid_plans',
            'catalog_identity':catalog['identity'],'context_identity':context_identity,
            'valid_plan_count':valid_plan_count,'posterior_updated':False})

    def choose_pair(self, step, plans, catalog, *, context_identity, mode="thompson"):
        if (type(step) is not int or step != len(self._decisions) or self._pending is not None
                or mode not in {"random", "thompson"}):
            raise ValueError("ordered decision with no outstanding pair required")
        plans = tuple(plans)
        if not plans or any(not isinstance(p, EditPlan) for p in plans):
            raise ValueError("nonempty typed preexecution plans required")
        if len({p.identity for p in plans}) != len(plans):
            raise ValueError("duplicate plan identity")
        features = {p.identity: plan_features(p, catalog, context_identity=context_identity) for p in plans}
        available = sorted((p for p in plans if p.identity not in self._used), key=lambda p: p.identity)
        if len(available) < 2:
            return None
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
        sampled_sigma2 = None
        if mode == "random":
            scores = {p.identity: float(rng.random()) for p in available}
        else:
            mean, precision, alpha, beta = self._state
            chol, _ = _validated_state(*self._state)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                sampled_sigma2 = float(1. / rng.gamma(alpha, 1. / beta))
                theta = mean + np.sqrt(sampled_sigma2) * np.linalg.solve(chol.T, rng.standard_normal(DIMENSION))
                scores = {p.identity: float(np.asarray(features[p.identity]) @ theta) for p in available}
            if not np.isfinite(sampled_sigma2) or sampled_sigma2 <= 0:
                raise ValueError("invalid working posterior draw")
        if not all(np.isfinite(v) for v in scores.values()):
            raise ValueError("nonfinite preexecution plan ranking")
        primary = min(available, key=lambda p: (-scores[p.identity], p.identity))
        alternatives = [p for p in available if p.identity != primary.identity]
        control = alternatives[int(rng.integers(len(alternatives)))]
        record = {"step": step, "mode": mode, "catalog_identity": catalog["identity"],
                  "context_identity": context_identity, "bank_identity": catalog["bank_identity"],
                  "cycle": catalog["cycle"], "primary": asdict(primary), "control": asdict(control),
                  "primary_id": primary.identity, "control_id": control.identity,
                  "primary_features": features[primary.identity], "control_features": features[control.identity],
                  "feature_identity": FEATURE_IDENTITY, "available_count": len(available),
                  "sampled_sigma2": sampled_sigma2, "scores": scores,
                  "control_probability_given_primary": 1. / len(alternatives)}
        digest(record)
        self._decisions.append(record)
        self._pending = step
        self._used.update((primary.identity, control.identity))
        return primary, control

    def observe_pair(self, step, *, primary_outcome, control_outcome, evidence_id, scoring_identity):
        if (type(step) is not int or self._pending != step or scoring_identity != self.scoring_identity
                or not isinstance(evidence_id, str) or not evidence_id or evidence_id in self._evidence):
            raise ValueError("matching pending pair and unique search evidence required")
        if not isinstance(primary_outcome, ExecutionOutcome) or not isinstance(control_outcome, ExecutionOutcome):
            raise ValueError("typed execution outcomes required")
        record = self._decisions[step]
        if primary_outcome.plan_id != record["primary_id"] or control_outcome.plan_id != record["control_id"]:
            raise ValueError("execution outcome does not match selected plan")
        x = np.asarray(record["primary_features"]) - np.asarray(record["control_features"])
        with np.errstate(over="raise", invalid="raise"):
            contrasts = np.asarray(primary_outcome.executed_gains) - control_outcome.executed_gains
            y = float(np.sum(contrasts / 2.))
        if not np.isfinite(y):
            raise ValueError("nonfinite paired search contrast")
        no_information = ("both_keep_bank" if primary_outcome.status != "scored" and control_outcome.status != "scored"
                          else "identical_preexecution_features" if not np.any(x) else None)
        staged = self._state
        if no_information is None:
            mean, precision, alpha, beta = self._state
            _, covariance = _validated_state(*self._state)
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                u = covariance @ x
                denominator = 1. + float(x @ u)
                residual = y - float(x @ mean)
                staged = (mean + u * residual / denominator, precision + np.outer(x, x), alpha + .5,
                          beta + .5 * (residual / np.sqrt(denominator)) ** 2)
            _validated_state(*staged)
        observation = {"step": step, "evidence_id": evidence_id, "scoring_identity": scoring_identity,
                       "context_identity": record["context_identity"], "bank_identity": record["bank_identity"],
                       "primary_outcome": asdict(primary_outcome), "control_outcome": asdict(control_outcome),
                       "fold_contrasts": contrasts.tolist(), "mean_contrast": y,
                       "updated": no_information is None, "no_information": no_information,
                       "observation_weight": 1 if no_information is None else 0}
        observation["identity"] = digest(observation)
        self._state = staged
        self._observations.append(observation)
        self._evidence.add(evidence_id)
        self._pending = None

    def audit(self):
        mean, precision, alpha, beta = self._state
        return copy.deepcopy({"schema": SCHEMA, "feature_names": FEATURE_NAMES,
            "feature_identity": FEATURE_IDENTITY, "task_identity": self.task_identity,
            "scoring_identity": self.scoring_identity, "seed": self.seed,
            "prior": {"mean": [0.] * DIMENSION, "precision": np.eye(DIMENSION).tolist(), "alpha": 1., "beta": 1.},
            "posterior": {"mean": mean.tolist(), "precision": precision.tolist(), "alpha": alpha, "beta": beta},
            "observation_count": len(self._observations), "update_count": sum(o["updated"] for o in self._observations),
            "pending_step": self._pending, "decisions": self._decisions, "observations": self._observations,
            "claim_boundary": "Preexecution paired working regression on adaptive search folds; no calibrated decision or scientific posterior claim."})
