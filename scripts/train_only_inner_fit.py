"""Opt-in train-only variable projection; never enabled by historical runners.

The caller registers literal indices and bounds before seeing evaluation data.
Powers are immutable. Every design evaluation counts against the hard budget,
including finite differences. Domain/rank failures fail closed, without clipping.
"""
import ast
import copy
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.reference_regression_predictive import fit_reference_regression
from scripts.predictive_scale_calibration import array_identity


@dataclass(frozen=True)
class InnerFitPolicy:
    literal_indices: tuple
    lower_bounds: tuple
    upper_bounds: tuple
    max_design_evaluations: int = 100


def fit_inner_parameters(expression, train_x, train_y, *, policy):
    """Return a newly frozen fixed-inner component, or an explicit failure.

    No reporting/calibration/admission data or scorer is accepted by this API.
    Local one-start fitting is not a claim of global parameter identification.
    """
    x = np.asarray(train_x, dtype=float)
    y = np.asarray(train_y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('finite aligned training arrays required')
    compile_fixed_formula_support(expression, x.shape[1])
    tree = ast.parse(expression, mode='eval')
    literals = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) in (int, float)]
    forbidden = {id(n) for parent in ast.walk(tree) if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Pow) for n in ast.walk(parent.right)}
    indices = policy.literal_indices
    lo, hi = np.asarray(policy.lower_bounds, float), np.asarray(policy.upper_bounds, float)
    if (not indices or len(set(indices)) != len(indices) or
            any(type(i) is not int or not 0 <= i < len(literals) or id(literals[i]) in forbidden for i in indices) or
            lo.shape != (len(indices),) or hi.shape != lo.shape or
            not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo >= hi) or
            type(policy.max_design_evaluations) is not int or policy.max_design_evaluations < 2):
        raise ValueError('registered literal indices, finite bounds and positive budget required')
    initial = np.array([literals[i].value for i in indices], float)
    if np.any(initial <= lo) or np.any(initial >= hi):
        raise ValueError('initial literals must be strictly inside registered bounds')
    audit = {'schema': 'train-only-inner-fit-v1', 'policy': asdict(policy),
             'source_expression': expression, 'training_x_identity': array_identity(x),
             'training_y_identity': array_identity(y), 'design_evaluations': 0,
             'reporting_accessed': False, 'restarts': 0}

    def materialize(parameters):
        updated = copy.deepcopy(tree)
        nodes = [n for n in ast.walk(updated) if isinstance(n, ast.Constant) and type(n.value) in (int, float)]
        for index, value in zip(indices, parameters):
            nodes[index].value = float(value)
        text = ast.unparse(updated)
        support = compile_fixed_formula_support(text, x.shape[1])
        return text, support, design_matrix(x, support)

    last = {}

    def residual(parameters):
        if audit['design_evaluations'] >= policy.max_design_evaluations:
            raise ValueError('hard_design_budget_exhausted')
        audit['design_evaluations'] += 1
        text, support, matrix = materialize(parameters)
        last.update(text=text, support=support, matrix=matrix)
        coefficients, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
        if rank != matrix.shape[1]:
            raise ValueError('rank_deficient_training_design')
        result = matrix @ coefficients - y
        if not np.isfinite(result).all():
            raise ValueError('nonfinite_training_residual')
        return result

    try:
        start = residual(initial)
        optimized = least_squares(residual, initial, bounds=(lo, hi),
                                  max_nfev=policy.max_design_evaluations)
        if not optimized.success:
            raise ValueError('optimizer_not_converged')
        final = residual(optimized.x)
        if np.dot(final, final) > np.dot(start, start):
            raise ValueError('training_loss_increased')
        text, support, matrix = last['text'], last['support'], last['matrix']
        model = fit_reference_regression(matrix, y)
        audit.update(status='success', expression=text,
                     parameters=optimized.x.tolist(),
                     train_sse_before=float(start @ start), train_sse_after=float(final @ final),
                     component={'support': support, 'predictor': model.snapshot()})
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        audit.update(status='failed', failure_reason=str(error), component=None)
    return audit
