"""Standalone RESTART-style E2E analysis over [X, f_parent(X)] -> y."""
import argparse
import ast
import hashlib
from importlib.metadata import version
import json
from pathlib import Path, PurePosixPath
import pickle
import re
import time
from types import SimpleNamespace

import numpy as np

from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.hypotheses.expression_limits import AST_NODE_BUDGET
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support


_BINARY = {'add': ast.Add, 'sub': ast.Sub, 'mul': ast.Mult, 'div': ast.Div, 'pow': ast.Pow}
_UNARY = {'abs': 'Abs', 'sqrt': 'sqrt', 'log': 'log', 'exp': 'exp',
          'sin': 'sin', 'cos': 'cos', 'tanh': 'tanh'}


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('pathlib', 'PosixPath'):
            return PurePosixPath
        return super().find_class(module, name)


def _tree_expression(tree, feature_count, parent):
    """Translate the relabeled upstream tree by node identity, never infix replacement."""
    remaining = AST_NODE_BUDGET

    def convert(node):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError('E2E tree exceeds the node budget')
        token, children = str(node.value), node.children
        if not children:
            match = re.fullmatch(r'x_([0-9]+)', token)
            if match:
                index = int(match[1])
                if index < feature_count:
                    return ast.Name(id=f'x{index}', ctx=ast.Load())
                if index == feature_count:
                    return ast.Name(id='y_hat', ctx=ast.Load()) if parent is None else parent
                raise ValueError(f'out-of-range E2E variable: {token}')
            value = float(token)
            if not np.isfinite(value):
                raise ValueError('nonfinite E2E constant')
            return ast.Constant(value=value)
        if len(children) == 2 and token in _BINARY:
            return ast.BinOp(left=convert(children[0]), op=_BINARY[token](), right=convert(children[1]))
        if len(children) == 1:
            arg = convert(children[0])
            if token in _UNARY:
                return ast.Call(func=ast.Name(id=_UNARY[token], ctx=ast.Load()), args=[arg], keywords=[])
            if token in ('pow2', 'pow3'):
                return ast.BinOp(left=arg, op=ast.Pow(), right=ast.Constant(value=int(token[-1])))
            if token == 'inv':
                return ast.BinOp(left=ast.Constant(value=1), op=ast.Div(), right=arg)
            if token == 'tan':
                import copy
                if 2*sum(1 for _ in ast.walk(arg))+7 > AST_NODE_BUDGET:
                    raise ValueError('lowered E2E tree exceeds the node budget')
                return ast.BinOp(
                    left=ast.Call(func=ast.Name(id='sin', ctx=ast.Load()), args=[copy.deepcopy(arg)], keywords=[]),
                    op=ast.Div(),
                    right=ast.Call(func=ast.Name(id='cos', ctx=ast.Load()), args=[arg], keywords=[]))
        raise ValueError(f'unsupported E2E operator: {token}/{len(children)}')

    result = convert(tree)
    if sum(1 for _ in ast.walk(result)) + 1 > AST_NODE_BUDGET:
        raise ValueError('composed E2E tree exceeds the node budget')
    return ast.unparse(ast.fix_missing_locations(result))


def analyze(estimator, parent_expression, fit_x, fit_y, *, seed, max_input_points=200,
            predict_tree=None, top_k=1):
    """Use fitting rows only. Return a validated formula or an auditable rejection."""
    started = time.perf_counter()
    x = np.asarray(fit_x, dtype=float)
    y = np.asarray(fit_y, dtype=float)
    if (x.ndim != 2 or not x.size or y.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or type(max_input_points) is not int or max_input_points < 1):
        raise ValueError('expected finite nonempty aligned fitting arrays and positive row budget')
    width = x.shape[1]
    equation = EquationRuntime(width, refit_policy='pcpi-expanded-fixed-inner-v1')
    parent = ast.parse(equation.normalize(parent_expression), mode='eval').body
    prediction = equation.predict(parent_expression, x)
    if prediction.shape != y.shape or not np.isfinite(prediction).all():
        raise ValueError('invalid parent prediction')
    boosted = np.column_stack((x, prediction))
    indices = np.sort(np.random.default_rng(seed).choice(len(x), min(len(x), max_input_points), replace=False))
    estimator.fit(boosted[indices].copy(), y[indices].copy())
    if top_k is None or top_k > 1:
        if predict_tree is None:
            raise ValueError('ranked analysis requires per-tree evaluation')
        ranked = estimator.retrieve_tree(with_infos=True, all_trees=True)
        ranked = ranked if isinstance(ranked, list) else []
        return {'sample_indices':indices.tolist(), 'seed':seed, 'returned_tree_count':len(ranked),
                'ranked_candidates':[{'rank':rank, 'refinement_type':info.get('refinement_type'),
                                      **_assess_tree(info.get('relabed_predicted_tree'), estimator,
                                                     equation, parent, boosted, x, y, prediction, predict_tree)}
                                     for rank, info in enumerate(ranked[:top_k], 1)],
                'elapsed_seconds':time.perf_counter()-started}
    info = estimator.retrieve_tree(with_infos=True)
    tree = info.get('relabed_predicted_tree') if info else None
    record = _assess_tree(tree, estimator, equation, parent, boosted, x, y, prediction, predict_tree)
    return {**record, 'sample_indices':indices.tolist(), 'seed':seed,
            'elapsed_seconds':time.perf_counter()-started}


def _assess_tree(tree, estimator, equation, parent, boosted, x, y, prediction, predict_tree):
    width = x.shape[1]
    record = {'correction_expression':None, 'composed_expression':None}
    if tree is None:
        record.update(status='no_tree')
    else:
        raw_tree = tree
        try:
            if hasattr(tree, 'nodes'):
                if len(tree.nodes) != 1:
                    raise ValueError('expected a single-output E2E tree')
                tree = tree.nodes[0]
            if len(tree) <= AST_NODE_BUDGET:
                record['tree_prefix'] = tree.prefix()
            record['correction_expression'] = _tree_expression(tree, width, None)
            expression = _tree_expression(tree, width, parent)
            record['composed_expression'] = expression
            record['support'] = compile_fixed_formula_support(expression, width)
            composed = equation.predict(expression, x)
            upstream_prediction = (estimator.predict(boosted.copy()) if predict_tree is None
                                   else predict_tree(raw_tree, boosted.copy()))
            upstream = np.asarray(upstream_prediction, dtype=float).reshape(-1)
            if composed.shape != y.shape or upstream.shape != y.shape or not np.isfinite(composed).all() or not np.isfinite(upstream).all():
                raise ValueError('nonfinite or misaligned E2E predictions')
            record['max_prediction_delta'] = float(np.max(np.abs(composed - upstream)))
            if not np.allclose(composed, upstream, rtol=1e-7, atol=1e-9):
                raise ValueError('composed and upstream E2E predictions differ')
            with np.errstate(over='raise', invalid='raise'):
                record['fit_mse'] = float(np.mean((composed - y)**2))
                record['parent_fit_mse'] = float(np.mean((prediction - y)**2))
        except (ValueError, SyntaxError, FloatingPointError, OverflowError) as error:
            record.update(status='rejected', reason=str(error))
        else:
            record.update(status='verified')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='trusted official serialized model')
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, help='new JSON result file')
    parser.add_argument('--top-k', type=int, default=1)
    parser.add_argument('--all-trees', action='store_true')
    parser.add_argument('--fit-input', type=Path,
                        help='NPZ with only x, y and the scalar Unicode parent expression')
    parser.add_argument('--seed', type=int, default=216)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    with args.checkpoint.open('rb') as handle:
        checksum = hashlib.file_digest(handle, 'sha256').hexdigest()
    if checksum != args.sha256.lower():
        parser.error('checkpoint SHA-256 mismatch')
    import torch
    from symbolicregression.model import SymbolicTransformerRegressor

    if args.output is not None and args.output.exists():
        parser.error('output already exists')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint_pickle = SimpleNamespace(__name__='pickle', Unpickler=_CheckpointUnpickler)
    model = torch.load(args.checkpoint, map_location=args.device, weights_only=False,
                       pickle_module=checkpoint_pickle)
    model.eval()
    if args.fit_input is None:
        x = np.linspace(.25, 8., 96).reshape(-1, 1)
        cases = {'square':(x[:,0] + x[:,0]**2, 'x0'),
                 'cube_root':(x[:,0] + np.cbrt(x[:,0]), 'x0')}
    else:
        with np.load(args.fit_input, allow_pickle=False) as payload:
            if set(payload.files) != {'x', 'y', 'parent'}:
                parser.error('fitting payload must contain exactly x, y, and parent')
            x = payload['x']
            targets, parent = payload['y'], payload['parent'].item()
        if not isinstance(parent, str):
            parser.error('parent must be a string')
        cases = {'analysis':(targets, parent)}
    results = {}
    for name, (targets, parent) in cases.items():
        estimator = SymbolicTransformerRegressor(model=model, max_input_points=200,
                                                  n_trees_to_refine=10, rescale=True)
        results[name] = analyze(estimator, parent, x, targets, seed=args.seed,
            top_k=None if args.all_trees else args.top_k,
            predict_tree=lambda tree, values: model.env.simplifier.tree_to_numexpr_fn(tree)(values))
    report = {'checkpoint_sha256':checksum, 'device':args.device,
              'packages':{name:version(name) for name in ('torch','numpy','scipy','scikit-learn')},
              'cases':results}
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(encoded + '\n')
    print(encoded)


if __name__ == '__main__':
    main()
