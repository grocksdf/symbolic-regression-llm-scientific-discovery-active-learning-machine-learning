from dataclasses import dataclass

import numpy as np

from scripts.e2e_analysis_adapter import analyze


@dataclass
class Node:
    value: str
    children: tuple = ()

    def prefix(self):
        return ','.join([self.value, *(child.prefix() for child in self.children)])

    def __len__(self):
        return 1 + sum(map(len, self.children))


class Estimator:
    def __init__(self, tree, offset=0):
        self.tree = tree
        self.offset = offset

    def fit(self, x, y):
        self.inputs = x
        self.targets = y

    def retrieve_tree(self, *, with_infos):
        assert with_infos
        return {'relabed_predicted_tree':self.tree}

    def predict(self, x):
        return x[:,2] + np.cbrt(x[:,1]) + self.offset


def test_e2e_analysis_preserves_column_order_and_composes_cube_root():
    x = np.column_stack((np.linspace(1., 2., 9), np.linspace(1., 27., 9)))
    y = 2*x[:,0] + np.cbrt(x[:,1])
    tree = Node('add', (Node('x_2'), Node('pow', (Node('x_1'), Node('0.3333333333333333')))))
    estimator = Estimator(tree)
    result = analyze(estimator, '2*x0', x, y, seed=7, max_input_points=4)
    assert result['status'] == 'verified'
    assert result['max_prediction_delta'] < 1e-12
    assert result['fit_mse'] < 1e-24
    rows = result['sample_indices']
    assert len(rows) == 4
    np.testing.assert_array_equal(estimator.inputs, np.column_stack((x, 2*x[:,0]))[rows])
    np.testing.assert_array_equal(estimator.targets, y[rows])


def test_e2e_analysis_reports_missing_unsupported_and_mismatched_outputs():
    x = np.ones((6, 2))
    y = np.ones(6)
    cases = [
        (Estimator(None), 'no_tree', None),
        (Estimator(Node('arctan', (Node('x_0'),))), 'rejected', 'unsupported E2E operator'),
        (Estimator(Node('x_3')), 'rejected', 'out-of-range E2E variable'),
        (Estimator(Node('x_0'), 1.), 'rejected', 'upstream E2E predictions differ'),
    ]
    for estimator, status, reason in cases:
        result = analyze(estimator, '2*x0', x, y, seed=7)
        assert result['status'] == status
        if reason:
            assert reason in result['reason']
