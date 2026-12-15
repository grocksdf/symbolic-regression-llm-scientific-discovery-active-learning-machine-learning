import numpy as np

from hypothesis_mvp.discovery.contracts import DiscoveryConfig
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from scripts.run_s2_structural_analysis import ComposedGrammar, POLICY, grammar_candidate, score


def test_parent_substitution_recovers_square_filtered_by_legacy():
    x = np.linspace(.25, 8., 96).reshape(-1, 1)
    y = x[:, 0] + x[:, 0]**2
    eq = EquationRuntime(1, refit_policy=POLICY)
    config = DiscoveryConfig(refit_policy=POLICY)
    legacy = grammar_candidate(eq, config, 'x0', x, y)
    fixed = grammar_candidate(eq, config, 'x0', x, y, validate_composed=True)
    legacy_mse, _ = score(eq, legacy['composed_expression'], x, y)
    fixed_mse, _ = score(eq, fixed['composed_expression'], x, y)
    assert legacy_mse > 1
    assert fixed_mse < 1e-12
    assert any(term['operator'] == 'square' for term in fixed['selected_terms'])


def test_composed_grammar_keeps_existing_bounded_compiler():
    eq = EquationRuntime(1, refit_policy=POLICY)
    runtime = ComposedGrammar(eq, DiscoveryConfig(refit_policy=POLICY), eq.dag('x0'))
    assert runtime._admissible_grammar_expression('y_hat**2', 1)
    assert not runtime._admissible_grammar_expression('y_hat**5', 1)
    assert not runtime._admissible_grammar_expression('y_hat + x1', 1)
