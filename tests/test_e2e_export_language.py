import ast
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.e2e_archived_tree import archived_tree
from scripts.r2_e2e_worker import export_tree,export_ranked
from scripts.e2e_analysis_adapter import _tree_expression
from hypothesis_mvp.discovery.r2_structural_analysis import evaluate
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support


def test_tan_lowering_preserves_prediction_and_feature_order():
    x=np.column_stack([np.linspace(-.8,.8,101),np.linspace(.9,-.9,101)])
    tree=archived_tree('tan((x_0 add (0.3 mul x_1)))')
    expression=export_tree(tree,2,[1,0])
    compile_fixed_formula_support(expression,2)
    np.testing.assert_allclose(evaluate(expression,x),np.tan(x[:,1]+.3*x[:,0]),rtol=1e-12,atol=1e-12)
    standalone=_tree_expression(tree,2,None)
    np.testing.assert_allclose(evaluate(standalone,x),np.tan(x[:,0]+.3*x[:,1]),rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('text',["__import__('os')","x_0[0]","x_0.attr","sin(x_0,x_1)","lambda x:x","f(x_0)"])
def test_archive_parser_rejects_unsafe_or_unregistered_syntax(text):
    with pytest.raises((ValueError,SyntaxError)):
        archived_tree(text)


def test_inverse_function_and_unbound_domain_remain_rejected():
    with pytest.raises(ValueError,match='arctan'):
        export_tree(archived_tree('arctan(x_0)'),1)
    with pytest.raises(ValueError,match='use_abs'):
        archived_tree('tan(log(x_0))')
    with pytest.raises(ValueError):
        export_tree(archived_tree('tan(x_2)'),1)
    with pytest.raises(ValueError,match='budget'):
        export_tree(archived_tree('tan('*90+'x_0'+')'*90),1)


def test_existing_prediction_consistency_gate_is_still_required():
    tree=archived_tree('tan(x_0)')
    tree.infix=lambda:'tan(x_0)'
    class Regressor:
        top_k_features=[[0]]
        model=SimpleNamespace(env=SimpleNamespace(simplifier=SimpleNamespace(
            tree_to_numexpr_fn=lambda _:lambda x:np.tan(x[:,0])+1.)))
        def retrieve_tree(self,**kwargs):
            return [{'predicted_tree':tree}]
    result,_=export_ranked(Regressor(),np.linspace(-.5,.5,20)[:,None],10)
    assert not result[0].get('expression')
    assert 'mismatch' in result[0]['error']

def test_archive_repair_checks_native_predictions_and_preserves_unsupported():
    from scripts.run_e2e_export_replay import repair
    x=np.column_stack([np.linspace(-.5,.5,20),np.linspace(.1,.6,20)])
    data=SimpleNamespace(X=x)
    saved=[{'raw_tree':'tan((x_0 add x_1))','feature_map':[1,0],
            'error':'unsupported upstream operator tan'},
           {'raw_tree':'arctan(x_0)','feature_map':[0],
            'error':'unsupported upstream operator arctan'},
           {'raw_tree':'log(x_0)','feature_map':[0],
            'error':'old log unknown'},
           {'expression':'x0','upstream_rank':4}]
    result=repair(saved,(data,),2)
    assert result[0]['recovery']=='verified_tan_lowering'
    np.testing.assert_allclose(evaluate(result[0]['expression'],x),np.tan(x.sum(axis=1)))
    assert result[1]['recovery']==result[2]['recovery']=='unresolved'
    assert 'expression' not in result[1] and 'expression' not in result[2]
    assert result[3]['expression']=='x0' and len(result)==len(saved)
