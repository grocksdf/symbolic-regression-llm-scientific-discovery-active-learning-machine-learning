"""Execution binding for opt-in methods; no experimental data or provider."""
from copy import deepcopy

import pytest

from scripts import run_predictive_plan_matrix as matrix
from scripts.predictive_plan_search import PRIMARY_ONLY_CONTRACT
from scripts.selector_llm_proposals import CONTEXT_CONTRACT


@pytest.mark.parametrize('intervention',[
    {'selection_contract':PRIMARY_ONLY_CONTRACT},
    {'proposal_context_contract':CONTEXT_CONTRACT,'proposal_context_mode':'local',
     'diagnostic_axes_rule':'all-fitting-covariate-axes'},
])
def test_new_contract_binds_dependency_content_and_runtime(intervention,monkeypatch):
    identity={'mainline':{'commit':'unchanged','code_digest':'main-v1'},
              'benchmark':{'commit':'unchanged','code_digest':'bench-v1'},
              'runtime':{'packages':{'scipy':'same'}}}
    monkeypatch.setattr(matrix,'execution_identity',lambda:deepcopy(identity))
    with pytest.raises(ValueError,match='requires full execution identity'):
        matrix.verify_execution_identity(intervention)
    frozen={**intervention,'execution_identity':deepcopy(identity)}
    matrix.verify_execution_identity(frozen)
    # Holding HEAD fixed is not sufficient when an imported module changes.
    identity['mainline']['code_digest']='main-v2'
    with pytest.raises(ValueError,match='source or runtime changed'):
        matrix.verify_execution_identity(frozen)
    identity['mainline']['code_digest']='main-v1'
    identity['runtime']['packages']['scipy']='changed'
    with pytest.raises(ValueError,match='source or runtime changed'):
        matrix.verify_execution_identity(frozen)


def test_legacy_does_not_silently_receive_new_identity_contract(monkeypatch):
    monkeypatch.setattr(matrix,'execution_identity',lambda:pytest.fail('legacy contract changed'))
    matrix.verify_execution_identity({})


@pytest.mark.parametrize('freeze',[
    {'selection_contract':'unknown'},
    {'proposal_context_mode':'local'},
    {'proposal_context_contract':CONTEXT_CONTRACT,'proposal_context_mode':'local'},
    {'proposal_context_contract':'unknown','proposal_context_mode':'local'},
])
def test_bad_intervention_stops_before_data_or_generation(freeze):
    # Empty row deliberately has no dataset or provider path; validation must
    # happen before coordinate attempts to resolve either.
    with pytest.raises(ValueError,match='contract|implicitly'):
        matrix.coordinate(freeze,{})
