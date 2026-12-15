"""Synthetic search contract checks, not method-effectiveness evidence."""
import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND
from scripts.conditional_repair_search import select_candidates


def fixture():
    def data(offset, role):
        x = np.linspace(.2, 2., 40)[:, None]+offset
        return RoleDataset(role, x, x[:, 0]**2+.07*np.sin(17*x[:, 0]))
    fit = data(0, DataRole.DEVELOPMENT)
    left, right = data(.001, DataRole.VALIDATION), data(.002, DataRole.VALIDATION)
    ids = {k: tuple(f"{k}:{i}" for i in range(40)) for k in ("fit", "left", "right")}
    def law(expression):
        return Law([{"expression": expression}], fit, ids["fit"], backend=REFERENCE_BACKEND)
    return dict(base=law("x0"), candidates={"quadratic": law("x0**2"), "cubic": law("x0**3"),
                "sine": law("sin(x0)")}, fit=fit, left=left, right=right, row_ids=ids)


@pytest.mark.parametrize("mode", ["random", "diversity", "bank_conditional"])
def test_remaining_candidates_are_rescored_on_selected_set_with_equal_budgets(mode):
    args = fixture()
    selected, audit = select_candidates(**args, slots=2, mode=mode, seed=7, max_evaluations=5)
    assert audit["complete"] and audit["score_attempts"] == 5
    assert len(set(selected)) == 2
    assert len(audit["steps"][0]["conditioning_component_ids"]) == 1
    assert len(audit["steps"][1]["conditioning_component_ids"]) == 2
    assert all(o["conditioned_on"] == [selected[0]] for o in audit["steps"][1]["observations"])
    assert audit["steps"][1]["conditioning_component_ids"][1] == args["candidates"][selected[0]].identity
    assert audit["independent_evidence"] is False


def test_budget_is_checked_before_any_scoring():
    args = fixture()
    args["base"].logpdf = lambda _: pytest.fail("budget was not reserved")
    with pytest.raises(ValueError, match="budget"):
        select_candidates(**args, slots=2, mode="bank_conditional", seed=1, max_evaluations=4)


def test_numeric_failure_is_preserved_and_not_zero_imputed():
    args = fixture()
    def broken(_):
        raise FloatingPointError("synthetic fault")
    args["candidates"]["cubic"].logpdf = broken
    audit = []
    with pytest.raises(FloatingPointError, match="synthetic fault"):
        select_candidates(**args, slots=1, mode="random", seed=1, max_evaluations=3, publish=audit.append)
    assert not audit[-1]["complete"] and audit[-1]["failure"]["type"] == "FloatingPointError"
    assert audit[-1]["density_evaluations"] > 0


def test_overlapping_search_roles_rejected():
    args = fixture()
    args["right"] = args["left"]
    with pytest.raises(ValueError, match="overlap"):
        select_candidates(**args, slots=1, mode="random", seed=1, max_evaluations=3)
