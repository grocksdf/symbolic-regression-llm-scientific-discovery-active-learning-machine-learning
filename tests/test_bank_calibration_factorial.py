"""Synthetic end-to-end fit/freeze/report and immutable source tests."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pytest

from scripts import run_bank_calibration_factorial as runner
from scripts.predictive_scale_calibration import ScaleCalibrationSpec
from scripts.run_gap_candidate_marginal_value import DATASET_GROUPS, three_arm_role_indices


def synthetic_case(tmp_path):
    n = 200
    x = np.linspace(-2, 2, n)[:, None]
    y = 1.2 + 2.3*x[:, 0] + .3*np.sin(19*x[:, 0])
    hdf = tmp_path / "fixture.h5"
    with h5py.File(hdf, "w") as h:
        h.create_dataset(f"{DATASET_GROUPS['lsr_transform']}/fixture/train", data=np.column_stack([y, x]))
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"shared": {"task": "fixture", "seed": 1,
        "E0_rows": [{"expression": "x0", "source": "fixture"}]}}))
    row = {"family": "lsr_transform", "task": "fixture", "seed": 1,
           "bank": str(bank), "bank_sha256": runner.hash_file(bank)}
    f = {"hdf5": str(hdf), "coordinates": [row], "scale_spec": asdict(ScaleCalibrationSpec()),
         "split_namespace": "synthetic-fixture", "stacking_random_starts": 4,
         "bootstrap_seed": 101, "bootstrap_resamples": 100}
    return f, row


def test_synthetic_four_arm_fit_freeze_report(tmp_path):
    f, row = synthetic_case(tmp_path)
    prepared = runner.prepare_coordinate(f, row, tmp_path / "coordinate")
    record = prepared["record"]
    groups = record["role_row_ids"]
    assert len(set(sum(groups.values(), []))) == sum(map(len, groups.values()))
    assert len(groups["scale"]) == len(groups["stack"])
    assert record["reporting_opened"] is False
    component = record["components"][0]
    assert component["calibration"]["plugin"]["spec"] == component["calibration"]["bayes"]["spec"]
    assert component["calibration"]["plugin"]["row_count"] == len(groups["scale"])
    assert component["calibration"]["bayes"]["row_count"] == len(groups["scale"])
    for arm in ("A_plugin_raw", "C_bayes_raw"):
        assert prepared["multipliers"][arm] == [0.]
    result = runner.report_coordinate(f, row, prepared)
    assert set(result["scores"]) == set(runner.ARMS)
    assert all(np.isfinite(v) for v in result["scores"].values())
    assert set(result['calibration_diagnostics'])==set(runner.ARMS)
    assert all(v['count']==result['report_row_count'] for v in result['calibration_diagnostics'].values())
    # A single-component scale change cannot alter its conditional location.
    assert result["rmse"]["A_plugin_raw"] == result["rmse"]["B_plugin_calibrated"]
    assert result["rmse"]["C_bayes_raw"] == result["rmse"]["D_bayes_calibrated"]


def test_reporting_changes_cannot_change_frozen_predictors(tmp_path):
    f, row = synthetic_case(tmp_path)
    first = runner.prepare_coordinate(f, row, tmp_path / "first")
    with h5py.File(f["hdf5"], "r+") as h:
        data = h[f"{DATASET_GROUPS['lsr_transform']}/fixture/train"]
        for index in first["reporting_ids"]:
            data[int(index), 0] += 100.
    second = runner.prepare_coordinate(f, row, tmp_path / "second")
    assert first["record"] == second["record"]


@pytest.mark.parametrize("field", ["coefficients", "feature_scaling", "weights", "multiplier",
                                   "reporting_ids", "bayes_power", "coordinate"])
def test_mutated_live_predictors_rejected_before_reporting_access(tmp_path, monkeypatch, field):
    f, row = synthetic_case(tmp_path)
    prepared = runner.prepare_coordinate(f, row, tmp_path / "prepared")
    if field == "coefficients":
        prepared["models"][0][3][0] += 1.
    elif field == "feature_scaling":
        prepared["models"][0][4][0] *= 2.
    elif field == "weights":
        prepared["weights"][runner.ARMS[0]][0] = .5
    elif field == "multiplier":
        prepared["multipliers"][runner.ARMS[1]][0] += .1
    elif field == "reporting_ids":
        prepared["reporting_ids"] = (prepared["record"]["role_row_ids"]["fit"][0], *prepared["reporting_ids"][1:])
    elif field == "bayes_power":
        prepared["models"][0][1].likelihood_power = .5
    elif field == "coordinate":
        row = dict(row, seed=99)
    monkeypatch.setattr(h5py, "File", lambda *a, **kw: pytest.fail("reporting opened before identity check"))
    with pytest.raises(ValueError, match="frozen in-memory"):
        runner.report_coordinate(f, row, prepared)


def test_preparation_never_opens_reporting_or_other_roles(tmp_path, monkeypatch):
    import scripts.run_gap_candidate_marginal_value as legacy
    f, row = synthetic_case(tmp_path)
    indices = three_arm_role_indices(200, task_name="fixture", seed=1)
    allowed = set(indices["discovery_development"]) | set(indices["gap_audit"])
    original = legacy._opened
    def guarded(dataset, row_ids, *, response):
        assert response
        assert set(row_ids) <= allowed
        return original(dataset, row_ids, response=response)
    monkeypatch.setattr(legacy, "_opened", guarded)
    runner.prepare_coordinate(f, row, tmp_path / "guarded")


def test_all_coordinates_frozen_before_any_reporting(tmp_path, monkeypatch):
    f, row = synthetic_case(tmp_path)
    f["coordinates"] = [row, dict(row, seed=2)]
    seen = []
    original_prepare = runner.prepare_coordinate
    # Use same synthetic prepared law for the barrier fixture; distinct mock
    # coordinates test orchestration, not the real task/seed identity adapter.
    def prepare(freeze, coordinate, folder):
        value = original_prepare(freeze, row, folder)
        seen.append(coordinate["seed"])
        return value
    original_report = runner.report_coordinate
    output = tmp_path / "out"
    def report(freeze, coordinate, state):
        assert seen == [1, 2]
        assert (output / "ALL_PREDICTORS_FROZEN.json").exists()
        assert all((output / f"coordinate_{i:03d}" / "PREDICTORS_FROZEN.json").exists() for i in range(2))
        return original_report(freeze, row, state)
    monkeypatch.setattr(runner, "verify_inputs", lambda _: None)
    monkeypatch.setattr(runner, "prepare_coordinate", prepare)
    monkeypatch.setattr(runner, "report_coordinate", report)
    assert runner.execute(f, output) == 0


def test_prepare_failure_prevents_all_reporting_and_retains_all_rows(tmp_path, monkeypatch):
    f, row = synthetic_case(tmp_path)
    f["coordinates"] = [row, dict(row, seed=2)]
    original = runner.prepare_coordinate
    def prepare(freeze, coordinate, folder):
        if coordinate["seed"] == 2:
            raise ValueError("synthetic preparation failure")
        return original(freeze, coordinate, folder)
    monkeypatch.setattr(runner, "verify_inputs", lambda _: None)
    monkeypatch.setattr(runner, "prepare_coordinate", prepare)
    monkeypatch.setattr(runner, "report_coordinate", lambda *args: pytest.fail("reporting must remain closed"))
    output = tmp_path / "failure"
    assert runner.execute(f, output) == 1
    summary = json.loads((output / "SUMMARY.json").read_text())
    assert summary["row_count"] == 2
    assert summary["failure_count"] == 1
    assert not summary["complete"] and summary["contrasts"] == {}
    assert not (output / "ALL_PREDICTORS_FROZEN.json").exists()


def test_source_identity_tracks_uncommitted_module_content(tmp_path):
    repo = tmp_path / "source"
    repo.mkdir()
    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    git("init")
    (repo / "tracked.py").write_text("VALUE = 1\n")
    git("add", "tracked.py")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "fixture")
    (repo / "untracked module.py").write_text("VALUE = 2\n")
    before = runner.source_identity(repo)
    (repo / "untracked module.py").write_text("VALUE = 3\n")
    after = runner.source_identity(repo)
    assert before["commit"] == after["commit"]
    assert before["code_digest"] != after["code_digest"]
    assert "untracked module.py" in before["code_files"]


def test_plugin_training_scale_is_not_calibration_scale():
    matrix = np.ones((4, 1))
    _, _, sigma = runner._plugin_fit(matrix, np.array([-2., -1., 1., 2.]))
    assert sigma == pytest.approx(np.sqrt(2.5))
    with pytest.raises(ValueError, match="unidentifiable"):
        runner._plugin_fit(matrix, np.zeros(4))


def test_aggregation_averages_seeds_then_tasks():
    metric_names = ("D_minus_B", "C_minus_A", "D_minus_C", "B_minus_A", "calibration_interaction")
    rows = [{"coordinate": {"family": "fixture", "task": task},
             "result": dict.fromkeys(metric_names, value)}
            for task, value in [("one", 1.), ("one", 3.), ("two", 6.)]]
    freeze = {"coordinates": [r["coordinate"] for r in rows], "bootstrap_seed": 1, "bootstrap_resamples": 100}
    summary = runner.summarize(freeze, rows)
    assert summary["contrasts"]["D_minus_B"]["task_mean"] == 4.


@pytest.mark.parametrize("substitution", ["duplicate", "reordered", "wrong_seed"])
def test_complete_count_cannot_mask_changed_registered_coordinates(substitution):
    coordinates = [{"family": "fixture", "task": "one", "seed": 1},
                   {"family": "fixture", "task": "two", "seed": 2}]
    actual = json.loads(json.dumps(coordinates))
    if substitution == "duplicate": actual[1] = actual[0]
    elif substitution == "reordered": actual.reverse()
    else: actual[0]["seed"] = 99
    rows = [{"coordinate": coordinate, "result": {}} for coordinate in actual]
    result = runner.summarize({"coordinates": coordinates}, rows)
    assert not result["complete"]
    assert not result["registered_coordinate_identity_match"]
    assert result["contrasts"] == {}


def test_prepare_verify_freeze_is_response_free_and_input_bound(tmp_path, monkeypatch):
    f, row = synthetic_case(tmp_path)
    roots = []
    for name in ("mainline", "benchmark"):
        root = tmp_path / name
        root.mkdir()
        def git(*args):
            subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
        git("init")
        (root / "source.py").write_text("VALUE = 1\n")
        git("add", "source.py")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "fixture")
        roots.append(root)
    monkeypatch.setattr(runner, "MAIN", roots[0])
    monkeypatch.setattr(runner, "ROOT", roots[1])
    historical = dict(f, schema="bank-prediction-ablation-v1", retrospective_development=True,
                      hdf5_sha256=runner.hash_file(f["hdf5"]))
    source = tmp_path / "previous.json"
    source.write_text(json.dumps(historical))
    monkeypatch.setattr(h5py, "File", lambda *args, **kwargs: pytest.fail("prepare must not read HDF5 arrays"))
    freeze = runner.prepare(source, tmp_path / "freeze.json", ScaleCalibrationSpec())
    runner.verify_inputs(freeze)
    assert freeze["coordinates"] == historical["coordinates"]
    assert freeze["runtime"]["python_sha256"]
    with pytest.raises(FileExistsError):
        runner.prepare(source, tmp_path / "freeze.json", ScaleCalibrationSpec())
    changed = json.loads(json.dumps(freeze))
    changed["coordinates"][0]["seed"] = 99
    with pytest.raises(ValueError, match="allocation"):
        runner.verify_inputs(changed)
    Path(row["bank"]).write_text("{}")
    with pytest.raises(ValueError, match="bank changed"):
        runner.verify_inputs(freeze)
