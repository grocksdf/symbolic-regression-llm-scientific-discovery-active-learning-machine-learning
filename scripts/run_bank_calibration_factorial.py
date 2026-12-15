"""Retrospective split-calibration diagnostic on an immutable engine bank.

A/B: least-squares Gaussian, without/with scale calibration.
C/D: conjugate Student-t, without/with the same calibration opportunity.
All arms use the same separate stacking role. This is NOT OOF cross-fitting,
not a new Bayesian posterior, and not an efficacy/confirmation experiment.
Preparation hashes inputs but never reads HDF5 arrays; execution is explicit.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get("HYPOTHESIS_MVP_ROOT", ROOT.parent / "hypothesis_mvp")).resolve()
sys.path[:0] = [str(ROOT), str(MAIN)]

import numpy as np
from scripts.predictive_scale_calibration import (
    ScaleCalibrationSpec, array_identity, fit_scale_multiplier, scaled_logpdf,
    split_calibration_ids, scaled_cdf, pit_summary,
)
from scripts.stacking_diagnostics import fit_stacking_weights, mixture_log_density
from scripts.run_regional_structural_matrix import hash_file, write
from hypothesis_mvp.discovery.pcpi_adapter import (
    EXPANDED_FORMULA_POLICY, freeze_expanded_formula_model,
)
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support

ARMS = ("A_plugin_raw", "B_plugin_calibrated", "C_bayes_raw", "D_bayes_calibrated")
CLAIM = ("Retrospective fixed-bank split-calibration diagnosis only. Equal scale/stacking "
         "data permissions; prior shrinkage, location fitting and parameter uncertainty "
         "still differ. No causal attribution to Bayesian inference, LLM, or confirmation.")


def source_identity(root):
    root = Path(root).resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    paths = subprocess.check_output([
        "git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard",
    ]).decode("utf-8").rstrip("\0").split("\0")
    files = {p: hash_file(root / p) for p in sorted(set(paths))
             if Path(p).suffix in (".py", ".toml", ".ini", ".cfg") and (root / p).is_file()}
    return {"root": str(root), "commit": git("rev-parse", "HEAD"),
            "tree": git("rev-parse", "HEAD^{tree}"),
            "tracked_status": git("status", "--porcelain", "--untracked-files=no"),
            "code_files": files, "code_digest": digest(files)}


def runtime_identity():
    return {"python": str(Path(sys.executable).resolve()), "version": sys.version,
            "python_sha256": hash_file(sys.executable),
            "base_python": str(Path(sys._base_executable).resolve()),
            "base_python_sha256": hash_file(sys._base_executable),
            "packages": {p: importlib.metadata.version(p)
                         for p in ("numpy", "scipy", "h5py")}}


def outside_worktrees(path):
    absolute = Path(path).resolve()
    if any(absolute == root or root in absolute.parents for root in (ROOT.resolve(), MAIN)):
        raise ValueError("freeze/data/output must be outside both Git worktrees")
    return absolute


def prepare(source_freeze, destination, spec):
    source_freeze = outside_worktrees(source_freeze)
    previous = json.loads(source_freeze.read_bytes())
    if previous.get("schema") != "bank-prediction-ablation-v1" or not previous.get("retrospective_development"):
        raise ValueError("requires the historical bank prediction ablation freeze")
    coordinates = previous["coordinates"]
    keys = [(r["family"], r["task"], r["seed"]) for r in coordinates]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("empty or duplicated coordinate allocation")
    for row in coordinates:
        if hash_file(outside_worktrees(row["bank"])) != row["bank_sha256"]:
            raise ValueError("historical engine bank changed")
    data = outside_worktrees(previous["hdf5"])
    if hash_file(data) != previous["hdf5_sha256"]:
        raise ValueError("historical dataset changed")
    record = {
        "schema": "bank-calibration-factorial-freeze-v1", "claim_boundary": CLAIM,
        "source_freeze": str(source_freeze), "source_freeze_sha256": hash_file(source_freeze),
        "coordinates": coordinates, "hdf5": str(data), "hdf5_sha256": hash_file(data),
        "mainline": source_identity(MAIN), "benchmark": source_identity(ROOT),
        "runtime": runtime_identity(), "scale_spec": asdict(spec), "arms": list(ARMS),
        "data_rule": "unchanged development fit; row-ID SHA256 split gap_audit into disjoint scale/stack; unchanged reporting",
        "split_namespace": "bank-calibration-factorial-v1", "stacking_random_starts": 4,
        "primary": "D_minus_B", "bootstrap_seed": 20261112, "bootstrap_resamples": 20000,
        "failure_policy": "preserve all errors; incomplete run has no aggregate primary or pass",
        "retrospective_development": True, "llm_calls": 0,
        "test_ood_access_authorized": False, "confirmation_access_authorized": False,
        "parameter_uncertainty_is_not_isolated": True,
        "reporting_diagnostics":"logscore-rmse-pit-central-coverage-v1",
    }
    write(outside_worktrees(destination), record)
    return record


def verify_inputs(freeze):
    if freeze["schema"] != "bank-calibration-factorial-freeze-v1":
        raise ValueError("unknown calibration protocol")
    for key, root in (("mainline", MAIN), ("benchmark", ROOT)):
        if freeze[key] != source_identity(root):
            raise ValueError(f"{key} source identity changed")
    if freeze["runtime"] != runtime_identity():
        raise ValueError("runtime identity changed")
    if hash_file(freeze["source_freeze"]) != freeze["source_freeze_sha256"]:
        raise ValueError("historical freeze changed")
    historical = json.loads(Path(freeze["source_freeze"]).read_bytes())
    if (freeze["coordinates"] != historical["coordinates"]
            or freeze["hdf5"] != str(Path(historical["hdf5"]).resolve())
            or freeze["hdf5_sha256"] != historical["hdf5_sha256"]
            or freeze["arms"] != list(ARMS)
            or freeze["primary"] != "D_minus_B"
            or freeze.get('reporting_diagnostics')!='logscore-rmse-pit-central-coverage-v1'
            or not freeze["retrospective_development"]
            or freeze["test_ood_access_authorized"]
            or freeze["confirmation_access_authorized"]):
        raise ValueError("historical allocation or diagnostic contract changed")
    if hash_file(freeze["hdf5"]) != freeze["hdf5_sha256"]:
        raise ValueError("dataset changed")
    for row in freeze["coordinates"]:
        if hash_file(row["bank"]) != row["bank_sha256"]:
            raise ValueError("engine bank changed")
    ScaleCalibrationSpec(**freeze["scale_spec"])


def _plugin_fit(matrix, y):
    scale = np.max(np.abs(matrix), axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    coefficients = np.linalg.lstsq(matrix / scale, y, rcond=None)[0]
    residual = y - (matrix / scale) @ coefficients
    sigma = float(np.linalg.norm(residual) / np.sqrt(len(y)))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("unidentifiable training residual scale; no clipping/fallback")
    return coefficients, scale, sigma


def _component_predictions(model, x):
    support, engine, posterior, coefficients, scaling, sigma = model
    location, squared_scale, df = engine.predictive_location_scale(posterior.members[0], x)
    plugin = (design_matrix(x, support) / scaling) @ coefficients
    return {"plugin": (plugin, np.full(len(x), sigma), "normal", None),
            "bayes": (location, np.sqrt(squared_scale), "student_t", float(df))}


def _predictor_state_identity(prepared):
    """Bind the in-memory scorer, not just its on-disk descriptive record."""
    models = []
    for support, engine, posterior, coefficients, scaling, sigma in prepared["models"]:
        models.append({"support": support, "bank": asdict(engine.bank),
            "likelihood_power": engine.likelihood_power,
            "design_preconditioner": (asdict(engine.design_preconditioner)
                                      if engine.design_preconditioner is not None else None),
            "posterior": asdict(posterior), "plugin_coefficients": coefficients,
            "plugin_feature_scaling": scaling, "plugin_sigma": sigma})
    value = {"models": models, "multipliers": prepared["multipliers"],
             "weights": prepared["weights"], "reporting_ids": prepared["reporting_ids"]}
    # Numeric arrays are serialized by value; no object repr or pointer identity.
    plain = json.loads(json.dumps(value, allow_nan=False,
                                  default=lambda item: np.asarray(item).tolist()))
    return digest(plain)


def prepare_coordinate(f, row, folder):
    import h5py
    from scripts.run_gap_candidate_marginal_value import _opened, DATASET_GROUPS, three_arm_role_indices
    shared = json.loads(Path(row["bank"]).read_bytes())["shared"]
    # Historical SHARED_BLOCK schemas include task and seed, but some do not
    # include family. Family is bound by the inherited freeze and bank hash.
    if (any(shared.get(k) != row[k] for k in ("task", "seed"))
            or ("family" in shared and shared["family"] != row["family"])):
        raise ValueError("engine bank coordinate mismatch")
    with h5py.File(f["hdf5"], "r") as handle:
        dataset = handle[f"{DATASET_GROUPS[row['family']]}/{row['task']}/train"]
        roles = three_arm_role_indices(len(dataset), task_name=row["task"], seed=row["seed"])
        scale_ids, stack_ids = split_calibration_ids(
            roles["gap_audit"], namespace=f"{f['split_namespace']}|{row['family']}|{row['task']}|{row['seed']}")
        groups = [roles["discovery_development"], scale_ids, stack_ids, roles["reporting"]]
        if len(set(np.concatenate(groups).tolist())) != sum(map(len, groups)):
            raise ValueError("fit/scale/stack/report row identity overlap")
        x, y = _opened(dataset, roles["discovery_development"], response=True)
        scale_x, scale_y = _opened(dataset, scale_ids, response=True)
        stack_x, stack_y = _opened(dataset, stack_ids, response=True)
    supports = {compile_fixed_formula_support(r["expression"], x.shape[1]): r for r in shared["E0_rows"]}
    if not supports:
        raise ValueError("empty engine bank")
    spec = ScaleCalibrationSpec(**f["scale_spec"])
    models, components = [], []
    matrices = {a: [] for a in ARMS}
    multipliers = {a: [] for a in ARMS}
    for support, bank_row in supports.items():
        frozen = freeze_expanded_formula_model([bank_row], n_features=x.shape[1],
            prior=NormalInverseGammaPrior(), exploration_identity=digest(bank_row),
            coefficient_policy=EXPANDED_FORMULA_POLICY, minimum_supports=1)
        engine = frozen.engine(frozen.stable_hash)
        posterior = engine.fit_batch(x, y)
        if len(posterior.members) != 1:
            raise ValueError("component must have exactly one structure")
        coefficients, scaling, sigma = _plugin_fit(design_matrix(x, support), y)
        model = (support, engine, posterior, coefficients, scaling, sigma)
        models.append(model)
        scale_predictions = _component_predictions(model, scale_x)
        stack_predictions = _component_predictions(model, stack_x)
        calibrations = {}
        for kind in ("plugin", "bayes"):
            loc, scale, family, df = scale_predictions[kind]
            multiplier, audit = fit_scale_multiplier(scale_y, loc, scale, family=family, df=df, spec=spec)
            calibrations[kind] = audit
            for arm in [a for a in ARMS if kind in a]:
                log_s = multiplier if arm.endswith("calibrated") else 0.0
                sloc, sscale, sfamily, sdf = stack_predictions[kind]
                matrices[arm].append(scaled_logpdf(stack_y, sloc, sscale, family=sfamily,
                                                df=sdf, log_multiplier=log_s))
                multipliers[arm].append(log_s)
        cp = engine.conditional_parameters(posterior.members[0])
        components.append({"support": list(support), "bank_row": bank_row,
            "bayes_model_identity": frozen.stable_hash,
            "bayes_conditional": {"mean": cp.mean.tolist(), "covariance_factor": cp.covariance_factor.tolist(),
                                  "noise_shape": cp.noise_shape, "noise_scale": cp.noise_scale},
            "plugin_coefficients": coefficients.tolist(), "plugin_feature_scaling": scaling.tolist(),
            "plugin_training_sigma": sigma, "calibration": calibrations})
    weights, optimizers = {}, {}
    for arm in ARMS:
        weights[arm], optimizers[arm] = fit_stacking_weights(
            np.column_stack(matrices[arm]), seed=row["seed"], random_starts=f["stacking_random_starts"])
    frozen_record = {"schema": "bank-calibration-coordinate-predictors-v1", "coordinate": row,
        "components": components, "multipliers": multipliers,
        "prior": asdict(NormalInverseGammaPrior()),
        "fit_inputs_sha256": array_identity(x), "fit_responses_sha256": array_identity(y),
        "input_bank_row_count": len(shared["E0_rows"]), "unique_support_count": len(supports),
        "weights": {k: v.tolist() for k, v in weights.items()}, "stacking_optimizers": optimizers,
        "role_row_ids": {"fit": list(map(int, groups[0])), "scale": list(map(int, scale_ids)),
                         "stack": list(map(int, stack_ids)), "report": list(map(int, groups[3]))},
        "scale_responses_sha256": array_identity(scale_y), "stack_responses_sha256": array_identity(stack_y),
        "reporting_opened": False, "test_ood_accessed": False}
    prepared = {"models": models, "multipliers": multipliers, "weights": weights,
                "reporting_ids": roles["reporting"], "record": frozen_record}
    frozen_record["predictor_state_identity"] = _predictor_state_identity(prepared)
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "PREDICTORS_FROZEN.json", frozen_record)
    return prepared


def report_coordinate(f, row, prepared):
    if (prepared["record"]["coordinate"] != row
            or prepared["record"].get("predictor_state_identity") != _predictor_state_identity(prepared)):
        raise ValueError("frozen in-memory predictor or reporting allocation changed")
    import h5py
    from scripts.run_gap_candidate_marginal_value import _opened, DATASET_GROUPS
    with h5py.File(f["hdf5"], "r") as handle:
        x, y = _opened(handle[f"{DATASET_GROUPS[row['family']]}/{row['task']}/train"],
                       prepared["reporting_ids"], response=True)
    matrices = {a: [] for a in ARMS}
    cdfs = {a: [] for a in ARMS}
    means = {a: [] for a in ARMS}
    for j, model in enumerate(prepared["models"]):
        predictions = _component_predictions(model, x)
        for arm in ARMS:
            kind = "plugin" if "plugin" in arm else "bayes"
            loc, scale, family, df = predictions[kind]
            matrices[arm].append(scaled_logpdf(y, loc, scale, family=family, df=df,
                                             log_multiplier=prepared["multipliers"][arm][j]))
            cdfs[arm].append(scaled_cdf(y,loc,scale,family=family,df=df,
                                      log_multiplier=prepared['multipliers'][arm][j]))
            means[arm].append(loc)
    scores, rmse, calibration_report = {}, {}, {}
    for arm in ARMS:
        scores[arm] = float(np.mean(mixture_log_density(np.column_stack(matrices[arm]), prepared["weights"][arm])))
        prediction = np.column_stack(means[arm]) @ prepared["weights"][arm]
        calibration_report[arm]=pit_summary(np.column_stack(cdfs[arm]) @ prepared['weights'][arm])
        rmse[arm] = float(np.linalg.norm(y - prediction) / np.sqrt(len(y)))
    if not all(np.isfinite(v) for v in (*scores.values(), *rmse.values())):
        raise FloatingPointError("nonfinite reporting score")
    return {"scores": scores, "rmse": rmse, "calibration_diagnostics":calibration_report,"report_row_count": len(y),
        "D_minus_B": scores[ARMS[3]] - scores[ARMS[1]],
        "C_minus_A": scores[ARMS[2]] - scores[ARMS[0]],
        "D_minus_C": scores[ARMS[3]] - scores[ARMS[2]],
        "B_minus_A": scores[ARMS[1]] - scores[ARMS[0]],
        "calibration_interaction": (scores[ARMS[3]] - scores[ARMS[2]]) - (scores[ARMS[1]] - scores[ARMS[0]]),
        "test_ood_accessed": False, "confirmation_accessed": False}


def summarize(f, rows):
    identities_match = [r.get("coordinate") for r in rows] == f["coordinates"]
    complete = identities_match and all("result" in r for r in rows)
    summary = {"schema": "bank-calibration-factorial-summary-v1", "complete": complete,
        "row_count": len(rows), "registered_count": len(f["coordinates"]),
        "failure_count": sum("failure" in r for r in rows), "claim_boundary": CLAIM,
        "retrospective_development": True, "confirmation_claim_authorized": False,
        "primary": "D_minus_B", "contrasts": {}, "llm_calls": 0,
        "test_ood_accessed": False, "confirmation_accessed": False,
        "registered_coordinate_identity_match": identities_match}
    if not complete:
        return summary
    for metric in ("D_minus_B", "C_minus_A", "D_minus_C", "B_minus_A", "calibration_interaction"):
        groups = {}
        for row in rows:
            coordinate = row["coordinate"]
            groups.setdefault(coordinate["family"] + "/" + coordinate["task"], []).append(row["result"][metric])
        task_means = {k: float(np.mean(v)) for k, v in groups.items()}
        values = np.asarray(list(task_means.values()))
        samples = np.random.default_rng(f["bootstrap_seed"]).choice(values, (f["bootstrap_resamples"], len(values)))
        summary["contrasts"][metric] = {"task_means": task_means, "task_mean": float(np.mean(values)),
            "ci95": np.quantile(np.mean(samples, axis=1), [.025, .975]).tolist()}
    return summary


def execute(f, output):
    verify_inputs(f)
    output = outside_worktrees(output)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "FREEZE.json", f)
    prepared, rows, preparations = [], [], []
    for index, coordinate in enumerate(f["coordinates"]):
        print(f"prepare [{index+1}/{len(f['coordinates'])}] {coordinate['task']} {coordinate['seed']}", flush=True)
        try:
            prepared.append(prepare_coordinate(f, coordinate, output / f"coordinate_{index:03d}"))
            preparations.append({"coordinate": coordinate, "stage": "predictor_frozen", "reporting_opened": False})
        except Exception as error:
            prepared.append(None)
            preparations.append({"coordinate": coordinate, "failure": type(error).__name__, "message": str(error), "stage": "fit"})
        write(output / f"PREPARATION_{index:03d}.json", preparations[-1])
    if any(state is None for state in prepared):
        write(output / "FAILURES.json", [r for r in preparations if "failure" in r])
        write(output / "SUMMARY.json", summarize(f, preparations))
        return 1
    frozen_paths = [output / f"coordinate_{i:03d}" / "PREDICTORS_FROZEN.json" for i in range(len(prepared))]
    identities = {str(path.relative_to(output)): hash_file(path) for path in frozen_paths}
    write(output / "ALL_PREDICTORS_FROZEN.json", {"predictors": identities, "reporting_opened": False})
    for path in frozen_paths:
        if hash_file(path) != identities[str(path.relative_to(output))]:
            raise ValueError("predictor changed before reporting barrier")
    # Global barrier: no report callback is reached until every predictor has
    # frozen. Reporting failure cannot trigger refitting or replacement.
    for index, (coordinate, state) in enumerate(zip(f["coordinates"], prepared, strict=True)):
        try:
            path = frozen_paths[index]
            if hash_file(path) != identities[str(path.relative_to(output))]:
                raise ValueError("frozen predictor file changed")
            result = report_coordinate(f, coordinate, state)
            entry = {"coordinate": coordinate, "result": result}
        except Exception as error:
            entry = {"coordinate": coordinate, "failure": type(error).__name__, "message": str(error), "stage": "report"}
        rows.append(entry)
        write(output / f"coordinate_{index:03d}" / "RESULT.json", entry)
    summary = summarize(f, rows)
    write(output / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary["complete"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--source-freeze", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if not args.source_freeze or args.freeze or args.output_root:
            parser.error("prepare requires only --source-freeze and --prepare")
        prepare(args.source_freeze, args.prepare, ScaleCalibrationSpec())
        print(f"Prepared diagnostic only: {args.prepare}")
        return 0
    if not args.freeze or not args.output_root or args.source_freeze:
        parser.error("execution requires --freeze and --output-root")
    return execute(json.loads(args.freeze.read_bytes()), args.output_root)


if __name__ == "__main__":
    raise SystemExit(main())
