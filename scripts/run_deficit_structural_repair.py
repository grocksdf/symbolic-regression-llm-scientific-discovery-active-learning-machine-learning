"""Explicit development-only entry point for deficit-conditioned repair.

Preparation reads JSON metadata and hashes file bytes; it does not load response
arrays or contact a provider. Execution accepts only an explicitly supplied role
allocation, never selects benchmark tasks, and never resumes an old output root.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get("HYPOTHESIS_MVP_ROOT", ROOT.parent / "hypothesis_mvp")).resolve()
sys.path[:0] = [str(ROOT), str(MAIN)]

import numpy as np
from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.run_bank_calibration_factorial import source_identity, runtime_identity, outside_worktrees
from scripts.run_regional_structural_matrix import hash_file, write
from scripts.structured_feedback_loop import REFERENCE_BACKEND
from scripts import structured_prompt_codec as codec

SCHEMA = "deficit-structural-repair-development-freeze-v1"
CYCLE_ROLES = ("diagnosis", "left", "right", "calibration", "admission")
CLAIM = ("Development mechanism run only. Diagnostic scores are advisory, not proof of "
         "missing topology; no confirmation, formula-recovery, or superiority claim is authorized.")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _absolute(path, *, external=True):
    value = Path(path)
    if not value.is_absolute():
        raise ValueError("all input/output paths must be explicit absolute paths")
    return outside_worktrees(value) if external else value.resolve()


def _configuration(raw):
    from scripts.deficit_structural_repair import RepairLoopConfig
    from scripts.predictive_deficit_diagnostics import DeficitConfig
    if not isinstance(raw, dict):
        raise ValueError("explicit repair configuration object required")
    value = dict(raw)
    value["diagnostic_config"] = DeficitConfig(**value.get("diagnostic_config", {}))
    return RepairLoopConfig(**value)


def _bound_role(raw):
    if isinstance(raw,dict) and set(raw)=={'path','dataset','indices','row_ids'}:
        path=_absolute(raw['path']);indices=raw['indices'];ids=raw['row_ids']
        if (path.suffix.lower() not in {'.h5','.hdf5'} or not isinstance(raw['dataset'],str)
                or not raw['dataset'].endswith('/train') or '..' in raw['dataset'].split('/')
                or not isinstance(indices,list) or not indices
                or any(type(i) is not int or i<0 for i in indices) or len(set(indices))!=len(indices)
                or not isinstance(ids,list) or len(ids)!=len(indices) or len(set(ids))!=len(ids)
                or any(not isinstance(i,str) or not i for i in ids)):
            raise ValueError('explicit development train dataset and aligned unique indices required')
        return {**raw,'path':str(path),'sha256':hash_file(path)}
    if not isinstance(raw, dict) or set(raw) != {"path", "row_ids"}:
        raise ValueError("role needs exactly an NPZ path and ordered row_ids")
    path = _absolute(raw["path"])
    ids = raw["row_ids"]
    if (path.suffix.lower() != ".npz" or not isinstance(ids, list) or not ids
            or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError("role needs NPZ and nonempty unique opaque row identities")
    return {"path": str(path), "row_ids": ids, "sha256": hash_file(path)}


def _provider(raw):
    required = {"provider_env", "provider_url", "provider_model", "reasoning_effort",
                "max_tokens", "max_total_input_bytes", "provider_gate"}
    if (not isinstance(raw, dict) or not required <= set(raw)
            or set(raw) - required - {"thinking_type"}):
        raise ValueError("explicit provider fields and saved transport gate required")
    value = dict(raw)
    value["thinking_type"] = value.get("thinking_type", "")
    for key in ("max_tokens", "max_total_input_bytes"):
        if type(value[key]) is not int or value[key] <= 0:
            raise ValueError("positive frozen provider and input-byte budgets required")
    if (not isinstance(value["provider_url"], str) or not value["provider_url"].startswith("https://")
            or not isinstance(value["provider_model"], str) or not value["provider_model"].strip()):
        raise ValueError("explicit HTTPS endpoint and model required")
    if value["reasoning_effort"] not in {"", "none", "minimal", "low", "medium", "high", "max"}:
        raise ValueError("unsupported reasoning effort")
    if value["thinking_type"] not in {"", "enabled", "disabled"}:
        raise ValueError("unsupported thinking type")
    gate_path = _absolute(value["provider_gate"])
    env = _absolute(value["provider_env"], external=False)
    gate = _read_json(gate_path)
    if (gate.get("schema") != "response-free-provider-transport-preflight-v2"
            or gate.get("http_status") != 200 or gate.get("classification") != "transport_2xx"
            or gate.get("openai_completion_contract_valid") is not True
            or gate.get("scientific_data_accessed") is not False
            or gate.get("base_url", "").rstrip("/") != value["provider_url"].rstrip("/")
            or gate.get("model") != value["provider_model"]
            or str(_absolute(gate.get("provider_env_path", ""), external=False)) != str(env)
            or gate.get("reasoning_effort", "") != value["reasoning_effort"]
            or gate.get("thinking_type", "") != value["thinking_type"]):
        raise ValueError("provider transport contract or saved identity mismatch")
    env_hash = hash_file(env)
    if "provider_env_sha256" in gate and gate["provider_env_sha256"] != env_hash:
        raise ValueError("credential file differs from transport preflight")
    value.update(provider_env=str(env), provider_gate=str(gate_path),
                 provider_env_sha256=env_hash, provider_gate_sha256=hash_file(gate_path),
                 provider_gate_credential_content_bound="provider_env_sha256" in gate,
                 attempts_per_request=2, retry_empty_content=True)
    return value


def _manifest_content(manifest):
    if (not isinstance(manifest, dict)
            or set(manifest) != {"development_only", "E0", "config", "data", "provider"}
            or manifest["development_only"] is not True):
        raise ValueError("explicit development-only manifest required; no confirmation reader")
    if (not isinstance(manifest["E0"], list) or not manifest["E0"]
            or any(not isinstance(r, dict) or not isinstance(r.get("expression"), str)
                   or not r["expression"].strip() for r in manifest["E0"])):
        raise ValueError("nonempty supplied engine formula bank required")
    config = _configuration(manifest["config"])
    data = manifest["data"]
    if not isinstance(data, dict) or set(data) != {"fit", "reporting", *CYCLE_ROLES}:
        raise ValueError("explicit fitting, diagnosis, search, calibration, admission and reporting allocation required")
    roles = {r: _bound_role(data[r]) for r in ("fit", "reporting")}
    for role in CYCLE_ROLES:
        if not isinstance(data[role], list) or len(data[role]) != config.cycles:
            raise ValueError("one fresh role shard per registered cycle required")
        roles[role] = [_bound_role(row) for row in data[role]]
    entries = [roles["fit"], roles["reporting"], *(v for r in CYCLE_ROLES for v in roles[r])]
    ids = [i for entry in entries for i in entry["row_ids"]]
    scopes=[(e['path'],e.get('dataset')) for e in entries]
    if len(ids) != len(set(ids)) or any(
            scopes[i]==scopes[j] and ("indices" not in a or "indices" not in b
                or set(a['indices']) & set(b['indices']))
            for i,a in enumerate(entries) for j,b in enumerate(entries) if i<j):
        raise ValueError("role/cycle identities or file paths overlap")
    return {"E0": manifest["E0"], "E0_identity": digest(manifest["E0"]),
            "config": asdict(config), "data": roles, "provider": _provider(manifest["provider"])}


def prepare(manifest_path, destination):
    manifest_path, destination = _absolute(manifest_path), _absolute(destination)
    if destination.exists():
        raise FileExistsError("freeze already exists")
    payload = _manifest_content(_read_json(manifest_path))
    freeze = {"schema": SCHEMA, "development_only": True,
              "manifest_path": str(manifest_path), "manifest_sha256": hash_file(manifest_path),
              **payload, "mainline": source_identity(MAIN), "benchmark": source_identity(ROOT),
              "runtime": runtime_identity(), "predictive_backend": REFERENCE_BACKEND,
              "prompt_codec": codec.CODEC, "input_byte_limits": codec.INPUT_BYTE_LIMITS,
              "fitting_interface": codec.FITTING_INTERFACE,
              "confirmation_access_authorized": False, "test_ood_access_authorized": False,
              "failure_policy": "terminal-preserve-no-resume-no-replacement",
              "claim_boundary": CLAIM}
    freeze["identity"] = digest(freeze)
    write(destination, freeze)
    return freeze


def verify(freeze):
    if (freeze.get("schema") != SCHEMA or freeze.get("development_only") is not True
            or freeze.get("predictive_backend") != REFERENCE_BACKEND
            or freeze.get("confirmation_access_authorized") is not False
            or freeze.get("test_ood_access_authorized") is not False
            or freeze.get("prompt_codec") != codec.CODEC
            or freeze.get("input_byte_limits") != codec.INPUT_BYTE_LIMITS
            or freeze.get("fitting_interface") != codec.FITTING_INTERFACE
            or freeze.get("failure_policy") != "terminal-preserve-no-resume-no-replacement"
            or freeze.get("claim_boundary") != CLAIM
            or freeze.get("identity") != digest({k: v for k, v in freeze.items() if k != "identity"})):
        raise ValueError("unknown or changed deficit repair registration")
    if (freeze["mainline"] != source_identity(MAIN) or freeze["benchmark"] != source_identity(ROOT)
            or freeze["runtime"] != runtime_identity()):
        raise ValueError("registered source or interpreter/dependencies changed")
    manifest = _absolute(freeze["manifest_path"])
    if hash_file(manifest) != freeze["manifest_sha256"]:
        raise ValueError("registered manifest changed")
    for key, value in _manifest_content(_read_json(manifest)).items():
        if freeze[key] != value:
            raise ValueError("registered input changed: " + key)


def _load_role(entry, role):
    path = _absolute(entry["path"])
    if hash_file(path) != entry["sha256"]:
        raise ValueError("role file changed before its response access")
    if 'dataset' in entry:
        import h5py
        indices=entry['indices'];ordered=sorted(indices)
        with h5py.File(path,'r') as handle:
            ds=handle[entry['dataset']]
            values=np.asarray(ds[ordered,:],dtype=float)
        lookup={index:i for i,index in enumerate(ordered)}
        values=values[[lookup[i] for i in indices]]
        data=RoleDataset(role,values[:,1:],values[:,0])
        if len(entry['row_ids'])!=len(data.X):raise ValueError('source row count mismatch')
        return tuple(entry['row_ids']),data
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != {"X", "y"}:
            raise ValueError("role NPZ must contain only numeric X and y arrays")
        data = RoleDataset(role, arrays["X"], arrays["y"])
    if len(entry["row_ids"]) != len(data.X):
        raise ValueError("role response row count differs from registered row IDs")
    return tuple(entry["row_ids"]), data


def _make_runtime(provider, n_features, plans_per_cycle, budget):
    from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
    from hypothesis_mvp.discovery.proposal_runtime import ProposalRuntime, ProviderSettings, ProviderRoute
    from scripts.provider_transport_preflight import _key
    settings = ProviderSettings(routes=(ProviderRoute(base_url=provider["provider_url"],
        model=provider["provider_model"], api_key=_key(Path(provider["provider_env"]))),),
        attempts=provider["attempts_per_request"], retry_empty_content=provider["retry_empty_content"],
        max_tokens=provider["max_tokens"], thinking_type=provider["thinking_type"],
        reasoning_effort=provider["reasoning_effort"])
    runtime = ProposalRuntime(EquationRuntime(n_features, refit_policy="pcpi-expanded-fixed-inner-v1"),
                              n_features, settings, plans_per_cycle)
    runtime.structured_input_budget = budget
    return runtime


def execute(freeze_path, output_root):
    from scripts.deficit_structural_repair import run_repair_loop
    freeze_path, root = _absolute(freeze_path), _absolute(output_root)
    freeze = _read_json(freeze_path)
    verify(freeze)
    root.mkdir(parents=True, exist_ok=False)
    # Copy the original registration bytes, rather than silently rewriting it.
    (root / "FREEZE.json").write_bytes(freeze_path.read_bytes())
    stage = "fit"
    try:
        config = _configuration(freeze["config"])
        fit_ids, fit = _load_role(freeze["data"]["fit"], DataRole.DEVELOPMENT)
        budget = codec.RunInputBudget(freeze["provider"]["max_total_input_bytes"], root / "INPUT_BUDGET_LEDGER")
        runtime = _make_runtime(freeze["provider"], fit.X.shape[1], config.plans_per_cycle, budget)
        row_ids = {"fit": fit_ids, "reporting": tuple(freeze["data"]["reporting"]["row_ids"])}
        row_ids.update({role: [tuple(e["row_ids"]) for e in freeze["data"][role]] for role in CYCLE_ROLES})
        opened = set()

        def read_cycle(cycle, role):
            if (type(cycle) is not int or not 0 <= cycle < config.cycles or role not in CYCLE_ROLES
                    or (cycle, role) in opened):
                raise ValueError("unregistered or repeated cycle response access")
            opened.add((cycle, role))
            return _load_role(freeze["data"][role][cycle], DataRole.VALIDATION)

        def read_reporting():
            if (len(opened) != config.cycles * len(CYCLE_ROLES)
                    or not (root / "loop" / "FINAL_BANK_FROZEN.json").is_file()
                    or ("reporting", None) in opened):
                raise ValueError("reporting requires every cycle and all frozen Banks")
            opened.add(("reporting", None))
            return _load_role(freeze["data"]["reporting"], DataRole.VALIDATION)

        stage = "repair_loop"
        result = run_repair_loop(E0=freeze["E0"], fit=fit, fit_ids=fit_ids, row_ids=row_ids,
            read_cycle=read_cycle, read_reporting=read_reporting, runtime=runtime,
            output_root=root / "loop", config=config)
        write(root / "RESULT.json", result)
        return result
    except Exception as error:
        # No exception text or provider request object: credentials are never
        # copied into wrapper failure artifacts. Detailed safe loop logs persist.
        write(root / "FAILURE.json", {"schema": SCHEMA, "stage": stage,
            "error_type": type(error).__name__, "protocol_complete": False,
            "retry_authorized": False, "artifacts_preserved": True})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="explicit development JSON manifest")
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    if args.prepare:
        if args.output_root:
            parser.error("prepare takes manifest and a new freeze file only")
        freeze = prepare(args.prepare, args.freeze)
        print(json.dumps({"freeze": str(args.freeze), "identity": freeze["identity"],
                          "provider_calls": 0, "response_arrays_opened": False}))
        return 0
    if not args.output_root:
        parser.error("execution requires an existing freeze and a new output-root")
    result = execute(args.freeze, args.output_root)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("protocol_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
