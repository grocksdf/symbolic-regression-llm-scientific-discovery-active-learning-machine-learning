"""Read-only mechanism audit of saved selector artifacts; never rescore data.

An observed-subset best reward is NOT the full-pool oracle. Search-fold
rewards also cannot certify independent admission or reporting improvement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def read(path, inputs):
    raw = Path(path).read_bytes()
    inputs[str(Path(path).resolve())] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def audit_coordinate(root, inputs):
    root = Path(root)
    pool = read(root / "PROPOSAL_POOL_FROZEN.json", inputs)
    identity = pool["identity"]
    if identity != digest({k:v for k,v in pool.items() if k != "identity"}):
        raise ValueError("pool identity mismatch")
    by_id = {r["plan_id"]:r for r in pool["rows"]}
    if len(by_id) != len(pool["rows"]):
        raise ValueError("duplicate plan IDs")
    frozen = read(root / "GENERATION_FROZEN.json", inputs)
    plan = read(root / "PLAN.json", inputs)
    observed, mode_rows = {}, {}
    for mode in ("random", "thompson"):
        g = read(root / f"{mode}_GENERATION.json", inputs)
        if digest(g) != frozen[mode] or g["pool_identity"] != identity:
            raise ValueError("generation identity mismatch")
        trace_path = root / f"{mode}_ATTEMPTS.jsonl"
        raw = trace_path.read_bytes()
        inputs[str(trace_path.resolve())] = hashlib.sha256(raw).hexdigest()
        if [json.loads(line) for line in raw.splitlines() if line.strip()] != g["records"]:
            raise ValueError("attempts/generation records mismatch")
        rewards = {"primary":[], "control":[]}
        counts = {"primary":Counter(), "control":Counter()}
        seen, entered = set(), {"primary":set(), "control":set()}
        for record in g["records"]:
            if len(record["slots"]) != 2:
                raise ValueError("paired record does not contain two slots")
            for role, slot in zip(("primary", "control"), record["slots"]):
                pid, outcome = slot["plan_id"], slot["outcome"]
                if pid not in by_id or pid in seen or outcome["plan_id"] != pid:
                    raise ValueError("unknown/repeated/misbound plan")
                if slot.get("slot_role", role) != role:
                    raise ValueError("slot role mismatch")
                seen.add(pid)
                status = outcome["status"]
                counts[role][status] += 1
                if status == "scored":
                    gains = outcome["fold_gains"]
                    if len(gains) != 2 or not np.all(np.isfinite(gains)):
                        raise ValueError("invalid saved fold rewards")
                    value = float(np.mean(gains))
                elif status in {"invalid", "duplicate"} and not outcome["fold_gains"]:
                    value = 0.  # Historical executed KEEP_E0, not an imputed missing score.
                else:
                    raise ValueError("unknown outcome cannot become zero")
                if pid in observed and observed[pid] != (status, value):
                    raise ValueError("same plan has inconsistent observed rewards across arms")
                observed[pid] = (status, value)
                rewards[role].append(value)
                eligible = slot.get("entered_candidate_bank", status == "scored")
                if eligible:
                    entered[role].add(by_id[pid]["plan"]["expression"])
        if len(seen) != g["executed_slots"]:
            raise ValueError("slot accounting mismatch")
        candidates = {r["expression"] for r in g["candidates"]}
        if candidates != entered["primary"] | entered["control"]:
            raise ValueError("candidate eligibility lineage mismatch")
        observations = g["policy"]["observations"]
        x = np.asarray([np.asarray(o["primary"]["features"]) - np.asarray(o["control"]["features"])
                        for o in observations], dtype=float)
        mode_rows[mode] = {
            "executed_slots": len(seen), "pool_coverage": len(seen)/len(by_id),
            "blocks": len(g["records"]), "status_by_role": {r:dict(c) for r,c in counts.items()},
            "mean_search_reward_by_role": {r:float(np.mean(v)) if v else None for r,v in rewards.items()},
            "best_observed_search_reward_with_keep_e0": max([0.] + rewards["primary"] + rewards["control"]),
            "best_primary_search_reward_with_keep_e0": max([0.] + rewards["primary"]),
            "control_better_than_primary_blocks": sum(c>p for p,c in zip(rewards["primary"],rewards["control"])),
            "candidate_count":len(candidates), "primary_candidates_entering_bank":len(entered["primary"]),
            "control_candidates_entering_bank":len(entered["control"]),
            "paired_feature_rank":int(np.linalg.matrix_rank(x)) if len(x) else 0,
            "uninformative_feature_columns": [i for i in range(x.shape[1]) if not np.any(x[:,i])] if len(x) else [],
            "policy_updates":g["policy"]["update_count"],
            "density_evaluations":g["density_evaluations"], "model_fits":g["model_fits"],
            "optimizer_fits":g["optimizer_fits"],
        }
    result = read(root / "RESULT.json", inputs)
    if result["pool_identity"] != identity or not result["protocol_complete"]:
        raise ValueError("result identity/incomplete coordinate")
    features = np.asarray([r["features"] for r in by_id.values()])
    known_scored = [v for status,v in observed.values() if status == "scored"]
    return {"task_identity":pool["task_identity"], "pool_identity":identity,
        "proposal_input_count":pool["input_count"], "unique_compiled_pool_count":len(by_id),
        "pool_rejections":dict(Counter(r["stage"] for r in pool["rejections"])),
        "core_duplicates_in_pool":sum(bool(r["core_duplicate"]) for r in by_id.values()),
        "observed_unique_plan_count":len(observed), "observed_scored_count":len(known_scored),
        "unobserved_plan_count":len(by_id)-len(observed),
        "observed_positive_search_rewards":sum(v>0 for v in known_scored),
        "observed_subset_best_search_reward_with_keep_e0":max([0.]+known_scored),
        "full_pool_oracle_known":len(observed)==len(by_id),
        "constant_feature_names":[name for i,name in enumerate(pool["feature_names"])
                                  if np.all(features[:,i] == features[0,i])],
        "shared_proposal_logical_calls":sum(a["logical_calls"] for a in plan["proposal_audits"]),
        "modes":mode_rows,
        "reporting_gain_by_mode":{m:result["reports"][m]["gains"]["screened_predictive_stacking"]
                                  for m in ("random","thompson")}}


def audit_run(source):
    source = Path(source).resolve()
    inputs = {}
    freeze = read(source / "FREEZE.json", inputs)
    # Only the local completed-output files below are opened. No bank paths,
    # metadata, HDF5, credential path, or dataset reader in the freeze is used.
    rows, failures = [], []
    for i, coordinate in enumerate(freeze["coordinates"]):
        try:
            row = audit_coordinate(source / f"coordinate_{i:03d}", inputs)
            if row["task_identity"] != coordinate["family"]+"/"+coordinate["task"]:
                raise ValueError("coordinate task identity mismatch")
            requests = sorted((source/f"coordinate_{i:03d}_proposals").glob("REQUEST_*.json"))
            contexts = []
            for path in requests:
                payload = read(path, inputs)["payload"]
                contexts.append({"contract":payload.get("contract"),
                                 "payload_keys":sorted(payload),
                                 "local_diagnostic_present":any("local" in k.lower() or "feedback" in k.lower()
                                                                for k in payload)})
            row["observed_generation_contexts"] = contexts
            row["generation_context_verified_from_requests"] = bool(contexts)
            row["registered_generation_context_contract"] = freeze.get("generation_context_contract")
            rows.append({"index":i,"family":coordinate["family"],"task":coordinate["task"],
                         "seed":coordinate["seed"],**row})
        except Exception as error:
            failures.append({"index":i,"error_type":type(error).__name__,"message":str(error)})
    summary = {"registered_coordinate_count":len(freeze["coordinates"]), "audited_coordinate_count":len(rows),
        "unique_compiled_pool_count":sum(r["unique_compiled_pool_count"] for r in rows),
        "observed_unique_plan_count":sum(r["observed_unique_plan_count"] for r in rows),
        "unobserved_plan_count":sum(r["unobserved_plan_count"] for r in rows),
        "coordinates_with_positive_observed_search_reward":sum(r["observed_subset_best_search_reward_with_keep_e0"]>0 for r in rows),
        "all_full_pool_oracles_known":bool(rows) and all(r["full_pool_oracle_known"] for r in rows),
        "modes":{m:{k:sum(r["modes"][m][k] for r in rows) for k in
                    ("executed_slots","blocks","candidate_count","control_candidates_entering_bank",
                     "control_better_than_primary_blocks","density_evaluations","model_fits","optimizer_fits")}
                 for m in ("random","thompson")}}
    return {"schema":"selector-observed-pool-readonly-audit-v1", "complete":not failures,
        "source_output":str(source), "summary":summary, "coordinates":rows,"failures":failures,
        "input_sha256":inputs, "provider_calls":0, "new_response_access":False,
        "new_candidate_scoring":False, "post_result_diagnostic_only":True,
        "claim_boundary":"Observed-subset search rewards only. Their maximum bounds this observed subset, not the unseen full pool; it is a lower bound on the full-pool best search reward. No independent reporting oracle, selector superiority, or new efficacy claim."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-output",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise ValueError("audit output already exists")
    source=args.source_output.resolve()
    target=args.output.resolve()
    if source == target or source in target.parents:
        raise ValueError("append audit outside the historical output root")
    result=audit_run(source)
    result["audit_source_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
    print(json.dumps({"complete":result["complete"],"summary":result["summary"],"failures":result["failures"]},ensure_ascii=False))
    return 0 if result["complete"] else 1


if __name__=="__main__":
    raise SystemExit(main())
