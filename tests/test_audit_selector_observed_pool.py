"""Saved-artifact diagnostics cannot invent scores for unobserved proposals."""
import json

import pytest

from scripts.audit_selector_observed_pool import audit_coordinate, audit_run, digest


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(root):
    root.mkdir()
    pool = {"task_identity":"fixture/task", "input_count":4, "rejections":[],
        "feature_names":[f"feature{i}" for i in range(8)],
        "rows":[{"plan_id":f"p{i}", "plan":{"expression":f"x0+{i}"},
                 "features":[float(i)/4]*8, "core_duplicate":False} for i in range(4)]}
    pool["identity"] = digest(pool)
    write(root/"PROPOSAL_POOL_FROZEN.json",pool)
    write(root/"PLAN.json",{"proposal_audits":[{"logical_calls":8}]})
    frozen = {}
    for mode in ("random","thompson"):
        primary = "p0" if mode=="random" else "p2"
        values = {"p0":-.5,"p1":3.,"p2":.25}
        slots=[{"plan_id":pid,"outcome":{"plan_id":pid,"status":"scored",
                  "fold_gains":[values[pid],values[pid]]}} for pid in (primary,"p1")]
        records=[{"block":0,"slots":slots}]
        generation={"pool_identity":pool["identity"],"records":records,"executed_slots":2,
            "candidates":[{"expression":pool["rows"][int(pid[1:])]["plan"]["expression"]}
                          for pid in (primary,"p1")],
            "policy":{"update_count":1,"observations":[
                {"primary":{"features":[0.]*8},"control":{"features":[1.]*8}}]},
            "density_evaluations":20,"model_fits":4,"optimizer_fits":2}
        write(root/f"{mode}_GENERATION.json",generation)
        (root/f"{mode}_ATTEMPTS.jsonl").write_text(json.dumps(records[0])+"\n",encoding="utf-8")
        frozen[mode]=digest(generation)
    write(root/"GENERATION_FROZEN.json",frozen)
    write(root/"RESULT.json",{"pool_identity":pool["identity"],"protocol_complete":True,
        "reports":{m:{"gains":{"screened_predictive_stacking":0.}} for m in ("random","thompson")}})


def test_observed_union_not_fabricated_full_pool_oracle(tmp_path):
    root=tmp_path/"coordinate"
    fixture(root)
    inputs={}
    result=audit_coordinate(root,inputs)
    assert result["observed_unique_plan_count"]==3
    assert result["unobserved_plan_count"]==1
    assert result["full_pool_oracle_known"] is False
    assert result["observed_subset_best_search_reward_with_keep_e0"]==3.
    assert result["observed_positive_search_rewards"]==2
    assert result["modes"]["thompson"]["best_primary_search_reward_with_keep_e0"]==.25
    assert result["modes"]["thompson"]["control_candidates_entering_bank"]==1
    assert all(".json" in name for name in inputs)


def test_tampered_generation_is_rejected(tmp_path):
    root=tmp_path/"coordinate"
    fixture(root)
    path=root/"random_GENERATION.json"
    generation=json.loads(path.read_text())
    generation["records"][0]["slots"][0]["outcome"]["fold_gains"]=[100.,100.]
    write(path,generation)
    with pytest.raises(ValueError,match="generation identity"):
        audit_coordinate(root,{})


def test_attempt_trace_mismatch_rejected(tmp_path):
    root=tmp_path/"coordinate"
    fixture(root)
    (root/"random_ATTEMPTS.jsonl").write_text("{}\n",encoding="utf-8")
    with pytest.raises(ValueError,match="attempts/generation"):
        audit_coordinate(root,{})


def test_run_does_not_follow_dataset_or_credential_paths(tmp_path):
    root=tmp_path/"source"
    root.mkdir()
    fixture(root/"coordinate_000")
    write(root/"FREEZE.json",{"coordinates":[{"family":"fixture","task":"task","seed":1}],
        "hdf5":"must-not-open.hdf5","provider_env":"must-not-open.env"})
    result=audit_run(root)
    assert result["complete"]
    assert result["provider_calls"]==0 and result["new_response_access"] is False
    assert result["summary"]["unobserved_plan_count"]==1
    assert not any(name.endswith((".hdf5",".env")) for name in result["input_sha256"])
