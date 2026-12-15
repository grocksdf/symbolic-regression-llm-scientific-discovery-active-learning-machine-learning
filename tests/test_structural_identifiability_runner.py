from dataclasses import asdict
from hashlib import sha256
import json
import numpy as np
import pytest
from scripts.run_structural_identifiability import fixture, synthetic_suite, _read_manifest, main


def input_manifest(tmp_path, *, extra_array=False):
    candidates,data,policy=fixture("wider_action_domain",4401)
    arrays=dict(refit_X=data.refit.X,refit_y=data.refit.y,check_X=data.check.X,check_y=data.check.y,action_X=data.actions.X)
    if extra_array: arrays["action_y"]=np.zeros(len(data.action_ids))
    np.savez(tmp_path/"INPUT.npz",**arrays)
    manifest=dict(schema="igasd-h1-input-v1",data_file="INPUT.npz",
        data_sha256=sha256((tmp_path/"INPUT.npz").read_bytes()).hexdigest(),
        candidates=[asdict(c) for c in candidates],candidate_freeze_identity=data.candidate_freeze_identity,
        refit_ids=data.refit_ids,check_ids=data.check_ids,action_ids=data.action_ids,folds=data.folds,
        policy=asdict(policy),source_provenance="synthetic fixture")
    p=tmp_path/"INPUT.json"
    p.write_text(json.dumps(manifest),encoding="utf-8")
    return p


def test_registered_manifest(tmp_path):
    r=_read_manifest(input_manifest(tmp_path))
    assert r["evaluated_candidates"]==2
    assert r["pairs"][0]["action_budget_resolution"]=="above_resolution"
    assert r["potential_competing_pairs"]==1
    assert not r["query_authorized"]


def test_hidden_action_response_rejected(tmp_path):
    with pytest.raises(ValueError,match="exactly"):
        _read_manifest(input_manifest(tmp_path,extra_array=True))


def test_undeclared_manifest_field_rejected(tmp_path):
    p=input_manifest(tmp_path)
    m=json.loads(p.read_text());m["truth"]="x0";p.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="unregistered fields"): _read_manifest(p)


def test_hash_tampering(tmp_path):
    p=input_manifest(tmp_path)
    with (tmp_path/"INPUT.npz").open("ab") as f: f.write(b"changed")
    with pytest.raises(ValueError,match="hash mismatch"): _read_manifest(p)


def test_receipt_and_no_overwrite(tmp_path):
    p=input_manifest(tmp_path); out=tmp_path/"output"
    argv=["--manifest",str(p),"--output-dir",str(out)]
    main(argv)
    assert json.loads((out/"RECEIPT.json").read_text())["result_sha256"]==sha256((out/"RESULT.json").read_bytes()).hexdigest()
    with pytest.raises(SystemExit):main(argv)


def test_frozen_six_scenario_suite():
    result=synthetic_suite();s=result["summary"]
    assert result["case_count"]==48
    assert all(r["evaluated_runs"]==8 for r in s.values())
    assert s["exact_equivalence"]["symbolic_relation"]=={"proved_equal_real_polynomials":8}
    assert s["narrow_domain"]["action_budget_resolution"]=={"below_resolution":8}
    assert s["wider_action_domain"]["action_budget_resolution"]=={"above_resolution":8}
    assert s["high_noise"]["action_budget_resolution"]=={"unresolved":8}
    assert s["missing_structure"]["adequacy"]=={"all_tested_rejected":8}
    interactions=[r["report"] for r in result["records"] if r["scenario"]=="interaction"]
    assert all([c["adequacy"]["status"] for c in r["candidates"]]==["rejected","not_rejected","rejected"] for r in interactions)
