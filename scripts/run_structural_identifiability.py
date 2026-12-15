"""IGASD H1 development runner. Does not receive a hidden response or oracle.

Run a strict registered manifest or the frozen six-scenario synthetic suite.
All outputs are new artifacts; no existing run may be overwritten.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from hypothesis_mvp.data.roles import DataRole, RoleDataset, AcquisitionCovariates, covariate_fingerprint
from hypothesis_mvp.discovery.structural_identifiability import (
    Candidate, H1Input, H1Policy, analyze, freeze_candidate_identity, pcpi_reference_view)
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior

SCENARIOS = ("exact_equivalence", "narrow_domain", "wider_action_domain",
             "high_noise", "missing_structure", "interaction")
SEEDS = tuple(range(4401,4409))
MANIFEST_SCHEMA = "igasd-h1-input-v1"
ARRAY_KEYS = {"refit_X", "refit_y", "check_X", "check_y", "action_X"}


def _sha(raw): return sha256(raw).hexdigest()


def _dump(value): return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def _read_manifest(path):
    raw = path.read_bytes()
    m = json.loads(raw)
    required = {"schema", "data_file", "data_sha256", "candidates", "candidate_freeze_identity",
                "refit_ids", "check_ids", "action_ids", "folds", "policy", "source_provenance"}
    if not isinstance(m,dict) or not required.issubset(m) or set(m)-required-{"pcpi_prior"}:
        raise ValueError("manifest has missing or unregistered fields")
    if m["schema"] != MANIFEST_SCHEMA or not isinstance(m["source_provenance"],str) or not m["source_provenance"].strip():
        raise ValueError("invalid manifest schema or provenance")
    if not isinstance(m["data_file"],str) or Path(m["data_file"]).name != m["data_file"]:
        raise ValueError("data_file must be a sibling NPZ filename")
    data_path = path.parent/m["data_file"]
    if data_path.stat().st_size > 128*1024*1024: raise ValueError("input byte budget exceeded")
    blob = data_path.read_bytes()
    if _sha(blob) != m["data_sha256"]: raise ValueError("NPZ hash mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 256*1024*1024:
            raise ValueError("expanded NPZ byte budget exceeded")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        if set(z.files)!=ARRAY_KEYS: raise ValueError("NPZ must contain exactly the registered response-free action schema")
        arrays={k:z[k] for k in ARRAY_KEYS}
    for key, arr in arrays.items():
        if arr.dtype.kind not in "iuf" or arr.ndim != (2 if key.endswith("_X") else 1):
            raise ValueError("arrays must be numeric matrices or target vectors")
    candidates=[Candidate(**c) for c in m["candidates"]]
    policy=H1Policy(**m["policy"])
    a=arrays["action_X"]
    data=H1Input(RoleDataset(DataRole.DEVELOPMENT,arrays["refit_X"],arrays["refit_y"]),
        RoleDataset(DataRole.VALIDATION,arrays["check_X"],arrays["check_y"]),
        AcquisitionCovariates(DataRole.ACQUISITION_POOL,a,covariate_fingerprint(a)),
        tuple(m["refit_ids"]),tuple(m["check_ids"]),tuple(m["action_ids"]),tuple(m["folds"]),m["candidate_freeze_identity"])
    report=analyze(candidates,data,policy)
    report["source_provenance"]=m["source_provenance"]
    report["manifest_sha256"]=_sha(raw)
    report["data_sha256"]=m["data_sha256"]
    if "pcpi_prior" in m:
        # Fail separately; H1 does not silently substitute a posterior for
        # unsupported formulas or for failed numerical inference.
        try:
            report["pcpi_reference_view"]=pcpi_reference_view(candidates,data,policy,NormalInverseGammaPrior(**m["pcpi_prior"]))
        except (TypeError,ValueError,SyntaxError,FloatingPointError,OverflowError,np.linalg.LinAlgError) as exc:
            report["pcpi_reference_view"]={"status":"blocked","reason":str(exc)[:240],"query_authorized":False}
    return report


def fixture(name, seed):
    """Six explicit mechanism fixtures, not benchmark confirmation tasks.

    Candidate structure and data roles are fixed before generated observations.
    Noise is known by construction. No fitted prior or tuned task thresholds.
    """
    rng=np.random.default_rng(seed)
    n,m,k=160,80,101
    if name=="exact_equivalence":
        exprs=("2*x0+1","1+x0*2")
        sigma=.1
        fit=rng.uniform(.2,5,(n,1)); check=rng.uniform(.2,5,(m,1)); action=np.linspace(.1,6,k)[:,None]
        law=lambda x: 2*x[:,0]+1
    elif name in {"narrow_domain","wider_action_domain","high_noise"}:
        exprs=("1+x0","1+x0**(1/3)")
        sigma=.05 if name!="high_noise" else 2.
        if name=="narrow_domain":
            fit=rng.uniform(4.5,5.5,(n,1)); check=rng.uniform(4.5,5.5,(m,1)); action=np.linspace(4.5,5.5,k)[:,None]
        else:
            fit=rng.uniform(1,5,(n,1)); check=rng.uniform(2.5,3.5,(m,1)); action=np.linspace(.2,12,k)[:,None]
        law=lambda x: 1+np.cbrt(x[:,0])
    elif name=="missing_structure":
        exprs=("1+x0","1+x0+x0**2")
        sigma=.05
        fit=rng.uniform(-2,2,(n,1)); check=rng.uniform(-2,2,(m,1)); action=np.linspace(-2,2,k)[:,None]
        law=lambda x: np.sin(6*x[:,0])
    elif name=="interaction":
        exprs=("1+x0**2","1+x0*x1","1+x0+x1")
        sigma=.1
        fit=rng.uniform(-2,2,(n,2)); check=rng.uniform(-2,2,(m,2)); action=rng.uniform(-2,2,(k,2))
        law=lambda x: x[:,0]*x[:,1]+1
    else: raise ValueError("unknown fixture")
    candidates=tuple(Candidate(f"c{i}",e,"synthetic_frozen") for i,e in enumerate(exprs))
    identity=freeze_candidate_identity(candidates)
    y=law(fit)+rng.normal(0,sigma,n); cy=law(check)+rng.normal(0,sigma,m)
    data=H1Input(RoleDataset(DataRole.DEVELOPMENT,fit,y),RoleDataset(DataRole.VALIDATION,check,cy),
        AcquisitionCovariates(DataRole.ACQUISITION_POOL,action,covariate_fingerprint(action)),
        tuple(f"fit-{i}" for i in range(n)),tuple(f"check-{i}" for i in range(m)),tuple(f"action-{i}" for i in range(k)),
        tuple(int(i%2) for i in range(n)),identity)
    policy=H1Policy(4,sigma,"known synthetic Gaussian generator","fixed_design_known_noise")
    return candidates,data,policy


def synthetic_suite():
    records=[]
    for name in SCENARIOS:
        for seed in SEEDS:
            candidates,data,policy=fixture(name,seed)
            report=analyze(candidates,data,policy)
            records.append({"scenario":name,"seed":seed,"report":report})
    summary={}
    for name in SCENARIOS:
        subset=[r["report"] for r in records if r["scenario"]==name]
        from collections import Counter
        pairs=[p for r in subset for p in r["pairs"]]
        summary[name]={"runs":len(subset),"evaluated_runs":sum(r["evaluated_candidates"]==r["candidate_count"] for r in subset),
            "adequacy":dict(Counter(r["adequacy_status"] for r in subset)),
            "observed_resolution":dict(Counter(p["observed_resolution"] for p in pairs)),
            "action_budget_resolution":dict(Counter(p["action_budget_resolution"] for p in pairs)),
            "symbolic_relation":dict(Counter(p["fixed_formula_relation"] for p in pairs))}
    return {"schema":"igasd-h1-synthetic-development-v1","case_count":len(records),"seeds":list(SEEDS),
            "summary":summary,"records":records,"external_llm_calls":0,"query_authorized":False,
            "claim_boundary":"Artificial known-noise mechanism fixtures only. No H2 efficacy, H3 structure recovery, historical or independent confirmation."}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--manifest",type=Path)
    modes.add_argument("--synthetic",action="store_true")
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args(argv)
    if args.output_dir.exists(): p.error("output directory already exists; no overwrite")
    result=synthetic_suite() if args.synthetic else _read_manifest(args.manifest)
    payload=_dump(result).encode("utf-8")
    args.output_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/"RESULT.json").write_bytes(payload)
    from hypothesis_mvp.discovery import structural_identifiability as h1
    receipt={"result_sha256":_sha(payload),"runner_sha256":_sha(Path(__file__).read_bytes()),
             "h1_module_sha256":_sha(Path(h1.__file__).read_bytes()),"python":sys.version,"numpy":np.__version__,
             "historical_or_independent_efficacy_established":False,"query_authorized":False}
    (args.output_dir/"RECEIPT.json").write_text(_dump(receipt),encoding="utf-8")
    print(_dump(result.get("summary",{k:result[k] for k in ("candidate_count","evaluated_candidates","adequacy_status")} if not args.synthetic else {})))


if __name__=="__main__": main()
