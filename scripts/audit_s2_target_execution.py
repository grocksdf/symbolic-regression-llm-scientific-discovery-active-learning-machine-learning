#!/usr/bin/env python3
"""No-provider, non-overwriting S2 target request/postflight audit.

Input JSON: {"plan":...,"parent_expression":"...","material_catalog":{...},
  "allowed_actions":[...], "executed_expression":"..." (optional)}
Write a new output path. No production runner is changed by this tool.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts.s2_target_subtree_contract import preflight, verify_execution


def audit_file(input_path: Path, output_path: Path) -> dict:
    source = input_path.resolve()
    target = output_path.resolve()
    if not source.is_file() or source == target or target.exists():
        raise FileExistsError("input must exist, output must be a NEW file different from input")
    original = source.read_bytes()
    doc = json.loads(original.decode("utf-8"))
    request = preflight(doc["plan"], parent_expression=doc["parent_expression"],
        material_catalog=doc["material_catalog"],
        allowed_actions=tuple(doc["allowed_actions"]))
    verdict = None
    if doc.get("executed_expression") is not None:
        verdict = verify_execution(request, doc["executed_expression"])
    result = {"input_sha256":sha256(original).hexdigest(),
              "execution_request":request, "postflight":verdict,
              "api_calls":0,"scoring_performed":False,"production_default_changed":False}
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-json',type=Path,required=True)
    parser.add_argument('--output-json',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(audit_file(args.input_json,args.output_json), ensure_ascii=False))

if __name__ == '__main__':
    main()
