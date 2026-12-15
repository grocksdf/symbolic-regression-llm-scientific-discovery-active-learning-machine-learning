"""Offline S2 contract checker; output is a NEW file, never overwrites input.

Example:
    python -m scripts.audit_s2_plan_contract --input S2_INPUT.json \
        --output S2_PLAN_CONTRACT_AUDIT.json
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts.s2_plan_batch_audit import audit_plan_batch


def audit_file(input_path: Path, output_path: Path, *, policy: str = "warn") -> dict:
    source = input_path.resolve(strict=True)
    target = output_path.resolve(strict=False)
    if source == target or target.exists():
        raise FileExistsError("audit must go to a new output path")
    raw = source.read_bytes()
    document = json.loads(raw)
    audit = audit_plan_batch(document, rationale_policy=policy)
    audit["source_file_sha256"] = sha256(raw).hexdigest()
    audit["source_file_bytes"] = len(raw)
    # No stdout dump of raw plans or LLM rationales; minimize sensitive text.
    serialized = json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True,
                            allow_nan=False) + "\n"
    # Atomic existence check (including in a concurrent rerun); no overwrite.
    with target.open("x", encoding="utf-8") as out:
        out.write(serialized)
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rationale-policy", choices=["warn", "require_explicit"],
                    default="warn")
    args = ap.parse_args()
    result = audit_file(args.input, args.output, policy=args.rationale_policy)
    print(json.dumps({"schema": result["schema"], "counts": result["counts"],
                      "input_sha256": result["input_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
