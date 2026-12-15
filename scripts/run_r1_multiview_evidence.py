#!/usr/bin/env python3
"""Offline R1 runner for a frozen, row-aligned search-side NPZ snapshot.

NPZ keys: X, y, bank_prediction, residual, fold_ids, sample_ids,
optional component_predictions + stacking_weights, and zero or more
probe__<registered_probe_id> arrays. Probe arrays must come from the frozen
original probe registry; this runner never generates probe functions.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def _sha(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-npz", required=True, type=Path)
    parser.add_argument("--bank-identity", required=True)
    parser.add_argument("--source-role", required=True,
                        choices=("development_search", "validation_search"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--min-region-count", type=int, default=8)
    parser.add_argument("--top-point-count", type=int, default=20)
    parser.add_argument("--strict-experiment", action="store_true",
                        help="fail closed on missing views, probe registry, and inconsistent residual")
    parser.add_argument("--expected-probes-json", type=Path,
                        help="frozen JSON list of ALL original probe IDs, required by --strict-experiment")
    parser.add_argument("--bank-logscore-protocol-id",
                        help="frozen paired Bank OOF logscore protocol ID, if score arrays supplied")
    parser.add_argument("--brief-max-point-rows", type=int, default=20)
    parser.add_argument("--brief-max-probe-rows", type=int, default=12)
    parser.add_argument("--brief-max-region-rows", type=int, default=12)
    args = parser.parse_args(argv)

    from hypothesis_mvp.discovery.multi_view_evidence import (
        MultiViewInput, build_multiview_evidence, build_llm_evidence_brief, write_report,
        canonical_llm_evidence_payload,
    )

    source = args.input_npz.resolve()
    if not source.is_file():
        parser.error(f"input NPZ does not exist: {source}")
    expected_probe_ids = None
    if args.strict_experiment and args.expected_probes_json is None:
        parser.error("--strict-experiment requires --expected-probes-json")
    if args.expected_probes_json is not None:
        expected_probe_ids = tuple(json.loads(args.expected_probes_json.read_text(encoding="utf-8")))
    with np.load(source, allow_pickle=False) as archive:
        required = {"X", "y", "bank_prediction", "residual", "fold_ids", "sample_ids"}
        missing = required - set(archive.files)
        if missing:
            parser.error(f"NPZ is missing required arrays: {sorted(missing)}")
        probes = {key[len("probe__"):]: np.asarray(archive[key])
                  for key in archive.files if key.startswith("probe__")}
        base_lp = np.asarray(archive["baseline_bank_logpdf_oof"]) if "baseline_bank_logpdf_oof" in archive.files else None
        candidate_lp = {key[len("candidate_bank_logpdf__"):]: np.asarray(archive[key])
                        for key in archive.files if key.startswith("candidate_bank_logpdf__")}
        components = np.asarray(archive["component_predictions"]) if "component_predictions" in archive.files else None
        weights = np.asarray(archive["stacking_weights"]) if "stacking_weights" in archive.files else None
        inputs = MultiViewInput(
            X=np.asarray(archive["X"]), y=np.asarray(archive["y"]),
            bank_prediction=np.asarray(archive["bank_prediction"]),
            residual=np.asarray(archive["residual"]), fold_ids=np.asarray(archive["fold_ids"]),
            sample_ids=tuple(str(v) for v in archive["sample_ids"].tolist()),
            bank_identity=args.bank_identity, source_role=args.source_role,
            component_predictions=components, stacking_weights=weights,
            probe_features=probes, min_region_count=args.min_region_count,
            top_point_count=args.top_point_count,
            strict_experiment=args.strict_experiment,
            expected_probe_ids=expected_probe_ids,
            baseline_bank_logpdf_oof=base_lp,
            candidate_bank_logpdf_oof=candidate_lp or None,
            bank_logscore_protocol_id=args.bank_logscore_protocol_id,
        )

    report = build_multiview_evidence(inputs)
    brief = build_llm_evidence_brief(report,
        max_point_rows=args.brief_max_point_rows,
        max_probe_rows=args.brief_max_probe_rows,
        max_region_rows=args.brief_max_region_rows)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"R1 output folder must be empty (to preserve historical results): {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_report(report, str(output / "REPORT.json"))
    (output / "LLM_BRIEF.json").write_text(
        json.dumps(brief, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    evidence_prompt = canonical_llm_evidence_payload(brief)
    (output / "LLM_EVIDENCE_PAYLOAD.txt").write_text(evidence_prompt, encoding="utf-8")
    manifest = {
        "schema": "r1-multiview-run-manifest-v1",
        "input_file": source.name,
        "input_sha256": _sha(source),
        "bank_identity": args.bank_identity,
        "source_role": args.source_role,
        "row_count": report["row_count"],
        "feature_count": report["feature_count"],
        "probe_count": report["views"]["V2_variable_interaction"]["probe_count"],
        "llm_api_calls": 0,
        "neural_training": False,
        "production_default_changed": False,
        "report_identity": report["report_identity"],
        "strict_experiment": args.strict_experiment,
        "brief_delivery_audit": brief["delivery_audit"],
        "llm_evidence_payload_sha256": sha256(evidence_prompt.encode("utf-8")).hexdigest(),
        "actual_llm_request_verified": False,
    }
    (output / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
