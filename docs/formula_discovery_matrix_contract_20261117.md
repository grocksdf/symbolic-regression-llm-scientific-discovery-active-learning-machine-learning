# Frozen-pool top-1 development matrix

Entry: scripts/run_formula_discovery_evaluation_matrix.py. This evaluator does
not generate/fix formulas or call an LLM. It evaluates explicitly supplied
fitted component pools under the new single-formula objective. Old Bank results
are retained and must not be renamed recovery efficacy results.

## Barrier and identity

Preparation hashes pool, response and truth-metadata files without loading their
contents, apart from manifest metadata. It binds source/runtime, all data roles,
ordered IDs, fitted-pool files, evaluator policy, OOD requirement, arms, primary
contrast and paired task/seed design. All paths must be outside Git worktrees.

Execution phase1 reads each frozen pool plus original fitting/selection rows.
It verifies fitting design/target hashes and chooses Top-1 using the fixed MSE,
AST-count, ID ordering. Every SELECTION_*.json is written before
ALL_TOP1_FROZEN.json. Only phase2 then reads truth metadata and final numeric
responses, with hashes rechecked and exact row IDs validated. Invalid source,
numerical or integrity failures leave FAILURE.json and no aggregate primary.
No existing output root may be reused and no failed coordinate replaced.

The prototype accepts development VALIDATION roles only. It has no authorization
to open untouched confirmation data; a separate confirmation runner/protocol is
needed. A caller falsely labelling sealed data as development is not prevented
by a string field, so allocation history must be reconciled before preparing
actual experiment manifests. No real efficacy manifest was created here.

## Manifest

Top-level fields are exactly development_only=true, arms, primary_compare
(two ordered arm names, treatment then baseline), policy (EvaluationPolicy),
require_ood, and rows. Each row has task, seed, arm, pool, fit, selection,
evaluation, generation_ids and truth_metadata.

pool is an absolute JSON file containing only {components: {candidate_id:
{support,predictor}}}. A density mixture cannot be passed as one formula.
Every fitted component has a verified reference snapshot. An empty pool remains
an explicit failed selection. Before compiling pools, the owning adapter must
freeze which engine/generation stages are included, with the same opportunities
for all compared methods; candidate-pool recall is not top-1 accuracy.

fit and selection use the existing NPZ/HDF5 development role descriptors.
evaluation maps ID, and OOD when required, to the same descriptor type. NPZ
files contain X/y only. HDF5 descriptors are restricted to explicitly indexed
train datasets, so they can represent independent development shards, not open
official sealed benchmark test/OOD files by path guessing. The OOD key must
represent a genuinely prespecified shifted-domain allocation; an arbitrary
random training shard must never be relabelled OOD.

generation_ids includes EVERY row used for adaptive pool construction.
Fit/generation/selection/evaluation IDs cannot overlap and all arms within a
task/seed share fitting, selection, truth-metadata and evaluation permissions.
Source-row intersection is additionally checked for shared HDF5 datasets.

truth_metadata is an absolute JSON file with expression,input_symbols and
optional parameter_bindings. It is hashed during prepare and parsed only after
the global selection barrier. No LLM judge, true-parameter estimation or
truth-dependent candidate re-selection is performed.

## Reporting

Keep exact canonical equality, parameter-abstracted topology and independent
numeric fidelity separate. The registered joint endpoint is topology plus
all-point numeric accuracy, not official symbolic accuracy or exact recovery.
Report failure and unresolved counts in the full denominator. When symbolic
applicability is unresolved, report success-rate bounds rather than silently
imputing success. Compute seed means within each task, then equal task means.
The paired contrast is a bounded interval if any outcome is unresolved; a point
estimate/task-bootstrap CI is released only when endpoints are fully resolved.
Detailed per-coordinate numeric metrics remain available regardless.

## Readiness status

31 synthetic correctness/regression tests pass. No provider or real benchmark
truth/response files were opened by those tests. The known-development inventory
currently reconciles81 tasks across three explicit historical registrations:
outputs/formula_discovery_readiness_20261117/KNOWN_DEVELOPMENT_INVENTORY_EXTENDED.json.
It is explicitly incomplete; remaining tasks are unknown, not automatically
fresh. Source artifacts are not overwritten.

Next authorized preparation is to construct audited fitted pools and disjoint
selection/development-evaluation allocations for a clearly retrospective check.
Fresh efficacy/confirmation requires a complete allocation/access inventory and
a separately frozen experiment. This document is not that execution freeze.
