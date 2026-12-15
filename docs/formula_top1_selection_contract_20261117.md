# Truth-blind top-1 and validated topology endpoint

Status: implemented/tested on artificial fixtures only; no new efficacy freeze
or real-data scoring. Entry: scripts/formula_discovery_selection.py.

## Fixed selection rule

All conditions expose the same type of frozen fitted components and use the
same independently allocated selection responses. Rank by single-component MSE;
exact floating-value ties use exported AST node count, then stable candidate
ID. No near-tie tolerance, ground-truth ranking, fitted-parameter adjustment,
candidate refill or selection based on final ID/OOD scores is allowed.
Candidate snapshot and fitting design/target identities must match the declared
fitting role. Empty/all-invalid pools are explicit failed selections.

Generation rows include every response used to generate/adapt the pool. Fit,
generation, selection and reserved final evaluation row identities are checked.
MSE is a selection objective for a single point-prediction formula, distinct
from the old mixture-density scoring objective. This change is registered as a
new question; historical density results are not rescored or relabelled.

The returned commitment binds the complete candidate pool identities, chosen
component, all selection scores, exact ranking rule, fitting/selection scope,
evaluation row reservations, evaluator policy and OOD requirement. An external
runner must durably freeze ALL arms' commitments before reading truth or any
final evaluation response. The API cannot establish that global barrier by
itself. It only accepts development VALIDATION evaluation datasets; untouched
confirmation requires a separate explicitly authorized runner.

## Explicit endpoint definitions

Three quantities are separate:

- Canonical exact equality: proven only under bounded symbolic construction;
  unresolved otherwise. No coefficient rounding or fitting to truth.
- Topology match: the existing parameter-abstracted shape comparison, with its
  known limitations; not proof of correct physical parameters.
- Numeric accuracy: all points pass the registered relative tolerance, alongside
  untrimmed NMSE/RMSE and pointwise accuracy diagnostics.

Implemented joint development endpoint is topology match AND all-point numeric
accuracy on ID, or on BOTH ID/OOD when require_ood=true. The selected OOD
requirement is frozen before evaluation. A future discovery protocol should
use the ID/OOD joint endpoint on tasks with prespecified OOD evaluation; an
ID-only result must retain that weaker name and scope.

This is "validated topology" / structural-and-numeric consistency, not exact
scientific law recovery, complete parameter identification, or the original
benchmark's LLM-judge symbolic accuracy. Finite data agreement does not prove
equivalence. Two mathematically equivalent formulas might remain unresolved
under the bounded checker. The topology abstraction can be permissive about
internal constants, so even a successful joint endpoint must not be relabelled
literal equality. A publication should show all endpoints rather than merge
them under an ambiguous recovery label.

Numeric tolerance defaults to0.1 with the explicit1e-12 relative denominator
floor already defined in EvaluationPolicy; both enter the commitment hash.
They are not estimated from current results. Additional tolerance curves, if
reported, must be diagnostic and frozen in advance. They may not replace the
primary criterion after outcomes are seen.

## Failure accounting

Unknown/evaluator-inapplicable topology stays unresolved unless an observed
numeric failure already establishes failure of the conjunction. Empty pools
count as failed selection. For aggregate outcomes, retain every registered row:
report success, failure and unresolved counts, plus lower and upper success
rate bounds. Do not silently drop unknown truths or extrapolation failures.
These row-level bounds are not task-weighted paired inference; a future matrix
runner must average seeds within tasks and use the predeclared task-level
analysis before claiming comparative efficacy.

Only original fitting and common selection data may influence Top-1. Truth
parameter bindings can only come from independently registered metadata; final
responses never fit unknown parameters. All production prediction, fit and
admission code remains unchanged. No historical test/confirmation data were
opened to implement this module.

## Remaining gate before an experiment command

Complete the historical allocation/truth-access inventory and choose a new
development/confirmation allocation without inspecting target contents.
Implement a durable all-arms Top-1 commitment barrier and source/runtime/data
freeze. Select the joint endpoint and denominator rule before running.
The older Bank runners cannot be used to claim this new top-1 objective merely
by adding a post-hoc truth lookup to their reports.
