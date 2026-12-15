# Reference predictive backend in the structured loop — 2026-11-16

## Explicit integration

The opt-in backend is `reference-flat-coefficients-scale-invariant-noise-v1`.
The existing default remains `conjugate-nig-structure-mixture-v1`. The same
structured-loop production path accepts either backend; no copied alternative
experiment runner or task-specific branch is introduced.

Reference prediction now supplies all of the following through `Law`:

1. frozen initial predictive Bank;
2. training-only Local/Blind context and common-location score derivatives;
3. candidate fitting and two-fold search log-score gains;
4. independent calibration and the unchanged admission screen;
5. the actual deployed mixture used by the next cycle;
6. final reporting after the all-arm freeze barrier.

The provider protocol, primary/control separation, attempt budgets, numeric
stacking objective, admission alpha/multiplicity and reporting roles are
unchanged. All four arms must use the same registered predictive backend.
No provider call or real-data efficacy run occurred during this integration.

## Core structure weights and probability semantics

The improper reference prior supplies no marginal-likelihood/Bayes-factor
weights over structures. A reference leaf with multiple protected structures
therefore uses an explicitly frozen equal mixture over unique compiled fixed
supports. Duplicate representations of the same support are not additional
probability mass. All protected input structures are checked for applicability;
none is silently deleted because it fails rank/residual conditions.

Later calibration learns predictive stacking weights between the deployed Bank
and candidate components, then independent admission screens that exact frozen
mixture. These are predictive mixture weights, not scientific structure posterior
probabilities. The reference initial weighting differs from the old NIG Bank's
evidence weighting. A future backend comparison must report that distinction;
do not attribute a full-loop difference solely to coefficient shrinkage.

## Unsupported candidates versus terminal errors

`UnsupportedReferenceRegression` distinguishes three declared applicability
conditions: `reference_rank_deficient`, `reference_degrees_of_freedom`, and
`reference_residual_unresolved`. These follow the existing posterior propriety,
finite-variance and residual-resolution contract.

- If a newly executed candidate fails one of those checks, the original scoring
  opportunity is consumed and an explicit `reference_unsupported` event is
  written. It executes KEEP_BANK, contributes no density component and receives
  zero executed search gain as a rejected action. There is no retry, jitter,
  candidate replacement or extra quota. Primary/control rules remain identical.
- If a protected initial structure fails, initialization is terminal before
  provider calls or independent-role reads. The protected Bank is not pruned.
- Nonfinite computations, linear-algebra exceptions and transport failures are
  terminal. They cannot become reference applicability abstentions or zero scores.

Rejecting an exact zero-SSE candidate is a limitation of this continuous-noise
improper-prior model, not evidence that the formula is scientifically useless.
A deterministic-law/noise-floor model would require a new explicit probability
contract. This patch does not invent one based on historical outcomes.

## Identity and isolation

Reference snapshots bind backend, fitting data/row identities, supports, full
reference regression parameters, and the equal-core-weight rule. Leaf and
mixture identity checks precede density, context-atom and snapshot access.
Changing rows or deployed weights is rejected. Mixture children must share a
backend; support-specific reference fits never acquire Bayesian structure
evidence authority. Tests verify atoms equal the deployed log-density law.

The matrix freeze now binds `predictive_backend`, `reference_core_weight_rule`
and `reference_unsupported_candidate_policy`. Unknown or changed rules are
rejected. Both preparation entry points expose `--predictive-backend` as an
explicit choice. Old source/configuration freezes must not be silently resumed.

## Validation and experiment boundary

Synthetic fake-provider checks exercise actual candidate materialization,
cross-fold scoring, accepted mixture deployment and next-cycle context; they
also verify no reporting influence, no control-candidate admission, unsupported
candidate KEEP_BANK without retries, terminal invalid protected cores, and
terminal injected numerical failures. Existing NIG, prompt, provider-budget,
historical reconstruction and fixed-bank reference tests are included in the
targeted regression run.

112 targeted tests passed, zero failures/errors/skips, warnings treated as
errors; test elapsed time 39.649 seconds. This is not full-repository pytest.
JUnit: D:/01/666/outputs/reference_regression_evidence_audit_20261116/BACKEND_INTEGRATION_TESTS.xml.

This is integration correctness, not proof of improved adaptive generation or
admission. Experiment B's full Random/Bayesian/Diversity/BCDS shared-pool runner
is not released by this gate. A future experiment must select the appropriate
scoring adapter, bind common proposals and cost budgets, and freeze before it
executes. No 106-coordinate LLM rerun is automatically authorized or launched.
