# Code-first repair audit — 2026-11-15

Scope: code correctness and synthetic checks only. No provider calls, benchmark
response reads, historical rescoring, admission relaxation or paper edits.
Historical results and failed runs remain unchanged.

## What the supplied proposal already has, and what it does not

| Proposal | Current implementation / boundary |
| --- | --- |
| Equal calibration opportunity for Bayesian and plugin predictions | Four-arm split-calibration runner exists. Both distributions use the same scale subset and a separate stacking subset. This is **split calibration**, not nested OOF cross-fitting. It does not isolate every difference in prior shrinkage or parameter uncertainty. |
| Local evidence before LLM generation | Explicit Local/Blind input contracts and a structured parent/site/material/operation planner exist. A fitting contract explains refitted outer coefficients and fixed inner constants. This is not evidence that generation quality improved. |
| Independent admission and control isolation | Existing primary-only policy keeps random control scores available for selector learning, but control candidates cannot acquire the primary candidate's admission slot. |
| Predictive diversity / BCDS | New opt-in two-fidelity search adapter added; historical Random/Thompson runners and the four-arm structured experiment retain their original policies. New BCDS is not silently inserted into those runs. |
| Internal nonlinear-constant fitting | **Not implemented or enabled by this patch.** Whether this explains the near-zero weights remains untested. Changing it requires an explicit new fitting contract and synthetic checks. |
| E-graphs / GP / full Successive Halving | Not implemented by this patch. BCDS below is a two-fidelity Pareto-shortlist prototype, not a claim of implementing those papers. |

## Concrete fixes

`run_bank_calibration_factorial.py` now fingerprints the live model state,
including posterior, feature scaling, plugin coefficients, mixture weights,
scale multipliers and reporting row allocation. Mutation is rejected before
opening reporting responses. Summary formation requires the exact registered
coordinate sequence, not merely the same row count.

`predictive_support_diagnostics.py` provides scale-safe design singular values,
explicit rank deficiency, prediction correlation with constant-vector handling,
and stable mixture-density diagnostics. Finite-sample correlation never grants
symbolic equivalence or automatic rejection. The derivative of calibration
log score at zero candidate weight is assessed separately from the candidate's
standalone mean log score: a weak standalone predictor can still complement a
Bank. A roundoff-sized derivative remains unresolved; this diagnostic is not a
rigorous numerical certificate.

`diagnose_structured_calibration.py` replaces the earlier ad-hoc diagnostic for
future use. It freezes the files actually read (PLAN, context, execution,
calibration and previous deployed law), current code and runtime identities;
checks complete role separation and candidate/component bindings before reads;
and requires complete fitted snapshots and calibration-density hashes to match.
It opens only inherited fitting and selected calibration rows. Fitting read
failures and per-target reconstruction failures remain explicit. Static arms
are rejected because their accumulated candidate construction differs.

The old external script is preserved for audit. Do not interpret its limited
checks as sufficient validation or use it for the next diagnostic execution.

## Optional BCDS adapter contract

`bank_conditional_search.py` accepts the same immutable, already-materialized
candidate pool for Random, Diversity and BCDS. It has no provider, reporting or
admission reader. Outer-coefficient-equivalent supports can be removed under
the existing fixed-inner model; merely correlated predictions are retained.

All three policies use the same initial subset and declared low/full score
quotas. Training fingerprint construction is a shared recorded cost. Each
callback is charged before execution; failures are terminal and never become
zero gains or replacement candidates. Fidelity-specific row identities and
order are fixed. Actual scoring wall time is recorded; cost units do not claim
equal wall-clock or token use. Full-score eligibility is frozen before any full
scores arrive. BCDS uses low-score/diversity Pareto fronts with seeded tie breaks;
it has no historical task names, formulas, thresholds or selected winning seeds.

This is a callable search adapter, **not yet a real-data scorer integration or
an immutable experiment registration**. A subsequent integration must bind the
real low/full scoring callbacks, fitting fingerprints and actual compute ledger.
Low-fidelity/full-fidelity agreement must be reported; early screening can miss
useful candidates. It must not be advertised as a proven selector improvement.

## Verification and next execution boundary

**177 targeted tests passed, zero failures/errors/skips**, with warnings treated
as errors; elapsed test time was 104.944 seconds. Tests cover artificial density/geometry cases, equal search budgets,
no full-score look-ahead, independent-row exclusion, source/snapshot tampering,
failure preservation, live predictor mutation, task/seed substitutions, and the
existing structured-loop source/role/provider contracts. The combined JUnit
record is `D:/01/666/outputs/structured_mechanism_audit_20261115/CODE_REPAIR_COMBINED_TESTS.xml`.
This is not a full-repository pytest run or an efficacy experiment.

Continue with the hash-bound **diagnostic**, using a new output directory.
Do not rerun 106 LLM coordinates to validate these code repairs. New search,
calibration or fitting choices require a new explicit source/configuration
freeze and must be evaluated separately from the old four-arm result.

## Method references

- [Stacking predictive distributions](https://arxiv.org/abs/1704.02030):
  predictive combination and posterior model probabilities are distinct.
- [Non-stochastic best-arm identification](https://proceedings.mlr.press/v51/jamieson16.html):
  background for allocating evaluation resources; the adapter above does not
  inherit a performance guarantee from this paper.

The attachment's other named 2026 systems are not adopted or claimed reproduced
in this patch. Correctness tests do not establish novelty, efficacy or safety
on unseen tasks.
