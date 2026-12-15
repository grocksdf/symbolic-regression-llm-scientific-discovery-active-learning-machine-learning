# Reference regression predictive candidate — 2026-11-15

## Motivation and explicit probability model

The completed fixed-composition diagnosis isolated a location-shrinkage and
base-noise-scale mismatch on near-exact formulas. This candidate does not tune
the original precision, inverse-gamma scale or calibration bounds. For one
frozen full-rank basis matrix X with p columns, it uses Gaussian regression and
the standard reference prior

    pi(beta, sigma^2) proportional to 1/sigma^2.

This prior is improper. Given full column rank, n>p and positive resolved SSE,
the conditional posterior is proper. The implementation additionally requires
n-p>2 to provide finite predictive variance. Its normalized predictive law is

    y_new | X,y,x_new ~ Student-t(n-p,
        x_new beta_OLS,
        sqrt(SSE/(n-p)) * sqrt(1+x_new (X'X)^-1 x_new')).

Scale is a Student-t location-scale parameter, not standard deviation. There
is no intercept automatically added; the same frozen symbolic basis is used.
Outer coefficients are estimated by QR, without shrinkage, and coefficient
uncertainty remains present. Inner nonlinear constants are still fixed.

The flat coefficient measure is invariant to invertible fixed-design coordinate
changes after normalization of the conditional posterior. This does not provide
a common proper prior across symbolic structures: **no structure evidence,
Bayes factors, generative prior-predictive claim or scientific Bank posterior
is authorized under this improper prior**. External stacking and independent
admission remain separate mechanisms. This is a classical reference method,
not a newly claimed algorithmic innovation.

Primary/official references:

- [University of Innsbruck, Bayesian inference notes](https://www.uibk.ac.at/statistics/personal/lang/publications/slides_bayesian_inference.pdf),
  noninformative regression prior and its impropriety.
- [Stan regression guide](https://mc-stan.org/docs/stan-users-guide/regression.html),
  proper-posterior requirement for improper priors and QR parameterization.

## Numerical and role contract

`scripts/reference_regression_predictive.py` is opt-in. It scales design columns
using fitting covariates only, checks numerical rank by a declared machine-
precision SVD rule, uses QR/triangular solves, and retains exact training row
identities. Zero/rank-deficient columns, insufficient degrees of freedom,
nonfinite values, and zero or roundoff-unresolved residual norm are rejected.
There is no jitter, ridge, noise floor, support deletion or task-specific rule.

The short fitting-only applicability audit found 123/123 inherited engine
components supported across all 16 coordinates. No calibration, admission,
reporting or test/OOD responses were read and no LLM was called. This establishes
applicability on that historical Bank only, not universal validity for future
LLM-generated structures or predictive improvement. Evidence:
D:/01/666/outputs/reference_regression_applicability_20261115/APPLICABILITY.json.

Synthetic tests verify closed-form prediction, density normalization, design-
unit and basis-order invariance, response-unit Jacobian, extrapolation leverage,
and failure on unsupported/unresolved cases. The comparison adapter tests the
freeze-before-reporting barrier, unchanged historical allocation, predictor
identity, and failure without deletion of core structures. JUnit evidence:
D:/01/666/outputs/reference_regression_applicability_20261115/REFERENCE_REPAIR_TESTS.xml.

## New optional comparison contract

`run_bank_component_ablation.py --method reference --prepare ...` freezes a
distinct protocol. The old factorial mode remains the default and does not
silently acquire the reference predictor. Three arms use the identical saved
Bank and D mixture weights:

1. plugin_normal: saved least-squares location and training-residual MLE sigma;
2. conjugate_student: saved current NIG posterior predictive, raw scale;
3. reference_student: the reference posterior predictive above.

No scale fitting or restacking occurs. The posterior is recovered only on the
original fitting rows and must match the saved original conditional parameters.
The reference posterior is fitted on those same rows. All predictive states
freeze before any reporting response is opened. No new engine or provider runs.

Two descriptive contrasts are frozen: reference minus conjugate and reference
minus plugin. Average seeds within tasks, then equal tasks; use the existing
20,000 task-bootstrap rule and seed 20261115. Report log score, RMSE, PIT and
central coverage. No PASS threshold, independent superiority claim or unadjusted
multiple-testing claim is made. Neither comparator is the separately calibrated
and restacked A--D pipeline, so do not identify their numerical scores.

This is a retrospective eight-task candidate check selected after inspecting
development mechanisms. A positive result would support further development,
not untouched confirmation. The production prior/default is unchanged. Future
deployment requires explicit Bank-generation/admission integration and separate
validation of adaptive candidate handling; this diagnostic module alone does
not replace the scientific PCPI core.
