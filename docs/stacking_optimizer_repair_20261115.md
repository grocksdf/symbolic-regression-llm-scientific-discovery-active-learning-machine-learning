# Predictive stacking numerical repair — 2026-11-15

## Confirmed failure

A read-only reconstruction of saved plugin predictors on their registered
stacking rows reproduced all 32 A/B objective values across 16 coordinates.
No model fitting, provider calls or reporting/admission responses were used.
One result was worse than a feasible single-component solution by more than
1e-6 mean log score: B at I.11.19_3_0, seed 2201.

Saved NLL: -21903.14661573645. Best single-component NLL:
-49599.60934413909. Avoidable loss: 6.924115682100661 per stacking row.
The saved SLSQP result was labeled successful, assigning 0.99902 weight to a
component with training residual sigma 12.2546 instead of the component with
sigma about 9.94e-7. The historical reporting RMSE change to 12.33798 is
consistent with this wrong weight allocation. The diagnosis establishes a
numerical optimization failure, rather than just different score preferences.

Evidence: D:/01/666/outputs/bank_calibration_optimizer_audit_20261115/OPTIMIZER_AUDIT.json.
This artifact preserves predictor hashes, reconstructed objectives, and all
checked coordinates; the 1e-6 audit screen is not an admission threshold.

## Repair

The scientific objective and simplex are unchanged. The implementation now:

- centers log densities separately within each row and minimizes mean NLL;
- supplies the analytic gradient instead of finite differences;
- checks every feasible simplex vertex before selecting a result;
- checks the simplex stationarity gap (numerical tolerance 1e-5 in mean
  log-score units) and raises on an unresolved/nonstationary solution;
- no longer labels a merely finite EM budget-exhaustion iterate successful;
- rejects rows with no predictive probability mass before optimization.

For the concave mean log-mixture objective, max_j gradient_j minus one is a
Frank-Wolfe gap that bounds remaining improvement in exact arithmetic. The
reported floating-point gap is not an interval-arithmetic certificate.
Feasible vertices are optimizer checks, not new comparators, fallback
observations, admission relaxation, or a changed score. All arms and all
callers use the same production helper. No task/seed/expression-specific
condition is present in the repair.

Synthetic tests include peaked versus broad densities, large row offsets,
row replication, complementary components, exact boundaries, duplicate
predictive components, false solver success, and nonfinite probability mass.
The saved real candidate is not embedded into fixtures. See the targeted
regression JUnit at D:/01/666/outputs/bank_calibration_optimizer_audit_20261115/OPTIMIZER_REPAIR_TESTS.xml.

## Remaining Bayesian scale issue

Saved conditional parameters show raw Bayesian noise scales around 0.00661
on I.11.19_3_0 and 0.00866 on I.27.6_2_0, versus plugin residual scales about
1e-6 and 2e-7. Scale postprocessing reduces but does not isolate the cause of
these differences. Two I.11.19_3_0 multipliers hit the registered -8 bound.
This supports inspecting prior/noise/location/model effects; it does not
authorize expanding the bound against historical reporting scores.

## Evidence boundary

The historical A run completed operationally but includes a failed numerical
optimization in its primary comparator. Its -0.308277 D-B result remains
unchanged and must carry that limitation. Do not substitute a predicted
corrected score or describe the old primary as a clean superiority test.

The new helper changes source identity. Old freezes and the prior completed
diagnostic manifests must not be silently resumed under this source. A corrected
A comparison requires a new immutable source/configuration record and a new
output directory. It remains retrospective diagnosis on the same eight tasks,
not untouched confirmation. This repair alone establishes no efficacy gain.
