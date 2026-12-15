# Fixed-composition location / noise / uncertainty diagnostic

This retrospective eight-task diagnostic follows the corrected four-arm scale
comparison. It changes no production prior, posterior target, coefficient fit,
admission threshold or system default. No LLM or symbolic engine runs.

## The three factors

All eight forecasts use the same saved structures, fixed D calibrated weights,
and per-component Student-t degrees of freedom from the saved posterior.

| Factor | Level 0 | Level 1 |
| --- | --- | --- |
| Location | Saved least-squares plugin prediction | Saved conjugate posterior location |
| Base location-scale | Saved plugin training-residual sigma | sqrt(saved posterior b_n / a_n) |
| Coefficient uncertainty | Multiplier one | sqrt(1 + phi V_n phi') from the exact-reference engine |

All arms use scale multiplier one. No calibration refitting or restacking is
performed. The inherited D weights already reflect historical scale/stacking
data; they are a common fixed reference, not independent observations or free
evidence. Recovery refits the historical reference posterior on the same fitting
rows and requires saved model/conditional parameters to match exactly. Plugin
coefficients and residual sigma are reused by value.

These crossed location/scale distributions are normalized Student-t diagnostic
hybrids. They are not all Bayesian posterior predictives. The plugin-location /
residual-scale / uncertainty-off arm uses Student-t, whereas old A/B used
Gaussian: do not identify their scores. The all-posterior arm uses raw scales
and the common fixed D weights, so it need not reproduce old C or D scores.

This fixed-composition design isolates predictive-component changes conditional
on a common Bank weighting. It does not measure retrained-system efficacy or
prove that a modified prior would produce any hybrid.

## Analysis frozen before new diagnostic execution

Twelve descriptive contrasts: location at each noise/uncertainty combination;
noise at each location/uncertainty combination; uncertainty at each location/
noise combination. Difference direction is posterior location minus plugin,
posterior base noise minus residual, and uncertainty on minus off, respectively.
Positive means the higher-factor-level forecast has higher log score.

Average seeds within task, then equal weight tasks. Report task means and fixed
20,000 task-bootstrap descriptive intervals, seed 20261115. No pass threshold,
no superiority claim, and no multiple-comparison-adjusted significance claim.
RMSE/PIT/central-interval coverage are also reported. Original raw and corrected
four-arm results remain unchanged. These eight historical tasks cannot become
fresh confirmation for a model selected using them.

## Isolation and failures

Preparation reads JSON and hashes files only. The same entire 16-coordinate
allocation is inherited. Source files, current code, interpreter and numerical
package identities enter a new immutable freeze. No task/seed substitutions,
response-based exclusions, provider calls or old-output reuse.

During execution, only fitting rows are opened until every coordinate's eight
forecasts are frozen. A global barrier precedes reporting. Scale/stacking roles
are not reopened. Both saved and registered fit/report row IDs must agree.
Runtime predictor identity binds model state, weights, reporting IDs and the
coordinate; changes are rejected before report reads. Every preparation failure
blocks reporting for all coordinates; any failed coordinate blocks aggregate
contrasts. Failure files remain explicit. Existing output directories are rejected.

The inference core is unchanged. Numerical checks and probability normalization
tests support correctness only; the actual task comparison is user-run.
