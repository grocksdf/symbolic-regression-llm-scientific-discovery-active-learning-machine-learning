# Deficit-conditioned structural repair: implementation contract

Status: opt-in research code, synthetic correctness only. This is not a claim
of algorithmic novelty or predictive efficacy. No historical results or
statistical-core defaults are changed. No live provider calls were used to
implement or test this code.

## Mechanism

`predictive_deficit_diagnostics.py` differentiates the actual Student-t density
mixture. With responsibilities r_k, residual e_k, scale s_k and df nu_k, the
common-location derivative is sum_k r_k (nu_k+1)e_k/(nu_k*s_k²+e_k²).
The common-log-scale derivative is sum_k r_k[-1+(nu_k+1)e_k²/(nu_k*s_k²+e_k²)].
These perturb every component, not a moment-matched Gaussian or an AST node.

A fixed row-ID split cross-fits an existing-support projection of the location
score. Linear, squared and interaction probes test residual predictable signal.
All probe budgets, splits and descriptive cutoffs are explicit in DeficitConfig.
Outputs distinguish location, scale, existing-span, mixed, and unresolved
signals. They are advisory: there is no hard generation gate or loosened
admission. The support span is only a coefficient-refit proxy; it does not
remove every mixture-weight, nonlinear-parameter or variance mismatch. A
location signal is NOT proof that a true topology is missing. In particular,
fixed probe language cannot detect every missing function.

`deficit_repair_protocol.py` binds these summaries to the current Bank and the
existing typed parent/site/material/operator protocol. It explicitly labels
`full_new_expert` and `parent_structural_repair`. Both create complete fitted
candidate densities. Parent repair never replaces a protected parent in place;
neither action adds a correction directly to a density. Outer amplitudes are
refitted, inner nonlinear constants remain fixed. This implementation does not
introduce a nonlinear parameter optimizer or an automatic calibration policy.

`conditional_repair_search.py` recomputes the marginal cross-fit log score of
every remaining candidate conditional on the already selected set. It refits
weights on each search fold and scores on the other fold, for both the baseline
set and each extension. Thus singleton gains are never added together. Random,
Diversity and Bank-conditional modes have the same evaluation opportunity and
charge the same full search schedule; Random/Diversity ignore gains for ranking.
These are adaptive SEARCH scores, not unbiased efficacy estimates. This is a
full-score sequential comparator, not the earlier two-fidelity BCDS prototype
or the historical eight-feature Bayesian selector.

`deficit_structural_repair.py` implements the complete local loop. Each cycle
gets fresh diagnosis, left/right search, calibration and admission shards.
Reference predictors fit only the original fitting role. Candidate generation
and selection freeze before calibration; calibrated weights freeze before
independent admission. Only the accepted frozen mixture is deployed. Next-cycle
diagnosis uses that deployed Bank and recent signed search outcomes. Final
reporting opens only after FINAL_BANK_FROZEN.json exists.

Every candidate gets lineage, action kind, AST size, novel basis terms, rejection
reason and search-fold gains. Full proposal/response records and provider costs
remain available through the existing protocol. The before/after diagnosis in
REPAIR_EVIDENCE.json is descriptive search-side evidence, not independent proof
that a defect was repaired. Fresh diagnostic rows prevent repeatedly using one
diagnostic response shard across cycles; finite data remains a resource cost.

## Comparisons and access boundaries

Context modes: blind, local, deficit. Local and deficit use the same allocated
diagnostic responses; Local exposes regional location summaries, whereas deficit
exposes separated location/scale/probe summaries. All use the same fitting
examples and proposal/execution ceilings. Diagnostic computations also run for
masked arms and their costs must be reported. Blind cannot receive diagnostics.

Feedback-off masks updated Bank/history from generation only. Deployment and
selection still condition on the current protected Bank. Therefore it isolates
generation feedback, not every possible effect of iterative deployment.

With multiple arms, register tested_mixture_count for the TOTAL planned
admission attempts across arms and cycles. The single-arm runner cannot infer a
larger experiment's multiplicity. Admission has only the original conditional
predictive-null interpretation; no arbitrary-truth or future-risk guarantee.

Expected invalid/duplicate/unsupported candidates consume slots, keep the Bank
and are not replaced. Provider, numerical or integrity failures are terminal.
Formula undefined on an independent shard stops the run; it is not repaired by
reading responses or deleting failed components. No hidden reruns or retries.

## Entry point and manifest

`run_deficit_structural_repair.py` accepts explicit development NPZ shards,
each containing only X and y, outside Git worktrees. It does not auto-select
tasks or open benchmark/confirmation files. The manifest has exactly:

- development_only: true
- E0: list of engine rows with expression
- config: RepairLoopConfig fields (defaults are expanded into the freeze)
- data: fit and reporting objects, and diagnosis/left/right/calibration/admission
  lists of one object per cycle; each object has absolute path and ordered row_ids
- provider: provider_env, provider_url, provider_model, reasoning_effort,
  max_tokens, max_total_input_bytes, provider_gate; optional thinking_type

Preparation hashes files without loading response arrays or calling a provider.
The freeze binds source hashes (including untracked code), runtime, all input
files, configuration and existing successful transport preflight. An older
transport preflight lacking credential-file content hash is disclosed as
provider_gate_credential_content_bound=false, not falsely certified.

CMD invocation templates (replace capitalized placeholders with prepared files):

```bat
set "HYPOTHESIS_MVP_ROOT=D:\01\666\hypothesis_mvp"
"D:\01\666\.venvs\llm_srbench_metadata_py312\Scripts\python.exe" -B "D:\01\666\llm-srbench\scripts\run_deficit_structural_repair.py" --prepare "D:\01\666\registrations\MANIFEST.json" --freeze "D:\01\666\registrations\NEW_FREEZE.json"
"D:\01\666\.venvs\llm_srbench_metadata_py312\Scripts\python.exe" -B "D:\01\666\llm-srbench\scripts\run_deficit_structural_repair.py" --freeze "D:\01\666\registrations\NEW_FREEZE.json" --output-root "D:\01\666\outputs\NEW_RUN"
```

These are interface templates, NOT a completed experimental registration or an
instruction to launch a historical 53-task run. No data allocation/freeze was
created in this implementation task. Real comparisons still require explicit
task allocations, equal permissions, budgets, registered contrasts and paired
analysis. Formula recovery/OOD evaluation are outside this code's authority.

## Related work and limits

RISR already uses residual-conditioned generation and post-fit correction value:
https://arxiv.org/abs/2610.11387

IGSR already evaluates granular marginal basis contribution with search:
https://arxiv.org/abs/2605.29184

Deliberate Evolution already separates generation/search control and uses
diagnostic/history feedback:
https://proceedings.mlr.press/v306/pang26f.html

The proposed testable distinction is whether separating distribution mismatch
from residual structural signals helps generate independently useful structures.
This hypothesis remains untested. Adding the modules is not a novelty proof.
