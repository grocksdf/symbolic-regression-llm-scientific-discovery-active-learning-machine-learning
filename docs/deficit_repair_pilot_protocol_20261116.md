# Proposed development pilot: diagnostic representation and generation feedback

Status: prospective DESIGN, not an execution freeze. No task responses or
provider calls were opened to create this design. Allocation and provider
preflight must be bound before execution. No PASS label is authorized here.

## Scientific question and arms

Primary question: does separated predictive-deficit context improve independent
predictive gain relative to a regional location-only context?

Three generation arms, all using the same reference predictor and
bank_conditional search:

- Local: context_mode=local, feedback=true.
- Deficit: context_mode=deficit, feedback=true.
- Deficit-static: context_mode=deficit, feedback=false.

Primary contrast: Deficit minus Local final reporting log-score gain.
Secondary mechanism contrast: Deficit minus Deficit-static.
Do not compare directly with old Run0007 scores or call this confirmation.
Random/Diversity selector comparisons remain a separate shared-pool experiment;
this pilot isolates generation context and generation feedback.

## Fixed budget and allocation

Use four historical development tasks, two seeds per task: eight blocks,
three arms, 24 arm runs. Task selection uses names and historical development
allocation only, without inspecting response values, recovery or recent gains.
The final allocation must be explicit before any provider call. No untouched
confirmation tasks are eligible. Seeds are fixed at 3301 and 3302.

Per arm: two cycles, four proposed plans per cycle, two executed slots,
one selected candidate per cycle. Maximum six logical provider calls per arm,
144 across the pilot. Invalid/missing/duplicate proposals consume slots; no
refill. Provider attempts and format repairs must also be recorded; logical
calls are not equivalent to physical requests. Register max_tokens=2048 and
one shared total input-byte ceiling of 8 MiB for this small pilot. This is a
cost ceiling, not a requirement to consume every token.

All arms share exact E0, fitting rows and ordered role allocations within a
block. Each cycle has fresh diagnosis, left/right search, calibration and
admission shards. Local and Deficit receive summaries from the same diagnostic
responses and the same fitting examples. Static masks generation Bank/history
updates; it still deploys independently admitted predictions and evaluates
conditional search against its current Bank. No KnowledgeRuntime is shared.

Set alpha=.05 and tested_mixture_count=48 (24 arms times two cycles) in every
arm configuration. This preserves the existing conditional-null evidence
interpretation and does not create a guarantee under arbitrary truth.
Default DeficitConfig must be expanded into the final freeze unchanged.

## Reporting and failures

Freeze all 24 final predictors before opening ANY pilot reporting responses.
The matrix entry point is scripts/run_deficit_repair_matrix.py. It retains
training-fitted predictors in memory, completes all 24 generations, writes
GENERATION_FROZEN.json, then permits reporting. A shared input reservation
ledger spans all arms/blocks. No manual sequence of single-arm commands may
bypass that barrier. The matrix manifest contains development_only=true,
shared_input_bytes=8388608, and eight blocks with task, seed, and the absolute
path to each explicit development manifest described in the implementation
contract. Those manifests use seed 3301/3302, tested_mixture_count=48 and
max_tokens=2048. No matrix data manifest has yet been allocated.

Provider, numerical, integrity or core-fitting failures are terminal and
preserved. No task/seed replacement or selective retry. A failed arm blocks
the aggregate primary; report completed/failed/unexecuted counts separately.
Invalid generated candidates keep the Bank under the existing policy.

For each complete block calculate paired reporting log-score differences;
average seeds within task, then equally average tasks. Report every block,
task means, overall mean and a task-level paired percentile bootstrap interval
(10,000 resamples, seed 20261116). Four tasks imply limited precision; no
significance or broad efficacy claim follows automatically. Retain zero and
negative effects. Secondary contrast is descriptive, with no separate PASS.

Diagnostics: location/scale classification, valid plans, materializations,
novel basis terms, action kind, fitted candidates, signed search-fold gains,
selected and independently admitted candidates, changed Bank identity,
next-cycle context changes, actual tokens/requests/wall time and failures.
Search-side deficit reduction cannot replace independent reporting gain.

## Remaining execution prerequisites

1. Bind four eligible historical task identities and their exact frozen E0.
2. Export explicit role shards without opening reporting responses during
   allocation; preserve source hashes and all parent allocation identities.
3. Matrix-level generation/reporting barrier and shared budget: implemented;
   synthetic barrier/failure tests and actual deferred-loop tests pass.
4. Run response-free provider preflight with the exact intended settings.
5. Create a new immutable matrix freeze with source/runtime/input identities.
6. Deliver the concrete CMD invocation for user execution.

This design alone is not that freeze. No experiment was launched.
