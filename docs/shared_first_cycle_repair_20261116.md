# Shared-first-cycle diagnostic exposure

This development mechanism generates and independently admits ONE first cycle
per task/seed, then deep-copies that fitted state into two isolated branches.
Both branches use the same deployed Bank, parent/site/material catalog, fitting
data, second-cycle diagnosis/search/calibration/admission rows and budgets.
Generation history is masked in both. One receives the fresh diagnostic
summary and repair instructions, the other receives fitting examples with that
summary masked. This is a diagnostic-exposure package intervention; it is NOT
a fresh-versus-stale summary comparison or the entire feedback mechanism.

The original proposed stale-diagnostic comparison would require explicit
cross-Bank provenance and a broader protocol. We do not relabel a stale
diagnostic as describing the new Bank. No such stale transport is implemented.

Shared initial fitted objects, all consumed row IDs, configuration, predictor
snapshots and data fingerprints are bound into FIRST_CYCLE_CHECKPOINT.json.
Each continuation validates its checkpoint and receives a deep copy. Changed
data allocation/configuration or checkpoint state is rejected. This is an
in-memory fork during one uninterrupted run, not disk resume or retry.

Each prefix/branch owns a separate provider runtime; the run input-byte ledger
is shared. Prefix costs are recorded ONCE. Two cycles with two execution slots
require at most 9 logical calls per block (3 shared + 3 + 3), versus 12 with
independent first cycles. Every branch freezes before ALL_BRANCHES_FROZEN.json
allows any reporting response access. Search/calibration weights are not
transferred across branches. Failures retain artifacts and block reporting or
aggregate primary as appropriate.

The paired primary is exposed-minus-masked final reporting log-score gain.
Both gains are relative to the same original E0, so the common first-cycle
contribution cancels in the contrast. Average seeds within task, then tasks
equally. The CLI reports a 10,000-resample task bootstrap with fixed seed
20261116. Tiny task counts do not establish general efficacy. The independent
admission count must include one prefix plus both branches per block (3N).

Target binding is disabled equally in both branches to avoid adding a new
target-selection instruction to only one side. Its implementation remains a
separate opt-in mechanism and does not alter this diagnostic-exposure contrast.

Entry point: scripts/run_shared_first_cycle_matrix.py. Its explicit development
matrix manifest uses the same role descriptors as run_deficit_repair_matrix:
absolute NPZ files or lazy indexed HDF5 train-only descriptors. Preparation
hashes bytes without loading responses or calling providers. Freeze binds
source/runtime, provider, data, budgets, roles and contrasts. No experiment is
launched by importing or preparing this code.

All correctness checks use artificial data and fake providers, including an
actual nine-call shared-prefix execution, identical branch catalogs, global
report barrier, stale checkpoint rejection and reused-runtime rejection.
Historical development tasks must retain that label. No confirmation/test/OOD
reader or formula-recovery attribution is authorized by this adapter.
