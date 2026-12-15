# Opt-in explicit diagnostic targets

Set RepairLoopConfig.bind_diagnostic_targets=true in a NEW registration to
enable the protocol. Defaults remain false; completed artifacts are immutable.
Source hashes have changed, so old freezes cannot authorize new execution.

The proposal request now explicitly supplies the finite list of positive
advisory probes and requires target_probe to be a listed string or JSON null.
Missing/unknown fields consume the proposal slot with no refill. Null is legal
when diagnosis is unresolved or the proposal has no matching target. Selection
does not add provider calls, executable slots or evidence authority.

TARGET_BINDINGS_FROZEN.json binds the parsed plan identity, diagnostic identity
and selected probe before execution. A selected target is sent explicitly in
the execution request. A per-slot target commitment is persisted before the
provider call. TARGET_ALIGNMENT.json records a conservative exact monomial
witness check, distinguishing introduced, already present, unresolved, and no
materialization. The full-loop event ledger includes binding/alignment status.

No target mismatch overrides search, calibration, or independent admission.
Syntactic presence does not prove functional repair: cancellation, semantic
equivalence, gradients and predictive efficacy are outside this check. This
code does not prove target compliance merely from variable co-occurrence or
rationale wording. The proposed finite probe language remains a limitation.

Tests cover model-selected targets, frozen commitment, execution forwarding,
wrong/stale bindings, additive co-occurrence versus interactions, and the
actual two-cycle loop with no extra call budget. All use synthetic data and
fake providers; no efficacy experiment is run.

The shared-first-cycle branching experiment is a distinct pending runner task.
This opt-in alone must not be presented as implementing that counterfactual.
