# Explicit diagnostic evidence provenance

Opt-in: RepairLoopConfig.track_diagnostic_evidence=true. Old defaults remain
false. This source change requires a NEW execution freeze; completed pilot
artifacts are unchanged. Do not resume an old registered run on this source.

The proposal request provides a hash-bound diagnostic evidence catalogue:
one-axis regional summaries, saved cross-fit probes and global summaries.
Each proposal declares diagnostic_claim and evidence_ids. Claims can describe
location direction, scale direction, interaction pattern, structural deficit,
or unverified exploration. Explicit exploratory with [] is always allowed.
Unknown references or missing required fields consume a slot without refill.

Known references with an unsupported claim remain valid exploratory candidates.
The audit labels no_evidence_cited, evidence_type_mismatch,
evidence_type_matches_claim, unsupported_structural_deficit_claim, or
declared_exploration. These labels neither grant evidence authority nor reject
a materialized candidate. One-axis splits do not establish joint interactions;
nonpositive probes cannot support a claim of a stable interaction pattern;
no diagnostic item proves missing symbolic topology. Even a type match is NOT
verification of the rationale's mathematical or causal correctness.

The claim/reference mapping is frozen in PLANS_FROZEN.json and
REPAIR_PROPOSALS.json before execution and carried into full-loop events.
The catalogue identity binds its diagnostic source. No reporting or independent
admission evidence is exposed. No additional LLM request or slot is introduced.

Evidence tracking and target selection are separate switches. Evidence-only
tracking does not silently force a target probe. Target binding, if explicitly
enabled too, continues to record syntax-level post-execution alignment.
The former audits why a plan is proposed; the latter audits what it produced.

This mechanism has only synthetic correctness checks so far. Its added schema
and instructions may change generation behavior and cannot be called a passive
measurement intervention in an efficacy comparison. No new experiment has
been frozen or launched in this implementation task. A future comparison must
account for this prompt change and full token usage before making efficacy
claims. The shared-first-cycle design remains separately available with this
feature disabled, unless a new protocol explicitly registers the extension.
