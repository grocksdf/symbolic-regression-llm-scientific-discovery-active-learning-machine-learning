# Evidence-referenced proposal intervention: development comparison

Scientific question: when a diagnostic summary is already exposed, does
requiring explicit typed evidence references improve generated candidate value?
This is not a repetition of the diagnostic-exposed versus masked contrast.

Use the same four historical development tasks, both seeds, and all eight
blocks of the previous pilot. No successful/failed task selection. Per block
run a single first cycle with the original diagnostic prompt, then fork the
exact frozen Bank and catalog into two branches. Both see the same fresh
diagnosis and fitting examples, and both mask search history. One adds the
diagnostic evidence catalogue and requires diagnostic_claim/evidence_ids; the
other uses the original diagnostic prompt. Target binding stays off equally.

Each branch proposes four plans, executes two, selects one and follows the
unchanged independent calibration/admission screen. Three admission attempts
per block; tested_mixture_count=24 for eight blocks. Maximum logical calls=72
including 24 common-prefix calls plus 48 branch calls. Shared input reservation
ceiling=8 MiB. Input token counts differ and must be reported as outcomes.

Primary: evidence_tracking minus original_diagnostic final reporting log score,
task-weighted after averaging seeds. Report every paired coordinate and a
10,000-resample task bootstrap with seed20261116. All branches freeze before
reporting. Missing/type-invalid model fields consume slots without refill;
known-reference evidence mismatches only receive audit labels, not rejection.
Terminal infrastructure/numerical failures block aggregate reporting.

Interpretation: the intervention includes a larger prompt, an explicit schema
and evidence-reference instructions. It cannot isolate those individual
components or establish that textual explanations are causally faithful.
This is a four-task retrospective development test, not confirmation. Do not
force positive weights, increase skeleton quotas or tune admission thresholds
after seeing results. A zero/negative effect remains a completed finding.

CLI: run_shared_first_cycle_matrix.py --prepare MATRIX_MANIFEST.json --freeze
NEW_FREEZE.json --intervention evidence_tracking. At execution, intervention
comes only from that frozen file; no command-line override is accepted.
