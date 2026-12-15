# Structured prompt cost repair

The old adapter sent 32,000 fitting-row identifiers in each context and expanded
every expression subtree repeatedly in the catalog. These records are retained
for local provenance, but the provider now receives a count/hash commitment for
row IDs and a shared AST DAG for the catalog. Every parent root, every editable
occurrence, and every distinct material remains representable. Node labels map
back to the original SHA identities before plan validation and selection. During
execution, the provider receives the selected parent expression and site rather
than all of that parent's possible sites. Training examples, regional summaries,
history, and the selected edit remain available. Admission/scoring are unchanged.

This changes the LLM presentation and requires a new source freeze. Past results
remain historical; prompt equivalence is not claimed for new model outputs.
The interrupted r6 run and its six completed coordinates are not overwritten.

## Pre-network enforcement

- Proposal: at most 49,152 UTF-8 bytes of message content.
- Execution: at most 16,384 bytes.
- Run: 67,108,864 bytes reserved by default across all coordinates and arms.
- Each transport reserves content bytes times its maximum retry attempts.
  Unused retries are not refunded. JSON format repairs reserve again and also
  undergo the individual-message check.
- Preflight has its own 1 MiB reservation ceiling.
- Exceeding a limit stops before that network request. No candidates or context
  are silently truncated to fit, and no extra attempts are granted.
- Output cap remains 16,384 tokens per attempt. Input byte caps are not a monetary
  cap or an exact provider token count. Frozen maximum provider attempts now also
  includes the runtime's one possible JSON-format repair (10,176 worst case).

`REQUEST.json` retains the full local request. `PROVIDER_REQUEST.json` records
the compact request, `MATERIAL_ALIAS_MAP.json` binds its node labels, and
`PROMPT_BUDGET.json` plus `TRANSPORT_INPUT_*.json` record message sizes. The shared
run ledger accounts for reservations before transmission.

## Offline validation

Evidence: `D:/01/666/outputs/structured_prompt_compaction_20261114`.
All 48 targeted tests passed, including exact AST roundtrip, short-label plan
execution, row-ID exclusion, material preservation, pre-network size limits,
format-repair guards, total reservations, reporting isolation, and skipped
generation cycles. No provider calls were made during this repair.

The saved r6 continuation contains 44 proposal and 84 execution requests.
Proposal bytes fall from 16,130,912 to 728,850 (95.48% reduction); execution bytes
fall from 20,854,108 to 696,781 (96.66%). All fit the new limits. Independent
AST reconstruction checked 329 parents, 22,311 editable occurrences and 13,722
material entries across the 44 catalogs without loss.

At the observed per-stage means, 848 proposal and 1,696 execution calls would
total about 28.1 million message bytes. The display estimate of 9.37 million input
tokens uses an explicit 3-bytes-per-token heuristic; this is not GLM tokenization,
includes no retry or output costs, and the early task subset may not represent
later banks. Live artificial compatibility preflight must precede the new run.
