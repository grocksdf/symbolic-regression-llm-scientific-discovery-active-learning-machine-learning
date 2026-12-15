# Scientific objective: validated single-formula discovery

Status: research direction and evaluator-readiness specification, not an
immutable efficacy registration. Historical Bank experiments retain their
original metrics and conclusions. No new truth, reporting or confirmation
responses were opened to write this specification.

## Question

Does diagnostic evidence help an LLM generate an independently accurate,
compact scientific formula beyond those found by the same engine execution?
Structural novelty alone is not successful discovery. Conversely, failure to
improve a density mixture does not establish that a single formula is wrong.
This new question is distinct from conditional density-Bank expansion.

The primary deliverable is a single selected FITTED expression per condition,
with verifiable lineage. Selection must freeze before truth and final numeric
evaluation. Never choose the equation with best true recovery or reporting
score. Bank recall is secondary: it measures search coverage, not the quality
of the formula the method would actually return. Candidate count/budget must
be reported because a larger pool can inflate recall.

## Required endpoints before an execution registration

1. Primary: top-1 formula recovery under an explicit parameter-aware evaluator.
   Literal canonical equality is a strict diagnostic, not a complete semantic
   equivalence algorithm. If numerical constants or physical parameters cannot
   be evaluated under registered metadata, retain unresolved status. A valid
   finite numeric approximation must not be called literally equal by rounding.
   Register permitted parameter accuracy and the evaluator before real scoring;
   do not choose them using outcomes of the current development pilot.
2. Independent numeric validity: frozen point prediction error on ID and OOD
   using benchmark definitions, with no tuning from final responses. Topology
   matches without correct numeric behavior must be reported as topology-only,
   not successful scientific recovery. Numerical agreement over finite samples
   does not prove symbolic identity either.
3. Complexity: fixed AST/operator count on the actual returned fitted expression,
   counted identically for all methods. Do not silently simplify only one arm.
4. Search provenance: engine support, post-LLM support, selected top-1, independent
   admission and final returned formula. Distinguish an LLM adding true support
   from selecting a formula already available from engines.
5. Cost/stability: all failures, legal/novel candidates, provider attempts/tokens,
   model fits, elapsed execution time and sample counts.
6. Secondary only: Bank-conditional log-score and predictive expansion safety.

The parameter-aware primary definition is not yet frozen. The current bounded
canonical equality/topology routines alone are insufficient to authorize a
new exact-recovery efficacy experiment. This is a STOP for efficacy execution,
not a rule change for any completed experiment.

## Minimal controlled methods

E: frozen engine bank from the same engine execution.
E+Blind: LLM proposals with the same hypothesis language and fitting samples.
E+Diagnostic: adds diagnostic context with the same structural permissions.
Evidence-reference instruction is a separately labelled ablation, not silently
bundled into every diagnostic arm. Every arm receives the same fitting backend,
top-1 selection rule and evaluation budget. LLM refinement and new-skeleton
slots must have equal opportunity; no hidden extra structure search.

Keep the current tested single-component reference regression as a fitting
baseline. Its fixed-inner nonlinear constants limitation must remain explicit.
Do not introduce nonlinear optimization or alter admission at the same time as
switching the research endpoint; each is a distinct intervention if studied.

## Readiness findings in the present code

The current reference Bank refits additive amplitudes. Raw generation text is
therefore not necessarily the actual fitted formula. New utility
scripts/fitted_formula_export.py exports an individual reference component's
mean with coefficients beta/column_scale from the exact saved predictor. It
does not fit or threshold coefficients, and rejects a mixture masquerading as
one scientific law. Exported arithmetic is equivalent up to floating roundoff;
it is not a proof of literal identity with an unknown true equation.

The actual discovery parser in mainline formula_recovery.py has a 256-node AST
limit. A response-free inventory found 12 of the 30 recent scored raw formulas
exceed that limit. Final fitted exports may be longer still. A common bounded
evaluation grammar must be registered and correctness-tested; do not simply
drop long candidates from the denominator. The old historical evaluator and
its outcomes remain immutable. No core AST limit was changed in this task.

Unbound truth parameters, finite-decimal coefficient recovery and partial
algebraic equivalence require explicit unresolved/failure accounting. Existing
structural_topology can abstract internal constants (e.g. offsets); its name
does not imply correct physical parameters. Truth may only be used by the
frozen evaluator after all candidate/selection artifacts are committed.

## Data and interpretation

The four recent pilot tasks and all 53 Run0007 historical tasks are development
material. New objectives do not make them untouched. A complete exclusion/
truth-access inventory must precede any claim about fresh or sealed tasks.
No fresh confirmation allocation is asserted by this document.

Use development data to validate interfaces and formulate the hypothesis;
freeze the method/evaluator/analysis, then independently evaluate tasks not
used for method choice. Preserve negative density-gain and recovery results.
No retrospective metric change turns them into prospective successes.

## Next implementation gates

- Verify exact fitted-expression export on artificial component fixtures.
- Resolve bounded evaluator grammar and parameter-aware numerical semantics
  against published benchmark definitions; document limitations before truth.
- Freeze top-1 selection and stage-wise lineage coverage on the same candidate
  pools; run only artificial/previously opened development correctness checks.
- Inventory all historical allocations and truth accesses without opening new
  target content, then prepare a separate experiment registration.

Related primary sources informing this direction:
https://proceedings.mlr.press/v267/shojaee25a.html
https://arxiv.org/abs/2404.18400
https://proceedings.neurips.cc/paper/2020/hash/c9f2f917078bd2db12f23c3b413d9cba-Abstract.html
