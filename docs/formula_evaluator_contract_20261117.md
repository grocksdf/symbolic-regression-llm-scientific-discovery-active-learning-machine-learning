# Bounded single-formula evaluation contract

Status: synthetic correctness checks, not an efficacy registration. Entry point:
scripts/formula_discovery_evaluator.py. No dataset/provider readers or parameter
optimization are present. Existing historical evaluation outputs stay unchanged.

## Symbolic endpoints

assess_symbolic accepts one raw candidate string or one exact saved reference
component plus a supplied truth expression and ordered input symbols. Truth is
an evaluation-only input: the owning runner must enforce its freeze barrier.
This function alone does not certify the caller's data permissions.

Candidate syntax uses the current bounded production grammar. Raw inputs use
at most512 AST nodes,4096 characters and32 additive support terms. The historical
mainline assessment keeps its original256-node default. Only the private parser
gets an explicit optional budget parameter; old public defaults remain unchanged.
No grammar operator, fitting policy, posterior or admission rule is changed.

Saved fitted components are evaluated compositionally: each registered basis
token is safely decoded under the same grammar and combined with its actual
fitted amplitude beta/column_scale. At most32 terms are accepted. This avoids
mistaking a long rendered export's extra outer-coefficient AST nodes for an
invalid original candidate. Complexity is the rendered fitted-expression AST
count, including amplitudes; a mixture is never exported as one physical law.

Exact assessment uses bounded canonical symbolic construction, with no global
simplify/expand search or numeric rounding. It returns proven_equal only when
that construction establishes equality. Other cases stay unresolved, not
proven_wrong. This is an incomplete symbolic diagnostic, NOT the benchmark's
GPT-based symbolic accuracy and not a finished parameter-tolerant recovery
primary. A different finite parameter estimate does not become literally equal
merely because its numerical predictions are close.

Physical parameter bindings must be supplied exactly as independently registered
metadata. Missing or invalid bindings are explicit; parameters are never fitted
from truth or evaluation responses. Topology matches abstract some coefficient/
internal-constant details and are not parameter recovery. Numerical fidelity is
a separate endpoint, not proof of symbolic equivalence.

## Numeric endpoints and compatibility

numeric_fidelity reports untrimmed MSE/Var(y) as NMSE, RMSE, all-point tolerance
accuracy, pointwise tolerance accuracy and maximum relative error. No samples
are dropped and NMSE is not clipped. Nonfinite or shape-invalid predictions
produce an explicit prediction_failure and zero numeric accuracy; overflow is
numerical_failure, not a successful score. Nonfinite evaluation targets violate
the data contract. Constant targets give NMSE unresolved rather than an arbitrary
variance floor. Every result binds the explicit policy identity.

Relative tolerance defaults to0.1 and the denominator floor to1e-12, visibly
registered in EvaluationPolicy. They are engineering metric definitions already
present in the local pipeline, not selected using the new pilot's results.
Both all-point and pointwise accuracy are reported because they are different
estimands. Zero-target count and the floor must be reported for interpretation.

Official upstream bench/pipelines.py currently computes NMSE after removing NaN
predictions and does not expose the same local strict-accuracy extensions:
https://raw.githubusercontent.com/deep-symbolic-mathematics/llm-srbench/main/bench/pipelines.py

The local bench/pipelines.py clips aggregate NMSE at100, floors target variance,
reports strict all-point accuracy and additionally preserves best95 diagnostics.
The new evaluator's untrimmed/unclipped/failure-inclusive metrics must therefore
be labelled explicitly; they are not asserted to be bitwise upstream-compatible.
Do not use best95 trimming to turn failed discoveries into successes.

The original paper describes numeric fidelity and a separate GPT-4o-based
symbolic evaluation:
https://proceedings.mlr.press/v267/shojaee25a.html
https://openreview.net/pdf?id=SyQPiZJVWY

No LLM judge is invoked by this evaluator. Do not label canonical recovery or
topology_match as that paper's official symbolic accuracy.

## Correctness and next gate

Synthetic tests cover candidates above256 but within512 nodes, unchanged legacy
default, oversized/unsafe syntax, unbound parameters, wrong internal constants,
actual fitted component predictions, exact-versus-approximate coefficients,
one bad point versus99 good points, NaN failures, zero/constant targets and
metric overflow. No real truth expressions, responses or confirmation data were
opened. Current efficacy execution remains blocked until the top-1 selection
rule and parameter-aware primary/recovery policy are explicitly registered.

Completed canonical/numeric correctness does not itself establish a new
formula-discovery method or authorize reinterpretation of old Bank experiments.
