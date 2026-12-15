# Train-only internal parameter fitting: opt-in prototype

This is a new candidate-generation adapter, not a change to the frozen statistical core. No historical runner enables it automatically. No real-data efficacy experiment has been run.

The caller must register numeric literal indices (Python AST breadth-first traversal), finite parameter bounds and a hard design-evaluation budget. Indices and bounds must not be selected using reporting results. Power exponents cannot be fitted. The adapter does not automatically infer which literals are physical constants, structural constants, or trainable parameters. Such a classification still needs a separately reviewed experiment adapter.

One deterministic bounded least-squares start optimizes internal literals. Each objective evaluation refits outer linear coefficients on training data by least squares. Finite-difference calls and the final verification count against the same design budget. The final candidate uses the existing reference predictive fit, including its rank, residual-resolution and posterior-propriety requirements. Local optimization does not guarantee global identification.

Domain errors, nonfinite values, rank failures, exhausted budgets, unsuccessful convergence and increased training loss produce an explicit failed result with no component. No clipping, protected division, restart, threshold pruning or evaluation-data fallback is used. Unexpected infrastructure errors propagate.

The function accepts only training arrays. Array hashes, source expression, policy, call count and fitted component are returned. External harness code must enforce physical row-role disjointness and freeze source/dependency identities; the API alone cannot prove supplied arrays are truly training data. This module must be applied symmetrically to comparator candidates if the experiment is intended to isolate generation quality.

The result is a new fixed-inner component and must pass the original independent admission procedure. Training improvement neither implies independent improvement nor authorizes bank admission. Historical artifacts, scorer and recovery results remain unchanged.
