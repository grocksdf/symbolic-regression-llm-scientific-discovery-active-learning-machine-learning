"""Explicit SymbolicRegression.jl transport for the BCSC solver contract."""
import math
from pathlib import Path
import subprocess
import time

from hypothesis_mvp.discovery import bcsc_solver_upgrade as core
from hypothesis_mvp.discovery import r2_structural_analysis as r2


def solve_native(req, *, executable, project, directory, env, timeout, identity):
    X, y, _, _, _ = core.validate_request(req)
    if req['backend'] != 'pysr':
        raise ValueError('native SymbolicRegression transport requires a PySR solver request')
    count, width = X.shape
    limits = req['limits']
    aliases = {'log':'SymbolicRegression.safe_log', 'sqrt':'SymbolicRegression.safe_sqrt',
               'square':'SymbolicRegression.square', 'cube':'SymbolicRegression.cube',
               '^':'SymbolicRegression.safe_pow'}
    binary = ', '.join(aliases.get(op, op) for op in req['binary'])
    unary = ', '.join(aliases.get(op, op) for op in req['unary'])
    constraints = ', constraints=[SymbolicRegression.safe_pow => (-1,1)]' if '^' in req['binary'] else ''
    script = f"""using SymbolicRegression, Random
println("phase: import complete"); flush(stdout)
println("versions\\t", VERSION, '\\t', Base.pkgversion(SymbolicRegression))
positive_cbrt(x) = x < zero(x) ? oftype(x, NaN) : cbrt(x)
{core.julia_loss(req)}
X = reshape({core._jvec(X)}, {width}, {count})
y = {core._jvec(y)}
names = ["x" * string(i-1) for i in 1:{width}]
Random.seed!({req['seed']})
opt = Options(; binary_operators=[{binary}], unary_operators=[{unary}],
    loss_function=bcsc_frozen_loss, loss_scale=:linear,
    population_size={limits['population_size']}, populations={limits['populations']},
    ncycles_per_iteration={limits['ncycles_per_iteration']}, max_evals={limits['max_evals']},
    maxsize={limits['maxsize']}, tournament_selection_n={min(15, limits['population_size']-1)},
    input_stream=devnull, deterministic=true, batching=false, parsimony=0.0,
    optimizer_algorithm="NelderMead", print_precision=17, verbosity=0{constraints})
println("phase: fit"); flush(stdout)
hof = equation_search(X, y; options=opt, niterations={limits['niterations']},
                       parallelism=:serial, progress=false, variable_names=names)
println("phase: export"); flush(stdout)
front = calculate_pareto_frontier(hof)
println("frontier\\t", length(front))
for (i, candidate) in enumerate(Iterators.take(front, {req['export_cap']}))
    pred, ok = eval_tree_array(candidate.tree, X, opt)
    text = string_tree(candidate.tree, opt; variable_names=names)
    if !ok || !all(isfinite, pred) || !isfinite(candidate.loss)
        println("rejected\\t", i-1, '\\t', text)
    else
        println("candidate\\t", i-1, '\\t', text, '\\t', candidate.loss, '\\t', join(pred, ","))
    end
end
"""
    path = Path(directory)/'search.jl'
    path.write_text(script, encoding='utf8')
    command = [str(executable), '--startup-file=no', '--compiled-modules=no', '--compile=min',
               '-O0', '--threads=1', f'--project={project}', str(path)]
    start = time.monotonic()
    try:
        process = subprocess.run(command, cwd=directory, env=env, capture_output=True,
                                 text=True, encoding='utf8', errors='replace', timeout=timeout)
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or ''
        if isinstance(stdout, bytes):
            stdout = stdout.decode('utf8', errors='replace')
        raise RuntimeError(f'native Julia solver timed out after {timeout} seconds: {stdout[-1500:]}') from error
    if process.returncode != 0:
        raise RuntimeError(f'native Julia solver exit {process.returncode}: '
                           f'{process.stdout[-1500:]}\n{process.stderr[:3000]}')
    versions = None
    frontier_count = None
    candidates = []
    for line in process.stdout.splitlines():
        fields = line.split('\t')
        if fields[0] == 'versions':
            versions = dict(zip(('julia', 'symbolicregression'), fields[1:], strict=True))
        elif fields[0] == 'frontier':
            frontier_count = int(fields[1])
        elif fields[0] == 'rejected':
            candidates.append({'source_index':int(fields[1]), 'expression':fields[2],
                               'error':'nonfinite or undefined original Julia tree'})
        elif fields[0] == 'candidate':
            _, index, expression, loss, prediction = fields
            row = {'source_index':int(index), 'expression':expression}
            try:
                original_prediction = [float(value) for value in prediction.split(',')]
                search_loss = float(loss)
                if not all(map(math.isfinite, [search_loss, *original_prediction])):
                    raise ValueError('nonfinite original Julia result')
                row.update(prediction=original_prediction, search_loss=search_loss)
                core.verify_export(req,row)
            except (ValueError, FloatingPointError, SyntaxError) as error:
                row.pop('prediction', None)
                row.pop('search_loss', None)
                row['error'] = f'{type(error).__name__}: {error}'
            candidates.append(row)
    if (versions is None or frontier_count is None or
            len(candidates) != min(frontier_count, req['export_cap'])):
        raise ValueError('incomplete native Julia export')
    return {'request_hash':r2.digest(req), 'candidates':candidates,
            'metadata':{'backend':'pysr', 'engine_transport':'native_symbolicregression_jl',
                        'backend_versions':versions, 'runtime_identity':identity,
                        'objective':req['objective'], 'exact_custom_loss':True,
                        'configured_limits':limits, 'actual_expression_evaluations':None,
                        'hall_of_fame_count':frontier_count, 'exported_count':len(candidates),
                        'elapsed_seconds':time.monotonic()-start}}
