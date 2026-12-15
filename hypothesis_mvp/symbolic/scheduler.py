"""Budgeted multi-engine execution with explicit failure and lineage records."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import asdict, dataclass, field, is_dataclass
from hashlib import sha256
import json
import multiprocessing as mp
import os
import re
import time
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import sympy as sp

from hypothesis_mvp.config import SymbolicConfig
from hypothesis_mvp.validation.metrics import evaluate_predictions

from .pysr_wrapper import get_symbolic_regressor


@runtime_checkable
class EngineProtocol(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...
    def best_expression(self) -> str: ...


@dataclass(frozen=True)
class EngineRunRecord:
    engine: str
    repeat: int
    attempt: int
    seed: int
    status: str
    elapsed_seconds: float
    lineage_id: str
    expression: str = ""
    error_type: str = ""
    error_message: str = ""
    controls: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineResult:
    engine: str
    expression: str
    mse_val: float
    complexity: float
    score: float
    diagnostics: Mapping[str, Any]
    repeats: tuple[Mapping[str, Any], ...] = ()
    lineage_id: str = ""


@dataclass(frozen=True)
class MultiEngineResult:
    best: EngineResult
    all_results: tuple[EngineResult, ...]
    run_records: tuple[EngineRunRecord, ...] = ()
    failures: tuple[Mapping[str, Any], ...] = ()
    evaluation_budget: int = 0
    evaluations_used: int = 0
    isolated_failures: tuple[Mapping[str, Any], ...] = ()


class EngineExecutionError(RuntimeError):
    """Terminal engine failure with all original attempt records preserved."""
    def __init__(self, message, records):
        super().__init__(message)
        self.run_records = tuple(asdict(row) if is_dataclass(row) else dict(vars(row)) for row in records)


@dataclass(frozen=True)
class _Job:
    engine: str
    repeat: int
    attempt: int
    seed: int
    controls: tuple[str, ...] = ()


def _stable_seed(base: int, engine: str, repeat: int, attempt: int) -> int:
    return int.from_bytes(
        sha256(f"{base}|{engine}|{repeat}|{attempt}".encode()).digest()[:4], "little"
    )


def _expand_job_controls(
    controls: Sequence[str], job_count: int,
) -> tuple[tuple[str, ...], ...]:
    """Compile one engine call into auditable, nonidentical skill jobs.

    A Scientist call with several requested operations is an experimental
    comparison, not permission to collapse all operations into one maximal
    search space.  Cover every requested operation with a singleton job first;
    any remaining jobs execute the complete requested operation set.
    """
    count = int(job_count)
    values = tuple(dict.fromkeys(str(value) for value in controls if str(value)))
    if count < 1:
        raise ValueError("job_count must be positive")
    if not values:
        return tuple(() for _ in range(count))
    if count >= len(values):
        return tuple((value,) for value in values) + tuple(
            values for _ in range(count - len(values)))
    partitions = [[] for _ in range(count)]
    for index, value in enumerate(values):
        partitions[index % count].append(value)
    return tuple(tuple(row) for row in partitions)


def _normalize_expression(expression: str) -> str:
    value = str(expression).strip().replace("^", "**")
    value = re.sub(r"\b(x\d+)\s+(x\d+)\b", r"\1*\2", value)
    return re.sub(r"(\d(?:\.\d+)?)\s+(x\d+)\b", r"\1*\2", value)


def _lineage(job: _Job, expression: str, X: np.ndarray) -> str:
    material = {
        "engine": job.engine, "repeat": job.repeat, "attempt": job.attempt,
        "seed": job.seed, "controls": list(job.controls),
        "expression": expression,
        "development_hash": sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),
    }
    return sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def _score(expression: str, prediction: np.ndarray, target: np.ndarray, penalty: float) -> tuple[float, float, float]:
    mse = float(evaluate_predictions(target, prediction, None, None)["mse_val"])
    complexity = float(sp.count_ops(sp.sympify(expression), visual=False))
    collapse = 0.0
    if not re.search(r"\bx\d+\b", expression):
        baseline = float(np.mean((target - np.mean(target)) ** 2))
        collapse = 1.0e6 + baseline if mse >= 0.98 * baseline else 0.0
    return mse, complexity, mse + penalty * complexity + collapse


def _execute(
    job: _Job, config_values: Mapping[str, Any], X_train: np.ndarray,
    y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
) -> tuple[tuple[EngineResult, ...], EngineRunRecord]:
    started = time.monotonic()
    try:
        config = SymbolicConfig(**dict(config_values))
        config.engine = job.engine
        config.mcts_random_seed = job.seed
        config.skill_controls = list(job.controls)
        backend = get_symbolic_regressor(config)
        backend.fit(X_train, y_train)
        primary = _normalize_expression(backend.best_expression())
        raw_candidates = (backend.candidate_expressions()
                          if hasattr(backend, "candidate_expressions") else (primary,))
        expressions = tuple(dict.fromkeys(
            _normalize_expression(value) for value in raw_candidates if str(value).strip()))
        if not primary or not expressions or expressions[0] != primary:
            raise ValueError("engine returned an empty expression")
        base_diagnostics = dict(backend.info() if hasattr(backend, "info") else {})
        results = []
        symbols = tuple(sp.Symbol(f"x{i}") for i in range(X_val.shape[1]))
        for rank, expression in enumerate(expressions):
            function = sp.lambdify(symbols, sp.sympify(expression), "numpy")
            with np.errstate(all="ignore"):
                prediction = function(*X_val.T)
            if np.isscalar(prediction):
                prediction = np.full(len(y_val), float(prediction), dtype=float)
            prediction = np.asarray(prediction, dtype=float).reshape(-1)
            if prediction.shape != np.asarray(y_val).reshape(-1).shape \
                    or not np.all(np.isfinite(prediction)):
                raise ValueError("engine candidate produced invalid validation predictions")
            mse, complexity, score = _score(
                expression, prediction, np.asarray(y_val).reshape(-1),
                config.complexity_penalty)
            lineage = _lineage(job, expression, X_train)
            diagnostics = {**base_diagnostics, "seed": job.seed,
                "provider": "symbolic_engine", "candidate_rank": rank,
                "candidate_count": len(expressions)}
            results.append(EngineResult(
                job.engine, expression, mse, complexity, score, diagnostics,
                lineage_id=lineage))
        lineage = results[0].lineage_id
        elapsed = time.monotonic() - started
        return tuple(results), EngineRunRecord(
            job.engine, job.repeat, job.attempt, job.seed,
            "succeeded", elapsed, lineage, primary,
            controls=job.controls,
        )
    except Exception as error:
        elapsed = time.monotonic() - started
        lineage = sha256(f"{job}|failed".encode()).hexdigest()
        return (), EngineRunRecord(
            job.engine, job.repeat, job.attempt, job.seed,
            "failed", elapsed, lineage,
            error_type=type(error).__name__, error_message=str(error),
            controls=job.controls,
        )


def _run_jobs(
    jobs: Sequence[_Job], config: SymbolicConfig, arrays: tuple[np.ndarray, ...],
    *, parallel: bool, workers: int, timeout_s: float,
) -> list[tuple[tuple[EngineResult, ...], EngineRunRecord]]:
    values = asdict(config)
    if os.environ.get("FORMULA_ENGINE_PROCESS_ISOLATION") == "1":
        return [
            _execute_isolated(job, values, arrays, timeout_s)
            for job in jobs]
    if not parallel or len(jobs) == 1:
        return [_execute(job, values, *arrays) for job in jobs]
    output: list[tuple[tuple[EngineResult, ...], EngineRunRecord]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [(job, executor.submit(_execute, job, values, *arrays)) for job in jobs]
        for job, future in futures:
            try:
                output.append(future.result(timeout=max(1.0, timeout_s)))
            except TimeoutError:
                future.cancel()
                lineage = sha256(f"{job}|timeout".encode()).hexdigest()
                output.append(((), EngineRunRecord(
                    job.engine, job.repeat, job.attempt, job.seed,
                    "timeout", timeout_s, lineage,
                    error_type="TimeoutError", error_message="engine timeout exceeded",
                    controls=job.controls,
                )))
    return output


def _isolated_engine_worker(connection, job, values, arrays):
    try:
        connection.send(_execute(job, values, *arrays))
    except BaseException as error:
        connection.send(("worker-error", type(error).__name__))
    finally:
        connection.close()


def _execute_isolated(job, values, arrays, timeout_s):
    """Hard-kill one engine job at its registered timeout on every platform."""
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_isolated_engine_worker,
        args=(sender, job, values, arrays), daemon=True)
    process.start()
    sender.close()
    try:
        if receiver.poll(max(1.0, timeout_s)):
            result = receiver.recv()
            process.join(5.)
            if (not isinstance(result, tuple) or len(result) != 2
                    or result[0] == "worker-error"):
                raise RuntimeError("isolated engine worker failed")
            return result
        process.terminate()
        process.join(5.)
        if process.is_alive():
            process.kill()
            process.join(5.)
        lineage = sha256(f"{job}|timeout".encode()).hexdigest()
        return (), EngineRunRecord(
            job.engine, job.repeat, job.attempt, job.seed,
            "timeout", timeout_s, lineage,
            error_type="TimeoutError",
            error_message="engine process timeout exceeded",
            controls=job.controls)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5.)
        process.close()
        receiver.close()


def _refuse_partial_engine_degradation(
    records,
) -> tuple[Mapping[str, Any], ...]:
    """Fail closed when a registered engine produced no candidate at all.

    A single attempt failing is legitimate: the scheduler retries within its
    budget and other attempts for the same engine may succeed. What must never
    happen silently is an allocated engine contributing zero candidates while
    the run still reports success on the strength of the remaining engines --
    that turns an infrastructure failure (e.g. an unusable PySR/Julia runtime)
    into a quietly changed experiment. Set FORMULA_ENGINE_ALLOW_DEGRADED=1 to
    restore the pre-fix behaviour explicitly.
    """
    if os.environ.get("FORMULA_ENGINE_ALLOW_DEGRADED") == "1":
        return ()
    by_engine: dict[str, list] = {}
    for row in records:
        by_engine.setdefault(row.engine, []).append(row)
    silent = sorted(
        engine for engine, rows in by_engine.items()
        if all(row.status != "succeeded" for row in rows))
    if not silent:
        return ()
    if os.environ.get("FORMULA_ENGINE_ISOLATE_LASSO_TIMEOUT") == "1":
        silent_rows = [
            row for row in records if row.engine in silent]
        pysr_succeeded = any(
            row.engine == "pysr" and row.status == "succeeded"
            for row in records)
        if (silent == ["polynomial_lasso"] and pysr_succeeded
                and silent_rows
                and all(
                    row.status == "timeout"
                    and row.error_type == "TimeoutError"
                    for row in silent_rows)):
            return ({
                "schema": "isolated-symbolic-engine-timeout-v1",
                "engine": "polynomial_lasso",
                "reason": "registered-engine-timeout",
                "peer_engine": "pysr",
                "peer_success_verified": True,
                "discarded_partial_output": True,
                "timeout_records": [{
                    key: getattr(row, key, None) for key in (
                        "engine", "repeat", "attempt", "seed", "status",
                        "elapsed_seconds", "lineage_id", "expression",
                        "error_type", "error_message", "controls")
                } for row in silent_rows],
            },)
    summary = "; ".join(
        f"{row.engine}:{row.status}:{row.error_type}" for row in records
        if row.engine in silent)
    raise EngineExecutionError(
        "allocated symbolic engine(s) produced no candidate and the run "
        "refused to degrade silently (set FORMULA_ENGINE_ALLOW_DEGRADED=1 to "
        f"override): {summary}", records)


def _aggregate(results: Sequence[EngineResult], budget: int, used: int) -> tuple[EngineResult, ...]:
    grouped: dict[str, list[EngineResult]] = {}
    for result in results:
        grouped.setdefault(result.engine, []).append(result)
    aggregated: list[EngineResult] = []
    for engine, rows in grouped.items():
        by_expression: dict[str, list[EngineResult]] = {}
        for row in rows:
            by_expression.setdefault(row.expression, []).append(row)
        candidates = []
        for expression, matches in by_expression.items():
            ordered = sorted(matches, key=lambda item: (item.score, item.lineage_id))
            best = ordered[0]
            diagnostics = {**dict(best.diagnostics), "budget": budget,
                           "evaluations_used": used,
                           "job_control_variants": sorted({
                               tuple(row.diagnostics.get("skill_controls", ()))
                               for row in matches})}
            repeats = tuple({"score": row.score, "mse_val": row.mse_val,
                "complexity": row.complexity, "lineage_id": row.lineage_id,
                "skill_controls": list(
                    row.diagnostics.get("skill_controls", ()))}
                for row in ordered)
            candidates.append(EngineResult(
                engine, expression, best.mse_val, best.complexity,
                float(np.median([row.score for row in ordered])), diagnostics,
                repeats, best.lineage_id))
        candidates.sort(key=lambda item: (item.score, item.complexity, item.expression))
        limit = max(int(row.diagnostics.get("frontier_size_limit", 1))
                    for row in rows)
        aggregated.extend(candidates[:limit])
    return tuple(sorted(aggregated, key=lambda item: (item.score, item.engine)))


class EngineScheduler:
    def run_allocated(
        self, *, allocations: Mapping[str, int], config: SymbolicConfig,
        X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray,
        y_val: np.ndarray, base_seed: int = 0, max_retries: int = 0,
        evaluation_budget: int | None = None, parallel: bool = True,
        max_workers: int = 2, timeout_s: float = 300.0,
        engine_controls: Mapping[str, Sequence[str]] | None = None,
    ) -> MultiEngineResult:
        plan = {str(name): int(count) for name, count in allocations.items()}
        if (not plan or any(not name or count < 1 for name, count in plan.items())
                or len(plan) != len(allocations)):
            raise ValueError("invalid allocated engine plan")
        retry_count = max(0, int(max_retries))
        default_budget = sum(plan.values()) * (retry_count + 1)
        budget = int(evaluation_budget or default_budget)
        if budget < sum(plan.values()):
            raise ValueError("allocated engine budget cannot cover planned jobs")
        controls = {name: tuple(str(value) for value in
                    (engine_controls or {}).get(name, ()))
                    for name in plan}
        pending = [
            _Job(name, repeat, 0,
                 _stable_seed(base_seed, name, repeat, 0),
                 job_controls)
            for name, count in plan.items()
            for repeat, job_controls in enumerate(
                _expand_job_controls(controls[name], count))
        ]
        arrays = tuple(np.asarray(value, dtype=float)
            for value in (X_train, y_train, X_val, y_val))
        return self._execute_plan(
            pending, config, arrays, retry_count, budget, base_seed,
            parallel, max_workers, timeout_s)

    @staticmethod
    def _execute_plan(pending, config, arrays, retry_count, budget, base_seed,
                      parallel, max_workers, timeout_s):
        results, records = [], []
        while pending and len(records) < budget:
            room = budget - len(records)
            batch, pending = pending[:room], pending[room:]
            jobs = {(job.engine, job.repeat, job.attempt): job
                    for job in batch}
            for job_results, record in _run_jobs(
                    batch, config, arrays, parallel=parallel,
                    workers=max_workers, timeout_s=timeout_s):
                records.append(record)
                if job_results:
                    results.extend(job_results)
                elif record.attempt < retry_count and len(records) + len(pending) < budget:
                    attempt = record.attempt + 1
                    source = jobs[(record.engine, record.repeat, record.attempt)]
                    pending.append(_Job(record.engine, record.repeat, attempt,
                        _stable_seed(base_seed, record.engine,
                                     record.repeat, attempt), source.controls))
        if not results:
            summary = "; ".join(
                f"{row.engine}:{row.status}:{row.error_type}" for row in records)
            raise EngineExecutionError(
                "all allocated symbolic engines failed; no fallback was used: " + summary, records)
        aggregated = _aggregate(results, budget, len(records))
        failures = tuple(asdict(row) for row in records if row.status != "succeeded")
        isolated_failures = _refuse_partial_engine_degradation(records)
        return MultiEngineResult(
            aggregated[0], aggregated, tuple(records), failures,
            budget, len(records), isolated_failures)

    def run(
        self, *, engines: Sequence[str], config: SymbolicConfig,
        X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
        repeats: int = 1, base_seed: int = 0, max_retries: int = 1,
        evaluation_budget: int | None = None, parallel: bool = True,
        max_workers: int = 2, timeout_s: float = 300.0,
        engine_controls: Mapping[str, Sequence[str]] | None = None,
    ) -> MultiEngineResult:
        names = tuple(dict.fromkeys(name.strip() for name in engines if name.strip()))
        if not names:
            raise ValueError("at least one symbolic engine is required")
        repeat_count, retry_count = max(1, repeats), max(0, max_retries)
        default_budget = len(names) * repeat_count * (retry_count + 1)
        budget = int(evaluation_budget or default_budget)
        if budget < len(names):
            raise ValueError("engine budget must allow at least one attempt per engine")
        return self.run_allocated(
            allocations={name: repeat_count for name in names}, config=config,
            X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
            base_seed=base_seed, max_retries=retry_count,
            evaluation_budget=budget, parallel=parallel,
            max_workers=max_workers, timeout_s=timeout_s,
            engine_controls=engine_controls)


def merge_multi_engine_results(
        parts: Sequence[MultiEngineResult], *,
        evaluation_budget: int) -> MultiEngineResult:
    if (not parts or evaluation_budget < 1
            or sum(part.evaluations_used for part in parts)
                != evaluation_budget):
        raise ValueError("invalid staged symbolic-engine results")
    results = tuple(row for part in parts for row in part.all_results)
    records = tuple(row for part in parts for row in part.run_records)
    failures = tuple(row for part in parts for row in part.failures)
    isolated = tuple(
        row for part in parts for row in part.isolated_failures)
    aggregated = _aggregate(results, evaluation_budget, len(records))
    if not aggregated:
        raise RuntimeError("staged symbolic engines produced no result")
    return MultiEngineResult(
        aggregated[0], aggregated, records, failures,
        evaluation_budget, len(records), isolated)


__all__ = [
    "EngineProtocol", "EngineResult", "EngineRunRecord",
    "EngineScheduler", "MultiEngineResult", "merge_multi_engine_results",
]
