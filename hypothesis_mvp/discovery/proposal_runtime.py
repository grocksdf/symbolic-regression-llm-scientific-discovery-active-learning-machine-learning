"""Single audited OpenAI-compatible transport for every LLM proposal."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Mapping, Sequence

import requests
from .resource_limits import before_provider_transport
from .closed_basis_composition import materialize_closed_basis_composition
from .expanded_formula_synthesis import witness_formula_terms
from .proposal_calibration import assert_generation_context_safe
from .pcpi_adapter import structural_terms
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import (
    compile_fixed_formula_support,
)

from .contracts import DISCOVERY_RUNTIME_ID, json_safe
from .equation_runtime import EquationRuntime, sha256_text
from .scientist_policy import (
    ENGINE_REVIEW_PROTOCOL, RESEARCH_PLAN_PROTOCOL, REGISTERED_ENGINE_SKILLS,
    ResearchPlan, ScientistReview, SYNTHESIS_OPERATIONS,
    plan_from_json, review_from_json,
)
from .skill_policy import allocate_bayesian_skill_jobs

PROPOSAL_PROTOCOL_ID = "hypothesis-proposal-v1"
SCIENTIST_REVIEW_FORMAT_REPAIR_ATTEMPTS = 2
PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS = 1
ALLOWED_ACTIONS = frozenset({
    "ADD", "DELETE", "REPLACE", "REPARAMETERIZE",
    "CHANGE_OPERATOR", "CHANGE_INTERACTION",
    # Expanded formula discovery must be able to add a topology that is not
    # present in the witnessed engine supports.  This action is accepted only
    # under pcpi-expanded-fixed-inner-v1 and is still subject to the frozen
    # candidate budget and grammar compiler.
    "PROPOSE_NEW_SKELETON",
})


class ProtocolError(ValueError):
    pass

class ScientistPlanProtocolError(ValueError):
    """Response-free diagnostic for a rejected typed Scientist plan."""
    def __init__(self, diagnostic: str) -> None:
        super().__init__(diagnostic)
        self.public_diagnostic = diagnostic


class ScientistReviewProtocolError(ValueError):
    """Response-free diagnostic for a rejected typed Scientist review."""
    def __init__(self, diagnostic: str) -> None:
        super().__init__(diagnostic)
        self.public_diagnostic = diagnostic


class ProviderInfrastructureError(RuntimeError):
    """Sanitized provider failure safe to cross the process boundary."""
    def __init__(self, diagnostic: str) -> None:
        super().__init__(diagnostic)
        self.public_diagnostic = diagnostic



def _unique_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, child in pairs:
        if key in value:
            raise ProtocolError(f"duplicate_json_key:{key}")
        value[key] = child
    return value


def strict_json_loads(text: str) -> Any:
    raw = str(text or "")
    if not raw.strip() or raw.lstrip().startswith("```"):
        raise ProtocolError("provider content must be unfenced JSON")
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object)
    try:
        value, end = decoder.raw_decode(raw.lstrip())
    except json.JSONDecodeError as error:
        raise ProtocolError(
            "provider content must be strict JSON") from error
    consumed = len(raw) - len(raw.lstrip()) + end
    if raw[consumed:].strip():
        raise ProtocolError("trailing_non_json_content")
    return value


def _environment(name: str, aliases: Sequence[str] = ()) -> str:
    return next((os.environ[key] for key in (name, *aliases) if key in os.environ), "")


@dataclass(frozen=True)
class ProviderRoute:
    base_url: str
    model: str
    api_key: str
    provider: str = "openai_compatible"
    api_path: str = "/chat/completions"
    api_method: str = "POST"
    role: str = "primary"

    @property
    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        path = "/" + self.api_path.strip("/")
        return base if base.endswith(path) else base + path

    @property
    def key(self) -> tuple[str, str]:
        return self.endpoint, self.model

    def validate(self) -> None:
        if not self.base_url.startswith("https://"):
            raise ValueError("LLM base URL must use HTTPS")
        if not self.model or not self.api_key:
            raise ValueError("LLM model/endpoint ID and API key are required")
        if self.api_method.upper() != "POST":
            raise ValueError("the audited chat transport supports POST only")


@dataclass(frozen=True)
class ProviderSettings:
    routes: tuple[ProviderRoute, ...] = ()
    attempts: int = 3
    connect_timeout_s: float = 15.0
    read_timeout_s: float = 150.0
    retry_backoff_s: float = 4.0
    rate_limit_backoff_s: float = 30.0
    min_request_interval_s: float = 2.0
    temperature: float = 0.25
    max_tokens: int = 4096
    thinking_type: str = ""
    reasoning_effort: str = ""
    do_sample: bool | None = None
    retry_empty_content: bool = False

    @classmethod
    def from_environment(cls, **overrides: Any) -> "ProviderSettings":
        route = ProviderRoute(
            base_url=str(overrides.get("base_url") or _environment(
                "HYPOTHESIS_LLM_API_BASE", ("API_BASE_URL", "OPENAI_BASE_URL")
            )).strip(),
            model=str(overrides.get("model") or _environment(
                "HYPOTHESIS_LLM_MODEL", ("MODEL",)
            )).strip(),
            api_key=str(overrides.get("api_key") or _environment(
                "HYPOTHESIS_LLM_API_KEY", ("API_KEY", "OPENAI_API_KEY")
            )).strip(),
            provider=_environment("HYPOTHESIS_LLM_PROVIDER") or "openai_compatible",
            api_path=_environment("HYPOTHESIS_LLM_API_PATH", ("API_PATH",)) or "/chat/completions",
            api_method=(_environment("HYPOTHESIS_LLM_API_METHOD", ("API_METHOD",)) or "POST").upper(),
        )
        if not route.base_url and not route.model and not route.api_key:
            return cls()
        route.validate()
        fields = {
            name: overrides[name]
            for name in cls.__dataclass_fields__
            if name != "routes" and name in overrides
        }
        return cls(routes=(route,), **fields)

    @classmethod
    def from_file(cls, path: str | Path) -> "ProviderSettings":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        required = {"api_base_url", "api_path", "api_method", "model", "api_key"}
        if not isinstance(values, dict) or required - set(values):
            raise ValueError("LLM config is missing required provider fields")
        route = ProviderRoute(
            base_url=str(values["api_base_url"]).strip(),
            model=str(values["model"]).strip(),
            api_key=str(values["api_key"]).strip(),
            provider=str(values.get("provider") or "openai_compatible"),
            api_path=str(values["api_path"]).strip(),
            api_method=str(values["api_method"]).upper().strip(),
        )
        route.validate()
        thinking_type = str(values.get("thinking_type") or "").strip()
        reasoning_effort = str(values.get("reasoning_effort") or "").strip()
        if thinking_type not in {"", "enabled", "disabled"}:
            raise ValueError("thinking_type must be enabled, disabled or empty")
        if reasoning_effort not in {"", "max", "xhigh", "high", "medium", "low", "minimal", "none"}:
            raise ValueError("unsupported reasoning_effort")
        return cls(
            routes=(route,), attempts=max(1, int(values.get("attempts", 3))),
            connect_timeout_s=max(1.0, float(values.get("connect_timeout_s", 15.0))),
            read_timeout_s=max(5.0, float(values.get("read_timeout_s", 150.0))),
            retry_backoff_s=max(0.0, float(values.get("retry_backoff_s", 4.0))),
            rate_limit_backoff_s=max(0.0, float(values.get("rate_limit_backoff_s", 30.0))),
            min_request_interval_s=max(0.0, float(values.get("min_request_interval_s", 2.0))),
            temperature=float(values.get("temperature", 0.25)),
            max_tokens=max(512, int(values.get("max_tokens", 4096))),
            thinking_type=thinking_type,
            reasoning_effort=reasoning_effort,
            do_sample=(
                bool(values["do_sample"]) if "do_sample" in values else None
            ),
        )


@dataclass(frozen=True)
class ProposalContext:
    round_id: int
    island: str
    parent_hash: str
    n_features: int
    max_candidates: int
    incumbent_expression: str = ""
    existing_supports: tuple[tuple[str, ...], ...] = ()
    gap_directed: bool = False
    # Zero keeps the historical closed-basis edit protocol.  Expanded
    # discovery callers set this to a small frozen quota (normally one).
    new_skeleton_quota: int = 0


@dataclass(frozen=True)
class ProposalCandidate:
    candidate_id: str
    island: str
    equation: str
    action: str
    rationale: str
    parent_hash: str
    expected_effect: Mapping[str, Any] = field(default_factory=dict)
    library_refs: tuple[str, ...] = ()
    lineage_id: str = ""
    prompt_hash: str = ""
    response_hash: str = ""
    proposal_index: int = 0
    generation_stream: str = ""
    generation_slot: int = 0
    generation_context_hash: str = ""
    local_gate: str = ""
    local_correction: str = ""


@dataclass(frozen=True)
class ProposalBatch:
    candidates: tuple[ProposalCandidate, ...]
    protocol_valid: bool
    reason: str
    prompt_hash: str = ""
    response_hash: str = ""
    telemetry: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class _ValidatedResponse:
    candidates: tuple[ProposalCandidate, ...]
    rejections: tuple[Mapping[str, Any], ...]
    normalizations: tuple[Mapping[str, Any], ...]
    prompt_hash: str
    response_hash: str
    telemetry: Mapping[str, Any]


class ProposalRuntime:
    """Strict proposal protocol with explicit provider failure semantics."""

    def __init__(
        self, equation_runtime: EquationRuntime, n_features: int,
        settings: ProviderSettings | None, candidates_per_island: int,
        *, skill_reliability: Mapping[str, Mapping[str, float]] | None = None,
        skill_policy_identity: str = "",
    ) -> None:
        self.equation_runtime = equation_runtime
        self.registry = equation_runtime.registry
        self.variable_metadata = dict(equation_runtime.variable_metadata)
        self.n_features = int(n_features)
        self.settings = settings
        self.candidates_per_island = max(1, int(candidates_per_island))
        self.skill_reliability = {
            str(key): dict(value)
            for key, value in (skill_reliability or {}).items()}
        self.skill_policy_identity = str(skill_policy_identity)
        self.call_count = 0
        self.attempt_count = 0
        self._errors: list[str] = []
        self._telemetry: list[dict[str, Any]] = []
        self._disabled: set[tuple[str, str]] = set()
        self._last_request = 0.0
        self._lock = threading.RLock()
        names = self.variable_metadata.get("feature_names")
        units = self.variable_metadata.get("feature_units")
        if ((names is not None and (not isinstance(names, (list, tuple))
                                    or len(names) != self.n_features))
                or (units is not None and (not isinstance(units, (list, tuple))
                                           or len(units) != self.n_features))):
            raise ValueError("registered variable semantics do not match feature dimension")

    @property
    def enabled(self) -> bool:
        return bool(self.settings and self.settings.routes)

    @property
    def errors(self) -> tuple[str, ...]:
        return tuple(self._errors)

    @property
    def telemetry(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._telemetry]

    @property
    def disabled_routes(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._disabled))

    def reset(self) -> None:
        with self._lock:
            self.call_count = 0
            self.attempt_count = 0
            self._errors.clear()
            self._telemetry.clear()
            self._disabled.clear()
            self._last_request = 0.0

    def _messages(self, payload: Mapping[str, Any], system: str) -> tuple[list[dict[str, str]], str]:
        content = json.dumps(json_safe(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(content.encode()).hexdigest()
        return [{"role": "system", "content": system}, {"role": "user", "content": content}], digest

    def _wait_for_rate_limit(self) -> None:
        assert self.settings is not None
        with self._lock:
            wait = self.settings.min_request_interval_s - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def _post(self, route: ProviderRoute, messages: Sequence[Mapping[str, str]]) -> tuple[str, dict[str, Any]]:
        assert self.settings is not None
        route.validate()
        self._wait_for_rate_limit()
        started = time.monotonic()
        request_body: dict[str, Any] = {
            "model": route.model, "messages": list(messages),
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens, "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.settings.thinking_type:
            request_body["thinking"] = {"type": self.settings.thinking_type}
        if self.settings.reasoning_effort:
            request_body["reasoning_effort"] = self.settings.reasoning_effort
        if self.settings.do_sample is not None:
            request_body["do_sample"] = self.settings.do_sample
        remaining = before_provider_transport()
        timeout = (self.settings.connect_timeout_s, self.settings.read_timeout_s)
        if remaining is not None:
            timeout = tuple(min(value, remaining) for value in timeout)
        response = requests.post(
            route.endpoint,
            headers={"Authorization": f"Bearer {route.api_key}", "Content-Type": "application/json"},
            json=request_body,
            timeout=timeout,
        )
        telemetry = {
            "actual_provider": route.provider, "actual_model": route.model,
            "provider_role": route.role, "provider_url": route.endpoint,
            "provider_api_method": route.api_method,
            "provider_http_status": response.status_code,
            "provider_elapsed_s": time.monotonic() - started,
        }
        if response.status_code >= 400:
            telemetry["provider_error_body_excerpt"] = str(response.text or "")[:500]
            raise RuntimeError(json.dumps(telemetry, sort_keys=True))
        body = response.json()
        # Missing/malformed usage is unknown, not free computation. Keep only
        # whitelisted counters; never copy arbitrary provider metadata/secrets.
        usage = body.get("usage") if isinstance(body, dict) else None
        usage_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        valid_usage = isinstance(usage, dict) and all(
            type(usage.get(key)) is int and usage[key] >= 0 for key in usage_fields)
        if valid_usage and usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
            valid_usage = False
        telemetry.update({f"provider_{key}": usage[key] if valid_usage else None
                          for key in usage_fields})
        telemetry["provider_usage_reported"] = valid_usage
        telemetry["provider_usage_status"] = (
            "reported" if valid_usage else "missing" if usage is None else "invalid")
        choices = body.get("choices") if isinstance(body, dict) else None
        first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = first.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        reason = first.get("finish_reason")
        telemetry["provider_finish_reason"] = reason if reason in {"stop", "length", "tool_calls", "content_filter", "function_call"} else "unknown"
        telemetry["provider_content_chars"] = len(content) if isinstance(content,str) else 0
        thinking = message.get("reasoning_content") if isinstance(message,dict) else None
        telemetry["provider_reasoning_chars"] = len(thinking) if isinstance(thinking,str) else 0
        if not isinstance(content, str) or not content.strip():
            error = ProtocolError("provider_content_missing")
            error.provider_telemetry = telemetry
            raise error
        return content, telemetry

    def _request(self, messages: Sequence[Mapping[str, str]], prompt_hash: str) -> tuple[str, dict[str, Any]]:
        if not self.enabled or self.settings is None:
            raise RuntimeError("ProposalRuntime has no configured provider route")
        route = self.settings.routes[0]
        if route.key in self._disabled:
            raise RuntimeError("LLM provider route was disabled after an authentication failure")
        outcomes: list[dict[str, Any]] = []
        for attempt in range(1, self.settings.attempts + 1):
            self.attempt_count += 1
            try:
                content, telemetry = self._post(route, messages)
                outcomes.append({**telemetry, "provider_attempt_index": attempt})
                aggregate = {
                    "prompt_hash": prompt_hash,
                    "provider_retry_attempt_count": len(outcomes),
                    "provider_outcomes": outcomes,
                    "provider_final_outcome": dict(outcomes[-1]),
                    "provider_all_attempts_preserved": True,
                }
                self._telemetry.append(aggregate)
                return content, aggregate
            except Exception as error:
                outcome = {**getattr(error, "provider_telemetry", {}),
                           "provider_attempt_index": attempt, "provider_error": repr(error)}
                outcomes.append(outcome)
                if isinstance(error, ProtocolError) and str(error) == "provider_content_missing":
                    # Legacy fail-fast remains the default. A new protocol may
                    # opt into a bounded retry for an untruncated empty answer;
                    # length/filter/tool termination cannot be repaired this way.
                    if (not self.settings.retry_empty_content
                            or outcome.get("provider_finish_reason") in {"length", "content_filter", "tool_calls", "function_call"}
                            or outcome.get("provider_http_status") != 200):
                        break
                if "401" in str(error) or "402" in str(error) or "403" in str(error):
                    self._disabled.add(route.key)
                    break
                if attempt < self.settings.attempts:
                    delay = (
                        self.settings.rate_limit_backoff_s
                        if "429" in str(error)
                        else self.settings.retry_backoff_s * (2 ** (attempt - 1))
                    )
                    time.sleep(delay)
        self._errors.append(outcomes[-1]["provider_error"])
        self._telemetry.append({
            "prompt_hash": prompt_hash,
            "provider_retry_attempt_count": len(outcomes),
            "provider_outcomes": outcomes,
            "provider_final_outcome": dict(outcomes[-1]),
            "provider_all_attempts_preserved": True,
        })
        last_error = outcomes[-1]["provider_error"]
        code = "unknown"
        if "Timeout" in last_error:
            code = "timeout"
        elif "ConnectionError" in last_error:
            code = "connection-error"
        else:
            match = re.search(r'"provider_http_status":\s*(\d+)', last_error)
            if match:
                code = f"http-{match.group(1)}"
            elif "provider_content_missing" in last_error:
                code = "provider-content-missing"
        raise ProviderInfrastructureError(
            f"provider-infrastructure-failure:{code}:"
            f"attempts={len(outcomes)}")

    def complete_json(
        self, *, system_message: str, payload: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        self.call_count += 1
        messages, prompt_hash = self._messages(payload, system_message)
        content, telemetry = self._request(messages, prompt_hash)
        repairs = []
        for repair_index in range(
                PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS + 1):
            try:
                parsed = strict_json_loads(content)
                if not isinstance(parsed, dict):
                    raise ProtocolError("root_must_be_object")
                public = (
                    telemetry if not repairs else {
                        "content_format_repair_attempted": True,
                        "content_format_repair_count": len(repairs),
                        "provider_requests": [
                            dict(telemetry), *(dict(row) for row in repairs)],
                    })
                return parsed, public
            except ProtocolError as error:
                if repair_index == PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS:
                    raise
                repair_payload = {
                    **dict(payload),
                    "content_format_repair": {
                        "kind": "format-only",
                        "repair_index": repair_index + 1,
                        "maximum_repairs":
                            PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS,
                        "previous_error": str(error),
                        "new_scientific_evidence_available": False,
                        "instruction": (
                            "Return the same answer as one complete unfenced "
                            "JSON object. Do not add, remove, reinterpret or "
                            "replace any scientific evidence."),
                    },
                }
                messages, repair_hash = self._messages(
                    repair_payload, system_message)
                content, repaired = self._request(messages, repair_hash)
                repairs.append(repaired)

    def _bind_dispatch_jobs(self, available, total_jobs, supplied_jobs):
        bound = {name: 1 for name in available}
        exact = (
            all(type(supplied_jobs[name]) is int and supplied_jobs[name] >= 1
                for name in available)
            and sum(supplied_jobs.values()) == total_jobs)
        if exact:
            bound = dict(supplied_jobs)
        else:
            extras = total_jobs - len(available)
            if extras < 0:
                return None, None, False
            order = sorted(available, key=lambda name: (
                -supplied_jobs[name] if type(supplied_jobs[name]) is int
                else 0, available.index(name)))
            for index in range(extras):
                bound[order[index % len(order)]] += 1
        bayesian = None
        if self.skill_reliability and total_jobs > len(available):
            bayesian = allocate_bayesian_skill_jobs(
                available, total_jobs, self.skill_reliability,
                llm_requested_jobs={
                    name: (supplied_jobs[name]
                           if type(supplied_jobs[name]) is int else 1)
                    for name in available})
            bound = dict(bayesian["allocated_jobs"])
        return bound, bayesian, exact

    def _compile_forced_coverage_calls(
        self,
        calls: Any, available: tuple[str, ...], total_jobs: int,
    ) -> tuple[list[dict[str, Any]] | None, Mapping[str, Any] | None]:
        if (not isinstance(calls, (list, tuple))
                or not all(isinstance(row, Mapping) for row in calls)):
            return None, None
        by_engine, discarded = {}, []
        for index, row in enumerate(calls):
            value, name = dict(row), str(row.get("engine", ""))
            if name not in available:
                discarded.append({"index": index, "engine": name,
                    "reason": "unregistered-engine"})
            elif name in by_engine:
                discarded.append({"index": index, "engine": name,
                    "reason": "duplicate-engine-call"})
            else:
                by_engine[name] = value
        if not by_engine:
            return None, None
        skills = {skill.name: skill for skill in REGISTERED_ENGINE_SKILLS}
        compiled_rows, synthesized, supplied_jobs = [], [], {}
        structured_fields, operation_projections = [], []
        for name in available:
            row = by_engine.get(name)
            if row is None:
                skill = skills[name]
                row = {"engine": name,
                    "objective": (
                        "Execute the registered skill under its inductive "
                        f"bias: {skill.inductive_bias}."),
                    "expected_evidence": (
                        "Validated expressions, predictive scores, complexity, "
                        "lineage, and registered engine diagnostics."),
                    "requested_operations": []}
                synthesized.append(name)
            else:
                row = dict(row)
                for field in ("objective", "expected_evidence"):
                    value, count = ProposalRuntime._compile_scalar_statement(
                        row.get(field))
                    row[field] = value
                    if count:
                        structured_fields.append({
                            "engine": name, "field": field})
            operations, operation_projection = self._compile_skill_operations(
                name, row.get("requested_operations"))
            row["requested_operations"] = operations
            if operation_projection is not None:
                operation_projections.append(operation_projection)
            supplied_jobs[name] = row.get("jobs")
            compiled_rows.append({**row, "engine": name})
        bound_jobs, bayesian, exact = self._bind_dispatch_jobs(
            available, total_jobs, supplied_jobs)
        if bound_jobs is None:
            return None, None
        compiled = [
            {**row, "jobs": bound_jobs[row["engine"]]}
            for row in compiled_rows]
        if (not synthesized and not discarded
                and not structured_fields and not operation_projections
                and exact and bayesian is None):
            return compiled, None
        projection = {"engines": list(available),
            "bound_jobs": bound_jobs,
            "supplied_jobs": supplied_jobs,
            "synthesized_required_calls": synthesized,
            "discarded_calls": discarded,
            "structured_engine_text_fields": structured_fields,
            "skill_operation_projections": operation_projections,
            "bayesian_skill_allocation": bayesian,
            "skill_policy_identity": self.skill_policy_identity,
            "reason": (
                "one-job-per-registered-skill-is-the-only-feasible-"
                "full-coverage-allocation")}
        return compiled, projection

    @staticmethod
    def _compile_skill_operations(name: str, supplied: Any):
        skill = next(skill for skill in REGISTERED_ENGINE_SKILLS
                     if skill.name == name)
        raw = list(supplied) if isinstance(supplied, (list, tuple)) else []
        retained, discarded = [], []
        for value in raw:
            operation = str(value)
            if operation in skill.capabilities and operation not in retained:
                retained.append(operation)
            else:
                discarded.append(operation)
        fallback = not retained
        if fallback:
            retained = list(skill.capabilities)
        if not discarded and not fallback and tuple(retained) == tuple(raw):
            return retained, None
        return retained, {
            "engine": name, "supplied": [str(value) for value in raw],
            "retained": retained, "discarded": discarded,
            "fallback_to_registered_capabilities": fallback,
            "reason": "engine-capability-set-is-code-owned"}

    @staticmethod
    def _compile_statement_collection(
        value: Any, *, allow_empty: bool,
    ) -> tuple[Any, int]:
        if isinstance(value, str) or value is None:
            return value, 0
        if isinstance(value, Mapping):
            if not value:
                return value, 0
            return json.dumps(dict(value), sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, allow_nan=False), 1
        if not isinstance(value, (list, tuple)):
            return value, 0
        compiled, structured = [], 0
        for item in value:
            if isinstance(item, str):
                compiled.append(item)
            elif isinstance(item, Mapping) and item:
                compiled.append(json.dumps(
                    dict(item), sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False))
                structured += 1
            else:
                compiled.append(item)
        if not compiled and allow_empty:
            return [], structured
        return compiled, structured

    @staticmethod
    def _compile_scalar_statement(value: Any) -> tuple[Any, int]:
        if isinstance(value, str):
            return value, 0
        if isinstance(value, Mapping) and value:
            return json.dumps(dict(value), sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, allow_nan=False), 1
        if isinstance(value, (list, tuple)) and value:
            return json.dumps(list(value), sort_keys=True, separators=(",", ":"),
                              ensure_ascii=False, allow_nan=False), 1
        return value, 0

    def _normalize_research_plan(
        self,
        raw_plan: Mapping[str, Any], available: tuple[str, ...], total_jobs: int,
    ) -> tuple[ResearchPlan, Mapping[str, Any] | None]:
        candidate, projection = dict(raw_plan), {}
        supplied_protocol = str(candidate.get("protocol_id", ""))
        candidate["protocol_id"] = RESEARCH_PLAN_PROTOCOL
        if supplied_protocol != RESEARCH_PLAN_PROTOCOL:
            projection["protocol_identity_projection"] = {
                "supplied": supplied_protocol,
                "bound": RESEARCH_PLAN_PROTOCOL,
                "reason": "protocol-identity-is-code-owned",
            }
        structured = {}
        for field in ("mechanisms", "comparison_questions", "stop_conditions"):
            value, count = ProposalRuntime._compile_statement_collection(
                candidate.get(field), allow_empty=False)
            candidate[field] = value
            if count:
                structured[field] = count
        goal, goal_count = ProposalRuntime._compile_scalar_statement(
            candidate.get("synthesis_goal"))
        candidate["synthesis_goal"] = goal
        if goal_count:
            structured["synthesis_goal"] = goal_count
        if structured:
            projection["structured_plan_statement_projection"] = {
                "canonical_json_statement_counts": structured,
                "reason": "typed-scientific-objects-preserved-as-canonical-json"}
        if len(available) == 1:
            calls = candidate.get("engine_calls")
            original = (dict(calls[0]) if isinstance(calls, (list, tuple))
                        and calls and isinstance(calls[0], Mapping) else {})
            skill = next(skill for skill in REGISTERED_ENGINE_SKILLS
                         if skill.name == available[0])
            operations, operation_projection = self._compile_skill_operations(
                skill.name, original.get("requested_operations"))
            candidate["engine_calls"] = [{
                "engine": skill.name, "jobs": total_jobs,
                "objective": (
                    f"Execute the registered {skill.name} skill under its "
                    f"inductive bias: {skill.inductive_bias}."),
                "expected_evidence": (
                    "Validated expressions, predictive scores, complexity, "
                    "lineage, and registered engine diagnostics."),
                "requested_operations": operations}]
            singleton_dispatch_projection = {
                "applied": True, "engine": available[0],
                "jobs": total_jobs,
                "original_engine": str(original.get("engine", "")),
                "original_jobs": original.get("jobs"),
                "scientist_objective": str(original.get("objective", "")),
                "scientist_expected_evidence": str(
                    original.get("expected_evidence", "")),
                "reason": (
                    "singleton-skill-dispatch-and-executable-contract-"
                    "are-code-owned-not-policy-decision-variables")}
            projection.update(singleton_dispatch_projection)
            if operation_projection is not None:
                projection["skill_operation_projection"] = (
                    operation_projection)
        elif total_jobs >= len(available):
            compiled, coverage_projection = (
                self._compile_forced_coverage_calls(
                    candidate.get("engine_calls"), available, total_jobs))
            if compiled is not None:
                candidate["engine_calls"] = compiled
            if coverage_projection is not None:
                projection["forced_coverage_dispatch_projection"] = (
                    coverage_projection)
        return (plan_from_json(candidate, available, total_jobs),
                projection or None)

    @staticmethod
    def _plan_telemetry(telemetry, projection, **extra):
        result = {**dict(telemetry), **extra}
        if projection is not None:
            result["plan_contract_projection"] = projection
            result["singleton_dispatch_projection"] = projection
        return result

    def plan_research(
        self, *, task_context: Mapping[str, Any],
        available_engines: Sequence[str], total_jobs: int,
    ) -> tuple[ResearchPlan, Mapping[str, Any]]:
        available = tuple(dict.fromkeys(str(value) for value in available_engines))
        require_controls = bool(
            task_context.get("require_explicit_skill_controls", False))
        skills = [skill.to_dict() for skill in REGISTERED_ENGINE_SKILLS
                  if skill.name in available]
        payload = {"protocol_id": RESEARCH_PLAN_PROTOCOL,
            "task_context": dict(task_context), "available_skills": skills,
            "total_engine_jobs": total_jobs,
            "authority": {
                "may_choose_engine_jobs": total_jobs > len(available),
                "may_access_pool_responses": False,
                "may_access_heldout": False,
                "may_modify_bayesian_target": False,
            }}
        if len(available) == 1:
            payload["fixed_singleton_dispatch"] = {
                "engine": available[0], "jobs": total_jobs}
        elif total_jobs == len(available):
            payload["fixed_full_coverage_dispatch"] = {
                "engines": list(available), "jobs_per_engine": 1}
        elif total_jobs > len(available):
            payload["minimum_skill_coverage"] = {
                "engines": list(available), "minimum_jobs_per_engine": 1,
                "total_jobs": total_jobs}
        system = (
            "Act as a scientific research planner. Return one unfenced JSON object. "
            f"Use protocol_id='{RESEARCH_PLAN_PROTOCOL}'. Provide mechanisms, engine_calls, "
            "comparison_questions, synthesis_goal and stop_conditions. Each engine call "
            "needs engine, jobs, objective, expected_evidence and requested_operations. "
            "requested_operations must be selected only from that skill's capabilities; "
            "use an empty list only when all registered capabilities are required. Allocate exactly the "
            "registered total_engine_jobs across available_skills. Choose tools based on "
            "their inductive bias; do not propose equations or request hidden responses. "
            "Objectives and expected evidence must use only declared capabilities and must "
            "not request any forbidden_requests. If fixed_singleton_dispatch is present, "
            "return exactly one engine call using that engine and jobs; objective and "
            "expected_evidence remain scientific planning fields.")

        raw, telemetry = self.complete_json(system_message=system, payload=payload)
        try:
            plan, projection = self._normalize_research_plan(
                raw, available, total_jobs)
            if require_controls and any(
                    not call.requested_operations
                    for call in plan.engine_calls):
                raise ValueError(
                    "scientist plan omits required explicit skill controls")
            return plan, self._plan_telemetry(telemetry, projection)
        except ValueError as error:
            repaired, second = self.complete_json(
                system_message=system, payload={**payload, "protocol_repair": {
                    "previous_error": str(error),
                    "instruction": (
                        "Return a complete replacement plan using only capabilities "
                        "declared by the selected engine skills. Respect "
                        "fixed_singleton_dispatch exactly when present. Every "
                        "engine call must select at least one requested_operations "
                        "entry when explicit controls are required.")}})
            try:
                plan, projection = self._normalize_research_plan(
                    repaired, available, total_jobs)
                if require_controls and any(
                        not call.requested_operations
                        for call in plan.engine_calls):
                    raise ValueError(
                        "scientist plan omits required explicit skill controls")
            except ValueError as repaired_error:
                reason = self._scientist_plan_error_code(repaired_error)
                raise ScientistPlanProtocolError(
                    "scientist-plan-invalid-after-one-provider-repair:"
                    + reason
                ) from repaired_error
            return plan, self._plan_telemetry(
                {}, projection, protocol_repair_attempted=True,
                provider_requests=[dict(telemetry), dict(second)])

    @staticmethod
    def _scientist_plan_error_code(error: ValueError) -> str:
        message = str(error)
        if message.startswith("scientist plan requests unsupported "):
            return "unsupported-engine-capability"
        return {
            "scientist research plan violates registered contract":
                "incomplete-or-inconsistent-plan",
            "invalid scientist engine call": "invalid-engine-call",
            "scientist text array items must be strings":
                "non-string-scientist-text",
            "scientist text collection must be a string or array":
                "invalid-scientist-text-container",
            "scientist text collection contains empty values":
                "empty-scientist-text",
            "scientist plan omits required explicit skill controls":
                "missing-explicit-skill-controls",
        }.get(message, "invalid-typed-plan")

    @staticmethod
    def _normalize_scientist_review(
        raw_review: Mapping[str, Any],
        *, require_typed_synthesis: bool = False,
        allowed_lineages: Sequence[str] = (),
        fallback_directives: Sequence[Mapping[str, Any]] = (),
        allowed_operations: Sequence[str] = SYNTHESIS_OPERATIONS[:3],
    ) -> tuple[ScientistReview, Mapping[str, Any] | None]:
        candidate, projection = dict(raw_review), {}
        supplied_protocol = str(candidate.get("protocol_id", ""))
        candidate["protocol_id"] = ENGINE_REVIEW_PROTOCOL
        if supplied_protocol != ENGINE_REVIEW_PROTOCOL:
            projection["protocol_identity_projection"] = {
                "supplied": supplied_protocol, "bound": ENGINE_REVIEW_PROTOCOL,
                "reason": "protocol-identity-is-code-owned"}
        fields = {
            "supported_mechanisms": True,
            "contradicted_mechanisms": True,
            "cross_engine_conflicts": True,
            "synthesis_instructions": False}
        supplied_instructions = candidate.get("synthesis_instructions")
        if (supplied_instructions is None
                or supplied_instructions == ""
                or supplied_instructions == []):
            candidate["synthesis_instructions"] = [
                ("Compile only the code-owned lineage-bound synthesis "
                 "directives from validated engine evidence.")
                if require_typed_synthesis else
                "Retain and compare only validated engine evidence."]
            projection["required_instruction_projection"] = {
                "supplied": supplied_instructions,
                "reason": (
                    "review-instruction-text-is-audit-only-and-does-not-"
                    "control-code-owned-synthesis")}
        structured = {}
        for field, allow_empty in fields.items():
            value, count = ProposalRuntime._compile_statement_collection(
                candidate.get(field), allow_empty=allow_empty)
            candidate[field] = value
            if count:
                structured[field] = count
        if structured:
            projection["structured_statement_projection"] = {
                "canonical_json_statement_counts": structured,
                "reason": "typed-evidence-objects-preserved-as-canonical-json"}
        supplied_stop = candidate.get("stop", False)
        if type(supplied_stop) is bool:
            candidate["stop"] = supplied_stop
        elif isinstance(supplied_stop, str) and supplied_stop.lower() in {
                "true", "false"}:
            candidate["stop"] = supplied_stop.lower() == "true"
            projection["stop_boolean_projection"] = {
                "supplied": supplied_stop, "bound": candidate["stop"],
                "reason": "stop-decision-must-be-a-typed-boolean"}
        else:
            raise ValueError("scientist stop decision must be boolean")
        supplied_reason = str(candidate.get("stop_reason") or "").strip()
        if not supplied_reason:
            candidate["stop_reason"] = (
                "provider requested stop under the registered evidence review"
                if candidate["stop"] else
                "continue the registered cycle after evidence review")
            projection["stop_reason_projection"] = {
                "supplied": supplied_reason,
                "bound": candidate["stop_reason"],
                "reason": (
                    "stop-reason-is-audit-text-and-cannot-change-the-"
                    "provider-stop-boolean")}
        if require_typed_synthesis:
            compiled, directive_projection = (
                ProposalRuntime._compile_review_directives(
                    candidate.get("synthesis_directives"),
                    allowed_lineages, fallback_directives,
                    allowed_operations=allowed_operations))
            candidate["synthesis_directives"] = compiled
            if directive_projection is not None:
                projection["synthesis_directive_projection"] = (
                    directive_projection)
        review = review_from_json(candidate)
        if (require_typed_synthesis and not review.synthesis_directives
                and not review.stop):
            raise ValueError("scientist review omits typed synthesis directives")
        return review, projection or None

    @staticmethod
    def _compile_review_directives(
        raw_directives: Any, allowed_lineages: Sequence[str],
        fallback_directives: Sequence[Mapping[str, Any]],
        *, allowed_operations: Sequence[str] = SYNTHESIS_OPERATIONS[:3],
    ):
        supplied = (list(raw_directives)
                    if isinstance(raw_directives, (list, tuple)) else [])
        allowed = {str(value) for value in allowed_lineages if str(value)}
        compiled, discarded = [], []
        for index, row in enumerate(supplied):
            if not isinstance(row, Mapping):
                discarded.append({"index": index, "reason": "not-object"})
                continue
            operation = str(row.get("operation", ""))
            lineages = tuple(dict.fromkeys(
                str(value) for value in row.get("lineage_ids", ())
                if str(value)))
            rationale = str(row.get("rationale", "")).strip()
            formula_ast = row.get("formula_ast")
            reason = (
                "unsupported-operation"
                if operation not in allowed_operations else
                "fewer-than-two-lineages" if len(lineages) < 2 else
                "unknown-lineage" if set(lineages) - allowed else
                "missing-rationale" if not rationale else
                "missing-formula-ast" if operation == "COMPOSE_FORMULA_AST"
                and not isinstance(formula_ast, Mapping) else "")
            if reason:
                discarded.append({
                    "index": index, "operation": operation,
                    "lineage_ids": list(lineages), "reason": reason})
            else:
                compiled.append({
                    "operation": operation, "lineage_ids": list(lineages),
                    "rationale": rationale,
                    **({"formula_ast": formula_ast}
                       if operation == "COMPOSE_FORMULA_AST" else {})})
        fallback_applied = not compiled and bool(fallback_directives)
        if fallback_applied:
            compiled = [dict(row) for row in fallback_directives]
        projection = None
        if discarded or fallback_applied:
            projection = {
                "supplied_count": len(supplied),
                "retained_count": len(compiled),
                "discarded": discarded,
                "fallback_applied": fallback_applied,
                "reason": "typed-synthesis-contract-is-code-owned"}
        return compiled, projection

    @staticmethod
    def _fallback_synthesis_directives(
        engine_evidence: Sequence[Mapping[str, Any]],
        *, allow_interactions: bool = False,
    ) -> list[dict[str, Any]]:
        rows = [dict(row) for row in engine_evidence
                if str(row.get("lineage_id") or "")
                and str(row.get("expression") or "")]
        rows.sort(key=lambda row: (
            float(row.get("selection_score", float("inf"))),
            float(row.get("complexity", float("inf"))),
            str(row.get("lineage_id"))))
        pair = None
        for left_index, left in enumerate(rows):
            for right in rows[left_index + 1:]:
                if (left["expression"] != right["expression"]
                        and left.get("engine") != right.get("engine")):
                    pair = (left, right); break
            if pair:
                break
        if pair is None:
            for left_index, left in enumerate(rows):
                for right in rows[left_index + 1:]:
                    if left["expression"] != right["expression"]:
                        pair = (left, right); break
                if pair:
                    break
        if pair is None and allow_interactions and len(rows) >= 2:
            pair = rows[0], rows[1]
        if pair is None:
            return []
        lineage_ids = [str(row["lineage_id"]) for row in pair]
        return [{
            "operation": operation, "lineage_ids": lineage_ids,
            "rationale": (
                "Code-owned fallback over the two highest-ranked distinct "
                "validated engine lineages because the provider supplied no "
                "executable typed directive.")}
            for operation in (("UNION_SUPPORTS", "INTERSECTION_SUPPORTS",
                               "INTERACT_SUPPORTS") if allow_interactions else
                              ("UNION_SUPPORTS", "INTERSECTION_SUPPORTS"))]

    @staticmethod
    def _scientist_review_error_code(error: ValueError) -> str:
        return {
            "invalid scientist evidence review": "incomplete-review",
            "scientist text array items must be strings":
                "invalid-evidence-statement",
            "scientist text collection must be a string or array":
                "invalid-evidence-container",
            "scientist text collection contains empty values":
                "empty-required-review-field",
            "scientist stop decision must be boolean":
                "invalid-stop-decision",
            "scientist review omits typed synthesis directives":
                "missing-typed-synthesis",
            "scientist synthesis references unknown evidence":
                "unknown-synthesis-lineage",
            "invalid scientist synthesis directive":
                "invalid-synthesis-directive",
        }.get(str(error), "invalid-typed-review")

    @staticmethod
    def _review_telemetry(
        first: Mapping[str, Any], projection: Mapping[str, Any] | None,
        requested: bool, available: bool,
        repairs: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        result = (
            dict(first) if not repairs else {
                "protocol_repair_attempted": True,
                "format_only_repair_count": len(repairs),
                "provider_requests": [
                    dict(first), *(dict(row) for row in repairs)]})
        result["typed_synthesis_availability"] = {
            "requested": requested, "available": available,
            "distinct_parent_lineages_required": 2}
        if projection is not None:
            result["review_contract_projection"] = projection
        return result

    def _review_evidence_contract(self, engine_evidence, allow_interactions,
                                  expanded_formula_synthesis, require_typed_synthesis):
        if expanded_formula_synthesis:
            witnessed = []
            for row in engine_evidence:
                try:
                    terms = witness_formula_terms(
                        str(row["expression"]), self.n_features)
                except (KeyError, SyntaxError, ValueError):
                    continue
                witnessed.append({**dict(row), "expanded_witness_terms": list(terms)})
            engine_evidence = witnessed
        lineages = tuple(str(row.get("lineage_id") or "")
                         for row in engine_evidence
                         if str(row.get("lineage_id") or ""))
        fallback_directives = ([] if expanded_formula_synthesis else
            self._fallback_synthesis_directives(
                engine_evidence, allow_interactions=allow_interactions))
        allowed_operations = (SYNTHESIS_OPERATIONS if expanded_formula_synthesis
                              else SYNTHESIS_OPERATIONS[:4] if allow_interactions
                              else SYNTHESIS_OPERATIONS[:3])
        typed_synthesis_available = (len(set(lineages)) >= 2
            if expanded_formula_synthesis else bool(fallback_directives))
        typed_synthesis_required = bool(
            require_typed_synthesis and typed_synthesis_available)
        return (engine_evidence, lineages, fallback_directives, allowed_operations,
                typed_synthesis_available, typed_synthesis_required)

    def _typed_synthesis_contract(self, typed_synthesis_required, allowed_operations,
                                  lineages, expanded_formula_synthesis,
                                  typed_synthesis_available, allow_interactions):
        return {
            "required": typed_synthesis_required,
            "allowed_operations": list(allowed_operations),
            "allowed_lineage_ids": list(lineages),
            "minimum_parent_lineages": 2,
            "instruction": (
                ("Return synthesis_directives as JSON objects with operation, "
                 "lineage_ids and rationale. Reference only supplied lineage IDs. "
                 "Do not emit equations or coefficients. "
                 + ("For COMPOSE_FORMULA_AST include formula_ast, a JSON tree "
                    "with ref={lineage_id,term_index} leaves (zero-based "
                    "indices of each evidence row's expanded_witness_terms), "
                    "numeric const leaves, "
                    "and op/args nodes using add,sub,mul,div,pow,neg, "
                    "sin,cos,tanh,exp,log,sqrt,Abs. Refer to terms from at "
                    "least two distinct declared lineages. Numeric literals "
                    "inside functions are frozen by the resulting hypothesis. "
                    "div/log/sqrt/pow carry domain obligations in the supplied "
                    "proposal_domain_context. Do not add abs, clamp or epsilon "
                    "unless explicitly proposing that operator as part of the hypothesis. "
                    if expanded_formula_synthesis else "")
                 + ("INTERACT_SUPPORTS combines already witnessed terms "
                    "from distinct lineages inside the closed degree-four "
                    "basis; choose it when additive unions repeat parent "
                    "support and a scientifically defensible interaction "
                    "is proposed." if allow_interactions else ""))
                if typed_synthesis_available else
                ("No two distinct evidence lineages are available. Omit "
                 "synthesis_directives and report the evidence limitation."))}

    def _review_system(self, scientific_context, typed_synthesis_required):
        return (
            "Act as a scientific evidence reviewer. Return one unfenced JSON object. "
            f"Use protocol_id='{ENGINE_REVIEW_PROTOCOL}'. Provide supported_mechanisms, "
            "contradicted_mechanisms, cross_engine_conflicts, synthesis_instructions, "
            "stop and stop_reason. Base every statement only on supplied engine evidence. "
            "Do not certify efficacy, posterior correctness, or hidden-data performance. "
            + ("Use the supplied response-free posterior_gap_brief to direct "
               "composition toward independently diagnosed inadequacy regions. "
               "The brief may guide generative proposals but grants no admission "
               "or posterior authority. "
               if scientific_context else "")
            + ("Provide at least one typed synthesis_directive and do not write a "
               "new equation; executable structure is compiled by code."
               if typed_synthesis_required else ""))

    def review_engine_evidence(
        self, *, plan: ResearchPlan, engine_evidence: Sequence[Mapping[str, Any]],
        require_typed_synthesis: bool = False,
        allow_interactions: bool = False,
        expanded_formula_synthesis: bool = False,
        scientific_context: Mapping[str, Any] | None = None,
    ) -> tuple[ScientistReview, Mapping[str, Any]]:
        assert_generation_context_safe(scientific_context or {})
        (engine_evidence, lineages, fallback_directives, allowed_operations,
         typed_synthesis_available, typed_synthesis_required) = self._review_evidence_contract(
            engine_evidence, allow_interactions, expanded_formula_synthesis,
            require_typed_synthesis)
        payload = {"protocol_id": ENGINE_REVIEW_PROTOCOL,
            "research_plan": plan.to_dict(),
            "engine_evidence": [dict(row) for row in engine_evidence],
            "scientific_context": dict(scientific_context or {}),
            "authority": {
                "may_synthesize_hypothesis_instructions": True,
                "may_run_additional_engines": False,
                "may_access_pool_responses": False,
                "may_access_heldout": False,
            }}
        if require_typed_synthesis:
            payload["typed_synthesis_contract"] = self._typed_synthesis_contract(
                typed_synthesis_required, allowed_operations, lineages,
                expanded_formula_synthesis, typed_synthesis_available, allow_interactions)
        system = self._review_system(scientific_context, typed_synthesis_required)
        return self._complete_review(system, payload, typed_synthesis_required, lineages,
            fallback_directives, allowed_operations, require_typed_synthesis, typed_synthesis_available)

    def _complete_review(self, system, payload, typed_synthesis_required, lineages,
                         fallback_directives, allowed_operations, require_typed_synthesis,
                         typed_synthesis_available):
        raw, telemetry = self.complete_json(
            system_message=system, payload=payload)
        repairs = []
        for repair_index in range(
                SCIENTIST_REVIEW_FORMAT_REPAIR_ATTEMPTS + 1):
            try:
                review, projection = self._normalize_scientist_review(
                    raw, require_typed_synthesis=typed_synthesis_required,
                    allowed_lineages=lineages,
                    fallback_directives=fallback_directives,
                    allowed_operations=allowed_operations)
                return review, self._review_telemetry(
                    telemetry, projection, require_typed_synthesis,
                    typed_synthesis_available, repairs)
            except (TypeError, ValueError) as error:
                if repair_index == SCIENTIST_REVIEW_FORMAT_REPAIR_ATTEMPTS:
                    reason = self._scientist_review_error_code(error)
                    if reason == "missing-typed-synthesis":
                        abstention = {
                            **dict(raw),
                            "stop": True,
                            "stop_reason": (
                                "code-owned semantic abstention: no executable "
                                "typed directive after fixed format repairs"),
                            "synthesis_directives": [],
                        }
                        review, projection = self._normalize_scientist_review(
                            abstention, require_typed_synthesis=False,
                            allowed_lineages=lineages,
                            fallback_directives=(),
                            allowed_operations=allowed_operations)
                        public = self._review_telemetry(
                            telemetry, projection, require_typed_synthesis,
                            typed_synthesis_available, repairs)
                        public["typed_synthesis_semantic_abstention"] = {
                            "reason":
                                "no-executable-typed-directive-after-repairs",
                            "new_scientific_evidence_available": False,
                            "fallback_formula_generated": False,
                        }
                        return review, public
                    raise ScientistReviewProtocolError(
                        "scientist-review-invalid-after-format-repairs:"
                        + reason) from error
                raw, repair_telemetry = self.complete_json(
                    system_message=system, payload={
                        **payload, "protocol_repair": {
                            "kind": "format-only",
                            "repair_index": repair_index + 1,
                            "maximum_repairs":
                                SCIENTIST_REVIEW_FORMAT_REPAIR_ATTEMPTS,
                            "previous_error": str(error),
                            "new_scientific_evidence_available": False,
                            "instruction": (
                                "Return a complete replacement evidence review "
                                "using only the unchanged supplied evidence. "
                                "Evidence collections may contain strings or "
                                "structured JSON objects; stop must be a JSON "
                                "boolean. If no synthesis is scientifically "
                                "warranted, set stop=true and explain why. "
                                + ("Otherwise include at least one "
                                   "synthesis_directives object using only "
                                   "allowed lineage IDs and operations."
                                   if typed_synthesis_required else ""))}})
                repairs.append(repair_telemetry)

    def _proposal_grammar_instruction(self, context, expanded):
        return (
            "The expanded formula contract permits the finite registered "
            "grammar: numeric constants, x variables, +, -, *, /, bounded "
            "numeric powers, sin, cos, tanh, exp, log, sqrt, Abs and abs, "
            "including their finite compositions. Numeric literals inside "
            "nonlinear transforms are frozen in the candidate identity; only "
            "outer linear amplitudes are refit downstream. Do not emit "
            "Respect proposal_domain_context and its operator obligations. "
            "Use development_failure_feedback to avoid repeating invalid proposals "
            "while keeping distinct structural families. No implicit semantic repair. "
            "symbolic theta parameters, y, y_hat, assignments, piecewise "
            "forms, or arbitrary code. "
            + ("At least one candidate must use "
               "action='PROPOSE_NEW_SKELETON' and provide a complete equation "
               "that is not already present in the frozen supports. "
               f"You may propose at most {context.new_skeleton_quota} "
               "distinct complete novel equations with that action; do not "
               "fill the budget with unsupported structures."
               if context.new_skeleton_quota else
               "PROPOSE_NEW_SKELETON is not registered for this run; "
               "do not use that action.")
            if expanded else
            "For downstream PCPI compatibility, each equation must be a sum "
            "of constants, x variables, degree-at-most-four monomials, or "
            "sin(xi), cos(xi), tanh(xi). Do not use division, log, Abs, "
            "sign, piecewise forms, transforms of compound expressions, or "
            "powers of a whole parent equation."
        )

    def _proposal_payload(
        self, task_name: str, task_desc: str, context: ProposalContext,
        island_context: Mapping[str, Any], library_rows: Sequence[Mapping[str, Any]],
        refinements: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        assert_generation_context_safe(island_context)
        bank_feedback = island_context.get("bank_predictive_search_feedback")
        bank_complementary = False
        if bank_feedback is not None:
            from .bank_search_feedback import validate_bank_prompt_feedback
            bank_complementary = validate_bank_prompt_feedback(bank_feedback)
            if (context.gap_directed or island_context.get("posterior_gap_brief") is not None
                    or (island_context.get("scientist_orchestration") or {}).get("posterior_gap_brief") is not None
                    or library_rows or refinements):
                raise ValueError("Bank feedback requires an isolated proposal context")
        expanded = (
            self.equation_runtime.refit_policy
            == "pcpi-expanded-fixed-inner-v1"
        )
        if context.new_skeleton_quota and not expanded:
            raise ProtocolError("new_skeleton_requires_expanded_contract")
        required_fields = (
            ["candidate_id", "parent_hash", "action", "equation", "rationale"]
            if expanded or not context.gap_directed
            else ["candidate_id", "parent_hash", "action", "rationale"]
        )
        localized = bool(
            island_context.get("localized_refinement_contract"))
        if localized:
            if not context.gap_directed or context.new_skeleton_quota:
                raise ProtocolError(
                    "localized_refinement_requires_gap_refinement_only")
            required_fields = [
                "local_gate", "local_correction", "rationale"]
        instruction_mode = str(
            island_context.get("diagnostic_instruction_mode")
            or "historical-hard")
        if instruction_mode not in {
                "historical-hard", "non-mandatory-evidence",
                "refinement-only-neutral"}:
            raise ProtocolError("invalid_diagnostic_instruction_mode")
        diagnostic_instruction = (
            "Use scientific_context.bank_predictive_search_feedback and its common "
            "bank_inventory to seek complementary predictive behavior across the "
            "whole frozen Bank, rather than optimizing only the current parent. "
            "The Bank is a comparison set, not a list of truths. Diagnostics are "
            "fallible generation evidence: disagree with or ignore a suggested "
            "direction if warranted. A parent edit or a complete structure is "
            "permitted only under the unchanged allowed_actions and quota. "
            "Explain complementarity in rationale without claiming empirical "
            "gain, admission or posterior authority. The blind condition receives "
            "the same inventory and search rights but no diagnostic direction."
            if bank_complementary else
            "Treat the supplied posterior-gap diagnostic as non-mandatory "
            "search evidence. You may disagree with it or ignore a suggested "
            "direction when the frozen parent and registered covariates support "
            "a different refinement. The operator grammar, candidate count, "
            "and new-skeleton quota remain unchanged."
            if context.gap_directed
            and instruction_mode == "non-mandatory-evidence"
            else
            "Use the supplied independently audited posterior-gap diagnostic "
            "to target the eligible regions without claiming admission."
            if context.gap_directed
            else
            "No posterior-gap direction is supplied. Refine only the frozen "
            "parent under the unchanged grammar and candidate budget."
        )
        grammar_instruction = self._proposal_grammar_instruction(context, expanded)
        return {
            "runtime_id": DISCOVERY_RUNTIME_ID,
            "protocol_id": PROPOSAL_PROTOCOL_ID,
            "task": {"name": task_name, "description": task_desc, "n_features": self.n_features},
            "round_id": context.round_id, "island": context.island,
            "parent_hash": context.parent_hash,
            "scientific_context": dict(island_context),
            "verified_structure_library": [dict(row) for row in library_rows],
            "accepted_refinements": [dict(row) for row in refinements],
            "contract": {
                "max_candidates": context.max_candidates,
                "equation_format": "right_hand_side_only_without_assignment",
                "allowed_symbols": [f"x{i}" for i in range(context.n_features)],
                "forbidden_symbols": ["y", "y_hat"],
                "expanded_formula_contract": expanded,
                "allowed_actions": sorted(ALLOWED_ACTIONS - (
                    set() if expanded and context.new_skeleton_quota else
                    {"PROPOSE_NEW_SKELETON"})),
                "new_skeleton_quota": context.new_skeleton_quota,
                **({"correction_field_enabled": True}
                    if context.gap_directed and not expanded else {}),
                "required_candidate_fields": required_fields,
                "localized_refinement_contract": localized,
                "instruction": (
                    "Each equation is only an executable right-hand-side expression. "
                    "Never emit y=, f(x)=, y_hat, or any symbol outside allowed_symbols. "
                    "Use scientific_context.registered_task_context to reason scientifically, "
                    "but keep x0, x1, ... symbols in every equation. "
                    "Diagnostic y_hat text describes the current predictor, not an output variable. "
                    "At least one candidate must be a mechanism-level structural alternative, "
                    "not merely a coefficient refit or tiny additive correction to the parent. "
                    "Prefer a falsifiable interaction, ratio, monotone transform, or regime term "
                    "that changes predictions over the registered feature domain. When returning "
                    "multiple candidates, cover distinct mechanism families (interaction, nonlinear "
                    "transform, scale/ratio, and regime-sensitive form) instead of repeating one "
                    "family with different coefficients. " + grammar_instruction
                    + (" Independently audited posterior gap is provided in "
                       "scientific_context.posterior_gap_brief. Propose for its eligible "
                       "regions. "
                       + ("Provide complete x-only equations; corrections are not registered."
                          if expanded else
                          "Optionally include correction containing y_hat and x "
                          "variables; the system substitutes current_expression and "
                          "rejects nonnovel supports. If both exist correction takes precedence.")
                       if context.gap_directed else "")
                    + " " + diagnostic_instruction
                    + (" Return local_gate and local_correction instead of "
                       "equation. The runtime constructs "
                       "parent + local_gate*local_correction. local_gate must "
                       "be an x-only smooth expression numerically bounded in "
                       "[0,1] on the registered domain; local_correction must "
                       "be x-only and low complexity."
                       if localized else "")
                ),
                "diagnostic_instruction_mode": instruction_mode,
            },
        }

    def _equation(
        self, raw: Any, context: ProposalContext,
    ) -> tuple[str, dict[str, Any]]:
        text = str(raw or "").strip()
        audit: dict[str, Any] = {"assignment_removed": False}
        if "=" in text:
            if text.count("=") != 1:
                raise ProtocolError("equation_has_multiple_assignments")
            left, text = (part.strip() for part in text.split("=", 1))
            if left.lower() != "y" or not text:
                raise ProtocolError("equation_assignment_lhs_must_be_y")
            audit = {"assignment_removed": True, "original_lhs": left}
        equation = self.registry.normalize(text)
        forbidden = sorted(set(re.findall(r"\b(?:y_hat|y)\b", equation)))
        if forbidden:
            raise ProtocolError("forbidden_output_symbol:" + ",".join(forbidden))
        if self.equation_runtime.refit_policy == "pcpi-expanded-fixed-inner-v1":
            compile_fixed_formula_support(equation, context.n_features)
        self.registry.parse(equation, context.n_features, evaluate=False)
        return equation, audit

    def _candidate(
        self, item: Mapping[str, Any], index: int, context: ProposalContext,
        prompt_hash: str, response_hash: str,
    ) -> tuple[ProposalCandidate, dict[str, Any]]:
        identifier = str(item.get("candidate_id") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", identifier):
            raise ProtocolError("invalid_candidate_id")
        supplied_parent = str(item.get("parent_hash") or "")
        action = str(item.get("action") or "").upper()
        if action not in ALLOWED_ACTIONS:
            raise ProtocolError("invalid_action")
        if action == "PROPOSE_NEW_SKELETON":
            if (self.equation_runtime.refit_policy != "pcpi-expanded-fixed-inner-v1"
                    or context.new_skeleton_quota < 1):
                raise ProtocolError("new_skeleton_not_registered_for_round")
            if item.get("correction") is not None or not str(item.get("equation") or "").strip():
                raise ProtocolError("new_skeleton_requires_complete_equation")
        localized = (
            item.get("local_gate") is not None
            or item.get("local_correction") is not None)
        correction = item.get("correction")
        if localized:
            if (item.get("local_gate") is None
                    or item.get("local_correction") is None
                    or not context.gap_directed
                    or context.new_skeleton_quota):
                raise ProtocolError("invalid_localized_refinement")
            from .localized_gap_refinement import (
                materialize_localized_refinement,
            )
            equation, normalization = materialize_localized_refinement(
                self.equation_runtime, context.incumbent_expression,
                str(item["local_gate"]), str(item["local_correction"]))
            if (self.equation_runtime.refit_policy
                    == "pcpi-expanded-fixed-inner-v1"):
                compile_fixed_formula_support(
                    equation, context.n_features)
        elif correction is not None:
            if self.equation_runtime.refit_policy == "pcpi-expanded-fixed-inner-v1":
                raise ProtocolError("expanded-correction-not-registered")
            if not context.gap_directed or not isinstance(correction, str):
                raise ProtocolError("correction_requires_independent_gap_context")
            expression, supports = materialize_closed_basis_composition(
                correction, context.incumbent_expression, context.n_features)
            if supports in context.existing_supports:
                raise ProtocolError("materialized_correction_duplicates_frozen_bank")
            equation, normalization = self._equation(expression, context)
            normalization = {**normalization, "materialized_correction": True,
                             "materialized_supports": list(supports),
                             "correction": correction,
                             "incumbent": context.incumbent_expression}
        else:
            equation, normalization = self._equation(item.get("equation"), context)
            support_parser = (compile_fixed_formula_support
                if self.equation_runtime.refit_policy == "pcpi-expanded-fixed-inner-v1"
                else structural_terms)
            if action == "PROPOSE_NEW_SKELETON":
                support = support_parser(equation, context.n_features)
                if support in context.existing_supports:
                    raise ProtocolError("new_skeleton_duplicates_frozen_bank")
                if context.incumbent_expression and support == support_parser(
                        context.incumbent_expression, context.n_features):
                    raise ProtocolError("new_skeleton_duplicates_incumbent")
            if context.gap_directed and support_parser(
                    equation, context.n_features) in context.existing_supports:
                raise ProtocolError("proposal_duplicates_frozen_bank")
        rationale = str(item.get("rationale") or "").strip()
        if not rationale or len(rationale) > 1200:
            raise ProtocolError("invalid_rationale")
        lineage = sha256_text(
            f"{prompt_hash}|{response_hash}|{identifier}|{context.parent_hash}|{equation}", 32
        )
        candidate = ProposalCandidate(
            identifier, context.island, equation, action, rationale, context.parent_hash,
            dict(item.get("expected_effect") or {}),
            tuple(str(value) for value in item.get("library_refs") or ()),
            lineage, prompt_hash, response_hash, index,
            local_gate=(
                str(item.get("local_gate") or "") if localized else ""),
            local_correction=(
                str(item.get("local_correction") or "")
                if localized else ""),
        )
        return candidate, {"candidate_id": identifier, "proposal_index": index,
            "parent_hash_projected": supplied_parent != context.parent_hash,
            "new_skeleton_action": action == "PROPOSE_NEW_SKELETON",
            "supplied_parent_hash": supplied_parent,
            "bound_parent_hash": context.parent_hash, **normalization}

    def _validate_batch(
        self, parsed: Mapping[str, Any], context: ProposalContext,
        prompt_hash: str, response_hash: str,
    ) -> tuple[
        tuple[ProposalCandidate, ...],
        tuple[Mapping[str, Any], ...],
        tuple[Mapping[str, Any], ...],
    ]:
        if parsed.get("protocol_id") != PROPOSAL_PROTOCOL_ID:
            raise ProtocolError("protocol_id_mismatch")
        if int(parsed.get("round_id", -1)) != context.round_id or parsed.get("island") != context.island:
            raise ProtocolError("round_or_island_mismatch")
        items = parsed.get("candidates")
        if not isinstance(items, list) or not 1 <= len(items) <= context.max_candidates:
            raise ProtocolError("candidate_count_out_of_range")
        candidates: list[ProposalCandidate] = []
        rejections: list[Mapping[str, Any]] = []
        normalizations: list[Mapping[str, Any]] = []
        seen: set[str] = set()
        skeleton_supports: set[tuple[str, ...]] = set()
        new_skeleton_count = 0
        for index, item in enumerate(items):
            identifier = str(item.get("candidate_id") or "") if isinstance(item, Mapping) else ""
            try:
                if not isinstance(item, Mapping):
                    raise ProtocolError("candidate_must_be_object")
                candidate, normalization = self._candidate(
                    item, index, context, prompt_hash, response_hash
                )
                if candidate.candidate_id in seen:
                    raise ProtocolError("duplicate_candidate_id")
                if candidate.action == "PROPOSE_NEW_SKELETON":
                    support = compile_fixed_formula_support(
                        candidate.equation, context.n_features)
                    if support in skeleton_supports:
                        raise ProtocolError("duplicate_new_skeleton_support")
                    skeleton_supports.add(support)
                    new_skeleton_count += 1
                    if context.new_skeleton_quota <= 0:
                        raise ProtocolError("new_skeleton_not_registered_for_round")
                    if new_skeleton_count > context.new_skeleton_quota:
                        raise ProtocolError("new_skeleton_quota_exceeded")
                seen.add(candidate.candidate_id)
                candidates.append(candidate)
                if (normalization.get("assignment_removed")
                        or normalization.get("parent_hash_projected")
                        or normalization.get("materialized_correction")
                        or normalization.get("localized_refinement")
                        or normalization.get("new_skeleton_action")):
                    normalizations.append(normalization)
            except Exception as error:
                rejections.append({
                    "proposal_index": index,
                    "candidate_id": identifier,
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
        if new_skeleton_count > context.new_skeleton_quota:
            raise ProtocolError("new_skeleton_quota_exceeded")
        if context.new_skeleton_quota > 0 and new_skeleton_count == 0:
            raise ProtocolError("expanded_batch_missing_new_skeleton")
        return tuple(candidates), tuple(rejections), tuple(normalizations)

    def _system_message(self, gap_directed: bool = False,
                        new_skeleton_quota: int = 0, *, envelope_policy: str = "legacy") -> str:
        allowed = ", ".join(f"x{i}" for i in range(self.n_features))
        expanded = self.equation_runtime.refit_policy == "pcpi-expanded-fixed-inner-v1"
        return (
            "You propose falsifiable structural equations as exactly one unfenced JSON object. "
            + ("Return only a root candidates array in that object. The runtime binds "
               "protocol_id, runtime_id, round_id and island to this synchronous request; "
               "omit those administrative fields. Conflicting echoed fields are rejected. "
               "Every candidate needs candidate_id, parent_hash, action, rationale, and "
               if envelope_policy == "request-bound-semantic-v1" else
            "Use protocol_id='hypothesis-proposal-v1', runtime_id='canonical-real-only-discovery', "
            "and preserve the requested round_id, island, and parent_hash. Every candidate needs "
            "candidate_id, parent_hash, action, rationale, and ")
            + ("equation or correction. " if gap_directed and not expanded
               else "equation. ")
            + "The equation field is RHS only: "
            f"use only {allowed}; never use '=', y, y_hat, or prose"
            + (" in equation" if gap_directed else "")
            + ". Diagnostic y_hat is not an allowed "
            "variable: express every final candidate completely in x variables. At least one "
            "candidate must introduce a falsifiable mechanism-level structural change rather "
            "than only refitting coefficients of the parent equation. Across the candidate batch, "
            + ("cover distinct mechanism families where the registered expanded grammar "
               "permits them." if expanded else
               "cover distinct mechanism families where the registered closed basis permits them.")
            + (" The registered expanded formula grammar permits exp, log, sqrt, "
               "Abs, sin, cos, tanh, division, fractional powers and their "
               "compositions. Propose only expressions finite on supplied "
               "development covariates; numeric literals inside transforms "
               "remain frozen in the candidate identity."
               if expanded else
               " The closed basis permits constants, x variables, degree-at-most-four "
               "monomials and sin(xi), cos(xi), tanh(xi) only; never use division "
               "or compound transforms.")
            + ((" At least one candidate must use action "
               "'PROPOSE_NEW_SKELETON' and include a complete equation; "
               "this action is the only registered route for a topology not "
               "already witnessed by an engine."
               + (f" You may emit at most {new_skeleton_quota} distinct "
                  "complete novel equations with that action; do not "
                  "invent a structure to fill the budget."))
               if expanded and new_skeleton_quota else "")
            + ((" If an independently supported posterior gap is supplied, you may "
               + ("send an equation field using x variables only; expanded "
                "y_hat corrections are not registered. " if expanded else
                "send a correction string in a candidate's correction field using "
                "y_hat and x variables. Its frozen incumbent is substituted and the "
                "result checked against the registered closed basis before use; ")
               + " do not assert that a proposal has been admitted.")
               if gap_directed else "")
        )

    def _request_validated(
        self, payload: Mapping[str, Any], context: ProposalContext,
    ) -> _ValidatedResponse:
        envelope_policy = payload.get("contract", {}).get("response_envelope_policy", "legacy")
        messages, prompt_hash = self._messages(
            payload, self._system_message(context.gap_directed,
                                          context.new_skeleton_quota, envelope_policy=envelope_policy))
        self.call_count += 1
        content, telemetry = self._request(messages, prompt_hash)
        response_hash = hashlib.sha256(content.encode()).hexdigest()
        try:
            parsed = strict_json_loads(content)
            if not isinstance(parsed, Mapping):
                raise ProtocolError("root_must_be_object")
            if envelope_policy == "request-bound-semantic-v1":
                bound = {"protocol_id": PROPOSAL_PROTOCOL_ID, "runtime_id": DISCOVERY_RUNTIME_ID,
                         "round_id": context.round_id, "island": context.island}
                if set(parsed) - (set(bound) | {"parent_hash", "candidates"}):
                    raise ProtocolError("unexpected_semantic_envelope_field")
                for key, expected in {**bound, "parent_hash": context.parent_hash}.items():
                    if key in parsed and (type(parsed[key]) is not type(expected) or parsed[key] != expected):
                        raise ProtocolError("request_binding_conflict:" + key)
                items = parsed.get("candidates")
                if not isinstance(items, list):
                    raise ProtocolError("candidate_count_out_of_range")
                for item in items:
                    if not isinstance(item, Mapping) or item.get("parent_hash") != context.parent_hash:
                        raise ProtocolError("request_binding_conflict:parent_hash")
                    for key, expected in bound.items():
                        if key in item and (type(item[key]) is not type(expected) or item[key] != expected):
                            raise ProtocolError("request_binding_conflict:" + key)
                telemetry["request_binding"] = {**bound, "parent_hash": context.parent_hash,
                    "prompt_hash": prompt_hash, "response_hash": response_hash,
                    "envelope_policy": envelope_policy, "binding_source": "synchronous_request",
                    "provider_freshness_attested": False}
                parsed = {**parsed, **bound}
            if payload.get("contract", {}).get(
                    "localized_refinement_contract"):
                items = parsed.get("candidates")
                if not isinstance(items, list):
                    raise ProtocolError("candidate_count_out_of_range")
                parsed = {
                    "protocol_id": PROPOSAL_PROTOCOL_ID,
                    "round_id": context.round_id,
                    "island": context.island,
                    "candidates": [{
                        "candidate_id":
                            f"localized-{context.round_id}-{context.island}-{index}",
                        "parent_hash": context.parent_hash,
                        "action": "ADD",
                        "local_gate": (
                            item.get("local_gate")
                            if isinstance(item, Mapping) else None),
                        "local_correction": (
                            item.get("local_correction")
                            if isinstance(item, Mapping) else None),
                        "rationale": (
                            item.get("rationale")
                            if isinstance(item, Mapping) else None),
                    } for index, item in enumerate(items)]}
            candidates, rejections, normalizations = self._validate_batch(
                parsed, context, prompt_hash, response_hash
            )
        except (ProtocolError, json.JSONDecodeError) as error:
            candidates, normalizations = (), ()
            rejections = ({"proposal_index": -1, "candidate_id": "",
                "error_type": type(error).__name__, "error": str(error)},)
        return _ValidatedResponse(
            candidates, rejections, normalizations,
            prompt_hash, response_hash, telemetry,
        )

    @staticmethod
    def _response_telemetry(
        responses: Sequence[_ValidatedResponse],
        library_rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        library_text = json.dumps(json_safe(list(library_rows)), sort_keys=True)
        return {
            "provider_requests": [dict(response.telemetry) for response in responses],
            "protocol_repair_attempted": len(responses) > 1,
            "candidate_validation_rejections": [
                dict(row) for response in responses for row in response.rejections
            ],
            "candidate_normalizations": [
                dict(row) for response in responses for row in response.normalizations
            ],
            "retrieved_structure_entry_ids": [
                str(row.get("entry_id")) for row in library_rows if row.get("entry_id")
            ],
            "retrieved_structure_count": len(library_rows),
            "structure_prompt_context_hash": hashlib.sha256(library_text.encode()).hexdigest(),
        }

    def _candidate_limit(self, requested):
        limit = self.candidates_per_island if requested is None else requested
        if type(limit) is not int or not 1 <= limit <= self.candidates_per_island:
            raise ProtocolError("invalid_candidate_limit")
        return limit

    def propose(
        self, *, task_name: str, task_desc: str, round_id: int, island: str,
        parent_hash: str, island_context: Mapping[str, Any],
        library_rows: Sequence[Mapping[str, Any]],
        ephemeral_refinements: Sequence[Mapping[str, Any]],
        max_candidates: int | None = None, allow_protocol_repair: bool = True,
        envelope_policy: str = "legacy",
    ) -> ProposalBatch:
        if envelope_policy not in {"legacy", "request-bound-semantic-v1"}:
            raise ProtocolError("invalid_response_envelope_policy")
        if envelope_policy != "legacy" and (allow_protocol_repair
                or island_context.get("localized_refinement_contract")):
            raise ProtocolError("request_bound_requires_no_repair_or_localized_projection")
        candidate_limit = self._candidate_limit(max_candidates)
        expanded = self.equation_runtime.refit_policy == "pcpi-expanded-fixed-inner-v1"
        gap_directed = bool(
            island_context.get("posterior_gap_brief", {}).get(
                "propose_allowed", False)
        )
        supplied_quota = island_context.get("new_skeleton_quota")
        if supplied_quota is None:
            quota = (
                1 if expanded and (gap_directed or
                                   island_context.get("expanded_formula_discovery", False))
                else 0
            )
            quota = min(candidate_limit, quota)
        else:
            if (type(supplied_quota) is not int or supplied_quota < 0
                    or supplied_quota > candidate_limit):
                raise ProtocolError("invalid_new_skeleton_quota")
            quota = supplied_quota
        context = ProposalContext(
            round_id, island, parent_hash, self.n_features, candidate_limit,
            incumbent_expression=str(island_context.get("current_expression") or ""),
            existing_supports=tuple(tuple(row) for row in
                island_context.get("posterior_gap_existing_supports", ())),
            gap_directed=gap_directed,
            new_skeleton_quota=quota,
        )
        payload = self._proposal_payload(
            task_name, task_desc, context, island_context,
            library_rows, ephemeral_refinements,
        )
        if envelope_policy != "legacy":
            payload["contract"]["response_envelope_policy"] = envelope_policy
        error_count_before = len(self._errors)
        try:
            first = self._request_validated(payload, context)
            responses = [first]
            selected = first
            if not first.candidates and allow_protocol_repair:
                repair_payload = {
                    **payload,
                    "protocol_repair": {
                        "previous_candidate_rejections": [dict(row) for row in first.rejections],
                        "instruction": "Regenerate the complete candidates array under the unchanged contract.",
                    },
                }
                selected = self._request_validated(repair_payload, context)
                responses.append(selected)
            telemetry = self._response_telemetry(responses, library_rows)
            telemetry["new_skeleton_quota"] = context.new_skeleton_quota
            bank_feedback = island_context.get("bank_predictive_search_feedback")
            if bank_feedback is not None:
                telemetry["bank_feedback_schema"] = bank_feedback["schema"]
                telemetry["bank_feedback_mode"] = bank_feedback["mode"]
                telemetry["bank_feedback_signal_identity"] = bank_feedback["signal_identity"]
                telemetry["bank_feedback_inventory_identity"] = bank_feedback.get("bank_inventory_identity")
                if "diagnostic_scope" in bank_feedback:
                    telemetry["bank_feedback_diagnostic_scope"] = bank_feedback["diagnostic_scope"]
            telemetry["valid_new_skeletons"] = sum(
                candidate.action == "PROPOSE_NEW_SKELETON"
                for candidate in selected.candidates)
            protocol_valid = bool(selected.candidates and not selected.rejections)
            reason = (
                "ok_after_protocol_repair" if len(responses) > 1 and protocol_valid
                else "ok" if protocol_valid
                else "partial_candidates_rejected" if selected.candidates
                else "all_candidates_rejected"
            )
            error = "" if selected.candidates else json.dumps(
                [dict(row) for row in selected.rejections], ensure_ascii=False
            )
            if error:
                self._errors.append(error)
            return ProposalBatch(
                selected.candidates, protocol_valid, reason,
                selected.prompt_hash, selected.response_hash, telemetry, error,
            )
        except Exception as error:
            rendered = f"configured LLM proposal failed explicitly: {error}"
            if len(self._errors) == error_count_before:
                self._errors.append(rendered)
            return ProposalBatch((), False, "provider_or_protocol_failure", error=rendered)


__all__ = [
    "PROPOSAL_PROTOCOL_ID", "ProposalBatch", "ProposalCandidate", "ProposalRuntime",
    "ProviderRoute", "ProviderSettings", "ProtocolError", "strict_json_loads",
]
