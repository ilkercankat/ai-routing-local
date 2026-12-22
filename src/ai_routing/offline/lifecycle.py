from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_LIFECYCLES,
    CatalogCandidate,
    ContractError,
    ProjectPolicyV1,
    SnapshotV1,
    TaskDescriptionV1,
    assert_no_sensitive_payload,
    canonical_payload_hash,
)
from ai_routing.router.gates import (
    EligibilityGateEngine,
    GateEvaluation,
    is_experiment_eligible,
)
from ai_routing.router.priors import FamilyPriors, meets_quality_floor, segment_rank

NON_AUTHORITATIVE_LIFECYCLES: frozenset[str] = frozenset({"discovered", "probing", "shadow"})
NO_NEW_WORK_LIFECYCLES: frozenset[str] = frozenset({"deprecated", "retired"})

_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "discovered": frozenset({"probing", "deprecated", "retired"}),
    "probing": frozenset({"shadow", "degraded", "deprecated", "retired"}),
    "shadow": frozenset({"canary", "degraded", "deprecated", "retired"}),
    "canary": frozenset({"active", "shadow", "degraded", "deprecated", "retired"}),
    "active": frozenset({"canary", "shadow", "degraded", "deprecated", "retired"}),
    "degraded": frozenset({"probing", "shadow", "deprecated", "retired"}),
    "deprecated": frozenset({"retired"}),
    "retired": frozenset(),
}

_ROLLBACK_CONDITION_ALIASES: dict[str, frozenset[str]] = {
    "critical_defect_observed": frozenset(
        {"critical_defect", "critical_defect_observed", "critical_incident", "critical_defects"}
    ),
    "defect_rate_exceeded": frozenset({"defect_rate_exceeded", "defect_ceiling", "high_defect_rate"}),
    "latency_limit_exceeded": frozenset({"latency_limit_exceeded", "latency_exceeded"}),
    "usage_draw_exceeded": frozenset({"usage_draw_exceeded", "usage_exceeded"}),
    "below_quality_floor": frozenset({"below_quality_floor", "quality_regression"}),
    "spend_cap_exceeded": frozenset({"spend_cap_exceeded", "spend_exceeded"}),
}


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"Expected non-empty string for {field_name!r}")
    return value.strip()


def _optional_non_empty(value: str | None, field_name: str, *, lower: bool = False) -> str | None:
    if value is None:
        return None
    cleaned = _require_non_empty(value, field_name)
    return cleaned.lower() if lower else cleaned


def _require_finite_number(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"Expected finite number for {field_name!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ContractError(f"{field_name!r} must be finite, got {value!r}")
    if strictly_positive and num <= 0.0:
        raise ContractError(f"{field_name!r} must be > 0, got {value!r}")
    if min_value is not None and num < min_value:
        raise ContractError(f"{field_name!r} must be >= {min_value}, got {value!r}")
    if max_value is not None and num > max_value:
        raise ContractError(f"{field_name!r} must be <= {max_value}, got {value!r}")
    return num


def _require_int(
    value: Any,
    field_name: str,
    *,
    min_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"Expected int for {field_name!r}")
    if min_value is not None and value < min_value:
        raise ContractError(f"{field_name!r} must be >= {min_value}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class CohortKey:
    """Comparable cohort key scoping lifecycle authority and metrics."""

    task_class: str
    domain: str | None = None
    harness: str | None = None
    effort: str | None = None
    resolved_release: str | None = None
    scoring_basis: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_class", _require_non_empty(self.task_class, "task_class").lower())
        object.__setattr__(self, "domain", _optional_non_empty(self.domain, "domain", lower=True))
        object.__setattr__(self, "harness", _optional_non_empty(self.harness, "harness", lower=True))
        object.__setattr__(self, "effort", _optional_non_empty(self.effort, "effort", lower=True))
        object.__setattr__(
            self, "resolved_release", _optional_non_empty(self.resolved_release, "resolved_release")
        )
        object.__setattr__(
            self, "scoring_basis", _optional_non_empty(self.scoring_basis, "scoring_basis", lower=True)
        )

    @classmethod
    def from_task(
        cls,
        task: TaskDescriptionV1,
        candidate: CatalogCandidate | None = None,
        *,
        scoring_basis: str | None = None,
    ) -> CohortKey:
        return cls(
            task_class=task.task_class,
            domain=task.domain,
            harness=candidate.identity.harness if candidate is not None else None,
            effort=candidate.identity.effort if candidate is not None else None,
            resolved_release=candidate.identity.resolved_release if candidate is not None else None,
            scoring_basis=scoring_basis,
        )

    @property
    def specificity(self) -> int:
        return sum(
            1
            for val in (
                self.domain,
                self.harness,
                self.effort,
                self.resolved_release,
                self.scoring_basis,
            )
            if val is not None
        )

    def matches(
        self,
        task: TaskDescriptionV1,
        candidate: CatalogCandidate | None = None,
        *,
        scoring_basis: str | None = None,
    ) -> bool:
        if self.task_class != task.task_class.strip().lower():
            return False
        if self.domain is not None and self.domain != task.domain.strip().lower():
            return False
        if self.harness is not None:
            if candidate is None or self.harness != candidate.identity.harness.strip().lower():
                return False
        if self.effort is not None:
            if candidate is None or self.effort != candidate.identity.effort.strip().lower():
                return False
        if self.resolved_release is not None:
            if candidate is None or self.resolved_release != candidate.identity.resolved_release:
                return False
        if self.scoring_basis is not None:
            if scoring_basis is None or self.scoring_basis != scoring_basis.strip().lower():
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_class": self.task_class,
            "domain": self.domain,
            "harness": self.harness,
            "effort": self.effort,
            "resolved_release": self.resolved_release,
            "scoring_basis": self.scoring_basis,
        }


@dataclass(frozen=True)
class CanaryGuardrails:
    """Explicit bounded limits required before enabling canary traffic."""

    min_samples: int
    max_uncertainty: float
    quality_floor: str | float
    max_defect_rate: float
    max_latency_ms: float
    max_usage_draw: float
    traffic_cap: float
    spend_cap_micros: int
    rollback_conditions: tuple[str, ...]
    min_net_gain: float = 0.0
    max_eval_calls: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_samples", _require_int(self.min_samples, "min_samples", min_value=1))
        object.__setattr__(
            self,
            "max_uncertainty",
            _require_finite_number(self.max_uncertainty, "max_uncertainty", min_value=0.0, max_value=1.0),
        )
        if isinstance(self.quality_floor, str):
            norm_floor = _require_non_empty(self.quality_floor, "quality_floor").upper()
            try:
                segment_rank(norm_floor)
            except ValueError as exc:
                raise ContractError(str(exc)) from exc
            object.__setattr__(self, "quality_floor", norm_floor)
        else:
            num_floor = _require_finite_number(
                self.quality_floor,
                "quality_floor",
                max_value=1.0,
                strictly_positive=True,
            )
            object.__setattr__(self, "quality_floor", num_floor)

        object.__setattr__(
            self,
            "max_defect_rate",
            _require_finite_number(self.max_defect_rate, "max_defect_rate", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "max_latency_ms",
            _require_finite_number(self.max_latency_ms, "max_latency_ms", strictly_positive=True),
        )
        object.__setattr__(
            self,
            "max_usage_draw",
            _require_finite_number(self.max_usage_draw, "max_usage_draw", strictly_positive=True),
        )
        object.__setattr__(
            self,
            "traffic_cap",
            _require_finite_number(self.traffic_cap, "traffic_cap", max_value=1.0, strictly_positive=True),
        )
        object.__setattr__(
            self,
            "spend_cap_micros",
            _require_int(self.spend_cap_micros, "spend_cap_micros", min_value=0),
        )
        if isinstance(self.rollback_conditions, (str, bytes)) or not isinstance(
            self.rollback_conditions, Sequence
        ):
            raise ContractError("Expected sequence of non-empty strings for 'rollback_conditions'")
        cleaned_conditions = tuple(_require_non_empty(cond, "rollback_conditions[]") for cond in self.rollback_conditions)
        if not cleaned_conditions:
            raise ContractError("rollback_conditions must be non-empty before enabling canary")
        known = frozenset({"silent_alias_regression"}).union(*_ROLLBACK_CONDITION_ALIASES.values())
        if any(cond.strip().lower() not in known for cond in cleaned_conditions):
            raise ContractError("Unknown rollback_conditions entry")
        object.__setattr__(self, "rollback_conditions", cleaned_conditions)
        object.__setattr__(
            self,
            "min_net_gain",
            _require_finite_number(self.min_net_gain, "min_net_gain", min_value=0.0),
        )
        if self.max_eval_calls is not None:
            object.__setattr__(
                self,
                "max_eval_calls",
                _require_int(self.max_eval_calls, "max_eval_calls", min_value=1),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_samples": self.min_samples,
            "max_uncertainty": self.max_uncertainty,
            "quality_floor": self.quality_floor,
            "max_defect_rate": self.max_defect_rate,
            "max_latency_ms": self.max_latency_ms,
            "max_usage_draw": self.max_usage_draw,
            "traffic_cap": self.traffic_cap,
            "spend_cap_micros": self.spend_cap_micros,
            "rollback_conditions": list(self.rollback_conditions),
            "min_net_gain": self.min_net_gain,
            "max_eval_calls": self.max_eval_calls,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CanaryGuardrails:
        required_keys = (
            "min_samples",
            "max_uncertainty",
            "quality_floor",
            "max_defect_rate",
            "max_latency_ms",
            "max_usage_draw",
            "traffic_cap",
            "spend_cap_micros",
            "rollback_conditions",
        )
        for key in required_keys:
            if key not in data or data[key] is None:
                raise ContractError(f"CanaryGuardrails missing required field {key!r}")
        raw_conditions = data["rollback_conditions"]
        if isinstance(raw_conditions, (str, bytes)) or not isinstance(raw_conditions, Sequence):
            raise ContractError("Expected sequence for 'rollback_conditions'")
        return cls(
            min_samples=data["min_samples"],
            max_uncertainty=data["max_uncertainty"],
            quality_floor=data["quality_floor"],
            max_defect_rate=data["max_defect_rate"],
            max_latency_ms=data["max_latency_ms"],
            max_usage_draw=data["max_usage_draw"],
            traffic_cap=data["traffic_cap"],
            spend_cap_micros=data["spend_cap_micros"],
            rollback_conditions=tuple(raw_conditions),
            min_net_gain=data.get("min_net_gain", 0.0),
            max_eval_calls=data.get("max_eval_calls"),
        )


@dataclass(frozen=True)
class LifecycleHistoryEntry:
    entry_id: str
    candidate_id: str
    cohort: CohortKey
    from_stage: str | None
    to_stage: str
    recorded_at: str
    reason: str
    actor: str = "lifecycle_manager"
    policy_revision: str | None = None
    resolved_release: str | None = None
    requested_alias: str | None = None
    suspect_cohort: bool = False
    capability_recheck_required: bool = False
    incident_code: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.from_stage is not None and self.from_stage not in ALLOWED_LIFECYCLES:
            raise ContractError(f"Unsupported lifecycle {self.from_stage!r}")
        if self.to_stage not in ALLOWED_LIFECYCLES:
            raise ContractError(f"Unsupported lifecycle {self.to_stage!r}")
        assert_no_sensitive_payload(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "candidate_id": self.candidate_id,
            "cohort": self.cohort.to_dict(),
            "from_stage": self.from_stage,
            "to_stage": self.to_stage,
            "recorded_at": self.recorded_at,
            "reason": self.reason,
            "actor": self.actor,
            "policy_revision": self.policy_revision,
            "resolved_release": self.resolved_release,
            "requested_alias": self.requested_alias,
            "suspect_cohort": self.suspect_cohort,
            "capability_recheck_required": self.capability_recheck_required,
            "incident_code": self.incident_code,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CanaryEvaluationMetrics:
    sample_count: int
    uncertainty: float
    canary_acceptance_rate: float
    baseline_acceptance_rate: float
    canary_net_outcome: float
    baseline_net_outcome: float
    defect_rate: float
    latency_ms: float
    usage_draw: float
    spent_micros: int = 0
    candidate_segment: str | None = None
    critical_defect_count: int = 0
    infra_fault_count: int = 0
    baseline_sample_count: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_count", _require_int(self.sample_count, "sample_count", min_value=0))
        object.__setattr__(
            self,
            "uncertainty",
            _require_finite_number(self.uncertainty, "uncertainty", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "canary_acceptance_rate",
            _require_finite_number(
                self.canary_acceptance_rate, "canary_acceptance_rate", min_value=0.0, max_value=1.0
            ),
        )
        object.__setattr__(
            self,
            "baseline_acceptance_rate",
            _require_finite_number(
                self.baseline_acceptance_rate, "baseline_acceptance_rate", min_value=0.0, max_value=1.0
            ),
        )
        object.__setattr__(
            self,
            "canary_net_outcome",
            _require_finite_number(self.canary_net_outcome, "canary_net_outcome"),
        )
        object.__setattr__(
            self,
            "baseline_net_outcome",
            _require_finite_number(self.baseline_net_outcome, "baseline_net_outcome"),
        )
        object.__setattr__(
            self,
            "defect_rate",
            _require_finite_number(self.defect_rate, "defect_rate", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "latency_ms",
            _require_finite_number(self.latency_ms, "latency_ms", min_value=0.0),
        )
        object.__setattr__(
            self,
            "usage_draw",
            _require_finite_number(self.usage_draw, "usage_draw", min_value=0.0),
        )
        object.__setattr__(self, "spent_micros", _require_int(self.spent_micros, "spent_micros", min_value=0))
        if self.candidate_segment is not None:
            norm_seg = _require_non_empty(self.candidate_segment, "candidate_segment").upper()
            try:
                segment_rank(norm_seg)
            except ValueError as exc:
                raise ContractError(str(exc)) from exc
            object.__setattr__(self, "candidate_segment", norm_seg)
        object.__setattr__(
            self,
            "critical_defect_count",
            _require_int(self.critical_defect_count, "critical_defect_count", min_value=0),
        )
        object.__setattr__(
            self,
            "infra_fault_count",
            _require_int(self.infra_fault_count, "infra_fault_count", min_value=0),
        )
        if self.baseline_sample_count is not None:
            object.__setattr__(
                self,
                "baseline_sample_count",
                _require_int(self.baseline_sample_count, "baseline_sample_count", min_value=0),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "uncertainty": self.uncertainty,
            "canary_acceptance_rate": self.canary_acceptance_rate,
            "baseline_acceptance_rate": self.baseline_acceptance_rate,
            "canary_net_outcome": self.canary_net_outcome,
            "baseline_net_outcome": self.baseline_net_outcome,
            "defect_rate": self.defect_rate,
            "latency_ms": self.latency_ms,
            "usage_draw": self.usage_draw,
            "spent_micros": self.spent_micros,
            "candidate_segment": self.candidate_segment,
            "critical_defect_count": self.critical_defect_count,
            "infra_fault_count": self.infra_fault_count,
            "baseline_sample_count": self.baseline_sample_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CanaryEvaluationMetrics:
        required_keys = (
            "sample_count",
            "uncertainty",
            "canary_acceptance_rate",
            "baseline_acceptance_rate",
            "canary_net_outcome",
            "baseline_net_outcome",
            "defect_rate",
            "latency_ms",
            "usage_draw",
        )
        for key in required_keys:
            if key not in data or data[key] is None:
                raise ContractError(f"CanaryEvaluationMetrics missing required field {key!r}")
        return cls(
            sample_count=data["sample_count"],
            uncertainty=data["uncertainty"],
            canary_acceptance_rate=data["canary_acceptance_rate"],
            baseline_acceptance_rate=data["baseline_acceptance_rate"],
            canary_net_outcome=data["canary_net_outcome"],
            baseline_net_outcome=data["baseline_net_outcome"],
            defect_rate=data["defect_rate"],
            latency_ms=data["latency_ms"],
            usage_draw=data["usage_draw"],
            spent_micros=data.get("spent_micros", 0),
            candidate_segment=data.get("candidate_segment"),
            critical_defect_count=data.get("critical_defect_count", 0),
            infra_fault_count=data.get("infra_fault_count", 0),
            baseline_sample_count=data.get("baseline_sample_count"),
        )


@dataclass(frozen=True)
class LastKnownGoodRecord:
    cohort: CohortKey
    candidate_id: str
    policy_revision: str
    policy: ProjectPolicyV1 | None = None
    recorded_at: str = ""
    resolved_release: str | None = None
    required_capabilities: tuple[str, ...] = ()
    task_risk: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort": self.cohort.to_dict(),
            "candidate_id": self.candidate_id,
            "policy_revision": self.policy_revision,
            "policy": self.policy.to_dict() if self.policy is not None else None,
            "recorded_at": self.recorded_at,
            "resolved_release": self.resolved_release,
            "required_capabilities": list(self.required_capabilities),
            "task_risk": self.task_risk,
        }


@dataclass(frozen=True)
class CanaryEvaluationResult:
    candidate_id: str
    cohort: CohortKey
    promoted: bool
    previous_lifecycle: str
    new_lifecycle: str
    baseline_preserved: bool
    sample_count: int
    min_samples: int
    net_gain: float
    guardrail_failures: tuple[str, ...]
    reason: str
    evaluated_at: str
    suspect_cohort: bool = False
    recheck_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "cohort": self.cohort.to_dict(),
            "promoted": self.promoted,
            "previous_lifecycle": self.previous_lifecycle,
            "new_lifecycle": self.new_lifecycle,
            "baseline_preserved": self.baseline_preserved,
            "sample_count": self.sample_count,
            "min_samples": self.min_samples,
            "net_gain": self.net_gain,
            "guardrail_failures": list(self.guardrail_failures),
            "reason": self.reason,
            "evaluated_at": self.evaluated_at,
            "suspect_cohort": self.suspect_cohort,
            "recheck_triggered": self.recheck_triggered,
        }


@dataclass(frozen=True)
class CandidateLifecycleRecord:
    candidate_id: str
    cohort: CohortKey
    lifecycle: str
    policy_revision: str
    requested_alias: str | None = None
    resolved_release: str | None = None
    model_family: str | None = None
    harness: str | None = None
    effort: str | None = None
    segment: str | None = None
    cli_version: str | None = None
    prompt_revision: str | None = None
    skill_revisions: dict[str, str] = field(default_factory=dict)
    guardrails: CanaryGuardrails | None = None
    suspect_cohort: bool = False
    capability_recheck_required: bool = False
    recheck_reasons: tuple[str, ...] = ()
    assigned_canary_calls: int = 0
    spent_micros: int = 0
    consumed_usage_draw: float = 0.0
    consumed_tokens: int = 0
    baseline_candidate_id: str | None = None
    created_at: str = ""
    updated_at: str = ""
    last_incident_reason: str | None = None
    last_promotion_result: CanaryEvaluationResult | None = None

    def __post_init__(self) -> None:
        if self.lifecycle not in ALLOWED_LIFECYCLES:
            raise ContractError(f"Unsupported lifecycle {self.lifecycle!r}")

    @property
    def production_authorized(self) -> bool:
        return self.lifecycle == "active" and not self.suspect_cohort and not self.capability_recheck_required

    @property
    def canary_authorized(self) -> bool:
        return (
            self.lifecycle == "canary" and self.guardrails is not None
            and not self.suspect_cohort and not self.capability_recheck_required
        )

    @property
    def accepts_new_work(self) -> bool:
        return self.production_authorized or self.canary_authorized

    @property
    def effective_traffic_cap(self) -> float:
        if self.canary_authorized and self.guardrails is not None:
            return self.guardrails.traffic_cap
        return 0.0

    @property
    def effective_spend_cap_micros(self) -> int:
        if self.canary_authorized and self.guardrails is not None:
            return self.guardrails.spend_cap_micros
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "cohort": self.cohort.to_dict(),
            "lifecycle": self.lifecycle,
            "policy_revision": self.policy_revision,
            "requested_alias": self.requested_alias,
            "resolved_release": self.resolved_release,
            "model_family": self.model_family,
            "harness": self.harness,
            "effort": self.effort,
            "segment": self.segment,
            "cli_version": self.cli_version,
            "prompt_revision": self.prompt_revision,
            "skill_revisions": dict(sorted(self.skill_revisions.items())),
            "guardrails": self.guardrails.to_dict() if self.guardrails is not None else None,
            "production_authorized": self.production_authorized,
            "canary_authorized": self.canary_authorized,
            "accepts_new_work": self.accepts_new_work,
            "suspect_cohort": self.suspect_cohort,
            "capability_recheck_required": self.capability_recheck_required,
            "recheck_reasons": list(self.recheck_reasons),
            "assigned_canary_calls": self.assigned_canary_calls,
            "spent_micros": self.spent_micros,
            "consumed_usage_draw": self.consumed_usage_draw,
            "consumed_tokens": self.consumed_tokens,
            "baseline_candidate_id": self.baseline_candidate_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_incident_reason": self.last_incident_reason,
            "last_promotion_result": (
                self.last_promotion_result.to_dict() if self.last_promotion_result is not None else None
            ),
        }


@dataclass(frozen=True)
class CanaryAssignment:
    work_unit_id: str
    cohort: CohortKey | None
    assigned_to_canary: bool
    selected_candidate_id: str | None
    baseline_candidate_id: str | None
    canary_candidate_id: str | None
    assignment_probability: float
    canary_probability: float
    hash_bucket: float | None
    traffic_cap: float
    spend_cap_micros: int
    remaining_spend_micros: int
    reason: str
    policy_revision: str
    snapshot_revision: int
    recorded_at: str
    experiment_assignment: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "work_unit_id": self.work_unit_id,
            "cohort": self.cohort.to_dict() if self.cohort is not None else None,
            "assigned_to_canary": self.assigned_to_canary,
            "selected_candidate_id": self.selected_candidate_id,
            "baseline_candidate_id": self.baseline_candidate_id,
            "canary_candidate_id": self.canary_candidate_id,
            "assignment_probability": self.assignment_probability,
            "canary_probability": self.canary_probability,
            "hash_bucket": self.hash_bucket,
            "traffic_cap": self.traffic_cap,
            "spend_cap_micros": self.spend_cap_micros,
            "remaining_spend_micros": self.remaining_spend_micros,
            "reason": self.reason,
            "policy_revision": self.policy_revision,
            "snapshot_revision": self.snapshot_revision,
            "recorded_at": self.recorded_at,
            "experiment_assignment": dict(self.experiment_assignment) if self.experiment_assignment else None,
        }


@dataclass(frozen=True)
class AliasRegressionReport:
    candidate_id: str
    cohort: CohortKey
    detected: bool
    suspended: bool
    alias_shifted: bool
    regression_detected: bool
    suspect_cohort: bool
    capability_recheck_required: bool
    reasons: tuple[str, ...]
    record: CandidateLifecycleRecord
    evaluated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "cohort": self.cohort.to_dict(),
            "detected": self.detected,
            "suspended": self.suspended,
            "alias_shifted": self.alias_shifted,
            "regression_detected": self.regression_detected,
            "suspect_cohort": self.suspect_cohort,
            "capability_recheck_required": self.capability_recheck_required,
            "reasons": list(self.reasons),
            "record": self.record.to_dict(),
            "evaluated_at": self.evaluated_at,
        }


@dataclass(frozen=True)
class RollbackResult:
    cohort: CohortKey
    restored: bool
    restored_candidate_id: str | None
    restored_policy_revision: str | None
    attempted_candidate_id: str | None
    attempted_policy_revision: str | None
    reason: str
    hard_reasons: tuple[str, ...]
    gate_evaluation: GateEvaluation | None
    evaluated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort": self.cohort.to_dict(),
            "restored": self.restored,
            "restored_candidate_id": self.restored_candidate_id,
            "restored_policy_revision": self.restored_policy_revision,
            "attempted_candidate_id": self.attempted_candidate_id,
            "attempted_policy_revision": self.attempted_policy_revision,
            "reason": self.reason,
            "hard_reasons": list(self.hard_reasons),
            "evaluated_at": self.evaluated_at,
        }


@dataclass
class _CanaryEpoch:
    assignments: dict[tuple[str, str, str, str], bool] = field(default_factory=dict)
    estimates: dict[tuple[str, str, str, str], int] = field(default_factory=dict)


class CanaryLifecycleManager:
    """Manages per-cohort candidate lifecycles, bounded canary traffic, promotion, and rollback."""

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        gate_engine: EligibilityGateEngine | None = None,
        priors: FamilyPriors | None = None,
    ) -> None:
        self._clock = clock
        self._priors = priors if priors is not None else FamilyPriors.default()
        self._gate_engine = (
            gate_engine if gate_engine is not None else EligibilityGateEngine(priors=self._priors)
        )
        self._records: dict[tuple[str, CohortKey], CandidateLifecycleRecord] = {}
        self._history: list[LifecycleHistoryEntry] = []
        self._history_seq = 0
        self._epochs: dict[tuple[str, CohortKey], _CanaryEpoch] = {}
        self._last_known_good: dict[CohortKey, LastKnownGoodRecord] = {}

    def _now_iso(self, now: datetime.datetime | None = None) -> str:
        if now is not None:
            return format_utc(now)
        if self._clock is not None:
            return self._clock.now_iso()
        return SystemClock().now_iso()

    def _append_history(
        self,
        *,
        candidate_id: str,
        cohort: CohortKey,
        from_stage: str | None,
        to_stage: str,
        recorded_at: str,
        reason: str,
        actor: str,
        policy_revision: str | None,
        resolved_release: str | None,
        requested_alias: str | None,
        suspect_cohort: bool = False,
        capability_recheck_required: bool = False,
        incident_code: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LifecycleHistoryEntry:
        self._history_seq += 1
        entry = LifecycleHistoryEntry(
            entry_id=f"lc-{self._history_seq:06d}",
            candidate_id=candidate_id,
            cohort=cohort,
            from_stage=from_stage,
            to_stage=to_stage,
            recorded_at=recorded_at,
            reason=reason,
            actor=actor,
            policy_revision=policy_revision,
            resolved_release=resolved_release,
            requested_alias=requested_alias,
            suspect_cohort=suspect_cohort,
            capability_recheck_required=capability_recheck_required,
            incident_code=incident_code,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._history.append(entry)
        return entry

    def get_record(self, candidate_id: str, cohort: CohortKey) -> CandidateLifecycleRecord | None:
        return self._records.get((candidate_id, cohort))

    def list_records(
        self,
        *,
        candidate_id: str | None = None,
        cohort: CohortKey | None = None,
        lifecycle: str | None = None,
    ) -> tuple[CandidateLifecycleRecord, ...]:
        out: list[CandidateLifecycleRecord] = []
        for (cid, coh), rec in self._records.items():
            if candidate_id is not None and cid != candidate_id:
                continue
            if cohort is not None and coh != cohort:
                continue
            if lifecycle is not None and rec.lifecycle != lifecycle:
                continue
            out.append(rec)
        return tuple(out)

    def get_history(
        self,
        *,
        candidate_id: str | None = None,
        cohort: CohortKey | None = None,
    ) -> tuple[LifecycleHistoryEntry, ...]:
        return tuple(
            entry
            for entry in self._history
            if (candidate_id is None or entry.candidate_id == candidate_id)
            and (cohort is None or entry.cohort == cohort)
        )

    def get_traffic_cap(self, candidate_id: str, cohort: CohortKey) -> float:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            return 0.0
        return rec.effective_traffic_cap

    def get_spend_cap_micros(self, candidate_id: str, cohort: CohortKey) -> int:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            return 0
        return rec.effective_spend_cap_micros

    def register_candidate(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        policy_revision: str,
        stage: str = "discovered",
        requested_alias: str | None = None,
        resolved_release: str | None = None,
        model_family: str | None = None,
        harness: str | None = None,
        effort: str | None = None,
        segment: str | None = None,
        cli_version: str | None = None,
        prompt_revision: str | None = None,
        skill_revisions: Mapping[str, str] | None = None,
        baseline_candidate_id: str | None = None,
        reason: str = "registered",
        actor: str = "lifecycle_manager",
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        cid = _require_non_empty(candidate_id, "candidate_id")
        pol_rev = _require_non_empty(policy_revision, "policy_revision")
        if stage not in {"discovered", "active"}:
            raise ContractError(
                f"Initial registration stage must be 'discovered' or 'active' baseline, got {stage!r}"
            )
        if (cid, cohort) in self._records:
            raise ContractError(f"Candidate {cid!r} already registered for cohort {cohort.to_dict()}")
        recorded_at = self._now_iso(now)
        rec = CandidateLifecycleRecord(
            candidate_id=cid,
            cohort=cohort,
            lifecycle=stage,
            policy_revision=pol_rev,
            requested_alias=requested_alias,
            resolved_release=resolved_release,
            model_family=model_family,
            harness=harness,
            effort=effort,
            segment=segment,
            cli_version=cli_version,
            prompt_revision=prompt_revision,
            skill_revisions=dict(skill_revisions) if skill_revisions is not None else {},
            baseline_candidate_id=baseline_candidate_id,
            created_at=recorded_at,
            updated_at=recorded_at,
        )
        self._records[(cid, cohort)] = rec
        if stage == "active" and cohort not in self._last_known_good:
            self._last_known_good[cohort] = LastKnownGoodRecord(
                cohort=cohort,
                candidate_id=cid,
                policy_revision=pol_rev,
                recorded_at=recorded_at,
                resolved_release=resolved_release,
            )
        self._append_history(
            candidate_id=cid,
            cohort=cohort,
            from_stage=None,
            to_stage=stage,
            recorded_at=recorded_at,
            reason=reason,
            actor=actor,
            policy_revision=pol_rev,
            resolved_release=resolved_release,
            requested_alias=requested_alias,
        )
        return rec

    def _start_epoch(self, rec: CandidateLifecycleRecord) -> CandidateLifecycleRecord:
        if rec.suspect_cohort or rec.capability_recheck_required:
            raise ContractError("Capability recheck required before canary")
        self._epochs[(rec.candidate_id, rec.cohort)] = _CanaryEpoch()
        return replace(
            rec, assigned_canary_calls=0, spent_micros=0, consumed_usage_draw=0.0,
            consumed_tokens=0, last_promotion_result=None,
        )

    def transition(
        self,
        candidate_id: str,
        cohort: CohortKey,
        target_stage: str,
        *,
        guardrails: CanaryGuardrails | None = None,
        reason: str = "stage_transition",
        actor: str = "lifecycle_manager",
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        if target_stage not in ALLOWED_LIFECYCLES:
            raise ContractError(f"Unsupported lifecycle {target_stage!r}")
        if target_stage not in _ALLOWED_TRANSITIONS[rec.lifecycle]:
            raise ContractError(
                f"Invalid lifecycle transition {rec.lifecycle!r} -> {target_stage!r} for {candidate_id!r}"
            )
        effective_guardrails = guardrails if guardrails is not None else rec.guardrails
        if target_stage == "canary" and effective_guardrails is None:
            raise ContractError("Cannot transition to 'canary' without complete CanaryGuardrails")
        if target_stage == "active" and rec.lifecycle == "canary":
            raise ContractError("Use evaluate_promotion(...) to promote 'canary' -> 'active'")

        recorded_at = self._now_iso(now)
        if target_stage == "canary":
            rec = self._start_epoch(rec)
        updated = replace(
            rec,
            lifecycle=target_stage,
            guardrails=effective_guardrails,
            updated_at=recorded_at,
        )
        self._records[(candidate_id, cohort)] = updated
        self._append_history(
            candidate_id=candidate_id,
            cohort=cohort,
            from_stage=rec.lifecycle,
            to_stage=target_stage,
            recorded_at=recorded_at,
            reason=reason,
            actor=actor,
            policy_revision=rec.policy_revision,
            resolved_release=rec.resolved_release,
            requested_alias=rec.requested_alias,
            suspect_cohort=updated.suspect_cohort,
            capability_recheck_required=updated.capability_recheck_required,
        )
        return updated

    def enable_canary(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        guardrails: CanaryGuardrails | None,
        baseline_candidate_id: str | None = None,
        reason: str = "canary_enabled",
        actor: str = "lifecycle_manager",
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        if guardrails is None or not isinstance(guardrails, CanaryGuardrails):
            raise ContractError("Complete CanaryGuardrails required before enabling canary")
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        if rec.lifecycle != "shadow":
            raise ContractError(
                f"Candidate {candidate_id!r} must be in 'shadow' before enabling canary, got {rec.lifecycle!r}"
            )
        recorded_at = self._now_iso(now)
        updated = replace(
            self._start_epoch(rec),
            lifecycle="canary",
            guardrails=guardrails,
            baseline_candidate_id=(
                baseline_candidate_id if baseline_candidate_id is not None else rec.baseline_candidate_id
            ),
            updated_at=recorded_at,
        )
        self._records[(candidate_id, cohort)] = updated
        self._append_history(
            candidate_id=candidate_id,
            cohort=cohort,
            from_stage=rec.lifecycle,
            to_stage="canary",
            recorded_at=recorded_at,
            reason=reason,
            actor=actor,
            policy_revision=rec.policy_revision,
            resolved_release=rec.resolved_release,
            requested_alias=rec.requested_alias,
            metadata={"guardrails": guardrails.to_dict()},
        )
        return updated

    def record_canary_usage(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        spend_micros: int | None = None,
        work_unit_id: str | None = None,
        project_id: str | None = None,
        job_id: str | None = None,
        policy_revision: str | None = None,
        usage_draw: float = 0.0,
        tokens: int = 0,
        calls: int = 0,
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        add_spend = _require_int(0 if spend_micros is None else spend_micros, "spend_micros", min_value=0)
        add_draw = _require_finite_number(usage_draw, "usage_draw", min_value=0.0)
        add_tokens = _require_int(tokens, "tokens", min_value=0)
        add_calls = _require_int(calls, "calls", min_value=0)
        epoch = self._epochs.get((candidate_id, cohort))
        if spend_micros is not None and epoch is not None:
            identity = (project_id, job_id, work_unit_id, policy_revision)
            pending = [
                key for key in epoch.estimates
                if all(value is None or value == part for value, part in zip(identity, key, strict=True))
            ]
            if len(pending) > 1:
                raise ContractError("Ambiguous estimate for canary spending")
            if pending:
                add_spend -= epoch.estimates.pop(pending[0])
        updated = replace(
            rec,
            assigned_canary_calls=rec.assigned_canary_calls + add_calls,
            spent_micros=rec.spent_micros + add_spend,
            consumed_usage_draw=rec.consumed_usage_draw + add_draw,
            consumed_tokens=rec.consumed_tokens + add_tokens,
            updated_at=self._now_iso(now),
        )
        self._records[(candidate_id, cohort)] = updated
        return updated

    def assign_traffic(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        cohort: CohortKey | None = None,
        candidate_id: str | None = None,
        baseline_candidate_id: str | None = None,
        estimated_spend_micros: int = 0,
        estimated_usage_draw: float = 0.0,
        now: datetime.datetime | None = None,
    ) -> CanaryAssignment:
        est_spend = _require_int(estimated_spend_micros, "estimated_spend_micros", min_value=0)
        est_draw = _require_finite_number(estimated_usage_draw, "estimated_usage_draw", min_value=0.0)
        eval_now = now if now is not None else (
            self._clock.now() if self._clock is not None else parse_utc(snapshot.generated_at)
        )
        recorded_at = format_utc(eval_now)
        if eval_now >= parse_utc(snapshot.valid_until):
            return CanaryAssignment(
                work_unit_id=task.work_unit_id,
                cohort=cohort,
                assigned_to_canary=False,
                selected_candidate_id=None,
                baseline_candidate_id=baseline_candidate_id,
                canary_candidate_id=candidate_id,
                assignment_probability=0.0,
                canary_probability=0.0,
                hash_bucket=None,
                traffic_cap=0.0,
                spend_cap_micros=0,
                remaining_spend_micros=0,
                reason="snapshot_expired",
                policy_revision=policy.policy_revision,
                snapshot_revision=snapshot.revision,
                recorded_at=recorded_at,
                experiment_assignment=None,
            )

        candidates_by_id = {cand.candidate_id: cand for cand in snapshot.candidates}
        matching_records: list[CandidateLifecycleRecord] = []
        for rec in self._records.values():
            if candidate_id is not None and rec.candidate_id != candidate_id:
                continue
            if cohort is not None:
                if rec.cohort == cohort:
                    matching_records.append(rec)
            elif rec.cohort.matches(task, candidates_by_id.get(rec.candidate_id)):
                matching_records.append(rec)

        matching_records.sort(
            key=lambda r: (
                -r.cohort.specificity,
                0 if r.lifecycle == "canary" else 1,
                r.candidate_id,
            )
        )
        canary_rec = matching_records[0] if matching_records and matching_records[0].lifecycle == "canary" else None
        target_cohort = cohort if cohort is not None else (
            canary_rec.cohort if canary_rec is not None else (
                matching_records[0].cohort if matching_records else None
            )
        )
        explicit_base = baseline_candidate_id or (
            canary_rec.baseline_candidate_id if canary_rec is not None else None
        )
        resolved_baseline = self._resolve_baseline_candidate_id(
            task=task,
            policy=policy,
            snapshot=snapshot,
            cohort=target_cohort,
            explicit_baseline=explicit_base,
            exclude_candidate_id=canary_rec.candidate_id if canary_rec is not None else candidate_id,
            now=eval_now,
        )

        def _blocked(reason: str, *, cand: str | None = None, cap: float = 0.0, spend_cap: int = 0, rem_spend: int = 0) -> CanaryAssignment:
            return CanaryAssignment(
                work_unit_id=task.work_unit_id,
                cohort=target_cohort,
                assigned_to_canary=False,
                selected_candidate_id=resolved_baseline,
                baseline_candidate_id=resolved_baseline,
                canary_candidate_id=cand,
                assignment_probability=1.0 if resolved_baseline is not None else 0.0,
                canary_probability=0.0,
                hash_bucket=None,
                traffic_cap=cap,
                spend_cap_micros=spend_cap,
                remaining_spend_micros=rem_spend,
                reason=reason,
                policy_revision=policy.policy_revision,
                snapshot_revision=snapshot.revision,
                recorded_at=recorded_at,
                experiment_assignment=None,
            )

        if canary_rec is None:
            if matching_records:
                first = matching_records[0]
                return _blocked(f"lifecycle_{first.lifecycle}", cand=first.candidate_id)
            return _blocked("no_eligible_canary", cand=candidate_id)

        if canary_rec.guardrails is None:
            return _blocked("missing_guardrails", cand=canary_rec.candidate_id)

        guardrails = canary_rec.guardrails
        rem_spend = max(0, guardrails.spend_cap_micros - canary_rec.spent_micros)

        if canary_rec.suspect_cohort or canary_rec.capability_recheck_required:
            return _blocked(
                "suspect_cohort_suspended",
                cand=canary_rec.candidate_id,
                cap=guardrails.traffic_cap,
                spend_cap=guardrails.spend_cap_micros,
                rem_spend=rem_spend,
            )

        if not is_experiment_eligible(task, policy):
            return _blocked(
                "experiment_not_eligible",
                cand=canary_rec.candidate_id,
                cap=guardrails.traffic_cap,
                spend_cap=guardrails.spend_cap_micros,
                rem_spend=rem_spend,
            )

        if policy.strict_pin is not None and policy.strict_pin != canary_rec.candidate_id:
            return _blocked(
                "strict_pin_active",
                cand=canary_rec.candidate_id,
                cap=guardrails.traffic_cap,
                spend_cap=guardrails.spend_cap_micros,
                rem_spend=rem_spend,
            )

        snap_cand = candidates_by_id.get(canary_rec.candidate_id)
        snap_cand, gate_failure = self._check_canary_snapshot_and_gate(
            canary_rec=canary_rec,
            task=task,
            policy=policy,
            snapshot=snapshot,
            snap_cand=snap_cand,
            eval_now=eval_now,
        )
        if snap_cand is None or gate_failure is not None:
            return _blocked(
                gate_failure or "gate_failed",
                cand=canary_rec.candidate_id,
                cap=guardrails.traffic_cap,
                spend_cap=guardrails.spend_cap_micros,
                rem_spend=rem_spend,
            )

        if (snap_cand.cost_tier == "paid_api" or est_spend > 0) and guardrails.spend_cap_micros == 0:
            return _blocked(
                "paid_spend_not_bounded",
                cand=canary_rec.candidate_id,
                cap=guardrails.traffic_cap,
                spend_cap=guardrails.spend_cap_micros,
                rem_spend=0,
            )

        epoch = self._epochs[(canary_rec.candidate_id, canary_rec.cohort)]
        assignment_key = (task.project_id, task.job_id, task.work_unit_id, policy.policy_revision)
        already_assigned = epoch.assignments.get(assignment_key)

        if already_assigned is None:
            budget_failure = self._check_canary_budgets(
                canary_rec=canary_rec,
                guardrails=guardrails,
                policy=policy,
                est_spend=est_spend,
                est_draw=est_draw,
            )
            if budget_failure is not None:
                return _blocked(
                    budget_failure,
                    cand=canary_rec.candidate_id,
                    cap=guardrails.traffic_cap,
                    spend_cap=guardrails.spend_cap_micros,
                    rem_spend=rem_spend,
                )

        seed = {
            "project_id": task.project_id,
            "job_id": task.job_id,
            "work_unit_id": task.work_unit_id,
            "cohort": canary_rec.cohort.to_dict(),
            "candidate_id": canary_rec.candidate_id,
            "policy_revision": policy.policy_revision,
        }
        hash_bucket = int(canonical_payload_hash(seed)[:16], 16) / float(16**16)
        in_canary = already_assigned if already_assigned is not None else (hash_bucket < guardrails.traffic_cap)

        if in_canary:
            if already_assigned is None:
                epoch.assignments[assignment_key] = True
                epoch.estimates[assignment_key] = est_spend
                new_spent = canary_rec.spent_micros + est_spend
                updated_rec = replace(
                    canary_rec,
                    assigned_canary_calls=canary_rec.assigned_canary_calls + 1,
                    spent_micros=new_spent,
                    consumed_usage_draw=canary_rec.consumed_usage_draw + est_draw,
                    updated_at=recorded_at,
                )
                self._records[(canary_rec.candidate_id, canary_rec.cohort)] = updated_rec
            else:
                new_spent = canary_rec.spent_micros
            rem_after = max(0, guardrails.spend_cap_micros - new_spent)
            exp_payload = {
                "canary_candidate_id": canary_rec.candidate_id,
                "baseline_candidate_id": resolved_baseline,
                "cohort": canary_rec.cohort.to_dict(),
                "assignment_probability": guardrails.traffic_cap,
                "hash_bucket": hash_bucket,
                "traffic_cap": guardrails.traffic_cap,
                "spend_cap_micros": guardrails.spend_cap_micros,
            }
            return CanaryAssignment(
                work_unit_id=task.work_unit_id,
                cohort=canary_rec.cohort,
                assigned_to_canary=True,
                selected_candidate_id=canary_rec.candidate_id,
                baseline_candidate_id=resolved_baseline,
                canary_candidate_id=canary_rec.candidate_id,
                assignment_probability=guardrails.traffic_cap,
                canary_probability=guardrails.traffic_cap,
                hash_bucket=hash_bucket,
                traffic_cap=guardrails.traffic_cap,
                spend_cap_micros=guardrails.spend_cap_micros,
                remaining_spend_micros=rem_after,
                reason="canary_assigned",
                policy_revision=policy.policy_revision,
                snapshot_revision=snapshot.revision,
                recorded_at=recorded_at,
                experiment_assignment=exp_payload,
            )

        if already_assigned is None:
            epoch.assignments[assignment_key] = False
        return CanaryAssignment(
            work_unit_id=task.work_unit_id,
            cohort=canary_rec.cohort,
            assigned_to_canary=False,
            selected_candidate_id=resolved_baseline,
            baseline_candidate_id=resolved_baseline,
            canary_candidate_id=canary_rec.candidate_id,
            assignment_probability=round(1.0 - guardrails.traffic_cap, 12),
            canary_probability=guardrails.traffic_cap,
            hash_bucket=hash_bucket,
            traffic_cap=guardrails.traffic_cap,
            spend_cap_micros=guardrails.spend_cap_micros,
            remaining_spend_micros=rem_spend,
            reason="randomized_control",
            policy_revision=policy.policy_revision,
            snapshot_revision=snapshot.revision,
            recorded_at=recorded_at,
            experiment_assignment=None,
        )

    def _check_canary_snapshot_and_gate(
        self,
        *,
        canary_rec: CandidateLifecycleRecord,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        snap_cand: CatalogCandidate | None,
        eval_now: datetime.datetime,
    ) -> tuple[CatalogCandidate | None, str | None]:
        if snap_cand is None:
            return None, "candidate_not_in_snapshot"
        if not snap_cand.enabled:
            return None, "candidate_disabled"
        if snap_cand.lifecycle in {"discovered", "probing", "shadow", "degraded", "deprecated", "retired"}:
            return None, f"snapshot_lifecycle_{snap_cand.lifecycle}"
        gated_cand = replace(snap_cand, lifecycle="canary")
        gate_meta = self._gate_engine.evaluate(
            task,
            policy,
            replace(snapshot, candidates=(gated_cand,)),
            now=eval_now,
            priors=self._priors,
        )
        gate_ev = gate_meta.evaluation_for(canary_rec.candidate_id)
        if gate_ev is None or not gate_ev.passed:
            reason = gate_ev.hard_reasons[0] if gate_ev is not None and gate_ev.hard_reasons else "gate_failed"
            return None, reason
        return snap_cand, None

    @staticmethod
    def _check_canary_budgets(
        *,
        canary_rec: CandidateLifecycleRecord,
        guardrails: CanaryGuardrails,
        policy: ProjectPolicyV1,
        est_spend: int,
        est_draw: float,
    ) -> str | None:
        if guardrails.max_eval_calls is not None and canary_rec.assigned_canary_calls >= guardrails.max_eval_calls:
            return "traffic_cap_exhausted"
        if policy.eval_budget_calls is not None and canary_rec.assigned_canary_calls >= policy.eval_budget_calls:
            return "eval_budget_calls_exhausted"
        if policy.eval_budget_tokens is not None and canary_rec.consumed_tokens >= policy.eval_budget_tokens:
            return "eval_budget_tokens_exhausted"
        if (
            canary_rec.consumed_usage_draw >= guardrails.max_usage_draw
            or canary_rec.consumed_usage_draw + est_draw > guardrails.max_usage_draw
        ):
            return "usage_draw_cap_exceeded"
        if guardrails.spend_cap_micros > 0 and (
            canary_rec.spent_micros >= guardrails.spend_cap_micros
            or canary_rec.spent_micros + est_spend > guardrails.spend_cap_micros
        ):
            return "spend_cap_exhausted"
        return None

    def _resolve_baseline_candidate_id(
        self,
        *,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        cohort: CohortKey | None,
        explicit_baseline: str | None,
        exclude_candidate_id: str | None,
        now: datetime.datetime,
    ) -> str | None:
        filtered_cands: list[CatalogCandidate] = []
        for cand in snapshot.candidates:
            if exclude_candidate_id is not None and cand.candidate_id == exclude_candidate_id:
                continue
            if cohort is not None:
                rec = self._records.get((cand.candidate_id, cohort))
                if rec is not None and rec.lifecycle != "active":
                    continue
            filtered_cands.append(cand)
        filtered_snap = replace(snapshot, candidates=tuple(filtered_cands))
        gate_meta = self._gate_engine.evaluate(task, policy, filtered_snap, now=now, priors=self._priors)
        if explicit_baseline is not None and explicit_baseline != exclude_candidate_id:
            ev = gate_meta.evaluation_for(explicit_baseline)
            if ev is not None and ev.passed:
                return explicit_baseline
        active_passing = [
            ev.candidate_id
            for ev in gate_meta.evaluations
            if ev.passed and ev.candidate.lifecycle == "active"
        ]
        if policy.strict_pin is not None and policy.strict_pin in active_passing:
            return policy.strict_pin
        for pref in policy.ordered_preferences:
            if pref in active_passing:
                return pref
        return active_passing[0] if active_passing else None

    def register_last_known_good(
        self,
        cohort: CohortKey,
        *,
        candidate_id: str,
        policy: ProjectPolicyV1 | None = None,
        policy_revision: str | None = None,
        resolved_release: str | None = None,
        required_capabilities: Sequence[str] = (),
        task_risk: str = "medium",
        now: datetime.datetime | None = None,
    ) -> LastKnownGoodRecord:
        cid = _require_non_empty(candidate_id, "candidate_id")
        pol_rev = policy.policy_revision if policy is not None else _require_non_empty(
            policy_revision or "", "policy_revision"
        )
        lkg = LastKnownGoodRecord(
            cohort=cohort,
            candidate_id=cid,
            policy_revision=pol_rev,
            policy=policy,
            recorded_at=self._now_iso(now),
            resolved_release=resolved_release,
            required_capabilities=tuple(required_capabilities),
            task_risk=task_risk,
        )
        self._last_known_good[cohort] = lkg
        return lkg

    def get_last_known_good(self, cohort: CohortKey) -> LastKnownGoodRecord | None:
        return self._last_known_good.get(cohort)

    def filter_snapshot_for_cohort(self, snapshot: SnapshotV1, cohort: CohortKey) -> SnapshotV1:
        updated_candidates = tuple(
            replace(cand, lifecycle=rec.lifecycle)
            if (rec := self._records.get((cand.candidate_id, cohort))) is not None
            else cand
            for cand in snapshot.candidates
        )
        return replace(snapshot, candidates=updated_candidates)

    def evaluate_promotion(
        self,
        candidate_id: str,
        cohort: CohortKey,
        metrics: CanaryEvaluationMetrics | Mapping[str, Any],
        *,
        actor: str = "lifecycle_manager",
        now: datetime.datetime | None = None,
    ) -> CanaryEvaluationResult:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        parsed = CanaryEvaluationMetrics.from_dict(metrics) if isinstance(metrics, Mapping) else metrics
        evaluated_at = self._now_iso(now)
        net_gain = parsed.canary_net_outcome - parsed.baseline_net_outcome

        if rec.lifecycle != "canary":
            return CanaryEvaluationResult(
                candidate_id=candidate_id,
                cohort=cohort,
                promoted=False,
                previous_lifecycle=rec.lifecycle,
                new_lifecycle=rec.lifecycle,
                baseline_preserved=True,
                sample_count=parsed.sample_count,
                min_samples=rec.guardrails.min_samples if rec.guardrails is not None else 0,
                net_gain=net_gain,
                guardrail_failures=(f"lifecycle_not_canary:{rec.lifecycle}",),
                reason=f"cannot_promote_from_{rec.lifecycle}",
                evaluated_at=evaluated_at,
                suspect_cohort=rec.suspect_cohort,
                recheck_triggered=rec.capability_recheck_required,
            )

        if rec.guardrails is None:
            return CanaryEvaluationResult(
                candidate_id=candidate_id,
                cohort=cohort,
                promoted=False,
                previous_lifecycle=rec.lifecycle,
                new_lifecycle=rec.lifecycle,
                baseline_preserved=True,
                sample_count=parsed.sample_count,
                min_samples=0,
                net_gain=net_gain,
                guardrail_failures=("missing_guardrails",),
                reason="missing_guardrails",
                evaluated_at=evaluated_at,
                suspect_cohort=rec.suspect_cohort,
                recheck_triggered=rec.capability_recheck_required,
            )

        guardrails = rec.guardrails
        failures: list[str] = []

        if parsed.sample_count < guardrails.min_samples:
            failures.append("insufficient_samples")
        if parsed.baseline_sample_count is not None and parsed.baseline_sample_count < guardrails.min_samples:
            failures.append("insufficient_baseline_samples")
        if parsed.uncertainty > guardrails.max_uncertainty:
            failures.append("uncertainty_exceeded")

        if isinstance(guardrails.quality_floor, str):
            seg = parsed.candidate_segment or rec.segment
            if seg is None and rec.model_family is not None:
                seg = self._priors.segment_for(rec.model_family)
            if not meets_quality_floor(seg, guardrails.quality_floor):
                failures.append("below_quality_floor")
        elif parsed.canary_acceptance_rate < float(guardrails.quality_floor):
            failures.append("below_quality_floor")

        if parsed.critical_defect_count > 0:
            failures.append("critical_defect_observed")
        if parsed.defect_rate > guardrails.max_defect_rate:
            failures.append("defect_rate_exceeded")
        if parsed.latency_ms > guardrails.max_latency_ms:
            failures.append("latency_limit_exceeded")
        if max(rec.consumed_usage_draw, parsed.usage_draw) > guardrails.max_usage_draw:
            failures.append("usage_draw_exceeded")
        if max(parsed.spent_micros, rec.spent_micros) > guardrails.spend_cap_micros:
            failures.append("spend_cap_exceeded")
        if net_gain <= 0.0 or net_gain < guardrails.min_net_gain:
            failures.append("no_net_outcome_gain")

        configured_rollbacks = {c.strip().lower() for c in guardrails.rollback_conditions}
        rollback_triggered = rec.suspect_cohort or rec.capability_recheck_required
        for failure in failures:
            aliases = _ROLLBACK_CONDITION_ALIASES.get(failure, frozenset())
            if configured_rollbacks & aliases:
                rollback_triggered = True
                break

        if rollback_triggered:
            recheck_reasons = rec.recheck_reasons + tuple(f for f in failures if f not in rec.recheck_reasons)
            result = CanaryEvaluationResult(
                candidate_id=candidate_id,
                cohort=cohort,
                promoted=False,
                previous_lifecycle="canary",
                new_lifecycle="degraded",
                baseline_preserved=True,
                sample_count=parsed.sample_count,
                min_samples=guardrails.min_samples,
                net_gain=net_gain,
                guardrail_failures=tuple(failures),
                reason=f"rollback_triggered:{','.join(failures) or 'suspect_cohort'}",
                evaluated_at=evaluated_at,
                suspect_cohort=True,
                recheck_triggered=True,
            )
            degraded_rec = replace(
                rec,
                lifecycle="degraded",
                suspect_cohort=True,
                capability_recheck_required=True,
                recheck_reasons=recheck_reasons,
                last_incident_reason=result.reason,
                last_promotion_result=result,
                updated_at=evaluated_at,
            )
            self._records[(candidate_id, cohort)] = degraded_rec
            self._append_history(
                candidate_id=candidate_id,
                cohort=cohort,
                from_stage="canary",
                to_stage="degraded",
                recorded_at=evaluated_at,
                reason=result.reason,
                actor=actor,
                policy_revision=rec.policy_revision,
                resolved_release=rec.resolved_release,
                requested_alias=rec.requested_alias,
                suspect_cohort=True,
                capability_recheck_required=True,
                incident_code="canary_guardrail_breach",
                metadata=result.to_dict(),
            )
            return result

        if failures:
            result = CanaryEvaluationResult(
                candidate_id=candidate_id,
                cohort=cohort,
                promoted=False,
                previous_lifecycle="canary",
                new_lifecycle="canary",
                baseline_preserved=True,
                sample_count=parsed.sample_count,
                min_samples=guardrails.min_samples,
                net_gain=net_gain,
                guardrail_failures=tuple(failures),
                reason=f"promotion_blocked:{','.join(failures)}",
                evaluated_at=evaluated_at,
            )
            self._records[(candidate_id, cohort)] = replace(
                rec,
                last_promotion_result=result,
                updated_at=evaluated_at,
            )
            return result

        if rec.baseline_candidate_id is not None and cohort not in self._last_known_good:
            base_rec = self._records.get((rec.baseline_candidate_id, cohort))
            self._last_known_good[cohort] = LastKnownGoodRecord(
                cohort=cohort,
                candidate_id=rec.baseline_candidate_id,
                policy_revision=base_rec.policy_revision if base_rec is not None else rec.policy_revision,
                recorded_at=evaluated_at,
                resolved_release=base_rec.resolved_release if base_rec is not None else None,
            )

        result = CanaryEvaluationResult(
            candidate_id=candidate_id,
            cohort=cohort,
            promoted=True,
            previous_lifecycle="canary",
            new_lifecycle="active",
            baseline_preserved=False,
            sample_count=parsed.sample_count,
            min_samples=guardrails.min_samples,
            net_gain=net_gain,
            guardrail_failures=(),
            reason="canary_promoted_to_active",
            evaluated_at=evaluated_at,
        )
        promoted_rec = replace(
            rec,
            lifecycle="active",
            last_promotion_result=result,
            updated_at=evaluated_at,
        )
        self._records[(candidate_id, cohort)] = promoted_rec
        self._append_history(
            candidate_id=candidate_id,
            cohort=cohort,
            from_stage="canary",
            to_stage="active",
            recorded_at=evaluated_at,
            reason="canary_promoted_to_active",
            actor=actor,
            policy_revision=rec.policy_revision,
            resolved_release=rec.resolved_release,
            requested_alias=rec.requested_alias,
            metadata=result.to_dict(),
        )
        return result

    def _suspend_cohort_record(
        self,
        rec: CandidateLifecycleRecord,
        *,
        reason: str,
        incident_code: str,
        trigger_recheck: bool,
        actor: str,
        recorded_at: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> CandidateLifecycleRecord:
        target_stage = rec.lifecycle if rec.lifecycle in NO_NEW_WORK_LIFECYCLES else "degraded"
        existing_reasons = list(rec.recheck_reasons)
        if reason not in existing_reasons:
            existing_reasons.append(reason)
        if target_stage == "canary":
            rec = self._start_epoch(rec)
        updated = replace(
            rec,
            lifecycle=target_stage,
            suspect_cohort=True,
            capability_recheck_required=rec.capability_recheck_required or trigger_recheck,
            recheck_reasons=tuple(existing_reasons),
            last_incident_reason=reason,
            updated_at=recorded_at,
        )
        self._records[(rec.candidate_id, rec.cohort)] = updated
        self._append_history(
            candidate_id=rec.candidate_id,
            cohort=rec.cohort,
            from_stage=rec.lifecycle,
            to_stage=target_stage,
            recorded_at=recorded_at,
            reason=reason,
            actor=actor,
            policy_revision=rec.policy_revision,
            resolved_release=rec.resolved_release,
            requested_alias=rec.requested_alias,
            suspect_cohort=True,
            capability_recheck_required=updated.capability_recheck_required,
            incident_code=incident_code,
            metadata=metadata,
        )
        return updated

    def report_incident(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        severity: str = "critical",
        reason: str,
        incident_code: str = "critical_defect",
        trigger_recheck: bool = True,
        actor: str = "monitor",
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        norm_severity = _require_non_empty(severity, "severity").lower()
        if norm_severity not in {"low", "medium", "high", "critical"}:
            raise ContractError(f"Unsupported incident severity {severity!r}")
        cleaned_reason = _require_non_empty(reason, "reason")
        cleaned_code = _require_non_empty(incident_code, "incident_code")
        recorded_at = self._now_iso(now)
        return self._suspend_cohort_record(
            rec,
            reason=cleaned_reason,
            incident_code=cleaned_code,
            trigger_recheck=trigger_recheck,
            actor=actor,
            recorded_at=recorded_at,
            metadata={"severity": norm_severity},
        )

    def detect_silent_alias_regression(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        snapshot: SnapshotV1 | None = None,
        observed_resolved_release: str | None = None,
        observed_cli_version: str | None = None,
        observed_prompt_revision: str | None = None,
        observed_skill_revisions: Mapping[str, str] | None = None,
        observed_metrics: CanaryEvaluationMetrics | Mapping[str, Any] | None = None,
        max_acceptance_drop: float = 0.10,
        actor: str = "monitor",
        now: datetime.datetime | None = None,
    ) -> AliasRegressionReport:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        drop_limit = _require_finite_number(
            max_acceptance_drop, "max_acceptance_drop", min_value=0.0, max_value=1.0
        )
        eval_now = now if now is not None else (
            self._clock.now() if self._clock is not None else (
                parse_utc(snapshot.generated_at) if snapshot is not None else SystemClock().now()
            )
        )
        recorded_at = format_utc(eval_now)

        snap_cand = (
            next((c for c in snapshot.candidates if c.candidate_id == candidate_id), None)
            if snapshot is not None
            else None
        )
        reasons: list[str] = []
        alias_shifted = False
        regression_detected = False

        obs_release = (
            observed_resolved_release
            if observed_resolved_release is not None
            else (snap_cand.identity.resolved_release if snap_cand is not None else None)
        )
        if rec.resolved_release is not None and (snapshot is not None or obs_release is not None) and obs_release != rec.resolved_release:
            alias_shifted = True
            reasons.append(f"silent_alias_shift:{rec.resolved_release}->{obs_release}")

        obs_cli = (
            observed_cli_version
            if observed_cli_version is not None
            else (snap_cand.identity.cli_version if snap_cand is not None else None)
        )
        if rec.cli_version is not None and (snapshot is not None or obs_cli is not None) and obs_cli != rec.cli_version:
            alias_shifted = True
            reasons.append(f"cli_version_drift:{rec.cli_version}->{obs_cli}")

        obs_prompt = (
            observed_prompt_revision
            if observed_prompt_revision is not None
            else (snap_cand.identity.prompt_revision if snap_cand is not None else None)
        )
        if rec.prompt_revision is not None and (snapshot is not None or obs_prompt is not None) and obs_prompt != rec.prompt_revision:
            alias_shifted = True
            reasons.append(f"prompt_revision_drift:{rec.prompt_revision}->{obs_prompt}")

        obs_skills = (
            dict(observed_skill_revisions)
            if observed_skill_revisions is not None
            else (dict(snap_cand.identity.skill_revisions) if snap_cand is not None else None)
        )
        if rec.skill_revisions and (snapshot is not None or obs_skills is not None) and obs_skills != rec.skill_revisions:
            alias_shifted = True
            reasons.append("skill_revision_drift")

        if observed_metrics is not None:
            parsed = (
                CanaryEvaluationMetrics.from_dict(observed_metrics)
                if isinstance(observed_metrics, Mapping)
                else observed_metrics
            )
            if parsed.critical_defect_count > 0:
                regression_detected = True
                reasons.append("critical_defect_observed")
            min_samples = rec.guardrails.min_samples if rec.guardrails else 5
            max_uncertainty = rec.guardrails.max_uncertainty if rec.guardrails else 0.2
            reliable = (
                parsed.sample_count >= min_samples and parsed.uncertainty <= max_uncertainty
                and (parsed.baseline_sample_count is None or parsed.baseline_sample_count >= min_samples)
            )
            if reliable and rec.guardrails is not None:
                if parsed.defect_rate > rec.guardrails.max_defect_rate:
                    regression_detected = True
                    reasons.append("defect_rate_exceeded")
                if parsed.latency_ms > rec.guardrails.max_latency_ms:
                    regression_detected = True
                    reasons.append("latency_limit_exceeded")
            if reliable and (
                parsed.baseline_acceptance_rate - parsed.canary_acceptance_rate > drop_limit
            ):
                regression_detected = True
                reasons.append("unexplained_acceptance_regression")

        detected = alias_shifted or regression_detected
        if detected:
            reason_str = ",".join(reasons)
            updated = self._suspend_cohort_record(
                rec,
                reason=reason_str,
                incident_code="silent_alias_regression",
                trigger_recheck=True,
                actor=actor,
                recorded_at=recorded_at,
                metadata={
                    "alias_shifted": alias_shifted,
                    "regression_detected": regression_detected,
                    "reasons": reasons,
                },
            )
            return AliasRegressionReport(
                candidate_id=candidate_id,
                cohort=cohort,
                detected=True,
                suspended=True,
                alias_shifted=alias_shifted,
                regression_detected=regression_detected,
                suspect_cohort=updated.suspect_cohort,
                capability_recheck_required=updated.capability_recheck_required,
                reasons=tuple(reasons),
                record=updated,
                evaluated_at=recorded_at,
            )

        return AliasRegressionReport(
            candidate_id=candidate_id,
            cohort=cohort,
            detected=False,
            suspended=False,
            alias_shifted=False,
            regression_detected=False,
            suspect_cohort=rec.suspect_cohort,
            capability_recheck_required=rec.capability_recheck_required,
            reasons=(),
            record=rec,
            evaluated_at=recorded_at,
        )

    def rollback_to_last_known_good(
        self,
        cohort: CohortKey,
        snapshot: SnapshotV1,
        policy: ProjectPolicyV1,
        *,
        task: TaskDescriptionV1 | None = None,
        suspend_active_candidate_id: str | None = None,
        actor: str = "rollback_controller",
        now: datetime.datetime | None = None,
    ) -> RollbackResult:
        eval_now = now if now is not None else (
            self._clock.now() if self._clock is not None else parse_utc(snapshot.generated_at)
        )
        evaluated_at = format_utc(eval_now)
        lkg = self._last_known_good.get(cohort)

        def _refused(
            reason: str,
            hard_reasons: tuple[str, ...],
            *,
            gate_ev: GateEvaluation | None = None,
        ) -> RollbackResult:
            return RollbackResult(
                cohort=cohort,
                restored=False,
                restored_candidate_id=None,
                restored_policy_revision=None,
                attempted_candidate_id=lkg.candidate_id if lkg is not None else None,
                attempted_policy_revision=lkg.policy_revision if lkg is not None else None,
                reason=reason,
                hard_reasons=hard_reasons,
                gate_evaluation=gate_ev,
                evaluated_at=evaluated_at,
            )

        if lkg is None:
            return _refused("no_last_known_good_recorded", ("no_last_known_good_recorded",))

        if eval_now >= parse_utc(snapshot.valid_until):
            return _refused("last_known_good_ineligible:snapshot_expired", ("snapshot_expired",))

        lkg_cand = next((c for c in snapshot.candidates if c.candidate_id == lkg.candidate_id), None)
        if lkg_cand is None:
            return _refused("last_known_good_ineligible:candidate_not_in_snapshot", ("candidate_not_in_snapshot",))

        existing_lkg_rec = self._records.get((lkg.candidate_id, cohort))
        if existing_lkg_rec is not None:
            if existing_lkg_rec.lifecycle not in {"active", "degraded"}:
                hard: tuple[str, ...] = (f"lifecycle_{existing_lkg_rec.lifecycle}",)
                return _refused(f"last_known_good_ineligible:{hard[0]}", hard)
            if (
                existing_lkg_rec.lifecycle == "degraded"
                or existing_lkg_rec.suspect_cohort
                or existing_lkg_rec.capability_recheck_required
            ):
                hard = ("suspect_cohort_requires_recheck",)
                return _refused(f"last_known_good_ineligible:{hard[0]}", hard)

        if lkg_cand.lifecycle in NON_AUTHORITATIVE_LIFECYCLES or (
            lkg_cand.lifecycle == "canary"
            and (existing_lkg_rec is None or not existing_lkg_rec.last_promotion_result
                 or not existing_lkg_rec.last_promotion_result.promoted)
        ):
            reason = f"lifecycle_{lkg_cand.lifecycle}"
            return _refused(f"last_known_good_ineligible:{reason}", (reason,))

        eval_task = task if task is not None else TaskDescriptionV1(
            project_id=policy.project_id,
            job_id=f"rollback-{cohort.task_class}",
            work_unit_id="rollback-eligibility-check",
            role=lkg_cand.identity.role,
            domain=cohort.domain or cohort.task_class,
            task_class=cohort.task_class,
            risk=lkg.task_risk,
            complexity="medium",
            uncertainty="low",
            required_capabilities=lkg.required_capabilities,
        )

        check_snap = replace(snapshot, candidates=(lkg_cand,))
        cur_gate = self._gate_engine.evaluate(eval_task, policy, check_snap, now=eval_now, priors=self._priors)
        cur_eval = cur_gate.evaluation_for(lkg.candidate_id)

        combined_reasons: list[str] = []
        if cur_eval is None or not cur_eval.passed:
            combined_reasons.extend(cur_eval.hard_reasons if (cur_eval and cur_eval.hard_reasons) else ("gate_failed",))

        if lkg.policy is not None and lkg.policy.policy_revision != policy.policy_revision:
            lkg_gate = self._gate_engine.evaluate(
                eval_task, lkg.policy, check_snap, now=eval_now, priors=self._priors
            )
            lkg_eval = lkg_gate.evaluation_for(lkg.candidate_id)
            if lkg_eval is None or not lkg_eval.passed:
                for hr in (lkg_eval.hard_reasons if (lkg_eval and lkg_eval.hard_reasons) else ("lkg_policy_gate_failed",)):
                    if hr not in combined_reasons:
                        combined_reasons.append(hr)

        if combined_reasons:
            reasons_tuple = tuple(combined_reasons)
            cur_stage = existing_lkg_rec.lifecycle if existing_lkg_rec is not None else lkg_cand.lifecycle
            self._append_history(
                candidate_id=lkg.candidate_id,
                cohort=cohort,
                from_stage=cur_stage,
                to_stage=cur_stage,
                recorded_at=evaluated_at,
                reason=f"rollback_refused:{','.join(reasons_tuple)}",
                actor=actor,
                policy_revision=lkg.policy_revision,
                resolved_release=lkg_cand.identity.resolved_release,
                requested_alias=lkg_cand.identity.requested_alias,
                metadata={"hard_reasons": list(reasons_tuple)},
            )
            return _refused(
                f"last_known_good_ineligible:{','.join(reasons_tuple)}",
                reasons_tuple,
                gate_ev=cur_eval,
            )

        for (cid, coh), rec in list(self._records.items()):
            if coh != cohort or cid == lkg.candidate_id:
                continue
            if rec.lifecycle == "canary" or (
                suspend_active_candidate_id is not None and cid == suspend_active_candidate_id and rec.lifecycle == "active"
            ):
                self._suspend_cohort_record(
                    rec,
                    reason=f"suspended_by_rollback_to:{lkg.candidate_id}",
                    incident_code="rollback_suspension",
                    trigger_recheck=True,
                    actor=actor,
                    recorded_at=evaluated_at,
                )

        if existing_lkg_rec is None:
            restored_rec = CandidateLifecycleRecord(
                candidate_id=lkg.candidate_id,
                cohort=cohort,
                lifecycle="active",
                policy_revision=lkg.policy_revision,
                requested_alias=lkg_cand.identity.requested_alias,
                resolved_release=lkg_cand.identity.resolved_release,
                model_family=lkg_cand.identity.model_family,
                harness=lkg_cand.identity.harness,
                effort=lkg_cand.identity.effort,
                segment=lkg_cand.segment_prior,
                cli_version=lkg_cand.identity.cli_version,
                prompt_revision=lkg_cand.identity.prompt_revision,
                skill_revisions=dict(lkg_cand.identity.skill_revisions),
                created_at=evaluated_at,
                updated_at=evaluated_at,
            )
            prev_stage: str | None = None
        else:
            prev_stage = existing_lkg_rec.lifecycle
            restored_rec = replace(
                existing_lkg_rec,
                lifecycle="active",
                policy_revision=lkg.policy_revision,
                updated_at=evaluated_at,
            )
        self._records[(lkg.candidate_id, cohort)] = restored_rec
        self._append_history(
            candidate_id=lkg.candidate_id,
            cohort=cohort,
            from_stage=prev_stage,
            to_stage="active",
            recorded_at=evaluated_at,
            reason="rollback_restored_last_known_good",
            actor=actor,
            policy_revision=lkg.policy_revision,
            resolved_release=lkg_cand.identity.resolved_release,
            requested_alias=lkg_cand.identity.requested_alias,
        )
        return RollbackResult(
            cohort=cohort,
            restored=True,
            restored_candidate_id=lkg.candidate_id,
            restored_policy_revision=lkg.policy_revision,
            attempted_candidate_id=lkg.candidate_id,
            attempted_policy_revision=lkg.policy_revision,
            reason="restored_last_known_good",
            hard_reasons=(),
            gate_evaluation=cur_eval,
            evaluated_at=evaluated_at,
        )

    def mark_revalidated(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        resolved_release: str | None = None,
        cli_version: str | None = None,
        prompt_revision: str | None = None,
        skill_revisions: Mapping[str, str] | None = None,
        reason: str = "capability_revalidated",
        actor: str = "capability_validator",
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        """Clear suspect-cohort flags after capability recheck in degraded, probing, or shadow stage."""
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        if rec.lifecycle not in {"degraded", "probing", "shadow"}:
            raise ContractError(
                f"Candidate {candidate_id!r} must be in 'degraded', 'probing', or 'shadow' to revalidate, got {rec.lifecycle!r}"
            )
        recorded_at = self._now_iso(now)
        target_stage = "probing" if rec.lifecycle == "degraded" else rec.lifecycle
        if target_stage == "canary":
            rec = self._start_epoch(rec)
        updated = replace(
            rec,
            lifecycle=target_stage,
            resolved_release=resolved_release if resolved_release is not None else rec.resolved_release,
            cli_version=cli_version if cli_version is not None else rec.cli_version,
            prompt_revision=prompt_revision if prompt_revision is not None else rec.prompt_revision,
            skill_revisions=dict(skill_revisions) if skill_revisions is not None else dict(rec.skill_revisions),
            suspect_cohort=False,
            capability_recheck_required=False,
            recheck_reasons=(),
            updated_at=recorded_at,
        )
        self._records[(candidate_id, cohort)] = updated
        self._append_history(
            candidate_id=candidate_id,
            cohort=cohort,
            from_stage=rec.lifecycle,
            to_stage=target_stage,
            recorded_at=recorded_at,
            reason=_require_non_empty(reason, "reason"),
            actor=actor,
            policy_revision=rec.policy_revision,
            resolved_release=updated.resolved_release,
            requested_alias=rec.requested_alias,
            suspect_cohort=False,
            capability_recheck_required=False,
        )
        return updated

    def deprecate(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        reason: str = "deprecated",
        actor: str = "operator",
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        if rec.lifecycle == "deprecated":
            return rec
        return self.transition(
            candidate_id,
            cohort,
            "deprecated",
            reason=_require_non_empty(reason, "reason"),
            actor=actor,
            now=now,
        )

    def retire(
        self,
        candidate_id: str,
        cohort: CohortKey,
        *,
        reason: str = "retired",
        actor: str = "operator",
        now: datetime.datetime | None = None,
    ) -> CandidateLifecycleRecord:
        rec = self._records.get((candidate_id, cohort))
        if rec is None:
            raise ContractError(f"Unknown candidate {candidate_id!r} for cohort {cohort.to_dict()}")
        if rec.lifecycle == "retired":
            return rec
        return self.transition(
            candidate_id,
            cohort,
            "retired",
            reason=_require_non_empty(reason, "reason"),
            actor=actor,
            now=now,
        )


__all__ = [
    "NON_AUTHORITATIVE_LIFECYCLES",
    "NO_NEW_WORK_LIFECYCLES",
    "AliasRegressionReport",
    "CanaryAssignment",
    "CanaryEvaluationMetrics",
    "CanaryEvaluationResult",
    "CanaryGuardrails",
    "CanaryLifecycleManager",
    "CandidateLifecycleRecord",
    "CohortKey",
    "LastKnownGoodRecord",
    "LifecycleHistoryEntry",
    "RollbackResult",
]
