from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ai_routing.ledger.store import LedgerStore

from ai_routing._compat import lazy_exports
from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_DECISION_OUTCOMES,
    CONTRACT_VERSION,
    CatalogCandidate,
    ContractError,
    ExecutionIdentity,
    ProjectPolicyV1,
    RouteDecisionV1,
    SnapshotV1,
    TaskDescriptionV1,
    assert_no_sensitive_payload,
    canonical_payload_hash,
)
from ai_routing.router.benchmarks import ReleaseComparisonSummary
from ai_routing.router.forecast import ForecastContext
from ai_routing.router.priors import segment_rank
from ai_routing.router.shadow import ShadowPredictionRecord, assert_no_private_shadow_material

OUTCOME_LABEL_OBSERVED_TR = "gözlendi"
OUTCOME_LABEL_UNOBSERVED_TR = "gözlenmedi"


class OverrideAction(StrEnum):
    PREFERENCE = "preference"
    STRICT_PIN = "strict_pin"
    BAN = "ban"
    POLICY_ROLLBACK = "policy_rollback"


ALLOWED_OVERRIDE_ACTIONS: frozenset[str] = frozenset(action.value for action in OverrideAction)


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"Expected non-empty string for {field_name!r}")
    return value.strip()


def _optional_non_empty(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_non_empty(value, field_name)


def _validate_utc(value: str, field_name: str) -> str:
    cleaned = _require_non_empty(value, field_name)
    try:
        parse_utc(cleaned)
    except ValueError as exc:
        raise ContractError(f"Invalid UTC timestamp for {field_name!r}: {value!r}") from exc
    return cleaned


def _dedupe_tuple(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        cleaned = _require_non_empty(raw, "list item")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


def _intersect_restrictions(base: tuple[str, ...], target: tuple[str, ...]) -> tuple[str, ...]:
    if not base:
        return target
    if not target:
        return base
    target_set = set(target)
    return tuple(item for item in base if item in target_set)


@dataclass(frozen=True)
class OverrideScope:
    project_id: str | None = None
    role: str | None = None
    task_class: str | None = None
    domain: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_id", _optional_non_empty(self.project_id, "project_id"))
        object.__setattr__(self, "role", _optional_non_empty(self.role, "role"))
        object.__setattr__(self, "task_class", _optional_non_empty(self.task_class, "task_class"))
        object.__setattr__(self, "domain", _optional_non_empty(self.domain, "domain"))
        assert_no_sensitive_payload(self.to_dict())

    def matches(self, task: TaskDescriptionV1) -> bool:
        if self.project_id is not None and task.project_id.strip() != self.project_id:
            return False
        if self.role is not None and task.role.strip().lower() != self.role.lower():
            return False
        if self.task_class is not None and task.task_class.strip().lower() != self.task_class.lower():
            return False
        if self.domain is not None and task.domain.strip().lower() != self.domain.lower():
            return False
        return True

    def matches_filter(self, other: OverrideScope) -> bool:
        if other.project_id is not None and self.project_id != other.project_id:
            return False
        if other.role is not None and (self.role is None or self.role.lower() != other.role.lower()):
            return False
        if other.task_class is not None and (
            self.task_class is None or self.task_class.lower() != other.task_class.lower()
        ):
            return False
        if other.domain is not None and (self.domain is None or self.domain.lower() != other.domain.lower()):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "role": self.role,
            "task_class": self.task_class,
            "domain": self.domain,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OverrideScope:
        assert_no_sensitive_payload(data)
        return cls(
            project_id=data.get("project_id") if isinstance(data.get("project_id"), str) else None,
            role=data.get("role") if isinstance(data.get("role"), str) else None,
            task_class=data.get("task_class") if isinstance(data.get("task_class"), str) else None,
            domain=data.get("domain") if isinstance(data.get("domain"), str) else None,
        )


@dataclass(frozen=True)
class OperatorOverride:
    override_id: str
    action: OverrideAction
    scope: OverrideScope
    actor: str
    policy_revision: str
    created_at: str
    reason: str
    candidate_id: str | None = None
    family: str | None = None
    ordered_preferences: tuple[str, ...] = ()
    rollback_policy: ProjectPolicyV1 | None = None
    target_policy_revision: str | None = None
    active: bool = True
    reverted_at: str | None = None
    reverted_by: str | None = None
    revert_reason: str | None = None
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        raw_action = self.action.value if isinstance(self.action, OverrideAction) else str(self.action).strip().lower()
        if raw_action not in ALLOWED_OVERRIDE_ACTIONS:
            raise ContractError(f"Unsupported override action {self.action!r}")
        action_enum = OverrideAction(raw_action)
        object.__setattr__(self, "action", action_enum)
        object.__setattr__(self, "override_id", _require_non_empty(self.override_id, "override_id"))
        object.__setattr__(self, "actor", _require_non_empty(self.actor, "actor"))
        object.__setattr__(self, "policy_revision", _require_non_empty(self.policy_revision, "policy_revision"))
        object.__setattr__(self, "created_at", _validate_utc(self.created_at, "created_at"))
        object.__setattr__(self, "reason", _require_non_empty(self.reason, "reason"))
        cand = _optional_non_empty(self.candidate_id, "candidate_id")
        fam = _optional_non_empty(self.family, "family")
        prefs = _dedupe_tuple(self.ordered_preferences)
        target_rev = _optional_non_empty(self.target_policy_revision, "target_policy_revision")
        if target_rev is None and self.rollback_policy is not None:
            target_rev = self.rollback_policy.policy_revision
        object.__setattr__(self, "candidate_id", cand)
        object.__setattr__(self, "family", fam)
        object.__setattr__(self, "ordered_preferences", prefs)
        object.__setattr__(self, "target_policy_revision", target_rev)
        if self.reverted_at is not None:
            object.__setattr__(self, "reverted_at", _validate_utc(self.reverted_at, "reverted_at"))
        if self.reverted_by is not None:
            object.__setattr__(self, "reverted_by", _require_non_empty(self.reverted_by, "reverted_by"))
        if self.revert_reason is not None:
            object.__setattr__(self, "revert_reason", _require_non_empty(self.revert_reason, "revert_reason"))

        if action_enum is OverrideAction.STRICT_PIN and cand is None:
            raise ContractError("strict_pin override requires 'candidate_id'")
        if action_enum is OverrideAction.BAN and cand is None and fam is None:
            raise ContractError("ban override requires 'candidate_id' or 'family'")
        if action_enum is OverrideAction.PREFERENCE and not prefs and cand is None:
            raise ContractError("preference override requires 'ordered_preferences' or 'candidate_id'")
        if action_enum is OverrideAction.POLICY_ROLLBACK and self.rollback_policy is None and target_rev is None:
            raise ContractError("policy_rollback override requires 'rollback_policy' or 'target_policy_revision'")

        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "override_id": self.override_id,
            "action": self.action.value,
            "scope": self.scope.to_dict(),
            "actor": self.actor,
            "policy_revision": self.policy_revision,
            "created_at": self.created_at,
            "reason": self.reason,
            "candidate_id": self.candidate_id,
            "family": self.family,
            "ordered_preferences": list(self.ordered_preferences),
            "rollback_policy": self.rollback_policy.to_dict() if self.rollback_policy is not None else None,
            "target_policy_revision": self.target_policy_revision,
            "active": self.active,
            "reverted_at": self.reverted_at,
            "reverted_by": self.reverted_by,
            "revert_reason": self.revert_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OperatorOverride:
        assert_no_private_shadow_material(data)
        raw_scope = data.get("scope", {})
        if not isinstance(raw_scope, Mapping):
            raise ContractError("OperatorOverride.scope must be a mapping")
        raw_prefs = data.get("ordered_preferences", ())
        if not isinstance(raw_prefs, Sequence) or isinstance(raw_prefs, (str, bytes)):
            raise ContractError("OperatorOverride.ordered_preferences must be a list of strings")
        raw_rb = data.get("rollback_policy")
        rb_policy: ProjectPolicyV1 | None = None
        if raw_rb is not None:
            if not isinstance(raw_rb, Mapping):
                raise ContractError("OperatorOverride.rollback_policy must be a mapping or null")
            rb_policy = ProjectPolicyV1.from_dict(raw_rb)
        raw_action = data.get("action")
        if not isinstance(raw_action, str) or raw_action.strip().lower() not in ALLOWED_OVERRIDE_ACTIONS:
            raise ContractError(f"Unsupported override action {raw_action!r}")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            override_id=_require_non_empty(str(data.get("override_id", "")), "override_id"),
            action=OverrideAction(raw_action.strip().lower()),
            scope=OverrideScope.from_dict(raw_scope),
            actor=_require_non_empty(str(data.get("actor", "")), "actor"),
            policy_revision=_require_non_empty(str(data.get("policy_revision", "")), "policy_revision"),
            created_at=_require_non_empty(str(data.get("created_at", "")), "created_at"),
            reason=_require_non_empty(str(data.get("reason", "")), "reason"),
            candidate_id=data.get("candidate_id") if isinstance(data.get("candidate_id"), str) else None,
            family=data.get("family") if isinstance(data.get("family"), str) else None,
            ordered_preferences=tuple(str(item) for item in raw_prefs),
            rollback_policy=rb_policy,
            target_policy_revision=(
                data.get("target_policy_revision")
                if isinstance(data.get("target_policy_revision"), str)
                else None
            ),
            active=bool(data.get("active", True)),
            reverted_at=data.get("reverted_at") if isinstance(data.get("reverted_at"), str) else None,
            reverted_by=data.get("reverted_by") if isinstance(data.get("reverted_by"), str) else None,
            revert_reason=data.get("revert_reason") if isinstance(data.get("revert_reason"), str) else None,
        )


def _format_identity_model(identity: ExecutionIdentity | None) -> str | None:
    if identity is None:
        return None
    return identity.resolved_release or identity.requested_alias or identity.model_family


def _find_candidate(snapshot: SnapshotV1, candidate_id: str | None) -> CatalogCandidate | None:
    if candidate_id is None:
        return None
    for cand in snapshot.candidates:
        if cand.candidate_id == candidate_id:
            return cand
    return None


@dataclass(frozen=True)
class AlternativeExplanation:
    candidate_id: str
    model: str
    model_family: str
    resolved_release: str | None
    harness: str
    effort: str
    eligible: bool
    score: float | None
    rejection_reasons: tuple[str, ...]
    outcome_observed: bool = False
    outcome_status_tr: str = OUTCOME_LABEL_UNOBSERVED_TR

    def __post_init__(self) -> None:
        expected = OUTCOME_LABEL_OBSERVED_TR if self.outcome_observed else OUTCOME_LABEL_UNOBSERVED_TR
        if self.outcome_status_tr != expected:
            raise ContractError("Alternative outcome status does not match observation")
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "model": self.model,
            "model_family": self.model_family,
            "resolved_release": self.resolved_release,
            "harness": self.harness,
            "effort": self.effort,
            "eligible": self.eligible,
            "score": self.score,
            "rejection_reasons": list(self.rejection_reasons),
            "outcome_observed": self.outcome_observed,
            "outcome_status_tr": self.outcome_status_tr,
        }


@dataclass(frozen=True)
class ShadowDisagreementView:
    prediction_id: str | None
    disagreement: bool
    active_candidate_id: str | None
    active_outcome: str
    shadow_candidate_id: str | None
    shadow_outcome: str
    active_policy_revision: str
    shadow_policy_revision: str
    active_outcome_observed: bool
    shadow_outcome_observed: bool
    shadow_outcome_label_tr: str

    def __post_init__(self) -> None:
        if self.active_outcome not in ALLOWED_DECISION_OUTCOMES:
            raise ContractError(f"Unsupported active_outcome {self.active_outcome!r}")
        if self.shadow_outcome not in ALLOWED_DECISION_OUTCOMES:
            raise ContractError(f"Unsupported shadow_outcome {self.shadow_outcome!r}")
        expected_label = OUTCOME_LABEL_OBSERVED_TR if self.shadow_outcome_observed else OUTCOME_LABEL_UNOBSERVED_TR
        if self.shadow_outcome_label_tr != expected_label:
            raise ContractError(f"shadow_outcome_label_tr must be {expected_label!r}")
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "disagreement": self.disagreement,
            "active_candidate_id": self.active_candidate_id,
            "active_outcome": self.active_outcome,
            "shadow_candidate_id": self.shadow_candidate_id,
            "shadow_outcome": self.shadow_outcome,
            "active_policy_revision": self.active_policy_revision,
            "shadow_policy_revision": self.shadow_policy_revision,
            "active_outcome_observed": self.active_outcome_observed,
            "shadow_outcome_observed": self.shadow_outcome_observed,
            "shadow_outcome_label_tr": self.shadow_outcome_label_tr,
        }


def _beta_uncertainty(accepted: int, evaluated: int) -> float | None:
    if evaluated <= 0:
        return None
    alpha = accepted + 1.0
    beta = (evaluated - accepted) + 1.0
    denom = (alpha + beta) ** 2 * (alpha + beta + 1.0)
    return round(math.sqrt((alpha * beta) / denom), 4)


@dataclass(frozen=True)
class MatchedReleaseComparisonView:
    baseline_release: str
    candidate_release: str
    task_type: str | None
    domain: str | None
    matched_task_count: int
    matched_stratum_sample_count: int
    comparison_method: str
    matched_winner: str | None
    baseline_acceptance_rate: float | None
    candidate_acceptance_rate: float | None
    baseline_uncertainty: float | None
    candidate_uncertainty: float | None
    baseline_tokens_mean: float | None
    baseline_tokens_p95: float | None
    baseline_tokens_per_accepted: float | None
    candidate_tokens_mean: float | None
    candidate_tokens_p95: float | None
    candidate_tokens_per_accepted: float | None
    baseline_time_ms_per_accepted: float | None
    candidate_time_ms_per_accepted: float | None
    baseline_cost_per_accepted: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    candidate_cost_per_accepted: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    baseline_later_defects: int = 0
    baseline_later_defect_rate: float | None = None
    candidate_later_defects: int = 0
    candidate_later_defect_rate: float | None = None
    baseline_missingness_rate: float = 0.0
    candidate_missingness_rate: float = 0.0
    harness_drift_detected: bool = False
    simpson_reversal_detected: bool = False
    local_evidence_share: float = 0.0

    def __post_init__(self) -> None:
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_release": self.baseline_release,
            "candidate_release": self.candidate_release,
            "task_type": self.task_type,
            "domain": self.domain,
            "matched_task_count": self.matched_task_count,
            "matched_stratum_sample_count": self.matched_stratum_sample_count,
            "comparison_method": self.comparison_method,
            "matched_winner": self.matched_winner,
            "baseline_acceptance_rate": self.baseline_acceptance_rate,
            "candidate_acceptance_rate": self.candidate_acceptance_rate,
            "baseline_uncertainty": self.baseline_uncertainty,
            "candidate_uncertainty": self.candidate_uncertainty,
            "baseline_tokens_mean": self.baseline_tokens_mean,
            "baseline_tokens_p95": self.baseline_tokens_p95,
            "baseline_tokens_per_accepted": self.baseline_tokens_per_accepted,
            "candidate_tokens_mean": self.candidate_tokens_mean,
            "candidate_tokens_p95": self.candidate_tokens_p95,
            "candidate_tokens_per_accepted": self.candidate_tokens_per_accepted,
            "baseline_time_ms_per_accepted": self.baseline_time_ms_per_accepted,
            "candidate_time_ms_per_accepted": self.candidate_time_ms_per_accepted,
            "baseline_cost_per_accepted": {
                fc: dict(sorted(cur.items())) for fc, cur in sorted(self.baseline_cost_per_accepted.items())
            },
            "candidate_cost_per_accepted": {
                fc: dict(sorted(cur.items())) for fc, cur in sorted(self.candidate_cost_per_accepted.items())
            },
            "baseline_later_defects": self.baseline_later_defects,
            "baseline_later_defect_rate": self.baseline_later_defect_rate,
            "candidate_later_defects": self.candidate_later_defects,
            "candidate_later_defect_rate": self.candidate_later_defect_rate,
            "baseline_missingness_rate": self.baseline_missingness_rate,
            "candidate_missingness_rate": self.candidate_missingness_rate,
            "harness_drift_detected": self.harness_drift_detected,
            "simpson_reversal_detected": self.simpson_reversal_detected,
            "local_evidence_share": self.local_evidence_share,
        }

    @classmethod
    def from_summary(cls, summary: ReleaseComparisonSummary) -> MatchedReleaseComparisonView:
        base = summary.baseline_metrics
        cand = summary.candidate_metrics
        base_unc = _beta_uncertainty(base.accepted_clean_count, base.reasoning_evaluated_count)
        cand_unc = (
            round(summary.candidate_cold_start_prior.blended_uncertainty, 4)
            if (
                summary.candidate_cold_start_prior is not None
                and summary.candidate_cold_start_prior.blended_uncertainty is not None
                and cand.reasoning_evaluated_count == 0
            )
            else _beta_uncertainty(cand.accepted_clean_count, cand.reasoning_evaluated_count)
        )
        return cls(
            baseline_release=summary.baseline_release,
            candidate_release=summary.candidate_release,
            task_type=summary.task_type,
            domain=summary.domain,
            matched_task_count=summary.matched_task_count,
            matched_stratum_sample_count=summary.matched_stratum_sample_count,
            comparison_method=summary.comparison_method,
            matched_winner=summary.matched_winner,
            baseline_acceptance_rate=base.reasoning_acceptance_rate,
            candidate_acceptance_rate=cand.reasoning_acceptance_rate,
            baseline_uncertainty=base_unc,
            candidate_uncertainty=cand_unc,
            baseline_tokens_mean=base.token_distribution.mean,
            baseline_tokens_p95=base.token_distribution.p95,
            baseline_tokens_per_accepted=base.tokens_per_accepted_task,
            candidate_tokens_mean=cand.token_distribution.mean,
            candidate_tokens_p95=cand.token_distribution.p95,
            candidate_tokens_per_accepted=cand.tokens_per_accepted_task,
            baseline_time_ms_per_accepted=base.time_ms_per_accepted_task,
            candidate_time_ms_per_accepted=cand.time_ms_per_accepted_task,
            baseline_cost_per_accepted={
                fc: dict(cur) for fc, cur in base.cost_micros_per_accepted_by_funding_class.items()
            },
            candidate_cost_per_accepted={
                fc: dict(cur) for fc, cur in cand.cost_micros_per_accepted_by_funding_class.items()
            },
            baseline_later_defects=base.escaped_defect_count,
            baseline_later_defect_rate=base.escaped_defect_rate,
            candidate_later_defects=cand.escaped_defect_count,
            candidate_later_defect_rate=cand.escaped_defect_rate,
            baseline_missingness_rate=base.missingness_rate,
            candidate_missingness_rate=cand.missingness_rate,
            harness_drift_detected=summary.harness_drift_detected,
            simpson_reversal_detected=summary.simpson_reversal_detected,
            local_evidence_share=summary.local_evidence_share,
        )


@dataclass(frozen=True)
class StoredDecisionEnvelope:
    decision_id: str
    recorded_at: str
    task: TaskDescriptionV1
    policy: ProjectPolicyV1
    snapshot: SnapshotV1
    decision: RouteDecisionV1
    forecast_context: ForecastContext | None = None
    applied_override_ids: tuple[str, ...] = ()
    shadow_record: ShadowPredictionRecord | None = None
    priors_fingerprint: str = ""
    schema_version: str = CONTRACT_VERSION
    base_policy: ProjectPolicyV1 | None = None
    pool_pressures: dict[str, float] = field(default_factory=dict)

    @property
    def effective_policy(self) -> ProjectPolicyV1:
        return self.policy

    def __post_init__(self) -> None:
        object.__setattr__(self, "decision_id", _require_non_empty(self.decision_id, "decision_id"))
        object.__setattr__(self, "recorded_at", _validate_utc(self.recorded_at, "recorded_at"))
        if self.base_policy is None:
            object.__setattr__(self, "base_policy", self.policy)
        if self.decision_id != self.decision.decision_id:
            raise ContractError("StoredDecisionEnvelope.decision_id must match decision.decision_id")
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_id": self.decision_id,
            "recorded_at": self.recorded_at,
            "task": self.task.to_dict(),
            "policy": self.policy.to_dict(),
            "effective_policy": self.policy.to_dict(),
            "base_policy": (self.base_policy or self.policy).to_dict(),
            "pool_pressures": dict(self.pool_pressures),
            "snapshot": self.snapshot.to_dict(),
            "decision": self.decision.to_dict(),
            "forecast_context": self.forecast_context.to_dict() if self.forecast_context is not None else None,
            "applied_override_ids": list(self.applied_override_ids),
            "shadow_record": self.shadow_record.to_dict() if self.shadow_record is not None else None,
            "priors_fingerprint": self.priors_fingerprint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoredDecisionEnvelope:
        assert_no_private_shadow_material(data)
        raw_task = data.get("task")
        raw_policy = data.get("effective_policy", data.get("policy"))
        base_policy = data.get("base_policy", raw_policy)
        pressures = data.get("pool_pressures", {})
        if not isinstance(base_policy, Mapping) or not isinstance(pressures, Mapping):
            raise ContractError("Expected base_policy and pool_pressures objects")
        raw_snapshot = data.get("snapshot")
        raw_decision = data.get("decision")
        if (
            not isinstance(raw_task, Mapping)
            or not isinstance(raw_policy, Mapping)
            or not isinstance(raw_snapshot, Mapping)
            or not isinstance(raw_decision, Mapping)
        ):
            raise ContractError("StoredDecisionEnvelope requires task, policy, snapshot, and decision objects")
        raw_forecast_ctx = data.get("forecast_context")
        if raw_forecast_ctx is not None and not isinstance(raw_forecast_ctx, Mapping):
            raise ContractError("StoredDecisionEnvelope.forecast_context must be an object or null")
        forecast_ctx = ForecastContext.from_dict(raw_forecast_ctx) if isinstance(raw_forecast_ctx, Mapping) else None
        raw_shadow = data.get("shadow_record")
        shadow_rec = ShadowPredictionRecord.from_dict(raw_shadow) if isinstance(raw_shadow, Mapping) else None
        raw_ids = data.get("applied_override_ids", ())
        if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
            raise ContractError("applied_override_ids must be a sequence of strings")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            decision_id=str(data["decision_id"]),
            recorded_at=str(data["recorded_at"]),
            task=TaskDescriptionV1.from_dict(raw_task),
            policy=ProjectPolicyV1.from_dict(raw_policy),
            base_policy=ProjectPolicyV1.from_dict(base_policy),
            pool_pressures={str(k): float(v) for k, v in pressures.items()},
            snapshot=SnapshotV1.from_dict(raw_snapshot),
            decision=RouteDecisionV1.from_dict(raw_decision),
            forecast_context=forecast_ctx,
            applied_override_ids=tuple(str(item) for item in raw_ids),
            shadow_record=shadow_rec,
            priors_fingerprint=str(data.get("priors_fingerprint", "")),
        )


@dataclass(frozen=True)
class ReplayVerificationResult:
    decision_id: str
    original_decision: RouteDecisionV1
    replayed_decision: RouteDecisionV1
    exact_match: bool
    original_policy_revision: str
    replayed_policy_revision: str
    snapshot_revision: int
    mismatches: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "original_decision": self.original_decision.to_dict(),
            "replayed_decision": self.replayed_decision.to_dict(),
            "exact_match": self.exact_match,
            "original_policy_revision": self.original_policy_revision,
            "replayed_policy_revision": self.replayed_policy_revision,
            "snapshot_revision": self.snapshot_revision,
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class DecisionExplanationView:
    decision_id: str
    project_id: str
    work_unit_id: str
    role: str
    domain: str
    task_class: str
    outcome: str
    policy_revision: str
    evidence_revision: str
    snapshot_revision: int
    tie_break: str
    reason: str
    actual_candidate_id: str | None
    actual_model: str | None
    actual_harness: str | None
    actual_effort: str | None
    proposed_candidate_id: str | None
    proposed_model: str | None
    proposed_harness: str | None
    proposed_effort: str | None
    quality_floor: str
    selected_pool_id: str | None
    pool_pressure_ratio: float | None
    pool_pressures: dict[str, float]
    switch_cost: float
    switched_owner: bool
    prior_owner_candidate_id: str | None
    evidence_age_seconds: float | None
    snapshot_age_seconds: float
    evidence_freshness: str
    alternatives: tuple[AlternativeExplanation, ...]
    outcome_observed: bool
    outcome_status_tr: str
    observed_accepted: bool | None = None
    observed_escaped_defect: bool | None = None
    shadow_disagreement: ShadowDisagreementView | None = None
    release_comparison: MatchedReleaseComparisonView | None = None
    applied_override_ids: tuple[str, ...] = ()
    operator_controls_tr: tuple[str, ...] = ()
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.outcome not in ALLOWED_DECISION_OUTCOMES:
            raise ContractError(f"Unsupported outcome {self.outcome!r}")
        expected_status = OUTCOME_LABEL_OBSERVED_TR if self.outcome_observed else OUTCOME_LABEL_UNOBSERVED_TR
        if self.outcome_status_tr != expected_status:
            raise ContractError(f"outcome_status_tr must be {expected_status!r}")
        assert_no_private_shadow_material(self.to_dict())

    @property
    def rejected_alternatives(self) -> tuple[AlternativeExplanation, ...]:
        return tuple(alt for alt in self.alternatives if not alt.eligible or bool(alt.rejection_reasons))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_id": self.decision_id,
            "project_id": self.project_id,
            "work_unit_id": self.work_unit_id,
            "role": self.role,
            "domain": self.domain,
            "task_class": self.task_class,
            "outcome": self.outcome,
            "policy_revision": self.policy_revision,
            "evidence_revision": self.evidence_revision,
            "snapshot_revision": self.snapshot_revision,
            "tie_break": self.tie_break,
            "reason": self.reason,
            "actual_candidate_id": self.actual_candidate_id,
            "actual_model": self.actual_model,
            "actual_harness": self.actual_harness,
            "actual_effort": self.actual_effort,
            "proposed_candidate_id": self.proposed_candidate_id,
            "proposed_model": self.proposed_model,
            "proposed_harness": self.proposed_harness,
            "proposed_effort": self.proposed_effort,
            "quality_floor": self.quality_floor,
            "selected_pool_id": self.selected_pool_id,
            "pool_pressure_ratio": self.pool_pressure_ratio,
            "pool_pressures": dict(sorted(self.pool_pressures.items())),
            "switch_cost": self.switch_cost,
            "switched_owner": self.switched_owner,
            "prior_owner_candidate_id": self.prior_owner_candidate_id,
            "evidence_age_seconds": self.evidence_age_seconds,
            "snapshot_age_seconds": self.snapshot_age_seconds,
            "evidence_freshness": self.evidence_freshness,
            "alternatives": [alt.to_dict() for alt in self.alternatives],
            "outcome_observed": self.outcome_observed,
            "outcome_status_tr": self.outcome_status_tr,
            "observed_accepted": self.observed_accepted,
            "observed_escaped_defect": self.observed_escaped_defect,
            "shadow_disagreement": self.shadow_disagreement.to_dict() if self.shadow_disagreement else None,
            "release_comparison": self.release_comparison.to_dict() if self.release_comparison else None,
            "applied_override_ids": list(self.applied_override_ids),
            "operator_controls_tr": list(self.operator_controls_tr),
        }


class OverrideStore:
    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._overrides: list[OperatorOverride] = []
        self._index_by_id: dict[str, int] = {}
        self._policy_revisions: dict[str, ProjectPolicyV1] = {}
        self._seq = 0
        self._generation = 0
        self._ledger: LedgerStore | None = None

    def bind_ledger(self, ledger: LedgerStore) -> None:
        if self._ledger is ledger:
            return
        if self._ledger is not None:
            raise ContractError("OverrideStore already bound to another ledger")
        self._generation = ledger.routing_generation()
        for policy in self._policy_revisions.values():
            ledger.save_routing_record("policy", policy.policy_revision, policy.to_dict())
        for override in self._overrides:
            ledger.save_routing_record("override", override.override_id, override.to_dict())
        for raw in ledger.routing_records("policy"):
            self.register_policy_revision(ProjectPolicyV1.from_dict(raw))
        self._overrides.clear()
        self._index_by_id.clear()
        for raw in ledger.routing_records("override"):
            self.add_override(raw)
        self._seq = len(self._overrides)
        self._ledger = ledger

    def _refresh_after_reseed(self) -> None:
        ledger = self._ledger
        if ledger is not None and ledger.routing_generation() != self._generation:
            self._overrides.clear()
            self._policy_revisions.clear()
            self._index_by_id.clear()
            self._ledger = None
            self.bind_ledger(ledger)

    def register_policy_revision(self, policy: ProjectPolicyV1) -> None:
        self._refresh_after_reseed()
        if self._ledger is None:
            assert_no_private_shadow_material(policy.to_dict(), path="$.policy")
        else:
            self._ledger.save_routing_record("policy", policy.policy_revision, policy.to_dict(), update=True)
        self._policy_revisions[policy.policy_revision] = policy

    def get_policy_revision(self, policy_revision: str) -> ProjectPolicyV1 | None:
        self._refresh_after_reseed()
        return self._policy_revisions.get(policy_revision)

    def add_override(self, override: OperatorOverride | Mapping[str, Any]) -> OperatorOverride:
        parsed = override if isinstance(override, OperatorOverride) else OperatorOverride.from_dict(override)
        self._refresh_after_reseed()
        if parsed.override_id in self._index_by_id:
            raise ContractError(f"Duplicate override_id {parsed.override_id!r}")
        if self._ledger is not None:
            self._ledger.save_routing_record("override", parsed.override_id, parsed.to_dict())
        if parsed.rollback_policy is not None:
            self._policy_revisions.setdefault(parsed.rollback_policy.policy_revision, parsed.rollback_policy)
        self._index_by_id[parsed.override_id] = len(self._overrides)
        self._overrides.append(parsed)
        return parsed

    def create_override(
        self,
        *,
        action: OverrideAction | str,
        scope: OverrideScope | Mapping[str, Any],
        actor: str,
        policy_revision: str,
        reason: str,
        candidate_id: str | None = None,
        family: str | None = None,
        ordered_preferences: Sequence[str] = (),
        rollback_policy: ProjectPolicyV1 | None = None,
        target_policy_revision: str | None = None,
        override_id: str | None = None,
        created_at: str | None = None,
    ) -> OperatorOverride:
        self._refresh_after_reseed()
        norm_scope = scope if isinstance(scope, OverrideScope) else OverrideScope.from_dict(scope)
        raw_action = action.value if isinstance(action, OverrideAction) else str(action).strip().lower()
        if raw_action not in ALLOWED_OVERRIDE_ACTIONS:
            raise ContractError(f"Unsupported override action {action!r}")
        action_enum = OverrideAction(raw_action)
        ts = created_at if created_at is not None else format_utc(self._clock.now())
        self._seq += 1
        if override_id is None:
            seed = {
                "seq": self._seq,
                "action": action_enum.value,
                "scope": norm_scope.to_dict(),
                "actor": actor,
                "policy_revision": policy_revision,
                "created_at": ts,
                "candidate_id": candidate_id,
                "family": family,
                "ordered_preferences": list(ordered_preferences),
                "target_policy_revision": target_policy_revision,
            }
            resolved_id = f"ovr-{canonical_payload_hash(seed)[:16]}"
        else:
            resolved_id = override_id

        override = OperatorOverride(
            override_id=resolved_id,
            action=action_enum,
            scope=norm_scope,
            actor=actor,
            policy_revision=policy_revision,
            created_at=ts,
            reason=reason,
            candidate_id=candidate_id,
            family=family,
            ordered_preferences=tuple(ordered_preferences),
            rollback_policy=rollback_policy,
            target_policy_revision=target_policy_revision,
            active=True,
        )
        return self.add_override(override)

    def revert_override(
        self,
        override_id: str,
        *,
        actor: str,
        reason: str = "reverted",
        reverted_at: str | None = None,
    ) -> OperatorOverride:
        self._refresh_after_reseed()
        idx = self._index_by_id.get(override_id)
        if idx is None:
            raise ContractError(f"Unknown override_id {override_id!r}")
        existing = self._overrides[idx]
        if not existing.active:
            return existing
        ts = reverted_at if reverted_at is not None else format_utc(self._clock.now())
        reverted = replace(
            existing,
            active=False,
            reverted_at=ts,
            reverted_by=_require_non_empty(actor, "actor"),
            revert_reason=_require_non_empty(reason, "reason"),
        )
        if self._ledger is not None:
            self._ledger.save_routing_record("override", override_id, reverted.to_dict(), update=True)
        self._overrides[idx] = reverted
        return reverted

    def get_override(self, override_id: str) -> OperatorOverride | None:
        self._refresh_after_reseed()
        idx = self._index_by_id.get(override_id)
        return self._overrides[idx] if idx is not None else None

    def list_overrides(
        self,
        *,
        active_only: bool = False,
        scope: OverrideScope | None = None,
        project_id: str | None = None,
    ) -> tuple[OperatorOverride, ...]:
        self._refresh_after_reseed()
        results: list[OperatorOverride] = []
        for ov in self._overrides:
            if active_only and not ov.active:
                continue
            if project_id is not None and ov.scope.project_id is not None and ov.scope.project_id != project_id:
                continue
            if scope is not None and not ov.scope.matches_filter(scope):
                continue
            results.append(ov)
        return tuple(results)

    def active_overrides_for(self, task: TaskDescriptionV1) -> tuple[OperatorOverride, ...]:
        self._refresh_after_reseed()
        return tuple(ov for ov in self._overrides if ov.active and ov.scope.matches(task))

    def apply_overrides(self, policy: ProjectPolicyV1, task: TaskDescriptionV1) -> ProjectPolicyV1:
        matching = self.active_overrides_for(task)
        if not matching:
            return policy

        current = policy
        for ov in matching:
            if ov.action is OverrideAction.POLICY_ROLLBACK:
                target = ov.rollback_policy
                if target is None and ov.target_policy_revision is not None:
                    target = self._policy_revisions.get(ov.target_policy_revision)
                if target is None:
                    raise ContractError(
                        f"policy_rollback override {ov.override_id!r} references unregistered revision "
                        f"{ov.target_policy_revision!r}"
                    )
                merged_floors: dict[str, str] = {}
                for risk_key in set(current.quality_floor_by_risk) | set(target.quality_floor_by_risk):
                    cur_seg = current.quality_floor_by_risk.get(risk_key)
                    tgt_seg = target.quality_floor_by_risk.get(risk_key)
                    if cur_seg is None and tgt_seg is not None:
                        merged_floors[risk_key] = tgt_seg
                    elif tgt_seg is None and cur_seg is not None:
                        merged_floors[risk_key] = cur_seg
                    elif cur_seg is not None and tgt_seg is not None:
                        merged_floors[risk_key] = cur_seg if segment_rank(cur_seg) >= segment_rank(tgt_seg) else tgt_seg
                current = replace(
                    current,
                    policy_revision=ov.policy_revision,
                    permitted_candidates=_intersect_restrictions(
                        current.permitted_candidates, target.permitted_candidates
                    ),
                    permitted_providers=_intersect_restrictions(
                        current.permitted_providers, target.permitted_providers
                    ),
                    banned_candidates=_dedupe_tuple((*current.banned_candidates, *target.banned_candidates)),
                    banned_families=_dedupe_tuple((*current.banned_families, *target.banned_families)),
                    strict_pin=target.strict_pin,
                    ordered_preferences=target.ordered_preferences,
                    quality_floor_by_risk=merged_floors,
                    escalation_max_steps=target.escalation_max_steps,
                    wait_max_minutes=target.wait_max_minutes,
                    eval_budget_calls=_min_optional_budget(current.eval_budget_calls, target.eval_budget_calls),
                    eval_budget_tokens=_min_optional_budget(current.eval_budget_tokens, target.eval_budget_tokens),
                    min_evidence_samples=target.min_evidence_samples,
                    allow_experimental=(current.allow_experimental and target.allow_experimental),
                    switch_cost_weight=target.switch_cost_weight,
                )
            elif ov.action is OverrideAction.BAN:
                new_banned_cands = list(current.banned_candidates)
                if ov.candidate_id is not None and ov.candidate_id not in new_banned_cands:
                    new_banned_cands.append(ov.candidate_id)
                new_banned_fams = list(current.banned_families)
                if ov.family is not None and ov.family not in new_banned_fams:
                    new_banned_fams.append(ov.family)
                current = replace(
                    current,
                    policy_revision=ov.policy_revision,
                    banned_candidates=tuple(new_banned_cands),
                    banned_families=tuple(new_banned_fams),
                )
            elif ov.action is OverrideAction.PREFERENCE:
                preferred = ov.ordered_preferences if ov.ordered_preferences else (
                    (ov.candidate_id,) if ov.candidate_id is not None else ()
                )
                merged = _dedupe_tuple((*preferred, *current.ordered_preferences))
                current = replace(
                    current,
                    policy_revision=ov.policy_revision,
                    ordered_preferences=merged,
                )
            elif ov.action is OverrideAction.STRICT_PIN:
                current = replace(
                    current,
                    policy_revision=ov.policy_revision,
                    strict_pin=ov.candidate_id,
                )
        return current


def _min_optional_budget(current: int | None, target: int | None) -> int | None:
    if current is None:
        return target
    if target is None:
        return current
    return min(current, target)


if TYPE_CHECKING:
    from ai_routing.offline.explain import (
        DecisionExplainer as DecisionExplainer,
        render_turkish_decision_view as render_turkish_decision_view,
    )

__getattr__ = lazy_exports(
    explain=(
        "DecisionExplainer",
        "render_turkish_decision_view",
    ),
)
