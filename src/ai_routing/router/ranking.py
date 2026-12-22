from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from ai_routing.clock import Clock, parse_utc
from ai_routing.contracts.v1 import (
    CatalogCandidate,
    ContractError,
    ProjectPolicyV1,
    SnapshotV1,
    TaskDescriptionV1,
    UsageReceipt,
    assert_no_sensitive_payload,
    canonical_payload_hash,
)
from ai_routing.ledger.receipts import reconcile_receipt_records
from ai_routing.router._primitives import (
    DEFAULT_NEAR_TIE_DELTA,
    apply_near_tie_preferences,
    assess_pool_availability,
    compute_switch_penalty,
)
from ai_routing.router.bayesian import hierarchical_beta_posterior
from ai_routing.router.benchmarks import (
    ALLOWED_BENCHMARK_TASK_TYPES,
    ALLOWED_OUTCOME_CLASSES,
    BenchmarkRecord,
    LocalOutcomeRecord,
    MatchedReleaseComparator,
    common_benchmark_basis,
)
from ai_routing.router.gates import EligibilityGateEngine
from ai_routing.router.priors import EFFORT_LEVELS, FamilyPriors, effort_rank, preference_index, segment_rank


class FailureCause(StrEnum):
    UNKNOWN = "unknown"
    MODEL_REASONING = "model_reasoning"
    SKILL_DRIFT = "skill_drift"
    QUOTA = "quota"
    PERMISSION_DENIED = "permission_denied"
    PROVIDER_INFRA = "provider_infra"
    INTEGRATION = "integration"
    INCOMPLETE_REQUIREMENTS = "incomplete_requirements"


ALLOWED_FAILURE_CAUSES: frozenset[str] = frozenset(cause.value for cause in FailureCause)

_EXACT_CAUSE_ALIASES: dict[str, FailureCause] = {
    "unknown": FailureCause.UNKNOWN,
    "model_reasoning": FailureCause.MODEL_REASONING,
    "reasoning": FailureCause.MODEL_REASONING,
    "model_error": FailureCause.MODEL_REASONING,
    "model_failure": FailureCause.MODEL_REASONING,
    "escaped_defect": FailureCause.MODEL_REASONING,
    "skill_drift": FailureCause.SKILL_DRIFT,
    "skill_revision_drift": FailureCause.SKILL_DRIFT,
    "quota": FailureCause.QUOTA,
    "rate_limit": FailureCause.QUOTA,
    "rate_limited": FailureCause.QUOTA,
    "quota_exhausted": FailureCause.QUOTA,
    "permission_denied": FailureCause.PERMISSION_DENIED,
    "permission": FailureCause.PERMISSION_DENIED,
    "forbidden": FailureCause.PERMISSION_DENIED,
    "guard_denied": FailureCause.PERMISSION_DENIED,
    "provider_infra": FailureCause.PROVIDER_INFRA,
    "provider_error": FailureCause.PROVIDER_INFRA,
    "provider_fault": FailureCause.PROVIDER_INFRA,
    "infra_fault": FailureCause.PROVIDER_INFRA,
    "infra_error": FailureCause.PROVIDER_INFRA,
    "integration": FailureCause.INTEGRATION,
    "integration_error": FailureCause.INTEGRATION,
    "harness_error": FailureCause.INTEGRATION,
    "incomplete_requirements": FailureCause.INCOMPLETE_REQUIREMENTS,
    "ambiguous_requirements": FailureCause.INCOMPLETE_REQUIREMENTS,
    "missing_requirements": FailureCause.INCOMPLETE_REQUIREMENTS,
}

_CAUSE_KEYWORDS: tuple[tuple[FailureCause, tuple[str, ...]], ...] = (
    (
        FailureCause.PERMISSION_DENIED,
        (
            "permission_denied",
            "permission denied",
            "unauthorized",
            "forbidden",
            "eacces",
            "eperm",
            "guard_denied",
            "policy_denied",
            "sandbox_denied",
            "approval_denied",
            "write_denied",
            "disallowed_tool",
        ),
    ),
    (
        FailureCause.QUOTA,
        (
            "quota",
            "rate_limit",
            "rate limit",
            "rate_limited",
            "insufficient_quota",
            "pool_exhausted",
            "budget_exceeded",
            "capacity_exhausted",
            "too_many_requests",
            "429",
        ),
    ),
    (
        FailureCause.SKILL_DRIFT,
        (
            "skill_drift",
            "skill drift",
            "skill_revision",
            "skill revision",
            "stale_skill",
            "outdated_skill",
            "prompt_drift",
            "capability_proof_skill_drift",
        ),
    ),
    (
        FailureCause.INCOMPLETE_REQUIREMENTS,
        (
            "incomplete_requirements",
            "incomplete requirements",
            "missing_spec",
            "missing spec",
            "missing_requirement",
            "missing requirement",
            "ambiguous_spec",
            "ambiguous spec",
            "clarification_required",
            "clarification_needed",
            "underspecified",
            "contradictory_requirements",
        ),
    ),
    (
        FailureCause.INTEGRATION,
        (
            "integration",
            "json_decode",
            "json parse",
            "cli_parse",
            "schema_mismatch",
            "mcp_error",
            "tool_crash",
            "adapter_error",
            "subprocess_error",
            "hook_error",
            "harness_error",
            "contract_error",
        ),
    ),
    (
        FailureCause.PROVIDER_INFRA,
        (
            "provider_infra",
            "provider_error",
            "provider_fault",
            "provider unavailable",
            "upstream",
            "service_unavailable",
            "service unavailable",
            "overloaded",
            "timeout",
            "timed_out",
            "timed out",
            "connection_reset",
            "connection_error",
            "network_error",
            "bad_gateway",
            "gateway_timeout",
            "infra_fault",
            "infra_error",
        ),
    ),
    (
        FailureCause.MODEL_REASONING,
        (
            "model_reasoning",
            "reasoning",
            "test_failure",
            "tests_failed",
            "tests failed",
            "review_rejected",
            "logic_error",
            "assertion_failed",
            "hallucination",
            "wrong_answer",
            "escaped_defect",
            "syntax_error",
            "model_failure",
        ),
    ),
)

_TASK_CLASS_TO_TYPE: dict[str, str] = {
    "coding": "coding",
    "code": "coding",
    "implement": "coding",
    "implementation": "coding",
    "feature": "coding",
    "refactor": "coding",
    "debugging": "debugging",
    "debug": "debugging",
    "bugfix": "debugging",
    "fix": "debugging",
    "triage": "debugging",
    "architecture": "architecture",
    "arch": "architecture",
    "design": "architecture",
    "plan": "architecture",
    "planning": "architecture",
    "tool_use": "tool_use",
    "tool": "tool_use",
    "ops": "tool_use",
    "modality": "modality",
    "audio": "modality",
    "video": "modality",
    "image": "modality",
    "vision": "modality",
    "language": "language",
    "writing": "language",
    "translation": "language",
    "instruction_adherence": "instruction_adherence",
    "review": "instruction_adherence",
    "qa": "instruction_adherence",
    "verification": "instruction_adherence",
}

_SEGMENT_PRIOR_ACCEPTANCE: dict[str, float] = {
    "S": 0.90,
    "A": 0.84,
    "B": 0.75,
    "C": 0.63,
}

_SEGMENT_PRIOR_DEFECT: dict[str, float] = {
    "S": 0.02,
    "A": 0.04,
    "B": 0.07,
    "C": 0.12,
}

_SEGMENT_BASE_DRAW: dict[str, float] = {
    "S": 4.0,
    "A": 2.5,
    "B": 1.5,
    "C": 0.8,
}

_EFFORT_DRAW_MULTIPLIER: dict[str, float] = {
    "low": 0.7,
    "medium": 1.0,
    "high": 1.5,
    "xhigh": 2.2,
}

_EFFORT_BASE_MS: dict[str, int] = {
    "low": 12_000,
    "medium": 28_000,
    "high": 55_000,
    "xhigh": 95_000,
}

_EFFORT_BASE_TOKENS: dict[str, int] = {
    "low": 3_500,
    "medium": 9_000,
    "high": 18_000,
    "xhigh": 32_000,
}

_COST_TIER_BONUS: dict[str, float] = {
    "free": 0.06,
    "subscription": 0.04,
    "included_credits": 0.02,
    "paid_api": 0.0,
}

_REVIEW_SEVERITY_CYCLES: dict[str, float] = {
    "none": 0.0,
    "minor": 0.25,
    "low": 0.25,
    "moderate": 0.5,
    "medium": 0.5,
    "major": 1.0,
    "high": 1.0,
    "critical": 1.5,
    "blocking": 1.5,
}

_REVIEW_CYCLE_OVERHEAD_MS = 4_000


@dataclass(frozen=True)
class FailureClassification:
    cause: FailureCause
    affects_reasoning_quality: bool
    counts_toward_delivery_cost: bool
    retryable: bool
    relax_guard_allowed: bool
    requires_clarification: bool
    requires_revalidation: bool
    escalate_reasoning: bool
    recommended_action: str
    diagnostic_reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.cause, FailureCause):
            object.__setattr__(self, "cause", FailureCause(str(self.cause)))
        if self.relax_guard_allowed:
            raise ValueError("relax_guard_allowed must always be False; guards cannot be relaxed on retry")
        if not self.counts_toward_delivery_cost:
            raise ValueError("counts_toward_delivery_cost must be True so real delivery overhead is accounted for")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause": self.cause.value,
            "affects_reasoning_quality": self.affects_reasoning_quality,
            "counts_toward_delivery_cost": self.counts_toward_delivery_cost,
            "retryable": self.retryable,
            "relax_guard_allowed": self.relax_guard_allowed,
            "requires_clarification": self.requires_clarification,
            "requires_revalidation": self.requires_revalidation,
            "escalate_reasoning": self.escalate_reasoning,
            "recommended_action": self.recommended_action,
            "diagnostic_reason": self.diagnostic_reason,
        }


def _classification_for(cause: FailureCause, diagnostic_reason: str) -> FailureClassification:
    if cause == FailureCause.MODEL_REASONING:
        return FailureClassification(
            cause=cause,
            affects_reasoning_quality=True,
            counts_toward_delivery_cost=True,
            retryable=True,
            relax_guard_allowed=False,
            requires_clarification=False,
            requires_revalidation=False,
            escalate_reasoning=True,
            recommended_action="retry_or_escalate_reasoning",
            diagnostic_reason=diagnostic_reason,
        )
    if cause == FailureCause.PERMISSION_DENIED:
        return FailureClassification(
            cause=cause,
            affects_reasoning_quality=False,
            counts_toward_delivery_cost=True,
            retryable=False,
            relax_guard_allowed=False,
            requires_clarification=False,
            requires_revalidation=False,
            escalate_reasoning=False,
            recommended_action="halt_preserve_guard",
            diagnostic_reason=diagnostic_reason,
        )
    if cause == FailureCause.QUOTA:
        return FailureClassification(
            cause=cause,
            affects_reasoning_quality=False,
            counts_toward_delivery_cost=True,
            retryable=True,
            relax_guard_allowed=False,
            requires_clarification=False,
            requires_revalidation=False,
            escalate_reasoning=False,
            recommended_action="wait_or_switch_pool",
            diagnostic_reason=diagnostic_reason,
        )
    if cause == FailureCause.SKILL_DRIFT:
        return FailureClassification(
            cause=cause,
            affects_reasoning_quality=False,
            counts_toward_delivery_cost=True,
            retryable=False,
            relax_guard_allowed=False,
            requires_clarification=False,
            requires_revalidation=True,
            escalate_reasoning=False,
            recommended_action="revalidate_skills",
            diagnostic_reason=diagnostic_reason,
        )
    if cause == FailureCause.INCOMPLETE_REQUIREMENTS:
        return FailureClassification(
            cause=cause,
            affects_reasoning_quality=False,
            counts_toward_delivery_cost=True,
            retryable=False,
            relax_guard_allowed=False,
            requires_clarification=True,
            requires_revalidation=False,
            escalate_reasoning=False,
            recommended_action="request_clarification",
            diagnostic_reason=diagnostic_reason,
        )
    if cause == FailureCause.INTEGRATION:
        return FailureClassification(
            cause=cause,
            affects_reasoning_quality=False,
            counts_toward_delivery_cost=True,
            retryable=True,
            relax_guard_allowed=False,
            requires_clarification=False,
            requires_revalidation=False,
            escalate_reasoning=False,
            recommended_action="repair_integration",
            diagnostic_reason=diagnostic_reason,
        )
    return FailureClassification(
        cause=cause,
        affects_reasoning_quality=False,
        counts_toward_delivery_cost=True,
        retryable=cause == FailureCause.PROVIDER_INFRA,
        relax_guard_allowed=False,
        requires_clarification=False,
        requires_revalidation=False,
        escalate_reasoning=False,
        recommended_action="inspect_failure" if cause == FailureCause.UNKNOWN else "retry_with_backoff_or_failover",
        diagnostic_reason=diagnostic_reason,
    )


def classify_failure(
    *,
    outcome: str | None = None,
    fault_class: str | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    http_status: int | None = None,
    exit_code: int | None = None,
    record: LocalOutcomeRecord | None = None,
) -> FailureClassification:
    eff_outcome = outcome if outcome is not None else (record.outcome if record is not None else None)
    eff_fault = fault_class if fault_class is not None else (record.fault_class if record is not None else None)

    if (
        eff_outcome is None
        and eff_fault is None
        and error_code is None
        and error_message is None
        and http_status is None
        and exit_code is None
    ):
        raise ContractError("classify_failure requires at least one failure signal or record")

    for raw_tag in (eff_fault, error_code):
        if raw_tag is not None:
            norm_tag = raw_tag.strip().lower()
            if norm_tag in _EXACT_CAUSE_ALIASES:
                cause = _EXACT_CAUSE_ALIASES[norm_tag]
                return _classification_for(cause, f"classified via tag={norm_tag}")

    if http_status == 403:
        return _classification_for(FailureCause.PERMISSION_DENIED, "classified via http_status=403")
    if http_status == 429:
        return _classification_for(FailureCause.QUOTA, "classified via http_status=429")
    if http_status is not None and http_status in {500, 502, 503, 504, 529}:
        return _classification_for(FailureCause.PROVIDER_INFRA, f"classified via http_status={http_status}")

    combined = " ".join(
        part.strip().lower()
        for part in (eff_fault or "", error_code or "", error_message or "")
        if part and part.strip()
    )
    for cause, keywords in _CAUSE_KEYWORDS:
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", combined):
                return _classification_for(cause, f"classified via marker={kw}")

    norm_outcome = (eff_outcome or "").strip().lower()
    if norm_outcome == "infra_fault":
        return _classification_for(FailureCause.PROVIDER_INFRA, "classified via outcome=infra_fault")
    if norm_outcome in {"model_failure", "escaped_defect", "rejected"}:
        return _classification_for(FailureCause.MODEL_REASONING, f"classified via outcome={norm_outcome}")
    if exit_code is not None and exit_code != 0:
        return _classification_for(FailureCause.INTEGRATION, f"classified via exit_code={exit_code}")

    return _classification_for(FailureCause.UNKNOWN, "unrecognized failure signal")


@dataclass(frozen=True)
class CandidateDeliveryProfile:
    candidate_id: str
    resolved_release: str
    segment: str
    role: str
    task_class: str
    first_pass_acceptance_rate: float
    expected_rework_attempts: float
    expected_review_cycles: float
    escaped_defect_rate: float
    non_reasoning_failure_rate: float
    expected_end_to_end_ms: int
    expected_tokens_per_accepted: int | None
    expected_pool_draw: float
    expected_cost_micros_by_funding_class: dict[str, int]
    predicted_quality_range: tuple[float, float]
    reasoning_sample_count: int
    total_sample_count: int
    role_evidence_used: bool
    evidence_source: str
    evidence_revision: str
    cash_cohorts: tuple[tuple[str, str | None, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "resolved_release": self.resolved_release,
            "segment": self.segment,
            "role": self.role,
            "task_class": self.task_class,
            "first_pass_acceptance_rate": self.first_pass_acceptance_rate,
            "expected_rework_attempts": self.expected_rework_attempts,
            "expected_review_cycles": self.expected_review_cycles,
            "escaped_defect_rate": self.escaped_defect_rate,
            "non_reasoning_failure_rate": self.non_reasoning_failure_rate,
            "expected_end_to_end_ms": self.expected_end_to_end_ms,
            "expected_tokens_per_accepted": self.expected_tokens_per_accepted,
            "expected_pool_draw": self.expected_pool_draw,
            "cash_cohorts": [
                {"currency": currency, "tariff_revision": revision, "total_micros": amount}
                for currency, revision, amount in self.cash_cohorts
            ],
            "expected_cost_micros_by_funding_class": dict(
                sorted(self.expected_cost_micros_by_funding_class.items())
            ),
            "predicted_quality_range": list(self.predicted_quality_range),
            "reasoning_sample_count": self.reasoning_sample_count,
            "total_sample_count": self.total_sample_count,
            "role_evidence_used": self.role_evidence_used,
            "evidence_source": self.evidence_source,
            "evidence_revision": self.evidence_revision,
        }


@dataclass(frozen=True)
class RankedCandidateOutcome:
    candidate: CatalogCandidate
    profile: CandidateDeliveryProfile
    score: float
    usable_ratio: float
    preference_index: int | None
    is_prior_owner: bool
    switch_cost_penalty: float
    quality_component: float
    rework_penalty: float
    review_penalty: float
    defect_penalty: float
    delivery_cost_penalty: float
    headroom_bonus: float
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate.candidate_id,
            "profile": self.profile.to_dict(),
            "score": self.score,
            "usable_ratio": self.usable_ratio,
            "preference_index": self.preference_index,
            "is_prior_owner": self.is_prior_owner,
            "switch_cost_penalty": self.switch_cost_penalty,
            "quality_component": self.quality_component,
            "rework_penalty": self.rework_penalty,
            "review_penalty": self.review_penalty,
            "defect_penalty": self.defect_penalty,
            "delivery_cost_penalty": self.delivery_cost_penalty,
            "headroom_bonus": self.headroom_bonus,
            "reasoning": self.reasoning,
        }


@dataclass(frozen=True)
class EscalationRecommendation:
    should_escalate: bool
    action: str
    failure_classification: FailureClassification
    current_candidate_id: str | None
    current_effort: str | None
    recommended_candidate_id: str | None
    recommended_effort: str | None
    escalation_step: int
    max_escalation_steps: int
    remaining_escalation_steps: int
    relax_guard_allowed: bool
    diagnostic_evidence: tuple[str, ...]
    reason: str

    def __post_init__(self) -> None:
        if self.relax_guard_allowed:
            raise ValueError("relax_guard_allowed must always be False; guards cannot be relaxed on escalation")

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_escalate": self.should_escalate,
            "action": self.action,
            "failure_classification": self.failure_classification.to_dict(),
            "current_candidate_id": self.current_candidate_id,
            "current_effort": self.current_effort,
            "recommended_candidate_id": self.recommended_candidate_id,
            "recommended_effort": self.recommended_effort,
            "escalation_step": self.escalation_step,
            "max_escalation_steps": self.max_escalation_steps,
            "remaining_escalation_steps": self.remaining_escalation_steps,
            "relax_guard_allowed": self.relax_guard_allowed,
            "diagnostic_evidence": list(self.diagnostic_evidence),
            "reason": self.reason,
        }


def _resolve_task_type(task: TaskDescriptionV1) -> str:
    norm_class = task.task_class.strip().lower()
    if norm_class in ALLOWED_BENCHMARK_TASK_TYPES:
        return norm_class
    mapped = _TASK_CLASS_TO_TYPE.get(norm_class)
    if mapped is not None:
        return mapped
    norm_role = task.role.strip().lower()
    if norm_role in ALLOWED_BENCHMARK_TASK_TYPES:
        return norm_role
    return _TASK_CLASS_TO_TYPE.get(norm_role, "coding")


def _base_pool_draw(segment: str, effort: str) -> float:
    return _SEGMENT_BASE_DRAW.get(segment, 1.5) * _EFFORT_DRAW_MULTIPLIER.get(effort, 1.0)


def _benchmark_matches_candidate(record: BenchmarkRecord, candidate: CatalogCandidate) -> bool:
    identity = candidate.identity
    return (
        record.resolved_release == (identity.resolved_release or identity.requested_alias)
        and record.model_family == identity.model_family.strip().lower()
        and record.harness == identity.harness
        and record.effort == identity.effort.strip().lower()
        and record.tools == tuple(sorted({tool.strip().lower() for tool in identity.tools}))
    )


def _record_matches_candidate(record: LocalOutcomeRecord, candidate: CatalogCandidate) -> bool:
    ident = candidate.identity
    if record.execution_identity is not None:
        return record.execution_identity == ident
    if record.harness != ident.harness:
        return False
    if record.effort != ident.effort.strip().lower():
        return False
    if ident.resolved_release is not None:
        return record.resolved_release == ident.resolved_release
    return (
        record.model_family == ident.model_family.strip().lower()
        and record.requested_alias == ident.requested_alias
    )


def _is_reasoning_record(record: LocalOutcomeRecord) -> bool:
    if record.is_clean_accepted or record.is_escaped_defect:
        return True
    return record.is_reasoning_evaluated and classify_failure(record=record).affects_reasoning_quality


def _task_counts(reasoning_records: list[LocalOutcomeRecord]) -> tuple[int, int, int]:
    by_task: dict[str, list[LocalOutcomeRecord]] = {}
    for rec in reasoning_records:
        by_task.setdefault(rec.task_id, []).append(rec)
    first_pass_clean = defects = 0
    for items in by_task.values():
        first = min(items, key=lambda r: (parse_utc(r.observed_at), r.outcome_id))
        if any(r.is_escaped_defect for r in items):
            defects += 1
        elif first.is_clean_accepted and not any(r.escalated for r in items):
            first_pass_clean += 1
    return first_pass_clean, len(by_task) - first_pass_clean, defects


class DeliveryOutcomeRanker:
    def __init__(
        self,
        *,
        comparator: MatchedReleaseComparator | None = None,
        outcomes: Sequence[LocalOutcomeRecord] = (),
        priors: FamilyPriors | None = None,
        benchmark_prior_weight: float = 0.65,
    ) -> None:
        self._comparator = comparator
        self._extra_outcomes: list[LocalOutcomeRecord] = []
        self._extra_ids: set[str] = set()
        self._default_priors = priors if priors is not None else FamilyPriors.default()
        self._benchmark_prior_weight = benchmark_prior_weight
        if outcomes:
            self.record_outcomes(outcomes)

    @classmethod
    def from_ledger_evidence(
        cls,
        task: TaskDescriptionV1,
        snapshot: SnapshotV1,
        receipts: Sequence[UsageReceipt],
        benchmarks: Sequence[BenchmarkRecord],
    ) -> DeliveryOutcomeRanker:
        task_type = _TASK_CLASS_TO_TYPE.get(task.task_class.strip().lower())
        if task_type is None:
            return cls()
        role = task.role.strip().lower()
        as_of = parse_utc(snapshot.generated_at)
        receipts, _ = reconcile_receipt_records(receipts)
        rework_by_unit: dict[tuple[str, str, str], list[UsageReceipt]] = {}
        for receipt in receipts:
            source = receipt.source.strip().lower()
            if (
                receipt.project_id != task.project_id
                or _TASK_CLASS_TO_TYPE.get(receipt.task_class.strip().lower()) != task_type
                or receipt.attribution_kind.strip().lower() not in {"retry", "rework"}
                or "gateway" in source or "litellm" in source
            ):
                continue
            target_unit = receipt.parent_work_unit_id or receipt.work_unit_id
            if not target_unit:
                continue
            try:
                if parse_utc(receipt.observed_at) > as_of:
                    continue
            except ValueError:
                continue
            rescue_key = (receipt.run_id, target_unit, receipt.task_class.strip().lower())
            rework_by_unit.setdefault(rescue_key, []).append(receipt)

        attempt_records: dict[tuple[str, str], LocalOutcomeRecord] = {}
        direct_units: dict[tuple[str, str], tuple[str, str, str]] = {}
        for receipt in receipts:
            identity = receipt.identity
            source = receipt.source.strip().lower()
            if (
                receipt.project_id != task.project_id
                or receipt.role.strip().lower() != role
                or _TASK_CLASS_TO_TYPE.get(receipt.task_class.strip().lower()) != task_type
                or receipt.attribution_kind.strip().lower() not in {"direct", "retry", "rework"}
                or "gateway" in source or "litellm" in source
                or identity.resolved_release is None
            ):
                continue
            candidate_ids = {
                c.candidate_id for c in snapshot.candidates
                if c.identity == identity and c.pool_id == receipt.pool_id
            }
            if not candidate_ids:
                continue

            outcome = receipt.outcome.strip().lower()
            fault_class = None
            if outcome == "success":
                outcome = "accepted"
            elif outcome in {"failed", "error"}:
                outcome = "unclassified_failure"
            elif outcome in _EXACT_CAUSE_ALIASES and outcome not in ALLOWED_OUTCOME_CLASSES:
                fault_class = _EXACT_CAUSE_ALIASES[outcome].value
                if fault_class == FailureCause.MODEL_REASONING:
                    outcome = "model_failure"
                elif fault_class in {FailureCause.PROVIDER_INFRA, FailureCause.QUOTA}:
                    outcome = "infra_fault"
                else:
                    outcome = "unclassified_failure"
            if outcome not in ALLOWED_OUTCOME_CLASSES:
                continue

            try:
                observed_at = parse_utc(receipt.observed_at)
                if observed_at > as_of:
                    continue
                record = LocalOutcomeRecord.from_receipt(
                    receipt, task_type=task_type, domain=None, difficulty=None,
                    outcome=outcome, fault_class=fault_class,
                    candidate_id=next(iter(candidate_ids)) if len(candidate_ids) == 1 else None,
                )
            except ValueError:
                continue
            attempt_key = (receipt.run_id, receipt.attempt_id)
            task_id = canonical_payload_hash({"run_id": receipt.run_id, "task_id": record.task_id})
            attempt_records[attempt_key] = replace(
                record,
                task_id=task_id,
                observed_at=observed_at.isoformat(timespec="microseconds"),
                total_tokens=None if receipt.tokens.partial_coverage else record.total_tokens,
                cost_micros=record.cost_micros if receipt.cost.currency and receipt.cost.tariff_revision else None,
            )
            if receipt.attribution_kind.strip().lower() == "direct" and receipt.work_unit_id:
                direct_units[attempt_key] = (receipt.run_id, receipt.work_unit_id, receipt.task_class.strip().lower())

        for attempt_key, unit_key in direct_units.items():
            rec = attempt_records[attempt_key]
            rescues = [
                r for r in rework_by_unit.get(unit_key, ())
                if (r.run_id, r.attempt_id) != attempt_key
            ]
            if not rescues:
                continue
            rescues = [r for r in rescues if (r.run_id, r.attempt_id) not in attempt_records]
            combined_tokens: int | None = rec.total_tokens
            if combined_tokens is not None:
                for rescue in rescues:
                    rescue_tokens = rescue.tokens.computed_total()
                    if rescue.tokens.partial_coverage or rescue_tokens is None:
                        combined_tokens = None
                        break
                    combined_tokens += rescue_tokens
            combined_ms: int | None = rec.end_to_end_ms
            if combined_ms is not None:
                for rescue in rescues:
                    rescue_ms = (
                        rescue.latency.end_to_end_ms
                        if rescue.latency.end_to_end_ms is not None
                        else rescue.latency.execution_ms
                    )
                    if rescue_ms is None:
                        combined_ms = None
                        break
                    combined_ms += rescue_ms
            attempt_records[attempt_key] = replace(
                rec,
                total_tokens=combined_tokens,
                end_to_end_ms=combined_ms,
                escalated=True,
            )

        comparator = MatchedReleaseComparator()
        for benchmark in benchmarks:
            if benchmark.task_type != task_type or not 0 <= benchmark.score <= 1:
                continue
            try:
                if parse_utc(benchmark.observed_date) > as_of:
                    continue
            except ValueError:
                continue
            if any(_benchmark_matches_candidate(benchmark, candidate) for candidate in snapshot.candidates):
                comparator.import_benchmarks((benchmark,))
        return cls(comparator=comparator, outcomes=tuple(attempt_records.values()), benchmark_prior_weight=0.20)

    def record_outcomes(self, outcomes: Sequence[LocalOutcomeRecord]) -> int:
        added = 0
        for rec in outcomes:
            assert_no_sensitive_payload(rec.to_dict())
            if rec.outcome_id in self._extra_ids:
                continue
            self._extra_ids.add(rec.outcome_id)
            self._extra_outcomes.append(rec)
            added += 1
        return added

    def list_outcomes(self) -> tuple[LocalOutcomeRecord, ...]:
        return self._all_outcomes()

    def _all_outcomes(self) -> tuple[LocalOutcomeRecord, ...]:
        combined: list[LocalOutcomeRecord] = []
        seen: set[str] = set()
        if self._comparator is not None:
            for rec in self._comparator.list_outcomes():
                if rec.outcome_id not in seen:
                    seen.add(rec.outcome_id)
                    combined.append(rec)
        for rec in self._extra_outcomes:
            if rec.outcome_id not in seen:
                seen.add(rec.outcome_id)
                combined.append(rec)
        return tuple(combined)

    def evidence_revision(self, priors: FamilyPriors | None = None) -> str:
        active_priors = priors if priors is not None else self._default_priors
        outcomes = self.list_outcomes()
        benchmarks = self._comparator.list_benchmarks() if self._comparator is not None else ()
        if not outcomes and not benchmarks:
            return f"priors-v1:{active_priors.fingerprint()[:12]}"
        payload = {
            "priors": active_priors.fingerprint(),
            "benchmark_prior_weight": self._benchmark_prior_weight,
            "outcomes": [r.to_dict() for r in sorted(outcomes, key=lambda r: r.outcome_id)],
            "benchmarks": sorted(
                (b.to_dict() for b in benchmarks), key=lambda b: str(b["record_id"]),
            ),
        }
        return f"evidence-v1:{canonical_payload_hash(payload)[:12]}"

    def estimate_profile(
        self,
        *,
        candidate: CatalogCandidate,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        priors: FamilyPriors | None = None,
        benchmark_basis: tuple[str, str] | None = None,
        use_benchmarks: bool = True,
    ) -> CandidateDeliveryProfile:
        active_priors = priors if priors is not None else self._default_priors
        segment = (
            active_priors.segment_for(
                candidate.identity.model_family,
                provider=candidate.identity.provider,
                fallback=candidate.segment_prior,
            )
            or "B"
        )
        effort_norm = candidate.identity.effort.strip().lower()
        task_type = _resolve_task_type(task)
        norm_domain = task.domain.strip().lower()
        norm_role = task.role.strip().lower()
        release = candidate.identity.resolved_release or candidate.identity.requested_alias
        ev_rev = self.evidence_revision(active_priors)

        all_outcomes = self.list_outcomes()
        task_matched = [
            rec
            for rec in all_outcomes
            if rec.task_type == task_type and (rec.role is None or rec.role == norm_role)
            and _record_matches_candidate(rec, candidate)
        ]
        domain_matched = [rec for rec in task_matched if rec.domain in {norm_domain, norm_role}]
        matched = domain_matched if domain_matched else task_matched

        base_ms = _EFFORT_BASE_MS.get(effort_norm, 28_000)
        base_tokens = _EFFORT_BASE_TOKENS.get(effort_norm, 9_000)
        base_draw = _base_pool_draw(segment, effort_norm)
        eff_adj = (effort_rank(effort_norm) - 2) * 0.025
        prior_accept = max(0.35, min(0.96, _SEGMENT_PRIOR_ACCEPTANCE.get(segment, 0.75) + eff_adj))
        prior_defect = _SEGMENT_PRIOR_DEFECT.get(segment, 0.07)

        ext_score: float | None = None
        ext_unc: float | None = None
        if self._comparator is not None and use_benchmarks:
            agg = self._comparator.aggregate_benchmarks(
                dataset=benchmark_basis[0] if benchmark_basis else None,
                scoring_method=benchmark_basis[1] if benchmark_basis else None,
                resolved_release=release,
                task_type=task_type,
                effort=effort_norm,
                harness=candidate.identity.harness,
                model_family=candidate.identity.model_family.strip().lower(),
                tools=candidate.identity.tools,
            )
            if agg.weighted_score is not None and 0.0 <= agg.weighted_score <= 1.0:
                ext_score = agg.weighted_score
                ext_unc = agg.combined_uncertainty

        if ext_score is not None:
            weight = self._benchmark_prior_weight
            prior_accept = weight * ext_score + (1.0 - weight) * prior_accept

        reasoning_records = [rec for rec in matched if _is_reasoning_record(rec)]
        non_reasoning_records = [rec for rec in matched if not _is_reasoning_record(rec)]
        reasoning_n = len(reasoning_records)
        total_n = len(matched)
        clean_accepted_n = sum(1 for rec in reasoning_records if rec.is_clean_accepted)

        cand_succ, cand_fail, escaped_defect_n = _task_counts(reasoning_records)
        task_n = cand_succ + cand_fail
        expected_tokens: int | None
        if task_n > 0:
            first_pass_rate = cand_succ / task_n
            defect_rate = escaped_defect_n / task_n
            non_reasoning_rate = len(non_reasoning_records) / total_n

            if clean_accepted_n > 0:
                attempts_per_accepted = total_n / clean_accepted_n
                reasoning_attempts_per_accepted = reasoning_n / clean_accepted_n
                expected_rework = max(0.0, reasoning_attempts_per_accepted - 1.0)
            else:
                attempts_per_accepted = float(total_n + 1)
                expected_rework = float(reasoning_n)

            severity_extra = sum(
                _REVIEW_SEVERITY_CYCLES.get((rec.review_severity or "none").strip().lower(), 0.0)
                + (0.5 if rec.escalated else 0.0)
                for rec in reasoning_records
            ) / reasoning_n
            expected_reviews = 1.0 + expected_rework + severity_extra

            token_values = [rec.total_tokens for rec in matched if rec.total_tokens is not None]
            if token_values:
                avg_tokens = sum(token_values) / len(token_values)
                if clean_accepted_n > 0 and len(token_values) == total_n:
                    expected_tokens = round(sum(token_values) / clean_accepted_n)
                else:
                    expected_tokens = round(avg_tokens * attempts_per_accepted)
            else:
                expected_tokens = None

            ms_values = [rec.end_to_end_ms for rec in matched if rec.end_to_end_ms is not None]
            review_extra_ms = round(max(0.0, expected_reviews - 1.0) * _REVIEW_CYCLE_OVERHEAD_MS)
            if ms_values:
                avg_ms = sum(ms_values) / len(ms_values)
                if clean_accepted_n > 0 and len(ms_values) == total_n:
                    expected_ms = round(sum(ms_values) / clean_accepted_n) + review_extra_ms
                else:
                    expected_ms = round(avg_ms * attempts_per_accepted) + review_extra_ms
            else:
                expected_ms = round(base_ms * attempts_per_accepted) + review_extra_ms

            expected_draw = round(base_draw * attempts_per_accepted, 4)

            prior_weight = 1.5 if task_n >= policy.min_evidence_samples else 3.0
            family_peers = [
                rec
                for rec in all_outcomes
                if rec.task_type == task_type
                and (rec.role is None or rec.role == norm_role)
                and rec.model_family == candidate.identity.model_family.strip().lower()
                and not _record_matches_candidate(rec, candidate)
                and _is_reasoning_record(rec)
            ]
            fam_succ, fam_fail, _ = _task_counts(family_peers)
            posterior = hierarchical_beta_posterior(
                segment_prior_mean=prior_accept,
                family_successes=fam_succ,
                family_failures=fam_fail,
                candidate_successes=cand_succ,
                candidate_failures=cand_fail,
                kappa_family=6.0,
                kappa_cell=prior_weight,
                min_samples=policy.min_evidence_samples,
            )
            posterior_defect = (defect_rate * task_n + prior_defect * prior_weight) / (
                task_n + prior_weight
            )
            unc_widen = 0.04 if task.uncertainty == "unknown" else (0.025 if task.uncertainty == "high" else 0.0)
            q_low = round(max(0.05, posterior.lcb_95 - 0.5 * posterior_defect - unc_widen), 3)
            q_high = round(min(0.99, max(q_low, posterior.ucb_95)), 3)

            role_evidence_used = True
            evidence_source = (
                "local_role_evidence"
                if ext_score is None
                else "local_plus_benchmark_prior"
            )
        else:
            first_pass_rate = round(prior_accept, 4)
            defect_rate = prior_defect
            non_reasoning_rate = 1.0 if total_n > 0 else 0.0
            attempts_per_accepted = (1.0 / max(0.25, first_pass_rate)) * (1.0 + non_reasoning_rate)
            expected_rework = max(0.0, (1.0 / max(0.25, first_pass_rate)) - 1.0)
            expected_reviews = 1.0 + expected_rework
            expected_tokens = round(base_tokens * attempts_per_accepted)
            expected_ms = round(base_ms * attempts_per_accepted) + round(
                expected_rework * _REVIEW_CYCLE_OVERHEAD_MS
            )
            if non_reasoning_records:
                baseline_attempts = 1.0 / max(0.25, first_pass_rate)
                known_tokens = [r.total_tokens for r in matched if r.total_tokens is not None]
                expected_tokens = (
                    round(baseline_attempts * (base_tokens + sum(known_tokens) / len(known_tokens)))
                    if known_tokens else None
                )
                overhead_ms = sum(
                    rec.end_to_end_ms if rec.end_to_end_ms is not None else base_ms for rec in non_reasoning_records
                ) / total_n
                expected_ms = round(baseline_attempts * (base_ms + overhead_ms)) + round(
                    expected_rework * _REVIEW_CYCLE_OVERHEAD_MS
                )
            expected_draw = round(base_draw * attempts_per_accepted, 4)
            unc_base = (ext_unc + 0.08) if ext_unc is not None else 0.14
            unc_widen = 0.04 if task.uncertainty in {"high", "unknown"} else (0.02 if task.uncertainty == "medium" else 0.0)
            effective_q = max(0.05, min(0.96, first_pass_rate - 0.5 * defect_rate))
            q_low = round(max(0.05, effective_q - unc_base - unc_widen), 3)
            q_high = round(min(0.99, effective_q + unc_base), 3)
            role_evidence_used = False
            evidence_source = "external_benchmark_prior" if ext_score is not None else "segment_prior_fallback"
            if non_reasoning_records:
                evidence_source = "local_delivery_overhead" if ext_score is None else "local_overhead_plus_benchmark_prior"

        cost_totals: dict[str, dict[tuple[str, str | None], int]] = {}
        for rec in matched:
            if rec.cost_micros is not None:
                cohort = (rec.currency, rec.tariff_revision)
                cost_groups = cost_totals.setdefault(rec.funding_class, {})
                cost_groups[cohort] = cost_groups.get(cohort, 0) + rec.cost_micros
        expected_costs: dict[str, int] = {}
        for funding_class, groups in cost_totals.items():
            if len(groups) != 1:
                continue
            (currency, _), total_micros = next(iter(groups.items()))
            if funding_class == "cash_spend" and currency != "USD":
                continue
            if clean_accepted_n > 0:
                expected_costs[funding_class] = round(total_micros / clean_accepted_n)
            else:
                expected_costs[funding_class] = round((total_micros / total_n) * attempts_per_accepted)

        return CandidateDeliveryProfile(
            candidate_id=candidate.candidate_id,
            resolved_release=release,
            segment=segment,
            role=task.role,
            task_class=task_type,
            first_pass_acceptance_rate=round(first_pass_rate, 4),
            expected_rework_attempts=round(expected_rework, 4),
            expected_review_cycles=round(expected_reviews, 4),
            escaped_defect_rate=round(defect_rate, 4),
            non_reasoning_failure_rate=round(non_reasoning_rate, 4),
            expected_end_to_end_ms=expected_ms,
            expected_tokens_per_accepted=expected_tokens,
            expected_pool_draw=expected_draw,
            expected_cost_micros_by_funding_class=expected_costs,
            cash_cohorts=tuple(
                (currency, revision, amount)
                for (currency, revision), amount in sorted(
                    cost_totals.get("cash_spend", {}).items(), key=lambda item: (item[0][0], item[0][1] or "")
                )
            ),
            predicted_quality_range=(q_low, q_high),
            reasoning_sample_count=task_n,
            total_sample_count=total_n,
            role_evidence_used=role_evidence_used,
            evidence_source=evidence_source,
            evidence_revision=ev_rev,
        )

    def rank_candidates(
        self,
        *,
        candidates: Sequence[CatalogCandidate],
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        usable_ratios: Mapping[str, float] | None = None,
        priors: FamilyPriors | None = None,
    ) -> tuple[RankedCandidateOutcome, ...]:
        active_priors = priors if priors is not None else self._default_priors
        ratios = usable_ratios if usable_ratios is not None else {}
        scored: list[RankedCandidateOutcome] = []

        basis = None
        if self._comparator is not None:
            task_type = _resolve_task_type(task)
            records = [r for r in self._comparator.list_benchmarks() if r.task_type == task_type]
            basis = common_benchmark_basis([
                [r for r in records if _benchmark_matches_candidate(r, candidate)] for candidate in candidates
            ])

        for candidate in candidates:
            profile = self.estimate_profile(
                benchmark_basis=basis,
                use_benchmarks=basis is not None,
                candidate=candidate,
                task=task,
                policy=policy,
                priors=active_priors,
            )
            usable = max(0.0, min(1.0, float(ratios.get(candidate.candidate_id, 1.0))))
            q_low, q_high = profile.predicted_quality_range
            conservative_q = 0.6 * profile.first_pass_acceptance_rate + 0.4 * q_low
            quality_component = round(1.20 * conservative_q, 6)
            defect_penalty = round(1.40 * profile.escaped_defect_rate, 6)
            rework_penalty = round(0.22 * min(profile.expected_rework_attempts, 5.0), 6)
            review_penalty = round(0.10 * min(max(0.0, profile.expected_review_cycles - 1.0), 5.0), 6)

            latency_pen = 0.22 * math.log1p(profile.expected_end_to_end_ms / 15_000.0)
            scoring_tokens = profile.expected_tokens_per_accepted
            if scoring_tokens is None:
                scoring_tokens = _EFFORT_BASE_TOKENS["medium"]
            token_pen = 0.20 * math.log1p(scoring_tokens / 4_000.0)
            draw_pen = 0.12 * math.log1p(profile.expected_pool_draw / 1.5)
            cash_micros = profile.expected_cost_micros_by_funding_class.get("cash_spend", 0)
            cash_pen = 0.18 * math.log1p(cash_micros / 50_000.0)
            tier_bonus = _COST_TIER_BONUS.get(candidate.cost_tier, 0.0)
            delivery_cost_penalty = round(max(0.0, latency_pen + token_pen + draw_pen + cash_pen - tier_bonus), 6)

            headroom_bonus = round(0.12 * usable, 6)
            scarcity_penalty = round(0.55 * (max(0.0, (0.25 - usable) / 0.25) ** 2), 6)
            is_owner, switch_penalty = compute_switch_penalty(candidate, task, policy)
            pref_idx = preference_index(candidate, task, policy)

            total_score = round(
                quality_component
                - defect_penalty
                - rework_penalty
                - review_penalty
                - delivery_cost_penalty
                - scarcity_penalty
                + headroom_bonus
                - switch_penalty,
                6,
            )

            owner_note = ", prior_owner=true" if is_owner else (
                f", switch_penalty={switch_penalty:.3f}" if switch_penalty > 0.0 else ""
            )
            reasoning = (
                f"{candidate.candidate_id}: score={total_score:.3f}, "
                f"accept={profile.first_pass_acceptance_rate:.2f}, "
                f"q_range=[{q_low:.3f},{q_high:.3f}], "
                f"rework={profile.expected_rework_attempts:.2f}, "
                f"reviews={profile.expected_review_cycles:.2f}, "
                f"defects={profile.escaped_defect_rate:.2f}, "
                f"tokens={profile.expected_tokens_per_accepted}, "
                f"e2e_ms={profile.expected_end_to_end_ms}, "
                f"reasoning_samples={profile.reasoning_sample_count}, "
                f"source={profile.evidence_source}{owner_note}"
            )

            if profile.cash_cohorts and "cash_spend" not in profile.expected_cost_micros_by_funding_class:
                reasoning += f", cash_spend_unpriced={profile.cash_cohorts}"

            scored.append(
                RankedCandidateOutcome(
                    candidate=candidate,
                    profile=profile,
                    score=total_score,
                    usable_ratio=usable,
                    preference_index=pref_idx,
                    is_prior_owner=is_owner,
                    switch_cost_penalty=switch_penalty,
                    quality_component=quality_component,
                    rework_penalty=rework_penalty,
                    review_penalty=review_penalty,
                    defect_penalty=defect_penalty,
                    delivery_cost_penalty=delivery_cost_penalty,
                    headroom_bonus=headroom_bonus,
                    reasoning=reasoning,
                )
            )

        return tuple(
            apply_near_tie_preferences(
                scored,
                score_fn=lambda r: r.score,
                preference_fn=lambda r: r.preference_index,
                key_fn=lambda r: r.candidate.candidate_id,
                delta=DEFAULT_NEAR_TIE_DELTA,
            )
        )

    def recommend_escalation(
        self,
        *,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        failure: FailureClassification,
        current_candidate_id: str | None = None,
        prior_reasoning_failures: int | None = None,
        current_escalation_step: int | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
        gate_engine: EligibilityGateEngine | None = None,
    ) -> EscalationRecommendation:
        active_priors = priors if priors is not None else self._default_priors
        active_gates = gate_engine if gate_engine is not None else EligibilityGateEngine(priors=active_priors)
        now = clock.now() if clock is not None else parse_utc(snapshot.generated_at)

        curr_id = current_candidate_id or task.prior_owner_candidate_id
        curr_cand = next((c for c in snapshot.candidates if c.candidate_id == curr_id), None) if curr_id else None
        curr_effort = curr_cand.identity.effort.strip().lower() if curr_cand is not None else None
        max_steps = max(0, int(policy.escalation_max_steps))

        if current_escalation_step is not None and current_escalation_step < 0:
            raise ValueError("current_escalation_step must be non-negative")
        if prior_reasoning_failures is not None and prior_reasoning_failures < 0:
            raise ValueError("prior_reasoning_failures must be non-negative")

        if failure.cause == FailureCause.PERMISSION_DENIED:
            evidence: tuple[str, ...] = (
                f"failure_cause:{failure.cause.value}",
                "guard_preserved:permission_denied_cannot_retry_via_more_permissive_harness",
                failure.diagnostic_reason,
            )
            return EscalationRecommendation(
                should_escalate=False,
                action="halt_guard_preserved",
                failure_classification=failure,
                current_candidate_id=curr_id,
                current_effort=curr_effort,
                recommended_candidate_id=None,
                recommended_effort=None,
                escalation_step=0,
                max_escalation_steps=max_steps,
                remaining_escalation_steps=max_steps,
                relax_guard_allowed=False,
                diagnostic_evidence=evidence,
                reason="permission_denied: guard preserved; retrying through a more permissive harness is forbidden",
            )

        if failure.cause == FailureCause.INCOMPLETE_REQUIREMENTS:
            return EscalationRecommendation(
                should_escalate=False,
                action="request_clarification",
                failure_classification=failure,
                current_candidate_id=curr_id,
                current_effort=curr_effort,
                recommended_candidate_id=None,
                recommended_effort=None,
                escalation_step=0,
                max_escalation_steps=max_steps,
                remaining_escalation_steps=max_steps,
                relax_guard_allowed=False,
                diagnostic_evidence=(f"failure_cause:{failure.cause.value}", failure.diagnostic_reason),
                reason="incomplete_requirements: clarify task specification before retrying",
            )

        if failure.cause == FailureCause.SKILL_DRIFT:
            return EscalationRecommendation(
                should_escalate=False,
                action="revalidate_skills",
                failure_classification=failure,
                current_candidate_id=curr_id,
                current_effort=curr_effort,
                recommended_candidate_id=None,
                recommended_effort=None,
                escalation_step=0,
                max_escalation_steps=max_steps,
                remaining_escalation_steps=max_steps,
                relax_guard_allowed=False,
                diagnostic_evidence=(f"failure_cause:{failure.cause.value}", failure.diagnostic_reason),
                reason="skill_drift: revalidate affected skill and capability proofs before dispatch",
            )

        gate_meta = active_gates.evaluate(task, policy, snapshot, now=now, priors=active_priors)
        pools = {pool.pool_id: pool for pool in snapshot.pools}
        passing = []
        for ev in gate_meta.evaluations:
            candidate = ev.candidate
            if not ev.passed or (policy.strict_pin and candidate.candidate_id != policy.strict_pin):
                continue
            pool = pools.get(candidate.pool_id)
            effort = candidate.identity.effort.strip().lower()
            if pool is None or effort not in EFFORT_LEVELS:
                continue
            _, blocked, _ = assess_pool_availability(
                pool=pool, task=task, policy=policy, snapshot=snapshot, now=now,
                estimated_draw=_base_pool_draw(ev.segment or "B", effort),
            )
            if not blocked:
                passing.append(ev)

        retry = next((ev.candidate for ev in passing if ev.candidate.candidate_id == curr_id), None)
        if failure.cause != FailureCause.MODEL_REASONING:
            action = "retry_without_escalation" if retry else "wait_for_capacity"
            if failure.cause == FailureCause.QUOTA:
                retry = next((
                    ev.candidate for ev in passing
                    if curr_cand is not None and ev.candidate.pool_id != curr_cand.pool_id
                    and ev.candidate.entitlement_id != curr_cand.entitlement_id
                ), None)
                action = "switch_pool" if retry else "wait_for_capacity"
            elif not failure.retryable:
                retry = None
                action = failure.recommended_action
            return EscalationRecommendation(
                should_escalate=False,
                action=action,
                failure_classification=failure,
                current_candidate_id=curr_id,
                current_effort=curr_effort,
                recommended_candidate_id=retry.candidate_id if retry else None,
                recommended_effort=retry.identity.effort if retry else None,
                escalation_step=0,
                max_escalation_steps=max_steps,
                remaining_escalation_steps=max_steps,
                relax_guard_allowed=False,
                diagnostic_evidence=(
                    f"failure_cause:{failure.cause.value}",
                    "non_reasoning_fault_excluded_from_model_escalation",
                    failure.diagnostic_reason,
                ),
                reason=(
                    f"{failure.cause.value}: non-reasoning failure; handle via "
                    f"{failure.recommended_action} without escalating model reasoning tier"
                ),
            )

        attempts = prior_reasoning_failures if prior_reasoning_failures is not None else task.prior_attempts
        if current_escalation_step is not None:
            if current_escalation_step >= max_steps or max_steps <= 0:
                return EscalationRecommendation(
                    should_escalate=False,
                    action="halt_max_escalation_reached",
                    failure_classification=failure,
                    current_candidate_id=curr_id,
                    current_effort=curr_effort,
                    recommended_candidate_id=None,
                    recommended_effort=None,
                    escalation_step=current_escalation_step,
                    max_escalation_steps=max_steps,
                    remaining_escalation_steps=0,
                    relax_guard_allowed=False,
                    diagnostic_evidence=(
                        f"failure_cause:{failure.cause.value}",
                        f"escalation_step:{current_escalation_step}/{max_steps}",
                        failure.diagnostic_reason,
                    ),
                    reason=f"escalation_limit_reached: step {current_escalation_step} reached escalation_max_steps={max_steps}",
                )
            next_step = current_escalation_step + 1
        else:
            if attempts <= 0:
                return EscalationRecommendation(
                    should_escalate=False,
                    action="retry_without_escalation" if retry else "wait_for_capacity",
                    failure_classification=failure,
                    current_candidate_id=curr_id,
                    current_effort=curr_effort,
                    recommended_candidate_id=retry.candidate_id if retry else None,
                    recommended_effort=retry.identity.effort if retry else None,
                    escalation_step=0,
                    max_escalation_steps=max_steps,
                    remaining_escalation_steps=max_steps,
                    relax_guard_allowed=False,
                    diagnostic_evidence=(
                        f"failure_cause:{failure.cause.value}",
                        "prior_reasoning_failures:0",
                        failure.diagnostic_reason,
                    ),
                    reason="retry current route once" if retry else "current route unavailable",
                )
            if max_steps <= 0 or attempts > max_steps:
                return EscalationRecommendation(
                    should_escalate=False,
                    action="halt_max_escalation_reached",
                    failure_classification=failure,
                    current_candidate_id=curr_id,
                    current_effort=curr_effort,
                    recommended_candidate_id=None,
                    recommended_effort=None,
                    escalation_step=max_steps,
                    max_escalation_steps=max_steps,
                    remaining_escalation_steps=0,
                    relax_guard_allowed=False,
                    diagnostic_evidence=(
                        f"failure_cause:{failure.cause.value}",
                        f"prior_reasoning_failures:{attempts}",
                        f"max_escalation_steps:{max_steps}",
                        failure.diagnostic_reason,
                    ),
                    reason=f"escalation_limit_reached: {attempts} reasoning failures exceed escalation_max_steps={max_steps}",
                )
            next_step = attempts

        remaining_steps = max(0, max_steps - next_step)

        if curr_cand is not None and curr_effort in EFFORT_LEVELS:
            curr_eff_rank = effort_rank(curr_cand.identity.effort)
            same_family_higher_effort = [
                ev.candidate
                for ev in passing
                if ev.candidate.candidate_id != curr_cand.candidate_id
                and ev.candidate.identity.model_family.lower() == curr_cand.identity.model_family.lower()
                and ev.candidate.identity.harness == curr_cand.identity.harness
                and effort_rank(ev.candidate.identity.effort) > curr_eff_rank
            ]
            if same_family_higher_effort:
                same_family_higher_effort.sort(
                    key=lambda c: (effort_rank(c.identity.effort), c.candidate_id)
                )
                chosen = same_family_higher_effort[0]
                evidence = (
                    f"failure_cause:{failure.cause.value}",
                    f"prior_reasoning_failures:{attempts}",
                    f"escalation_step:{next_step}/{max_steps}",
                    f"from:{curr_cand.candidate_id}@{curr_cand.identity.effort}",
                    f"to:{chosen.candidate_id}@{chosen.identity.effort}",
                    failure.diagnostic_reason,
                )
                return EscalationRecommendation(
                    should_escalate=True,
                    action="escalate_effort",
                    failure_classification=failure,
                    current_candidate_id=curr_cand.candidate_id,
                    current_effort=curr_cand.identity.effort,
                    recommended_candidate_id=chosen.candidate_id,
                    recommended_effort=chosen.identity.effort,
                    escalation_step=next_step,
                    max_escalation_steps=max_steps,
                    remaining_escalation_steps=remaining_steps,
                    relax_guard_allowed=False,
                    diagnostic_evidence=evidence,
                    reason=(
                        f"escalate_effort: step {next_step}/{max_steps} from "
                        f"{curr_cand.candidate_id} ({curr_cand.identity.effort}) to "
                        f"{chosen.candidate_id} ({chosen.identity.effort})"
                    ),
                )

            curr_seg = (
                active_priors.segment_for(
                    curr_cand.identity.model_family,
                    provider=curr_cand.identity.provider,
                    fallback=curr_cand.segment_prior,
                )
                or "B"
            )
            curr_seg_rank = segment_rank(curr_seg)
            higher_candidates = [
                ev.candidate
                for ev in passing
                if ev.candidate.candidate_id != curr_cand.candidate_id
                and ev.segment is not None
                and (
                    segment_rank(ev.segment) > curr_seg_rank
                    or (
                        segment_rank(ev.segment) == curr_seg_rank
                        and effort_rank(ev.candidate.identity.effort) > curr_eff_rank
                    )
                )
            ]
            if higher_candidates:
                ranked_higher = self.rank_candidates(
                    candidates=higher_candidates,
                    task=task,
                    policy=policy,
                    priors=active_priors,
                )
                chosen = ranked_higher[0].candidate
                evidence = (
                    f"failure_cause:{failure.cause.value}",
                    f"prior_reasoning_failures:{attempts}",
                    f"escalation_step:{next_step}/{max_steps}",
                    f"from:{curr_cand.candidate_id}@{curr_cand.identity.effort}",
                    f"to:{chosen.candidate_id}@{chosen.identity.effort}",
                    failure.diagnostic_reason,
                )
                return EscalationRecommendation(
                    should_escalate=True,
                    action="escalate_candidate",
                    failure_classification=failure,
                    current_candidate_id=curr_cand.candidate_id,
                    current_effort=curr_cand.identity.effort,
                    recommended_candidate_id=chosen.candidate_id,
                    recommended_effort=chosen.identity.effort,
                    escalation_step=next_step,
                    max_escalation_steps=max_steps,
                    remaining_escalation_steps=remaining_steps,
                    relax_guard_allowed=False,
                    diagnostic_evidence=evidence,
                    reason=(
                        f"escalate_candidate: step {next_step}/{max_steps} from "
                        f"{curr_cand.candidate_id} ({curr_seg}/{curr_cand.identity.effort}) to "
                        f"{chosen.candidate_id} ({chosen.identity.effort})"
                    ),
                )

        elif curr_cand is None and passing:
            ranked_all = self.rank_candidates(
                candidates=[ev.candidate for ev in passing],
                task=task,
                policy=policy,
                priors=active_priors,
            )
            chosen = ranked_all[0].candidate
            return EscalationRecommendation(
                should_escalate=True,
                action="escalate_candidate",
                failure_classification=failure,
                current_candidate_id=curr_id,
                current_effort=curr_effort,
                recommended_candidate_id=chosen.candidate_id,
                recommended_effort=chosen.identity.effort,
                escalation_step=next_step,
                max_escalation_steps=max_steps,
                remaining_escalation_steps=remaining_steps,
                relax_guard_allowed=False,
                diagnostic_evidence=(
                    f"failure_cause:{failure.cause.value}",
                    f"prior_reasoning_failures:{attempts}",
                    f"escalation_step:{next_step}/{max_steps}",
                    f"to:{chosen.candidate_id}@{chosen.identity.effort}",
                    failure.diagnostic_reason,
                ),
                reason=f"escalate_candidate: step {next_step}/{max_steps} selected {chosen.candidate_id}",
            )

        return EscalationRecommendation(
            should_escalate=False,
            action="halt_no_higher_candidate",
            failure_classification=failure,
            current_candidate_id=curr_id,
            current_effort=curr_effort,
            recommended_candidate_id=None,
            recommended_effort=None,
            escalation_step=next_step,
            max_escalation_steps=max_steps,
            remaining_escalation_steps=remaining_steps,
            relax_guard_allowed=False,
            diagnostic_evidence=(
                f"failure_cause:{failure.cause.value}",
                f"prior_reasoning_failures:{attempts}",
                "no_higher_qualified_candidate_available",
                failure.diagnostic_reason,
            ),
            reason="halt_no_higher_candidate: no higher effort or stronger qualified candidate is eligible",
        )


def recommend_escalation(
    *,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    snapshot: SnapshotV1,
    failure: FailureClassification,
    current_candidate_id: str | None = None,
    prior_reasoning_failures: int | None = None,
    current_escalation_step: int | None = None,
    clock: Clock | None = None,
    priors: FamilyPriors | None = None,
    ranker: DeliveryOutcomeRanker | None = None,
) -> EscalationRecommendation:
    active_ranker = ranker if ranker is not None else DeliveryOutcomeRanker(priors=priors)
    return active_ranker.recommend_escalation(
        task=task,
        policy=policy,
        snapshot=snapshot,
        failure=failure,
        current_candidate_id=current_candidate_id,
        prior_reasoning_failures=prior_reasoning_failures,
        current_escalation_step=current_escalation_step,
        clock=clock,
        priors=priors,
    )
