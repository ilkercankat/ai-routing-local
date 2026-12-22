from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ai_routing.ledger.store import LedgerStore

from ai_routing._compat import lazy_exports
from ai_routing.clock import Clock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_DECISION_OUTCOMES,
    ALLOWED_FUNDING_CLASSES,
    CONTRACT_VERSION,
    ContractError,
    ProjectPolicyV1,
    RouteDecisionV1,
    SnapshotV1,
    TaskDescriptionV1,
    assert_no_sensitive_payload,
    canonical_payload_hash,
)
from ai_routing.router.forecast import ForecastContext, ForecastRouteSelector
from ai_routing.router.priors import FamilyPriors
from ai_routing.router.selector import RouteSelector
from ai_routing.router.ranking import ALLOWED_FAILURE_CAUSES, DeliveryOutcomeRanker, FailureCause

OUTCOME_STATUS_UNOBSERVED = "unobserved"
OUTCOME_STATUS_OBSERVED = "observed"
ALLOWED_OUTCOME_STATUSES: frozenset[str] = frozenset({
    OUTCOME_STATUS_UNOBSERVED,
    OUTCOME_STATUS_OBSERVED,
})
ALLOWED_DEFECT_SEVERITIES: frozenset[str] = frozenset({"low", "medium", "high", "critical"})

_EXTRA_FORBIDDEN_SHADOW_KEYS: frozenset[str] = frozenset({
    "eğilim_profili",
    "diff",
    "git_diff",
    "patch",
    "file_content",
    "file_contents",
    "repo_content",
    "repo_files",
    "source_file",
    "private_key",
    "raw_transcript",
    "prompt_text",
})

_EXTRA_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----"),
)


class _Selectable(Protocol):
    def select(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> RouteDecisionV1: ...


def assert_no_private_shadow_material(payload: Any, path: str = "$") -> None:
    assert_no_sensitive_payload(
        payload, path=path, extra_keys=_EXTRA_FORBIDDEN_SHADOW_KEYS, extra_patterns=_EXTRA_SECRET_VALUE_PATTERNS
    )


def _validate_probability(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"Expected numeric probability for {name!r}")
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ContractError(f"{name!r} must be within [0.0, 1.0], got {value!r}")


def _validate_utc(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"Expected non-empty UTC timestamp for {name!r}")
    try:
        parse_utc(value)
    except ValueError as exc:
        raise ContractError(f"Invalid UTC timestamp for {name!r}: {value!r}") from exc


def _call_selector(
    selector: _Selectable | ForecastRouteSelector,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    snapshot: SnapshotV1,
    *,
    context: ForecastContext | None,
    clock: Clock | None,
    priors: FamilyPriors | None,
    ranker: DeliveryOutcomeRanker | None,
) -> RouteDecisionV1:
    if isinstance(selector, ForecastRouteSelector):
        if ranker is None:
            return selector.select(task, policy, snapshot, context=context, clock=clock, priors=priors)
        return selector.select(
            task,
            policy,
            snapshot,
            context=context,
            clock=clock,
            priors=priors,
            ranker=ranker,
        )
    if ranker is not None:
        if not isinstance(selector, RouteSelector):
            raise ContractError("Selector does not support ledger evidence. Set use_ledger_evidence=False to opt out.")
        return selector.select(task, policy, snapshot, clock=clock, priors=priors, ranker=ranker)
    return selector.select(
        task,
        policy,
        snapshot,
        clock=clock,
        priors=priors,
    )


@dataclass(frozen=True)
class ShadowPredictionRecord:
    prediction_id: str
    work_unit_id: str
    job_id: str
    group_id: str
    project_id: str
    task_class: str
    role: str
    active_decision_id: str
    active_outcome: str
    active_candidate_id: str | None
    shadow_decision_id: str
    shadow_outcome: str
    shadow_candidate_id: str | None
    active_policy_revision: str
    shadow_policy_revision: str
    snapshot_revision: int
    recorded_at: str
    assignment_probability: float
    disagreement: bool
    active_outcome_status: str = OUTCOME_STATUS_UNOBSERVED
    shadow_outcome_status: str = OUTCOME_STATUS_UNOBSERVED
    shadow_overhead_ms: float = field(default=0.0, compare=False)
    shadow_overhead_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.active_outcome not in ALLOWED_DECISION_OUTCOMES:
            raise ContractError(f"Unsupported active_outcome {self.active_outcome!r}")
        if self.shadow_outcome not in ALLOWED_DECISION_OUTCOMES:
            raise ContractError(f"Unsupported shadow_outcome {self.shadow_outcome!r}")
        if self.active_outcome_status not in ALLOWED_OUTCOME_STATUSES:
            raise ContractError(f"Unsupported active_outcome_status {self.active_outcome_status!r}")
        if self.shadow_outcome_status not in ALLOWED_OUTCOME_STATUSES:
            raise ContractError(f"Unsupported shadow_outcome_status {self.shadow_outcome_status!r}")
        if self.disagreement and self.shadow_outcome_status == OUTCOME_STATUS_OBSERVED:
            raise ContractError("Unexecuted disagreeing shadow candidate cannot be marked observed")
        _validate_probability(self.assignment_probability, "assignment_probability")
        _validate_utc(self.recorded_at, "recorded_at")
        if self.shadow_overhead_ms < 0.0 or not math.isfinite(self.shadow_overhead_ms):
            raise ContractError("shadow_overhead_ms must be a non-negative finite number")
        if self.shadow_overhead_tokens < 0:
            raise ContractError("shadow_overhead_tokens must be non-negative")
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "prediction_id": self.prediction_id,
            "work_unit_id": self.work_unit_id,
            "job_id": self.job_id,
            "group_id": self.group_id,
            "project_id": self.project_id,
            "task_class": self.task_class,
            "role": self.role,
            "active_decision_id": self.active_decision_id,
            "active_outcome": self.active_outcome,
            "active_candidate_id": self.active_candidate_id,
            "shadow_decision_id": self.shadow_decision_id,
            "shadow_outcome": self.shadow_outcome,
            "shadow_candidate_id": self.shadow_candidate_id,
            "active_policy_revision": self.active_policy_revision,
            "shadow_policy_revision": self.shadow_policy_revision,
            "snapshot_revision": self.snapshot_revision,
            "recorded_at": self.recorded_at,
            "assignment_probability": self.assignment_probability,
            "disagreement": self.disagreement,
            "active_outcome_status": self.active_outcome_status,
            "shadow_outcome_status": self.shadow_outcome_status,
            "shadow_overhead_ms": self.shadow_overhead_ms,
            "shadow_overhead_tokens": self.shadow_overhead_tokens,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShadowPredictionRecord:
        assert_no_private_shadow_material(data)
        raw_meta = data.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise ContractError("ShadowPredictionRecord.metadata must be a mapping")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            prediction_id=str(data["prediction_id"]),
            work_unit_id=str(data["work_unit_id"]),
            job_id=str(data["job_id"]),
            group_id=str(data.get("group_id") or data["job_id"]),
            project_id=str(data["project_id"]),
            task_class=str(data["task_class"]),
            role=str(data["role"]),
            active_decision_id=str(data["active_decision_id"]),
            active_outcome=str(data["active_outcome"]),
            active_candidate_id=(
                str(data["active_candidate_id"]) if data.get("active_candidate_id") is not None else None
            ),
            shadow_decision_id=str(data["shadow_decision_id"]),
            shadow_outcome=str(data["shadow_outcome"]),
            shadow_candidate_id=(
                str(data["shadow_candidate_id"]) if data.get("shadow_candidate_id") is not None else None
            ),
            active_policy_revision=str(data["active_policy_revision"]),
            shadow_policy_revision=str(data["shadow_policy_revision"]),
            snapshot_revision=int(data["snapshot_revision"]),
            recorded_at=str(data["recorded_at"]),
            assignment_probability=float(data["assignment_probability"]),
            disagreement=bool(data["disagreement"]),
            active_outcome_status=str(data.get("active_outcome_status", OUTCOME_STATUS_UNOBSERVED)),
            shadow_outcome_status=str(data.get("shadow_outcome_status", OUTCOME_STATUS_UNOBSERVED)),
            shadow_overhead_ms=float(data.get("shadow_overhead_ms", 0.0)),
            shadow_overhead_tokens=int(data.get("shadow_overhead_tokens", 0)),
            metadata=dict(raw_meta),
        )


class ShadowRouter:
    def __init__(
        self,
        active_selector: _Selectable | ForecastRouteSelector,
        *,
        shadow_selector: _Selectable | ForecastRouteSelector | None = None,
        shadow_policy: ProjectPolicyV1 | None = None,
        shadow_priors: FamilyPriors | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._active_selector = active_selector
        self._shadow_selector = shadow_selector if shadow_selector is not None else active_selector
        self._default_shadow_policy = shadow_policy
        self._default_shadow_priors = shadow_priors
        self._clock = clock
        self._records: list[ShadowPredictionRecord] = []
        self._ledger: LedgerStore | None = None

    def bind_ledger(self, ledger: LedgerStore) -> None:
        if self._ledger is not None and self._ledger is not ledger:
            raise ContractError("ShadowRouter already bound to another ledger")
        if self._ledger is None:
            for record in self._records:
                ledger.save_routing_record("shadow", record.prediction_id, record.to_dict())
            self._records.clear()
            self._ledger = ledger

    @property
    def records(self) -> tuple[ShadowPredictionRecord, ...]:
        if self._ledger is not None:
            return tuple(ShadowPredictionRecord.from_dict(raw) for raw in self._ledger.routing_records("shadow"))
        return tuple(self._records)

    @property
    def last_record(self) -> ShadowPredictionRecord | None:
        records = self.records
        return records[-1] if records else None

    def clear_records(self) -> None:
        if self._ledger is not None:
            raise ContractError("Cannot clear persistent shadow audit history")
        self._records.clear()

    def decide(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        shadow_enabled: bool = False,
        shadow_policy: ProjectPolicyV1 | None = None,
        group_id: str | None = None,
        assignment_probability: float = 1.0,
        context: ForecastContext | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
        shadow_priors: FamilyPriors | None = None,
        metadata: Mapping[str, Any] | None = None,
        ranker: DeliveryOutcomeRanker | None = None,
    ) -> RouteDecisionV1:
        decision, _ = self.decide_with_record(
            task,
            policy,
            snapshot,
            shadow_enabled=shadow_enabled,
            shadow_policy=shadow_policy,
            group_id=group_id,
            assignment_probability=assignment_probability,
            context=context,
            clock=clock,
            priors=priors,
            shadow_priors=shadow_priors,
            metadata=metadata,
            ranker=ranker,
        )
        return decision

    def decide_with_record(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        shadow_enabled: bool = False,
        shadow_policy: ProjectPolicyV1 | None = None,
        group_id: str | None = None,
        assignment_probability: float = 1.0,
        context: ForecastContext | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
        shadow_priors: FamilyPriors | None = None,
        metadata: Mapping[str, Any] | None = None,
        ranker: DeliveryOutcomeRanker | None = None,
    ) -> tuple[RouteDecisionV1, ShadowPredictionRecord | None]:
        assert_no_private_shadow_material(task.to_dict(), path="$.task")
        assert_no_private_shadow_material(policy.to_dict(), path="$.policy")
        if metadata is not None:
            assert_no_private_shadow_material(metadata, path="$.metadata")
        _validate_probability(assignment_probability, "assignment_probability")

        active_clock = clock if clock is not None else self._clock
        active_decision = _call_selector(
            self._active_selector,
            task,
            policy,
            snapshot,
            context=context,
            clock=active_clock,
            priors=priors,
            ranker=ranker,
        )

        if not shadow_enabled:
            return active_decision, None

        effective_shadow_policy = (
            shadow_policy
            if shadow_policy is not None
            else (self._default_shadow_policy if self._default_shadow_policy is not None else policy)
        )
        if effective_shadow_policy is not policy:
            assert_no_private_shadow_material(effective_shadow_policy.to_dict(), path="$.shadow_policy")
        effective_shadow_priors = (
            shadow_priors
            if shadow_priors is not None
            else (self._default_shadow_priors if self._default_shadow_priors is not None else priors)
        )

        started = time.perf_counter()
        shadow_decision = _call_selector(
            self._shadow_selector,
            task,
            effective_shadow_policy,
            snapshot,
            context=context,
            clock=active_clock,
            priors=effective_shadow_priors,
            ranker=ranker,
        )
        elapsed_ms = max(0.0, (time.perf_counter() - started) * 1000.0)

        now = active_clock.now() if active_clock is not None else parse_utc(snapshot.generated_at)
        recorded_at = format_utc(now)
        resolved_group_id = group_id.strip() if isinstance(group_id, str) and group_id.strip() else task.job_id

        disagreement = (
            active_decision.selected_candidate_id != shadow_decision.selected_candidate_id
            or active_decision.outcome != shadow_decision.outcome
        )
        seed = {
            "active_decision_id": active_decision.decision_id,
            "shadow_decision_id": shadow_decision.decision_id,
            "work_unit_id": task.work_unit_id,
            "job_id": task.job_id,
            "group_id": resolved_group_id,
            "active_policy_revision": policy.policy_revision,
            "shadow_policy_revision": effective_shadow_policy.policy_revision,
            "snapshot_revision": snapshot.revision,
            "recorded_at": recorded_at,
            "assignment_probability": float(assignment_probability),
        }
        prediction_id = f"shd-{canonical_payload_hash(seed)[:16]}"
        record = ShadowPredictionRecord(
            prediction_id=prediction_id,
            work_unit_id=task.work_unit_id,
            job_id=task.job_id,
            group_id=resolved_group_id,
            project_id=task.project_id,
            task_class=task.task_class,
            role=task.role,
            active_decision_id=active_decision.decision_id,
            active_outcome=active_decision.outcome,
            active_candidate_id=active_decision.selected_candidate_id,
            shadow_decision_id=shadow_decision.decision_id,
            shadow_outcome=shadow_decision.outcome,
            shadow_candidate_id=shadow_decision.selected_candidate_id,
            active_policy_revision=policy.policy_revision,
            shadow_policy_revision=effective_shadow_policy.policy_revision,
            snapshot_revision=snapshot.revision,
            recorded_at=recorded_at,
            assignment_probability=float(assignment_probability),
            disagreement=disagreement,
            active_outcome_status=OUTCOME_STATUS_UNOBSERVED,
            shadow_outcome_status=OUTCOME_STATUS_UNOBSERVED,
            shadow_overhead_ms=round(elapsed_ms, 4),
            shadow_overhead_tokens=0,
            metadata=dict(metadata) if metadata is not None else {},
        )
        if self._ledger is not None:
            saved = self._ledger.save_routing_record("shadow", prediction_id, record.to_dict())
            if saved["shadow_overhead_ms"] != record.shadow_overhead_ms:
                record = ShadowPredictionRecord.from_dict(saved)
        else:
            self._records.append(record)
        return active_decision, record


@dataclass(frozen=True)
class SplitDataset:
    train: tuple[ShadowPredictionRecord, ...]
    holdout: tuple[ShadowPredictionRecord, ...]
    train_group_ids: tuple[str, ...]
    holdout_group_ids: tuple[str, ...]
    boundary_recorded_at: str | None
    group_overlap_count: int
    temporal_leakage_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train": [r.to_dict() for r in self.train],
            "holdout": [r.to_dict() for r in self.holdout],
            "train_group_ids": list(self.train_group_ids),
            "holdout_group_ids": list(self.holdout_group_ids),
            "boundary_recorded_at": self.boundary_recorded_at,
            "group_overlap_count": self.group_overlap_count,
            "temporal_leakage_count": self.temporal_leakage_count,
        }


def split_grouped_holdout(
    records: Sequence[ShadowPredictionRecord],
    *,
    holdout_fraction: float = 0.2,
) -> SplitDataset:
    if (
        isinstance(holdout_fraction, bool)
        or not isinstance(holdout_fraction, (int, float))
        or not math.isfinite(holdout_fraction)
        or holdout_fraction <= 0.0
        or holdout_fraction >= 1.0
    ):
        raise ContractError(f"holdout_fraction must be in (0.0, 1.0), got {holdout_fraction!r}")

    if not records:
        return SplitDataset(
            train=(),
            holdout=(),
            train_group_ids=(),
            holdout_group_ids=(),
            boundary_recorded_at=None,
            group_overlap_count=0,
            temporal_leakage_count=0,
        )

    grouped: dict[str, list[ShadowPredictionRecord]] = {}
    for rec in records:
        group_key = rec.group_id.strip() if rec.group_id.strip() else rec.job_id
        grouped.setdefault(group_key, []).append(rec)

    ordered_groups: list[tuple[str, list[ShadowPredictionRecord]]] = []
    for gid, items in grouped.items():
        items_sorted = sorted(items, key=lambda r: (parse_utc(r.recorded_at), r.prediction_id))
        ordered_groups.append((gid, items_sorted))

    ordered_groups.sort(
        key=lambda entry: (
            parse_utc(entry[1][0].recorded_at),
            parse_utc(entry[1][-1].recorded_at),
            entry[0],
        )
    )

    if len(ordered_groups) == 1:
        gid, items_sorted = ordered_groups[0]
        return SplitDataset(
            train=tuple(items_sorted),
            holdout=(),
            train_group_ids=(gid,),
            holdout_group_ids=(),
            boundary_recorded_at=None,
            group_overlap_count=0,
            temporal_leakage_count=0,
        )

    total_records = len(records)
    target_holdout = max(1, round(total_records * holdout_fraction))

    cut_idx = len(ordered_groups) - 1
    accumulated = len(ordered_groups[cut_idx][1])
    while cut_idx > 1 and accumulated < target_holdout:
        next_count = accumulated + len(ordered_groups[cut_idx - 1][1])
        if abs(next_count - target_holdout) <= abs(accumulated - target_holdout):
            cut_idx -= 1
            accumulated = next_count
        else:
            break

    def _leakage_at(idx: int) -> int:
        max_train_ts = max(parse_utc(r.recorded_at) for _, grp in ordered_groups[:idx] for r in grp)
        return sum(1 for _, grp in ordered_groups[idx:] for r in grp if parse_utc(r.recorded_at) < max_train_ts)

    if _leakage_at(cut_idx) > 0:
        best_idx = cut_idx
        best_leak = _leakage_at(cut_idx)
        for cand_idx in range(1, len(ordered_groups)):
            leak = _leakage_at(cand_idx)
            if leak < best_leak or (
                leak == best_leak and abs(cand_idx - cut_idx) < abs(best_idx - cut_idx)
            ):
                best_leak = leak
                best_idx = cand_idx
        cut_idx = best_idx

    train_groups = ordered_groups[:cut_idx]
    holdout_groups = ordered_groups[cut_idx:]

    train_records = tuple(
        sorted(
            (r for _, grp in train_groups for r in grp),
            key=lambda r: (parse_utc(r.recorded_at), r.prediction_id),
        )
    )
    holdout_records = tuple(
        sorted(
            (r for _, grp in holdout_groups for r in grp),
            key=lambda r: (parse_utc(r.recorded_at), r.prediction_id),
        )
    )
    train_gids = tuple(gid for gid, _ in train_groups)
    holdout_gids = tuple(gid for gid, _ in holdout_groups)
    overlap = len(set(train_gids) & set(holdout_gids))

    max_train_dt = parse_utc(train_records[-1].recorded_at)
    temporal_leakage = sum(1 for r in holdout_records if parse_utc(r.recorded_at) < max_train_dt)
    boundary = holdout_records[0].recorded_at

    return SplitDataset(
        train=train_records,
        holdout=holdout_records,
        train_group_ids=train_gids,
        holdout_group_ids=holdout_gids,
        boundary_recorded_at=boundary,
        group_overlap_count=overlap,
        temporal_leakage_count=temporal_leakage,
    )


@dataclass(frozen=True, kw_only=True)
class EvaluationCost:
    funding_class: str = ""
    currency: str = ""
    tariff_revision: str = ""

    def validate_cost(self, amount: int) -> None:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise ContractError("Expected non-negative integer cost")
        if amount or any(self.cost_unit):
            if not all(isinstance(v, str) and v.strip() for v in self.cost_unit):
                raise ContractError("Missing cost metadata")
            if self.funding_class not in ALLOWED_FUNDING_CLASSES:
                raise ContractError("Unknown funding class")

    @property
    def cost_unit(self) -> tuple[str, str, str]:
        return self.funding_class, self.currency, self.tariff_revision

    def cost_fields(self) -> dict[str, str]:
        return {
            "currency": self.currency,
            "funding_class": self.funding_class,
            "tariff_revision": self.tariff_revision,
        }


@dataclass(frozen=True)
class ObservedOutcomeRecord(EvaluationCost):
    outcome_id: str
    prediction_id: str
    work_unit_id: str
    executed_candidate_id: str
    observed_at: str
    accepted: bool
    outcome_class: str = "accepted"
    failure_cause: str | None = None
    is_infra_fault: bool = False
    elapsed_ms: int = 0
    total_tokens: int = 0
    cost_micros: int = 0
    rework_count: int = 0
    escaped_defect: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        self.validate_cost(self.cost_micros)
        _validate_utc(self.observed_at, "observed_at")
        if self.failure_cause is not None and self.failure_cause not in ALLOWED_FAILURE_CAUSES:
            raise ContractError(f"Unsupported failure_cause {self.failure_cause!r}")
        for field_name, val in (
            ("elapsed_ms", self.elapsed_ms),
            ("total_tokens", self.total_tokens),
            ("cost_micros", self.cost_micros),
            ("rework_count", self.rework_count),
        ):
            if val < 0:
                raise ContractError(f"{field_name} must be non-negative, got {val!r}")
        assert_no_private_shadow_material(self.to_dict())

    @property
    def effective_infra_fault(self) -> bool:
        return (
            self.is_infra_fault
            or self.outcome_class == "infra_fault"
            or self.failure_cause == FailureCause.PROVIDER_INFRA.value
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "outcome_id": self.outcome_id,
            "prediction_id": self.prediction_id,
            "work_unit_id": self.work_unit_id,
            "executed_candidate_id": self.executed_candidate_id,
            "observed_at": self.observed_at,
            "accepted": self.accepted,
            "outcome_class": self.outcome_class,
            "failure_cause": self.failure_cause,
            "is_infra_fault": self.is_infra_fault,
            "elapsed_ms": self.elapsed_ms,
            "total_tokens": self.total_tokens,
            **self.cost_fields(),
            "cost_micros": self.cost_micros,
            "rework_count": self.rework_count,
            "escaped_defect": self.escaped_defect,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObservedOutcomeRecord:
        assert_no_private_shadow_material(data)
        raw_meta = data.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise ContractError("ObservedOutcomeRecord.metadata must be a mapping")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            outcome_id=str(data["outcome_id"]),
            prediction_id=str(data["prediction_id"]),
            work_unit_id=str(data["work_unit_id"]),
            executed_candidate_id=str(data["executed_candidate_id"]),
            observed_at=str(data["observed_at"]),
            accepted=bool(data["accepted"]),
            outcome_class=str(data.get("outcome_class", "accepted")),
            failure_cause=str(data["failure_cause"]) if data.get("failure_cause") is not None else None,
            is_infra_fault=bool(data.get("is_infra_fault", False)),
            elapsed_ms=int(data.get("elapsed_ms", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            cost_micros=data.get("cost_micros", 0),
            funding_class=data.get("funding_class", ""),
            currency=data.get("currency", ""),
            tariff_revision=data.get("tariff_revision", ""),
            rework_count=int(data.get("rework_count", 0)),
            escaped_defect=bool(data.get("escaped_defect", False)),
            metadata=dict(raw_meta),
        )


@dataclass(frozen=True)
class TeacherHypothesis:
    hypothesis_id: str
    prediction_id: str
    work_unit_id: str
    teacher_candidate_id: str
    teacher_model: str
    rationale_code: str
    recorded_at: str
    is_ground_truth: bool = False
    teacher_segment: str | None = None
    confidence: float | None = None
    overhead_ms: float = 0.0
    overhead_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.is_ground_truth:
            raise ContractError("TeacherHypothesis can never be ground truth (is_ground_truth must be False)")
        if self.teacher_segment is not None and self.teacher_segment.strip().upper() == "S":
            raise ContractError("S-segment models are forbidden for routing or teaching calls")
        _validate_utc(self.recorded_at, "recorded_at")
        if self.confidence is not None:
            _validate_probability(self.confidence, "confidence")
        if self.overhead_ms < 0.0 or not math.isfinite(self.overhead_ms):
            raise ContractError("overhead_ms must be a non-negative finite number")
        if self.overhead_tokens < 0:
            raise ContractError("overhead_tokens must be non-negative")
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hypothesis_id": self.hypothesis_id,
            "prediction_id": self.prediction_id,
            "work_unit_id": self.work_unit_id,
            "teacher_candidate_id": self.teacher_candidate_id,
            "teacher_model": self.teacher_model,
            "rationale_code": self.rationale_code,
            "recorded_at": self.recorded_at,
            "is_ground_truth": self.is_ground_truth,
            "teacher_segment": self.teacher_segment,
            "confidence": self.confidence,
            "overhead_ms": self.overhead_ms,
            "overhead_tokens": self.overhead_tokens,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TeacherHypothesis:
        assert_no_private_shadow_material(data)
        raw_meta = data.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise ContractError("TeacherHypothesis.metadata must be a mapping")
        raw_conf = data.get("confidence")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            hypothesis_id=str(data["hypothesis_id"]),
            prediction_id=str(data["prediction_id"]),
            work_unit_id=str(data["work_unit_id"]),
            teacher_candidate_id=str(data["teacher_candidate_id"]),
            teacher_model=str(data["teacher_model"]),
            rationale_code=str(data["rationale_code"]),
            recorded_at=str(data["recorded_at"]),
            is_ground_truth=bool(data.get("is_ground_truth", False)),
            teacher_segment=str(data["teacher_segment"]) if data.get("teacher_segment") is not None else None,
            confidence=float(raw_conf) if raw_conf is not None else None,
            overhead_ms=float(data.get("overhead_ms", 0.0)),
            overhead_tokens=int(data.get("overhead_tokens", 0)),
            metadata=dict(raw_meta),
        )


@dataclass(frozen=True)
class DelayedDefectCorrection(EvaluationCost):
    correction_id: str
    prediction_id: str
    work_unit_id: str
    executed_candidate_id: str
    discovered_at: str
    severity: str
    defect_code: str
    reverts_acceptance: bool = True
    remediation_tokens: int = 0
    remediation_elapsed_ms: int = 0
    remediation_cost_micros: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        self.validate_cost(self.remediation_cost_micros)
        _validate_utc(self.discovered_at, "discovered_at")
        if self.severity not in ALLOWED_DEFECT_SEVERITIES:
            raise ContractError(f"Unsupported defect severity {self.severity!r}")
        for field_name, val in (
            ("remediation_tokens", self.remediation_tokens),
            ("remediation_elapsed_ms", self.remediation_elapsed_ms),
            ("remediation_cost_micros", self.remediation_cost_micros),
        ):
            if val < 0:
                raise ContractError(f"{field_name} must be non-negative, got {val!r}")
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "correction_id": self.correction_id,
            "prediction_id": self.prediction_id,
            "work_unit_id": self.work_unit_id,
            "executed_candidate_id": self.executed_candidate_id,
            "discovered_at": self.discovered_at,
            "severity": self.severity,
            "defect_code": self.defect_code,
            "reverts_acceptance": self.reverts_acceptance,
            "remediation_tokens": self.remediation_tokens,
            "remediation_elapsed_ms": self.remediation_elapsed_ms,
            **self.cost_fields(),
            "remediation_cost_micros": self.remediation_cost_micros,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DelayedDefectCorrection:
        assert_no_private_shadow_material(data)
        raw_meta = data.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise ContractError("DelayedDefectCorrection.metadata must be a mapping")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            correction_id=str(data["correction_id"]),
            prediction_id=str(data["prediction_id"]),
            work_unit_id=str(data["work_unit_id"]),
            executed_candidate_id=str(data["executed_candidate_id"]),
            discovered_at=str(data["discovered_at"]),
            severity=str(data["severity"]),
            defect_code=str(data["defect_code"]),
            reverts_acceptance=bool(data.get("reverts_acceptance", True)),
            remediation_tokens=int(data.get("remediation_tokens", 0)),
            remediation_elapsed_ms=int(data.get("remediation_elapsed_ms", 0)),
            remediation_cost_micros=data.get("remediation_cost_micros", 0),
            funding_class=data.get("funding_class", ""),
            currency=data.get("currency", ""),
            tariff_revision=data.get("tariff_revision", ""),
            metadata=dict(raw_meta),
        )


@dataclass(frozen=True)
class PolicyMetricsSnapshot(EvaluationCost):
    observed_reasoning_count: int
    accepted_count: int
    acceptance_rate: float | None
    escaped_defect_count: int
    escaped_defect_rate: float | None
    total_cost_micros: int
    total_tokens: int
    total_elapsed_ms: int
    cost_per_accepted_micros: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_reasoning_count": self.observed_reasoning_count,
            "accepted_count": self.accepted_count,
            "acceptance_rate": self.acceptance_rate,
            "escaped_defect_count": self.escaped_defect_count,
            "escaped_defect_rate": self.escaped_defect_rate,
            **self.cost_fields(),
            "total_cost_micros": self.total_cost_micros,
            "total_tokens": self.total_tokens,
            "total_elapsed_ms": self.total_elapsed_ms,
            "cost_per_accepted_micros": self.cost_per_accepted_micros,
        }


@dataclass(frozen=True)
class ReplayEntry(EvaluationCost):
    prediction_id: str
    work_unit_id: str
    job_id: str
    group_id: str
    recorded_at: str
    active_candidate_id: str | None
    shadow_candidate_id: str | None
    disagreement: bool
    assignment_probability: float
    active_outcome_status: str
    shadow_outcome_status: str
    active_accepted_pre_defect: bool | None
    active_accepted_post_defect: bool | None
    shadow_accepted: bool | None
    infra_fault_excluded_from_reasoning: bool
    delivery_cost_micros: int
    delivery_tokens: int | None
    delivery_elapsed_ms: int
    shadow_overhead_ms: float
    shadow_overhead_tokens: int
    delayed_defect_count: int
    delayed_defect_ids: tuple[str, ...]
    teacher_hypotheses: tuple[TeacherHypothesis, ...]
    uncertain_counterfactual: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "work_unit_id": self.work_unit_id,
            "job_id": self.job_id,
            "group_id": self.group_id,
            "recorded_at": self.recorded_at,
            "active_candidate_id": self.active_candidate_id,
            "shadow_candidate_id": self.shadow_candidate_id,
            "disagreement": self.disagreement,
            "assignment_probability": self.assignment_probability,
            "active_outcome_status": self.active_outcome_status,
            "shadow_outcome_status": self.shadow_outcome_status,
            "active_accepted_pre_defect": self.active_accepted_pre_defect,
            "active_accepted_post_defect": self.active_accepted_post_defect,
            "shadow_accepted": self.shadow_accepted,
            "infra_fault_excluded_from_reasoning": self.infra_fault_excluded_from_reasoning,
            **self.cost_fields(),
            "delivery_cost_micros": self.delivery_cost_micros,
            "delivery_tokens": self.delivery_tokens,
            "delivery_elapsed_ms": self.delivery_elapsed_ms,
            "shadow_overhead_ms": self.shadow_overhead_ms,
            "shadow_overhead_tokens": self.shadow_overhead_tokens,
            "delayed_defect_count": self.delayed_defect_count,
            "delayed_defect_ids": list(self.delayed_defect_ids),
            "teacher_hypotheses": [h.to_dict() for h in self.teacher_hypotheses],
            "uncertain_counterfactual": self.uncertain_counterfactual,
        }


@dataclass(frozen=True)
class ReplayComparisonReport:
    total_predictions: int
    agreement_count: int
    disagreement_count: int
    disagreement_rate: float
    active_observed_count: int
    active_unobserved_count: int
    shadow_observed_count: int
    shadow_unobserved_count: int
    infra_fault_count: int
    teacher_hypothesis_count: int
    teacher_disagreement_count: int
    delayed_defect_correction_count: int
    pre_defect_metrics: PolicyMetricsSnapshot
    post_defect_metrics: PolicyMetricsSnapshot
    shadow_ipw_acceptance_rate: float | None
    shadow_observed_acceptance_rate: float | None
    shadow_routing_overhead_ms_total: float
    shadow_routing_overhead_ms_mean: float
    shadow_routing_overhead_tokens_total: int
    uncertain_estimate: bool
    uncertainty_reasons: tuple[str, ...]
    entries: tuple[ReplayEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_predictions": self.total_predictions,
            "agreement_count": self.agreement_count,
            "disagreement_count": self.disagreement_count,
            "disagreement_rate": self.disagreement_rate,
            "active_observed_count": self.active_observed_count,
            "active_unobserved_count": self.active_unobserved_count,
            "shadow_observed_count": self.shadow_observed_count,
            "shadow_unobserved_count": self.shadow_unobserved_count,
            "infra_fault_count": self.infra_fault_count,
            "teacher_hypothesis_count": self.teacher_hypothesis_count,
            "teacher_disagreement_count": self.teacher_disagreement_count,
            "delayed_defect_correction_count": self.delayed_defect_correction_count,
            "pre_defect_metrics": self.pre_defect_metrics.to_dict(),
            "post_defect_metrics": self.post_defect_metrics.to_dict(),
            "shadow_ipw_acceptance_rate": self.shadow_ipw_acceptance_rate,
            "shadow_observed_acceptance_rate": self.shadow_observed_acceptance_rate,
            "shadow_routing_overhead_ms_total": self.shadow_routing_overhead_ms_total,
            "shadow_routing_overhead_ms_mean": self.shadow_routing_overhead_ms_mean,
            "shadow_routing_overhead_tokens_total": self.shadow_routing_overhead_tokens_total,
            "uncertain_estimate": self.uncertain_estimate,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "entries": [e.to_dict() for e in self.entries],
        }


if TYPE_CHECKING:
    from ai_routing.offline.shadow import (
        ShadowReplayEngine as ShadowReplayEngine,
    )

__getattr__ = lazy_exports(
    shadow=(
        "ShadowReplayEngine",
    ),
)
