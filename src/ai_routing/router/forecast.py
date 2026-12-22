from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from ai_routing.clock import Clock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    AlternativeOutcomeV1,
    CatalogCandidate,
    ContractError,
    HoldRecord,
    PoolState,
    ProjectPolicyV1,
    ProtectedShare,
    RouteDecisionV1,
    SnapshotV1,
    TaskDescriptionV1,
    canonical_payload_hash,
)
from ai_routing.router._primitives import (
    DEFAULT_NEAR_TIE_DELTA,
    apply_near_tie_preferences,
    assess_pool_availability,
    check_context_issues,
    compute_switch_penalty,
    entitlement_scope,
    merge_protected_shares,
    role_matches_share,
)
from ai_routing.router.gates import (
    EligibilityGateEngine,
    GateDecisionMetadata,
    GateEvaluation,
)
from ai_routing.router.priors import (
    DEFAULT_QUALITY_FLOOR_BY_RISK,
    FamilyPriors,
    effort_rank,
    preference_index,
    segment_distance,
    target_effort_for,
)
from ai_routing.router.ranking import DeliveryOutcomeRanker, RankedCandidateOutcome

_EPSILON = 1e-12

_COST_TIER_SCORES: dict[str, float] = {
    "free": 0.12,
    "subscription": 0.08,
    "included_credits": 0.04,
    "paid_api": 0.0,
}

_SEGMENT_QUALITY_RANGE: dict[str, tuple[float, float]] = {
    "S": (0.86, 0.96),
    "A": (0.78, 0.90),
    "B": (0.68, 0.82),
    "C": (0.55, 0.72),
}

_EFFORT_ELAPSED_MS: dict[str, int] = {
    "low": 12_000,
    "medium": 28_000,
    "high": 55_000,
    "xhigh": 95_000,
}

_EFFORT_TOKENS: dict[str, int] = {
    "low": 3_500,
    "medium": 9_000,
    "high": 18_000,
    "xhigh": 32_000,
}

_SEGMENT_DRAW: dict[str, float] = {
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

_PROTECTED_ROLES: frozenset[str] = frozenset({"interactive", "vekil", "mandatory_review", "review", "final_review"})


def _as_finite_float(value: Any, name: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise ContractError(f"{name} must be >= {min_value}, got {result!r}")
    return result


def _as_checked_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{name} must be an integer")
    result = int(value)
    if min_value is not None and result < min_value:
        raise ContractError(f"{name} must be >= {min_value}, got {result!r}")
    return result


@dataclass(frozen=True)
class CompetingWorkload:
    workload_id: str
    project_id: str
    remaining_units: int = 1
    role: str = "implement"
    pool_id: str | None = None
    preferred_family: str | None = None
    candidate_id: str | None = None
    estimated_draw: float | None = None
    effort: str = "medium"
    segment: str | None = None
    risk: str = "medium"
    priority: int = 50
    required_capabilities: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    feasible_parallelism: int = 1
    dependencies: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "project_id": self.project_id,
            "remaining_units": self.remaining_units,
            "role": self.role,
            "pool_id": self.pool_id,
            "preferred_family": self.preferred_family,
            "candidate_id": self.candidate_id,
            "estimated_draw": self.estimated_draw,
            "effort": self.effort,
            "segment": self.segment,
            "risk": self.risk,
            "priority": self.priority,
            "required_capabilities": list(self.required_capabilities),
            "required_tools": list(self.required_tools),
            "feasible_parallelism": self.feasible_parallelism,
            "dependencies": list(self.dependencies),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompetingWorkload:
        raw_caps = data.get("required_capabilities", ())
        raw_tools = data.get("required_tools", ())
        raw_deps = data.get("dependencies", ())
        if not isinstance(raw_caps, Sequence) or isinstance(raw_caps, (str, bytes)):
            raise ContractError("CompetingWorkload.required_capabilities must be a sequence")
        if not isinstance(raw_tools, Sequence) or isinstance(raw_tools, (str, bytes)):
            raise ContractError("CompetingWorkload.required_tools must be a sequence")
        if not isinstance(raw_deps, Sequence) or isinstance(raw_deps, (str, bytes)):
            raise ContractError("CompetingWorkload.dependencies must be a sequence")
        raw_draw = data.get("estimated_draw")
        raw_wid = data.get("workload_id")
        raw_pid = data.get("project_id")
        if not isinstance(raw_wid, str) or not raw_wid.strip():
            raise ContractError("CompetingWorkload.workload_id must be a non-empty string")
        if not isinstance(raw_pid, str) or not raw_pid.strip():
            raise ContractError("CompetingWorkload.project_id must be a non-empty string")
        return cls(
            workload_id=raw_wid,
            project_id=raw_pid,
            remaining_units=_as_checked_int(
                data.get("remaining_units", 1), "CompetingWorkload.remaining_units", min_value=0
            ),
            role=str(data.get("role", "implement")),
            pool_id=str(data["pool_id"]) if data.get("pool_id") is not None else None,
            preferred_family=(
                str(data["preferred_family"]) if data.get("preferred_family") is not None else None
            ),
            candidate_id=str(data["candidate_id"]) if data.get("candidate_id") is not None else None,
            estimated_draw=(
                _as_finite_float(raw_draw, "CompetingWorkload.estimated_draw", min_value=0.0)
                if raw_draw is not None
                else None
            ),
            effort=str(data.get("effort", "medium")),
            segment=str(data["segment"]) if data.get("segment") is not None else None,
            risk=str(data.get("risk", "medium")),
            priority=_as_checked_int(data.get("priority", 50), "CompetingWorkload.priority"),
            required_capabilities=tuple(str(item) for item in raw_caps),
            required_tools=tuple(str(item) for item in raw_tools),
            feasible_parallelism=_as_checked_int(
                data.get("feasible_parallelism", 1), "CompetingWorkload.feasible_parallelism", min_value=1
            ),
            dependencies=tuple(str(item) for item in raw_deps),
        )


@dataclass(frozen=True)
class ForecastContext:
    competing_workloads: tuple[CompetingWorkload, ...] = ()
    task_priority: int = 50
    pool_queue_waits_seconds: dict[str, float] = field(default_factory=dict)
    expiring_horizon_seconds: float = 14_400.0
    step_duration_seconds: float = 300.0
    max_parallelism: int = 4
    promised_reviews: int = 0
    projected_interactive_draw_by_pool: dict[str, float] = field(default_factory=dict)
    burn_rate_per_hour_by_pool: dict[str, float] = field(default_factory=dict)
    parent_share_id: str | None = None
    wait_for_protected_allocation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "competing_workloads": [w.to_dict() for w in self.competing_workloads],
            "task_priority": self.task_priority,
            "pool_queue_waits_seconds": dict(sorted(self.pool_queue_waits_seconds.items())),
            "expiring_horizon_seconds": self.expiring_horizon_seconds,
            "step_duration_seconds": self.step_duration_seconds,
            "max_parallelism": self.max_parallelism,
            "promised_reviews": self.promised_reviews,
            "projected_interactive_draw_by_pool": dict(sorted(self.projected_interactive_draw_by_pool.items())),
            "burn_rate_per_hour_by_pool": dict(sorted(self.burn_rate_per_hour_by_pool.items())),
            "parent_share_id": self.parent_share_id,
            "wait_for_protected_allocation": self.wait_for_protected_allocation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ForecastContext:
        raw_workloads = data.get("competing_workloads", ())
        if not isinstance(raw_workloads, Sequence) or isinstance(raw_workloads, (str, bytes)):
            raise ContractError("ForecastContext.competing_workloads must be a sequence")
        workloads: list[CompetingWorkload] = []
        for item in raw_workloads:
            if not isinstance(item, Mapping):
                raise ContractError("CompetingWorkload entries must be mappings")
            workloads.append(CompetingWorkload.from_dict(item))

        def _float_map(key: str) -> dict[str, float]:
            raw = data.get(key, {})
            if not isinstance(raw, Mapping):
                raise ContractError(f"ForecastContext.{key} must be a mapping")
            return {
                str(k): _as_finite_float(v, f"ForecastContext.{key}.{k}", min_value=0.0)
                for k, v in raw.items()
            }

        raw_parent = data.get("parent_share_id")
        if raw_parent is not None and not isinstance(raw_parent, str):
            raise ContractError("ForecastContext.parent_share_id must be a string or null")
        raw_wait_prot = data.get("wait_for_protected_allocation", False)
        if not isinstance(raw_wait_prot, bool):
            raise ContractError("ForecastContext.wait_for_protected_allocation must be a boolean")
        return cls(
            competing_workloads=tuple(workloads),
            task_priority=_as_checked_int(data.get("task_priority", 50), "ForecastContext.task_priority"),
            pool_queue_waits_seconds=_float_map("pool_queue_waits_seconds"),
            expiring_horizon_seconds=_as_finite_float(
                data.get("expiring_horizon_seconds", 14_400.0),
                "ForecastContext.expiring_horizon_seconds",
                min_value=0.0,
            ),
            step_duration_seconds=_as_finite_float(
                data.get("step_duration_seconds", 300.0),
                "ForecastContext.step_duration_seconds",
                min_value=0.0,
            ),
            max_parallelism=_as_checked_int(
                data.get("max_parallelism", 4), "ForecastContext.max_parallelism", min_value=1
            ),
            promised_reviews=_as_checked_int(
                data.get("promised_reviews", 0), "ForecastContext.promised_reviews", min_value=0
            ),
            projected_interactive_draw_by_pool=_float_map("projected_interactive_draw_by_pool"),
            burn_rate_per_hour_by_pool=_float_map("burn_rate_per_hour_by_pool"),
            parent_share_id=raw_parent,
            wait_for_protected_allocation=raw_wait_prot,
        )


@dataclass(frozen=True)
class PoolPressure:
    pool_id: str
    usable_capacity: float
    binding_window_id: str | None
    binding_limit: float | None
    active_holds_draw: float
    protected_reserved: float
    offline_reserved: float
    task_graph_demand: float
    competing_demand: float
    scarce_tool_demand: float
    projected_protected_demand: float
    total_advisory_demand: float
    pressure_ratio: float
    post_demand_usable_ratio: float
    expiring_surplus: float
    earliest_reset_at: str | None
    seconds_until_reset: float | None
    queue_wait_seconds: float
    feasible_parallel_demand_waves: int
    covers_protected_shares: bool
    concurrency_overflow: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "usable_capacity": self.usable_capacity,
            "binding_window_id": self.binding_window_id,
            "binding_limit": self.binding_limit,
            "active_holds_draw": self.active_holds_draw,
            "protected_reserved": self.protected_reserved,
            "offline_reserved": self.offline_reserved,
            "task_graph_demand": self.task_graph_demand,
            "competing_demand": self.competing_demand,
            "scarce_tool_demand": self.scarce_tool_demand,
            "projected_protected_demand": self.projected_protected_demand,
            "total_advisory_demand": self.total_advisory_demand,
            "pressure_ratio": self.pressure_ratio,
            "post_demand_usable_ratio": self.post_demand_usable_ratio,
            "expiring_surplus": self.expiring_surplus,
            "earliest_reset_at": self.earliest_reset_at,
            "seconds_until_reset": self.seconds_until_reset,
            "queue_wait_seconds": self.queue_wait_seconds,
            "feasible_parallel_demand_waves": self.feasible_parallel_demand_waves,
            "covers_protected_shares": self.covers_protected_shares,
            "concurrency_overflow": self.concurrency_overflow,
        }


@dataclass(frozen=True)
class _FutureUnit:
    unit_id: str
    project_id: str
    role: str
    pool_id: str | None
    candidate_id: str | None
    preferred_family: str | None
    effort: str
    segment: str | None
    risk: str
    priority: int
    estimated_draw: float | None
    estimated_windows: dict[str, float]
    required_capabilities: tuple[str, ...]
    required_tools: tuple[str, ...]
    dependencies: tuple[str, ...]
    feasible_parallelism: int | None
    is_competing: bool
    base_unit_id: str = ""


@dataclass(frozen=True)
class _PoolBaseline:
    pool: PoolState
    usable_capacity: float
    binding_window_id: str | None
    binding_limit: float | None
    binding_ttl_seconds: float | None
    active_holds_draw: float
    protected_reserved: float
    offline_reserved: float
    covers_protected_shares: bool
    expiring_usable: float
    expiring_limit: float | None
    earliest_reset_at: str | None
    seconds_until_reset: float | None
    protected_shares_by_purpose: dict[tuple[str, str | None], float]
    protected_share_entries: tuple[ProtectedShare, ...] = ()


@dataclass(frozen=True)
class _ForecastCandidateEval:
    candidate: CatalogCandidate
    segment: str | None
    hard_reasons: tuple[str, ...]
    temp_reasons: tuple[str, ...]
    retry_at: datetime.datetime | None
    usable_ratio: float
    estimated_draw: float
    preference_index: int | None
    predicted_elapsed_ms: int
    expiring_applied: bool
    uses_protected_share: bool
    score: float | None
    delivery: RankedCandidateOutcome | None

    @property
    def eligible_now(self) -> bool:
        return not self.hard_reasons and not self.temp_reasons

    @property
    def qualifying_but_temporarily_unavailable(self) -> bool:
        return not self.hard_reasons and bool(self.temp_reasons)

    @property
    def all_reasons(self) -> tuple[str, ...]:
        return self.hard_reasons + self.temp_reasons

    def predictions(self, uncertainty: str, floor: str) -> tuple[tuple[float, float], int, int | None, float]:
        if self.delivery is not None:
            profile = self.delivery.profile
            return (
                profile.predicted_quality_range, self.predicted_elapsed_ms,
                profile.expected_tokens_per_accepted, profile.expected_pool_draw,
            )
        effort = self.candidate.identity.effort
        return (
            _predict_quality_range(self.segment or floor, effort, uncertainty),
            self.predicted_elapsed_ms, _EFFORT_TOKENS.get(effort.lower(), 9_000), self.estimated_draw,
        )


class DemandForecaster:
    def __init__(
        self,
        *,
        priors: FamilyPriors | None = None,
        gate_engine: EligibilityGateEngine | None = None,
    ) -> None:
        self._default_priors = priors if priors is not None else FamilyPriors.default()
        self._gate_engine = gate_engine

    def forecast(
        self,
        task: TaskDescriptionV1,
        snapshot: SnapshotV1,
        *,
        context: ForecastContext | None = None,
        policy: ProjectPolicyV1 | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> dict[str, PoolPressure]:
        active_priors = priors if priors is not None else self._default_priors
        active_gates = (
            self._gate_engine
            if self._gate_engine is not None
            else EligibilityGateEngine(priors=active_priors)
        )
        active_ctx = context if context is not None else ForecastContext()
        now = clock.now() if clock is not None else parse_utc(snapshot.generated_at)

        baselines = {
            pool.pool_id: _compute_pool_baseline(pool, snapshot, now=now)
            for pool in snapshot.pools
        }
        units = _collect_future_units(task, active_ctx)
        waves = _compute_wave_indices(units)

        task_graph_demand: dict[str, float] = {p.pool_id: 0.0 for p in snapshot.pools}
        competing_demand: dict[str, float] = {p.pool_id: 0.0 for p in snapshot.pools}
        scarce_tool_demand: dict[str, float] = {p.pool_id: 0.0 for p in snapshot.pools}
        projected_protected_demand: dict[str, float] = {p.pool_id: 0.0 for p in snapshot.pools}
        waves_seen_per_pool: dict[str, set[int]] = {p.pool_id: set() for p in snapshot.pools}
        pool_wave_counts: dict[str, dict[int, int]] = {p.pool_id: {} for p in snapshot.pools}
        protected_share_consumed: dict[tuple[str, str], float] = {}

        all_pool_ids = tuple(p.pool_id for p in snapshot.pools)
        for idx, unit in enumerate(units):
            wave_idx = waves[idx]
            target_weights, is_scarce = _resolve_unit_pool_weights(
                unit=unit,
                parent_task=task,
                snapshot=snapshot,
                priors=active_priors,
                gate_engine=active_gates,
                policy=policy if unit.project_id == task.project_id else None,
                now=now,
            )
            if not target_weights:
                continue

            prio_weight = _priority_weight(unit.priority, active_ctx.task_priority)
            for pool_id, share_weight in target_weights.items():
                baseline = baselines.get(pool_id)
                if baseline is None:
                    continue
                if (
                    baseline.binding_ttl_seconds is not None
                    and baseline.binding_ttl_seconds > 0.0
                    and wave_idx * active_ctx.step_duration_seconds >= baseline.binding_ttl_seconds
                ):
                    continue

                base_draw = _resolve_unit_draw(
                    unit=unit,
                    snapshot=snapshot,
                    priors=active_priors,
                    baselines=baselines,
                    pool_id=pool_id,
                )
                waves_seen_per_pool[pool_id].add(wave_idx)
                pool_wave_counts[pool_id][wave_idx] = pool_wave_counts[pool_id].get(wave_idx, 0) + 1
                portion = base_draw * prio_weight * share_weight

                if unit.role in _PROTECTED_ROLES:
                    policy_ids = (
                        policy.protected_share_ids
                        if policy is not None and unit.project_id == task.project_id
                        else ()
                    )
                    portion = _absorb_into_protected_shares(
                        portion,
                        pool_id=pool_id,
                        role=unit.role,
                        project_id=unit.project_id,
                        policy_ids=policy_ids,
                        baseline=baseline,
                        protected_share_consumed=protected_share_consumed,
                    )
                    if portion <= 0.0:
                        continue

                if is_scarce:
                    scarce_tool_demand[pool_id] += portion
                elif unit.is_competing:
                    competing_demand[pool_id] += portion
                else:
                    task_graph_demand[pool_id] += portion

        for pool_id, extra_interactive in active_ctx.projected_interactive_draw_by_pool.items():
            baseline = baselines.get(pool_id)
            if baseline is not None and pool_id in projected_protected_demand and extra_interactive > 0.0:
                overflow = _absorb_into_protected_shares(
                    float(extra_interactive),
                    pool_id=pool_id,
                    role="interactive",
                    project_id=None,
                    policy_ids=(),
                    baseline=baseline,
                    protected_share_consumed=protected_share_consumed,
                )
                if overflow > 0.0:
                    projected_protected_demand[pool_id] += overflow

        if active_ctx.promised_reviews > 0 and all_pool_ids:
            review_pools = _eligible_review_pools(
                task,
                snapshot,
                all_pool_ids,
                policy=policy,
                priors=active_priors,
                gate_engine=active_gates,
                now=now,
            )
            if review_pools:
                review_draw = float(active_ctx.promised_reviews) * 2.5 / len(review_pools)
                policy_ids = policy.protected_share_ids if policy is not None else ()
                for pid in review_pools:
                    baseline = baselines.get(pid)
                    if baseline is None:
                        continue
                    overflow = _absorb_into_protected_shares(
                        review_draw,
                        pool_id=pid,
                        role="mandatory_review",
                        project_id=task.project_id,
                        policy_ids=policy_ids,
                        baseline=baseline,
                        protected_share_consumed=protected_share_consumed,
                    )
                    if overflow > 0.0:
                        projected_protected_demand[pid] += overflow

        pressures: dict[str, PoolPressure] = {}
        for pool in snapshot.pools:
            pid = pool.pool_id
            base = baselines[pid]
            total_demand = (
                task_graph_demand[pid]
                + competing_demand[pid]
                + scarce_tool_demand[pid]
                + projected_protected_demand[pid]
            )
            if total_demand <= _EPSILON:
                pressure_ratio = 0.0
            elif base.usable_capacity <= _EPSILON:
                pressure_ratio = 10.0
            else:
                pressure_ratio = round(min(10.0, total_demand / base.usable_capacity), 6)

            denom = base.binding_limit if (base.binding_limit is not None and base.binding_limit > 0.0) else 100.0
            post_demand_ratio = round(max(0.0, min(1.0, (base.usable_capacity - total_demand) / denom)), 6)

            expiring_surplus = 0.0
            if (
                base.seconds_until_reset is not None
                and 0.0 < base.seconds_until_reset <= active_ctx.expiring_horizon_seconds
                and base.expiring_usable > 0.0
            ):
                burn_per_hour = max(0.0, active_ctx.burn_rate_per_hour_by_pool.get(pid, 0.0))
                expected_burn = burn_per_hour * (base.seconds_until_reset / 3600.0)
                raw_surplus = max(0.0, base.expiring_usable - total_demand - expected_burn)
                binding_cap = max(0.0, base.usable_capacity - total_demand)
                expiring_surplus = round(min(raw_surplus, binding_cap), 6)

            queue_wait = max(0.0, float(active_ctx.pool_queue_waits_seconds.get(pid, 0.0)))
            max_wave_parallel = min(
                active_ctx.max_parallelism,
                max(pool_wave_counts[pid].values(), default=0),
            )
            overflow = max(0, max_wave_parallel - pool.concurrency_limit) if pool.concurrency_limit > 0 else 0
            pressures[pid] = PoolPressure(
                pool_id=pid,
                usable_capacity=round(base.usable_capacity, 6),
                binding_window_id=base.binding_window_id,
                binding_limit=base.binding_limit,
                active_holds_draw=round(base.active_holds_draw, 6),
                protected_reserved=round(base.protected_reserved, 6),
                offline_reserved=round(base.offline_reserved, 6),
                task_graph_demand=round(task_graph_demand[pid], 6),
                competing_demand=round(competing_demand[pid], 6),
                scarce_tool_demand=round(scarce_tool_demand[pid], 6),
                projected_protected_demand=round(projected_protected_demand[pid], 6),
                total_advisory_demand=round(total_demand, 6),
                pressure_ratio=pressure_ratio,
                post_demand_usable_ratio=post_demand_ratio,
                expiring_surplus=expiring_surplus,
                earliest_reset_at=base.earliest_reset_at,
                seconds_until_reset=base.seconds_until_reset,
                queue_wait_seconds=queue_wait,
                feasible_parallel_demand_waves=len(waves_seen_per_pool[pid]),
                covers_protected_shares=base.covers_protected_shares,
                concurrency_overflow=overflow,
            )

        return pressures


class ForecastRouteSelector:
    def __init__(
        self,
        *,
        priors: FamilyPriors | None = None,
        clock: Clock | None = None,
        decision_ttl_seconds: int = 300,
        gate_engine: EligibilityGateEngine | None = None,
        forecaster: DemandForecaster | None = None,
    ) -> None:
        self._default_priors = priors if priors is not None else FamilyPriors.default()
        self._default_clock = clock
        self._decision_ttl_seconds = decision_ttl_seconds
        self._gate_engine = (
            gate_engine if gate_engine is not None else EligibilityGateEngine(priors=self._default_priors)
        )
        self._forecaster = (
            forecaster if forecaster is not None else DemandForecaster(priors=self._default_priors)
        )

    @property
    def gate_engine(self) -> EligibilityGateEngine:
        return self._gate_engine

    @property
    def forecaster(self) -> DemandForecaster:
        return self._forecaster

    def evaluate_gates(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> GateDecisionMetadata:
        active_priors = priors if priors is not None else self._default_priors
        active_clock = clock if clock is not None else self._default_clock
        now = active_clock.now() if active_clock is not None else parse_utc(snapshot.generated_at)
        return self._gate_engine.evaluate(task, policy, snapshot, now=now, priors=active_priors)

    def forecast(
        self,
        task: TaskDescriptionV1,
        snapshot: SnapshotV1,
        *,
        context: ForecastContext | None = None,
        policy: ProjectPolicyV1 | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> dict[str, PoolPressure]:
        active_priors = priors if priors is not None else self._default_priors
        active_clock = clock if clock is not None else self._default_clock
        return self._forecaster.forecast(
            task,
            snapshot,
            context=context,
            policy=policy,
            clock=active_clock,
            priors=active_priors,
        )

    def select(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        context: ForecastContext | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
        ranker: DeliveryOutcomeRanker | None = None,
        pressure_ratios: dict[str, float] | None = None,
    ) -> RouteDecisionV1:
        active_priors = priors if priors is not None else self._default_priors
        active_clock = clock if clock is not None else self._default_clock
        active_ctx = context if context is not None else ForecastContext()
        now = active_clock.now() if active_clock is not None else parse_utc(snapshot.generated_at)
        valid_until = parse_utc(snapshot.valid_until)
        ttl_expiry = now + datetime.timedelta(seconds=self._decision_ttl_seconds)
        expires_at = format_utc(min(ttl_expiry, valid_until) if now <= valid_until else now)
        evidence_revision = (
            ranker.evidence_revision(active_priors)
            if ranker is not None
            else f"priors-v1:{active_priors.fingerprint()[:12]}"
        )

        if now >= valid_until:
            stale_alts = tuple(
                AlternativeOutcomeV1(
                    candidate_id=cand.candidate_id,
                    identity=cand.identity,
                    eligible=False,
                    score=None,
                    rejection_reasons=("snapshot_expired",),
                )
                for cand in sorted(snapshot.candidates, key=lambda c: c.candidate_id)
            )
            return self._build_non_selected_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=active_ctx,
                priors=active_priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                alternatives=stale_alts,
                escalation_conditions=("refresh_snapshot_before_dispatch",),
                tie_break="snapshot_expired",
                reason=f"snapshot_expired: valid_until {snapshot.valid_until} elapsed at {format_utc(now)}",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        clarify_reasons = check_context_issues(task)
        if clarify_reasons:
            clarify_alts = tuple(
                AlternativeOutcomeV1(
                    candidate_id=cand.candidate_id,
                    identity=cand.identity,
                    eligible=False,
                    score=None,
                    rejection_reasons=("clarification_required",),
                )
                for cand in sorted(snapshot.candidates, key=lambda c: c.candidate_id)
            )
            return self._build_non_selected_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=active_ctx,
                priors=active_priors,
                now=now,
                outcome="clarify",
                evidence_revision=evidence_revision,
                alternatives=clarify_alts,
                escalation_conditions=("clarify_missing_or_contradictory_metadata",),
                tie_break="clarification_required",
                reason=f"clarification_required: {'; '.join(clarify_reasons)}",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        gate_meta = self._gate_engine.evaluate(task, policy, snapshot, now=now, priors=active_priors)
        floor = gate_meta.quality_floor
        target_effort = target_effort_for(task)
        pools_by_id = {pool.pool_id: pool for pool in snapshot.pools}
        bound_share = _resolve_task_protected_share(snapshot, task, policy, active_ctx, now=now)

        pressures: dict[str, PoolPressure] = {}
        if policy.strict_pin is None or pressure_ratios is not None:
            pressures = self._forecaster.forecast(
                task,
                snapshot,
                context=active_ctx,
                policy=policy,
                clock=active_clock,
                priors=active_priors,
            )
            if pressure_ratios is not None:
                pressure_ratios.update((pid, p.pressure_ratio) for pid, p in pressures.items())
        if policy.strict_pin is not None:
            pin_evaluations = self._evaluate_strict_pin_candidates(
                pin_id=policy.strict_pin,
                gate_evaluations=gate_meta.evaluations,
                task=task,
                policy=policy,
                snapshot=snapshot,
                pools_by_id=pools_by_id,
                context=active_ctx,
                bound_share=bound_share,
                now=now,
                ranker=ranker,
                priors=active_priors,
            )
            return self._resolve_strict_pin(
                pin_id=policy.strict_pin,
                evaluations=pin_evaluations,
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=active_ctx,
                priors=active_priors,
                floor=floor,
                evidence_revision=evidence_revision,
                now=now,
                expires_at=expires_at,
            )

        evaluations = self._evaluate_candidates_jointly(
            gate_evaluations=gate_meta.evaluations,
            task=task,
            policy=policy,
            snapshot=snapshot,
            pools_by_id=pools_by_id,
            pressures=pressures,
            context=active_ctx,
            bound_share=bound_share,
            floor=floor,
            target_effort=target_effort,
            now=now,
            ranker=ranker,
            priors=active_priors,
        )

        if (
            bound_share is not None
            and (active_ctx.wait_for_protected_allocation or active_ctx.parent_share_id is not None)
        ):
            share_pool_evals = [
                ev
                for ev in evaluations
                if not ev.hard_reasons and ev.candidate.pool_id == bound_share.pool_id
            ]
            if share_pool_evals and not any(ev.eligible_now for ev in share_pool_evals):
                waiting_share = [ev for ev in share_pool_evals if ev.qualifying_but_temporarily_unavailable]
                retry_times = [ev.retry_at for ev in waiting_share if ev.retry_at is not None and ev.retry_at > now]
                if retry_times:
                    earliest_retry = min(retry_times)
                    if policy.wait_max_minutes > 0 and (earliest_retry - now) <= datetime.timedelta(
                        minutes=policy.wait_max_minutes
                    ):
                        earliest_iso = format_utc(earliest_retry)
                        return self._build_non_selected_decision(
                            task=task,
                            policy=policy,
                            snapshot=snapshot,
                            context=active_ctx,
                            priors=active_priors,
                            now=now,
                            outcome="wait",
                            evidence_revision=evidence_revision,
                            alternatives=_build_alternatives(evaluations, selected_id=None),
                            escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                            tie_break="protected_allocation_wait",
                            reason=(
                                f"protected_allocation_wait: share {bound_share.share_id} on pool "
                                f"{bound_share.pool_id} temporarily unavailable until {earliest_iso}"
                            ),
                            earliest_retry_at=earliest_iso,
                            expires_at=expires_at,
                        )

        eligible = [ev for ev in evaluations if ev.eligible_now]
        if eligible:
            ranked = _rank_evaluations(eligible)
            chosen = ranked[0]
            sole_required = gate_meta.required_candidate_id == chosen.candidate.candidate_id
            tie_break = gate_meta.selection_reason(
                chosen.candidate.candidate_id,
                _determine_tie_break(ranked=ranked, evaluations=evaluations, pressures=pressures),
            )
            alternatives = _build_alternatives(evaluations, selected_id=chosen.candidate.candidate_id)
            seg = chosen.segment or floor
            quality_range, elapsed_ms, tokens, pool_draw = chosen.predictions(task.uncertainty, floor)
            chosen_pressure = pressures.get(chosen.candidate.pool_id)
            pressure_note = (
                f", pressure={chosen_pressure.pressure_ratio:.3f}"
                if chosen_pressure is not None
                else ""
            )
            req_tag = f", required_candidate_id={gate_meta.required_candidate_id}" if sole_required else ""
            exp_tag = ", expiring_capacity" if chosen.expiring_applied else ""
            reason = (
                f"selected {chosen.candidate.candidate_id} "
                f"(segment={seg}, floor={floor}, effort={chosen.candidate.identity.effort}, "
                f"tie_break={tie_break}{pressure_note}{exp_tag}{req_tag})"
            )
            if chosen.delivery is not None:
                reason = f"{reason}. {chosen.delivery.reasoning}"
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=active_ctx,
                priors=active_priors,
                now=now,
                outcome="selected",
                evidence_revision=evidence_revision,
                selected=chosen.candidate,
                predicted_quality_range=quality_range,
                predicted_elapsed_ms=elapsed_ms,
                predicted_tokens=tokens,
                predicted_pool_draw=round(pool_draw, 4),
                alternatives=alternatives,
                escalation_conditions=_escalation_conditions(policy, seg, chosen.candidate.identity.effort),
                tie_break=tie_break,
                reason=reason,
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        alternatives = _build_alternatives(evaluations, selected_id=None)
        waiting = [ev for ev in evaluations if ev.qualifying_but_temporarily_unavailable]
        retry_times = [ev.retry_at for ev in waiting if ev.retry_at is not None and ev.retry_at > now]
        req_id = gate_meta.required_candidate_id
        if retry_times:
            earliest_retry = min(retry_times)
            earliest_iso = format_utc(earliest_retry)
            waiting_ids = ", ".join(ev.candidate.candidate_id for ev in waiting)
            req_note = f" required_candidate_id={req_id}" if req_id is not None else ""
            if policy.wait_max_minutes > 0 and (earliest_retry - now) <= datetime.timedelta(
                minutes=policy.wait_max_minutes
            ):
                return self._build_non_selected_decision(
                    task=task,
                    policy=policy,
                    snapshot=snapshot,
                    context=active_ctx,
                    priors=active_priors,
                    now=now,
                    outcome="wait",
                    evidence_revision=evidence_revision,
                    alternatives=alternatives,
                    escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                    tie_break="sole_required_candidate_wait" if req_id is not None else "wait_earliest_reset",
                    reason=(
                        f"wait_for_pool_reset:{req_note} qualifying candidate(s) [{waiting_ids}] "
                        f"temporarily unavailable until {earliest_iso}"
                    ),
                    earliest_retry_at=earliest_iso,
                    expires_at=expires_at,
                )
            return self._build_non_selected_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=active_ctx,
                priors=active_priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                alternatives=alternatives,
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="wait_exceeds_policy_limit",
                reason=(
                    f"wait_exceeds_policy_limit:{req_note} earliest qualifying reset {earliest_iso} "
                    f"exceeds wait_max_minutes={policy.wait_max_minutes}"
                ),
                earliest_retry_at=earliest_iso,
                expires_at=expires_at,
            )

        if waiting and req_id is not None:
            return self._build_non_selected_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=active_ctx,
                priors=active_priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                alternatives=alternatives,
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="sole_required_candidate_unavailable",
                reason=(
                    f"sole_required_candidate_unavailable: required_candidate_id={req_id} "
                    f"is temporarily scarce with no known reset"
                ),
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        return self._build_non_selected_decision(
            task=task,
            policy=policy,
            snapshot=snapshot,
            context=active_ctx,
            priors=active_priors,
            now=now,
            outcome="decline",
            evidence_revision=evidence_revision,
            alternatives=alternatives,
            escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
            tie_break="no_eligible_candidate",
            reason=f"no_eligible_candidate: none cleared quality floor {floor}",
            earliest_retry_at=None,
            expires_at=expires_at,
        )

    def _resolve_strict_pin(
        self,
        *,
        pin_id: str,
        evaluations: list[_ForecastCandidateEval],
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        context: ForecastContext,
        priors: FamilyPriors,
        floor: str,
        evidence_revision: str,
        now: datetime.datetime,
        expires_at: str,
    ) -> RouteDecisionV1:
        pinned = next((ev for ev in evaluations if ev.candidate.candidate_id == pin_id), None)
        if pinned is None:
            return self._build_non_selected_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=context,
                priors=priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                alternatives=_build_alternatives(evaluations, selected_id=None),
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="strict_pin_impossible",
                reason=f"impossible_strict_pin: candidate {pin_id!r} not found in snapshot",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        if pinned.hard_reasons:
            reasons_text = ", ".join(pinned.hard_reasons)
            return self._build_non_selected_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=context,
                priors=priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                alternatives=_build_alternatives(evaluations, selected_id=None),
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="strict_pin_impossible",
                reason=f"impossible_strict_pin: candidate {pin_id!r} ineligible ({reasons_text})",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        if pinned.temp_reasons:
            retry_iso = format_utc(pinned.retry_at) if pinned.retry_at is not None else None
            reasons_text = ", ".join(pinned.temp_reasons)
            if (
                pinned.retry_at is not None
                and policy.wait_max_minutes > 0
                and (pinned.retry_at - now) <= datetime.timedelta(minutes=policy.wait_max_minutes)
            ):
                return self._build_non_selected_decision(
                    task=task,
                    policy=policy,
                    snapshot=snapshot,
                    context=context,
                    priors=priors,
                    now=now,
                    outcome="wait",
                    evidence_revision=evidence_revision,
                    alternatives=_build_alternatives(evaluations, selected_id=None),
                    escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                    tie_break="strict_pin_wait",
                    reason=f"strict_pin_wait: pinned candidate {pin_id!r} unavailable ({reasons_text}) until {retry_iso}",
                    earliest_retry_at=retry_iso,
                    expires_at=expires_at,
                )
            return self._build_non_selected_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                context=context,
                priors=priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                alternatives=_build_alternatives(evaluations, selected_id=None),
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="strict_pin_unavailable",
                reason=f"impossible_strict_pin: pinned candidate {pin_id!r} unavailable ({reasons_text})",
                earliest_retry_at=retry_iso,
                expires_at=expires_at,
            )

        seg = pinned.segment or floor
        quality_range, elapsed_ms, tokens, pool_draw = pinned.predictions(task.uncertainty, floor)
        reason = f"strict_pin: selected pinned candidate {pin_id} (segment={seg}, floor={floor})"
        if pinned.delivery is not None:
            reason = f"{reason}. {pinned.delivery.reasoning}"
        alternatives = tuple(
            AlternativeOutcomeV1(
                candidate_id=ev.candidate.candidate_id,
                identity=ev.candidate.identity,
                eligible=ev.eligible_now,
                score=ev.score,
                rejection_reasons=("superseded_by_strict_pin",) if ev.eligible_now else ev.all_reasons,
            )
            for ev in evaluations
            if ev.candidate.candidate_id != pin_id
        )
        return self._build_decision(
            task=task,
            policy=policy,
            snapshot=snapshot,
            context=context,
            priors=priors,
            now=now,
            outcome="selected",
            evidence_revision=evidence_revision,
            selected=pinned.candidate,
            predicted_quality_range=quality_range,
            predicted_elapsed_ms=elapsed_ms,
            predicted_tokens=tokens,
            predicted_pool_draw=round(pool_draw, 4),
            alternatives=alternatives,
            escalation_conditions=_escalation_conditions(policy, seg, pinned.candidate.identity.effort),
            tie_break="strict_pin",
            reason=reason,
            earliest_retry_at=None,
            expires_at=expires_at,
        )

    def _evaluate_strict_pin_candidates(
        self,
        *,
        pin_id: str,
        gate_evaluations: Sequence[GateEvaluation],
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        pools_by_id: dict[str, PoolState],
        context: ForecastContext,
        bound_share: ProtectedShare | None,
        now: datetime.datetime,
        ranker: DeliveryOutcomeRanker | None,
        priors: FamilyPriors,
    ) -> list[_ForecastCandidateEval]:
        out: list[_ForecastCandidateEval] = []
        for gate_ev in gate_evaluations:
            candidate = gate_ev.candidate
            segment = gate_ev.segment
            effort_norm = candidate.identity.effort.strip().lower()
            estimated_draw = _estimate_pool_draw(segment or "B", effort_norm)
            base_elapsed_ms = _EFFORT_ELAPSED_MS.get(effort_norm, 28_000)
            queue_wait_ms = int(round(max(0.0, context.pool_queue_waits_seconds.get(candidate.pool_id, 0.0)) * 1000.0))
            predicted_elapsed_ms = base_elapsed_ms + queue_wait_ms
            pref_idx = preference_index(candidate, task, policy)
            uses_protected = bound_share is not None and candidate.pool_id == bound_share.pool_id
            if candidate.candidate_id != pin_id:
                out.append(
                    _ForecastCandidateEval(
                        candidate=candidate,
                        segment=segment,
                        hard_reasons=gate_ev.hard_reasons,
                        temp_reasons=(),
                        retry_at=None,
                        usable_ratio=0.0,
                        estimated_draw=estimated_draw,
                        preference_index=pref_idx,
                        predicted_elapsed_ms=predicted_elapsed_ms,
                        expiring_applied=False,
                        uses_protected_share=uses_protected,
                        score=None,
                        delivery=None,
                    )
                )
                continue

            pool = pools_by_id.get(candidate.pool_id)
            temp_reasons: list[str] = []
            usable_ratio = 0.0
            retry_at: datetime.datetime | None = None
            if pool is not None:
                usable_ratio, pool_temp, retry_at = assess_pool_availability(
                    pool=pool,
                    snapshot=snapshot,
                    task=task,
                    policy=policy,
                    bound_share=bound_share,
                    estimated_draw=estimated_draw,
                    now=now,
                )
                temp_reasons.extend(pool_temp)

            delivery: RankedCandidateOutcome | None = None
            if not gate_ev.hard_reasons and not temp_reasons and segment is not None and ranker is not None:
                ranked_tuple = ranker.rank_candidates(
                    candidates=(candidate,),
                    task=task,
                    policy=policy,
                    usable_ratios={candidate.candidate_id: usable_ratio},
                    priors=priors,
                )
                if ranked_tuple and ranked_tuple[0].profile.evidence_source != "segment_prior_fallback":
                    delivery = ranked_tuple[0]
                    estimated_draw = max(0.0, delivery.profile.expected_pool_draw)
                    predicted_elapsed_ms = delivery.profile.expected_end_to_end_ms + queue_wait_ms

            out.append(
                _ForecastCandidateEval(
                    candidate=candidate,
                    segment=segment,
                    hard_reasons=gate_ev.hard_reasons,
                    temp_reasons=tuple(temp_reasons),
                    retry_at=retry_at,
                    usable_ratio=usable_ratio,
                    estimated_draw=estimated_draw,
                    preference_index=pref_idx,
                    predicted_elapsed_ms=predicted_elapsed_ms,
                    expiring_applied=False,
                    uses_protected_share=uses_protected,
                    score=None,
                    delivery=delivery,
                )
            )
        return out

    def _evaluate_candidates_jointly(
        self,
        *,
        gate_evaluations: Sequence[GateEvaluation],
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        pools_by_id: dict[str, PoolState],
        pressures: dict[str, PoolPressure],
        context: ForecastContext,
        bound_share: ProtectedShare | None,
        floor: str,
        target_effort: str,
        now: datetime.datetime,
        ranker: DeliveryOutcomeRanker | None,
        priors: FamilyPriors,
    ) -> list[_ForecastCandidateEval]:
        preliminary: list[
            tuple[
                GateEvaluation,
                PoolState | None,
                PoolPressure | None,
                tuple[str, ...],
                datetime.datetime | None,
                float,
                float,
                int,
                int,
                int | None,
                bool,
            ]
        ] = []
        for gate_ev in gate_evaluations:
            candidate = gate_ev.candidate
            segment = gate_ev.segment
            effort_norm = candidate.identity.effort.strip().lower()
            estimated_draw = _estimate_pool_draw(segment or "B", effort_norm)
            pool = pools_by_id.get(candidate.pool_id)
            usable_ratio = 0.0
            retry_at: datetime.datetime | None = None
            temp_reasons: list[str] = []
            if pool is not None:
                usable_ratio, pool_temp, retry_at = assess_pool_availability(
                    pool=pool,
                    snapshot=snapshot,
                    task=task,
                    policy=policy,
                    bound_share=bound_share,
                    estimated_draw=estimated_draw,
                    now=now,
                )
                temp_reasons.extend(pool_temp)
            pressure = pressures.get(candidate.pool_id)
            base_elapsed_ms = _EFFORT_ELAPSED_MS.get(effort_norm, 28_000)
            queue_wait_seconds = pressure.queue_wait_seconds if pressure is not None else 0.0
            queue_wait_ms = int(round(queue_wait_seconds * 1000.0))
            pref_idx = preference_index(candidate, task, policy)
            uses_protected = bound_share is not None and candidate.pool_id == bound_share.pool_id
            preliminary.append(
                (
                    gate_ev,
                    pool,
                    pressure,
                    tuple(temp_reasons),
                    retry_at,
                    usable_ratio,
                    estimated_draw,
                    base_elapsed_ms,
                    queue_wait_ms,
                    pref_idx,
                    uses_protected,
                )
            )

        rankable = [
            item
            for item in preliminary
            if not item[0].hard_reasons and not item[3] and item[0].segment is not None
        ]
        ranked_by_id: dict[str, RankedCandidateOutcome] = {}
        baseline_by_id: dict[str, RankedCandidateOutcome] = {}
        if ranker is not None and rankable:
            rankable_cands = tuple(item[0].candidate for item in rankable)
            rankable_ratios = {item[0].candidate.candidate_id: item[5] for item in rankable}
            ranked_outcomes = ranker.rank_candidates(
                candidates=rankable_cands,
                task=task,
                policy=policy,
                usable_ratios=rankable_ratios,
                priors=priors,
            )
            ranked_by_id = {r.candidate.candidate_id: r for r in ranked_outcomes}
            if any(r.profile.evidence_source != "segment_prior_fallback" for r in ranked_outcomes):
                baseline_outcomes = DeliveryOutcomeRanker(priors=priors).rank_candidates(
                    candidates=rankable_cands,
                    task=task,
                    policy=policy,
                    usable_ratios=rankable_ratios,
                    priors=priors,
                )
                baseline_by_id = {r.candidate.candidate_id: r for r in baseline_outcomes}

        share_cap_cache: dict[str, float | None] = {}
        evaluations: list[_ForecastCandidateEval] = []
        for (
            gate_ev,
            pool,
            pressure,
            cand_temp_reasons,
            retry_at,
            usable_ratio,
            estimated_draw,
            base_elapsed_ms,
            queue_wait_ms,
            pref_idx,
            uses_protected,
        ) in preliminary:
            candidate = gate_ev.candidate
            segment = gate_ev.segment
            effective_draw = estimated_draw
            predicted_elapsed_ms = base_elapsed_ms + queue_wait_ms
            expiring_applied = False
            score: float | None = None
            delivery: RankedCandidateOutcome | None = None
            delivery_delta = 0.0

            if not gate_ev.hard_reasons and not cand_temp_reasons and segment is not None:
                ranked = ranked_by_id.get(candidate.candidate_id)
                if ranked is not None and ranked.profile.evidence_source != "segment_prior_fallback":
                    delivery = ranked
                    effective_draw = max(0.0, ranked.profile.expected_pool_draw)
                    predicted_elapsed_ms = ranked.profile.expected_end_to_end_ms + queue_wait_ms
                    baseline = baseline_by_id.get(candidate.candidate_id)
                    if baseline is not None:
                        delivery_delta = ranked.score - baseline.score
                    if effective_draw > estimated_draw and pool is not None:
                        recheck_ratio, recheck_temp, recheck_retry = assess_pool_availability(
                            pool=pool,
                            snapshot=snapshot,
                            task=task,
                            policy=policy,
                            bound_share=bound_share,
                            estimated_draw=effective_draw,
                            now=now,
                        )
                        if recheck_temp:
                            cand_temp_reasons = tuple(recheck_temp)
                            retry_at = recheck_retry
                            usable_ratio = 0.0
                        else:
                            usable_ratio = recheck_ratio

            if not gate_ev.hard_reasons and not cand_temp_reasons and segment is not None:
                share_cap: float | None = None
                if uses_protected and pool is not None and bound_share is not None:
                    if pool.pool_id not in share_cap_cache:
                        share_cap_cache[pool.pool_id] = _compute_bound_share_capacity(
                            pool=pool,
                            snapshot=snapshot,
                            bound_share=bound_share,
                            now=now,
                        )
                    share_cap = share_cap_cache[pool.pool_id]
                raw_score, expiring_applied = _score_candidate_with_forecast(
                    candidate=candidate,
                    segment=segment,
                    floor=floor,
                    target_effort=target_effort,
                    task=task,
                    policy=policy,
                    usable_ratio=usable_ratio,
                    estimated_draw=effective_draw,
                    pressure=pressure,
                    context=context,
                    predicted_elapsed_ms=predicted_elapsed_ms,
                    uses_protected_share=uses_protected,
                    protected_share_capacity=share_cap,
                )
                score = round(raw_score + delivery_delta, 6)

            evaluations.append(
                _ForecastCandidateEval(
                    candidate=candidate,
                    segment=segment,
                    hard_reasons=gate_ev.hard_reasons,
                    temp_reasons=cand_temp_reasons,
                    retry_at=retry_at,
                    usable_ratio=usable_ratio,
                    estimated_draw=effective_draw,
                    preference_index=pref_idx,
                    predicted_elapsed_ms=predicted_elapsed_ms,
                    expiring_applied=expiring_applied,
                    uses_protected_share=uses_protected,
                    score=score,
                    delivery=delivery,
                )
            )
        return evaluations

    def _build_non_selected_decision(
        self,
        *,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        context: ForecastContext,
        priors: FamilyPriors,
        now: datetime.datetime,
        outcome: str,
        evidence_revision: str,
        alternatives: tuple[AlternativeOutcomeV1, ...],
        escalation_conditions: tuple[str, ...],
        tie_break: str,
        reason: str,
        earliest_retry_at: str | None,
        expires_at: str,
    ) -> RouteDecisionV1:
        return self._build_decision(
            task=task,
            policy=policy,
            snapshot=snapshot,
            context=context,
            priors=priors,
            now=now,
            outcome=outcome,
            evidence_revision=evidence_revision,
            selected=None,
            predicted_quality_range=None,
            predicted_elapsed_ms=None,
            predicted_tokens=None,
            predicted_pool_draw=None,
            alternatives=alternatives,
            escalation_conditions=escalation_conditions,
            tie_break=tie_break,
            reason=reason,
            earliest_retry_at=earliest_retry_at,
            expires_at=expires_at,
        )

    def _build_decision(
        self,
        *,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        context: ForecastContext,
        priors: FamilyPriors,
        now: datetime.datetime,
        outcome: str,
        evidence_revision: str,
        selected: CatalogCandidate | None,
        predicted_quality_range: tuple[float, float] | None,
        predicted_elapsed_ms: int | None,
        predicted_tokens: int | None,
        predicted_pool_draw: float | None,
        alternatives: tuple[AlternativeOutcomeV1, ...],
        escalation_conditions: tuple[str, ...],
        tie_break: str,
        reason: str,
        earliest_retry_at: str | None,
        expires_at: str,
    ) -> RouteDecisionV1:
        canonical_snapshot = {
            "revision": snapshot.revision,
            "policy_revision": snapshot.policy_revision,
            "generated_at": snapshot.generated_at,
            "valid_until": snapshot.valid_until,
            "candidates": sorted((c.to_dict() for c in snapshot.candidates), key=lambda d: str(d["candidate_id"])),
            "capabilities": sorted((p.to_dict() for p in snapshot.capabilities), key=lambda d: str(d["proof_id"])),
            "pools": sorted((p.to_dict() for p in snapshot.pools), key=lambda d: str(d["pool_id"])),
            "project_limits": {k: v.to_dict() for k, v in sorted(snapshot.project_limits.items())},
            "active_holds": sorted((h.to_dict() for h in snapshot.active_holds), key=lambda d: str(d["hold_id"])),
            "protected_shares": sorted(
                (s.to_dict() for s in snapshot.protected_shares), key=lambda d: str(d["share_id"])
            ),
        }
        decision_seed: dict[str, Any] = {
            "task": task.to_dict(),
            "policy": policy.to_dict(),
            "context": context.to_dict(),
            "snapshot_hash": canonical_payload_hash(canonical_snapshot),
            "priors_fingerprint": priors.fingerprint(),
            "evidence_revision": evidence_revision,
            "now": format_utc(now),
            "outcome": outcome,
            "selected_candidate_id": selected.candidate_id if selected else None,
            "tie_break": tie_break,
        }
        decision_id = f"dec-{canonical_payload_hash(decision_seed)[:16]}"
        return RouteDecisionV1(
            decision_id=decision_id,
            outcome=outcome,
            policy_revision=policy.policy_revision,
            evidence_revision=evidence_revision,
            snapshot_revision=snapshot.revision,
            selected_candidate_id=selected.candidate_id if selected else None,
            selected_identity=selected.identity if selected else None,
            selected_pool_id=selected.pool_id if selected else None,
            predicted_quality_range=predicted_quality_range,
            predicted_elapsed_ms=predicted_elapsed_ms,
            predicted_tokens=predicted_tokens,
            predicted_pool_draw=predicted_pool_draw,
            alternatives=alternatives,
            escalation_conditions=escalation_conditions,
            tie_break=tie_break,
            reason=reason,
            earliest_retry_at=earliest_retry_at,
            expires_at=expires_at,
            experiment_assignment=None,
            shadow_decision=None,
        )


def _absorb_into_protected_shares(
    amount: float,
    *,
    pool_id: str,
    role: str,
    project_id: str | None,
    policy_ids: tuple[str, ...],
    baseline: _PoolBaseline,
    protected_share_consumed: dict[tuple[str, str], float],
) -> float:
    if amount <= 0.0:
        return 0.0
    matching_shares = [
        s
        for s in baseline.protected_share_entries
        if role_matches_share(role, s.purpose)
        and (project_id is None or s.project_id is None or s.project_id == project_id)
        and (not policy_ids or s.share_id in policy_ids)
    ]
    matching_shares.sort(
        key=lambda s: (0 if (project_id is not None and s.project_id == project_id) else 1, s.share_id)
    )
    remaining = amount
    for share in matching_shares:
        if remaining <= 0.0:
            break
        skey = (pool_id, share.share_id)
        already_covered = protected_share_consumed.get(skey, 0.0)
        remaining_cover = max(0.0, share.amount - already_covered)
        absorbed = min(remaining, remaining_cover)
        protected_share_consumed[skey] = already_covered + absorbed
        remaining = max(0.0, remaining - absorbed)
    return remaining


def _compute_pool_baseline(pool: PoolState, snapshot: SnapshotV1, *, now: datetime.datetime) -> _PoolBaseline:
    shares_by_id = {s.share_id: s for s in merge_protected_shares(snapshot, pool)}
    entitlement_pools, _, active_holds = entitlement_scope(pool, snapshot)

    binding_window_id: str | None = None
    binding_limit: float | None = None
    binding_ttl: float | None = None
    min_ratio = float("inf")
    min_usable = 0.0
    binding_holds = 0.0
    binding_protected = 0.0
    binding_offline = 0.0
    covers_protected = True
    has_invalid_window = False
    shares_by_purpose: dict[tuple[str, str | None], float] = {}
    binding_share_entries: tuple[ProtectedShare, ...] = ()
    max_holds = 0.0
    max_protected = 0.0
    max_offline = 0.0
    all_shares_by_purpose: dict[tuple[str, str | None], float] = {}
    all_active_shares: dict[str, ProtectedShare] = {}

    expiring_ttl: float | None = None
    expiring_usable = 0.0
    expiring_limit: float | None = None
    earliest_reset_at: str | None = None

    for window in pool.windows:
        reset_dt = parse_utc(window.resets_at) if window.resets_at is not None else None
        observed_dt = parse_utc(window.observed_at)
        ttl: float | None = (reset_dt - now).total_seconds() if reset_dt is not None else None
        is_expired_reset = reset_dt is not None and reset_dt <= now
        is_stale_reading = (
            window.freshness == "stale"
            or now > observed_dt + datetime.timedelta(seconds=window.validity_seconds)
        )
        is_invalid = (
            window.freshness in {"missing", "expired"}
            or is_stale_reading
            or window.remaining is None
            or is_expired_reset
        )

        holds_draw = sum(h.estimated_windows.get(window.window_id, 0.0) for h in active_holds)
        protected_sum = 0.0
        window_shares: dict[tuple[str, str | None], float] = {}
        active_window_shares: list[ProtectedShare] = []
        for share in shares_by_id.values():
            if share.unit != window.unit or share.converted_hold_id is not None:
                continue
            if share.expires_at is not None and parse_utc(share.expires_at) <= now:
                continue
            protected_sum += share.amount
            key = (share.purpose, share.project_id)
            window_shares[key] = window_shares.get(key, 0.0) + share.amount
            active_window_shares.append(share)
            if share.share_id not in all_active_shares:
                all_active_shares[share.share_id] = share
                all_shares_by_purpose[key] = all_shares_by_purpose.get(key, 0.0) + share.amount

        offline_sum = sum(
            max(0.0, alloc.amount - alloc.consumed)
            for ep in entitlement_pools
            for alloc in ep.offline_allocations
            if alloc.unit == window.unit and parse_utc(alloc.expires_at) > now
        )
        max_holds = max(max_holds, holds_draw)
        max_protected = max(max_protected, protected_sum)
        max_offline = max(max_offline, offline_sum)

        if is_invalid or window.remaining is None:
            has_invalid_window = True
            covers_protected = False
            usable_w = 0.0
            ratio = 0.0
        else:
            available_before_shares = window.remaining - pool.safety_margin - holds_draw - offline_sum
            if available_before_shares + _EPSILON < protected_sum:
                covers_protected = False
            usable_w = max(0.0, available_before_shares - protected_sum)
            denom = window.limit if (window.limit is not None and window.limit > 0.0) else 100.0
            ratio = usable_w / denom

        if ttl is not None and ttl > 0.0 and (expiring_ttl is None or ttl < expiring_ttl):
            expiring_ttl = ttl
            expiring_usable = 0.0 if (has_invalid_window or is_invalid) else usable_w
            expiring_limit = window.limit
            earliest_reset_at = window.resets_at

        if ratio < min_ratio:
            min_ratio = ratio
            min_usable = usable_w
            binding_window_id = window.window_id
            binding_limit = window.limit
            binding_ttl = ttl if (ttl is not None and ttl > 0.0) else None
            binding_holds = holds_draw
            binding_protected = protected_sum
            binding_offline = offline_sum
            shares_by_purpose = window_shares
            binding_share_entries = tuple(active_window_shares)

    if not pool.windows:
        covers_protected = False

    if has_invalid_window:
        min_usable = 0.0
        expiring_usable = 0.0
        covers_protected = False
        binding_holds = max_holds
        binding_protected = max_protected
        binding_offline = max_offline
        shares_by_purpose = all_shares_by_purpose
        binding_share_entries = tuple(all_active_shares[sid] for sid in sorted(all_active_shares))
        if binding_ttl is None:
            binding_ttl = expiring_ttl

    return _PoolBaseline(
        pool=pool,
        usable_capacity=min_usable,
        binding_window_id=binding_window_id,
        binding_limit=binding_limit,
        binding_ttl_seconds=binding_ttl,
        active_holds_draw=binding_holds,
        protected_reserved=binding_protected,
        offline_reserved=binding_offline,
        covers_protected_shares=covers_protected,
        expiring_usable=expiring_usable,
        expiring_limit=expiring_limit,
        earliest_reset_at=earliest_reset_at,
        seconds_until_reset=expiring_ttl,
        protected_shares_by_purpose=shares_by_purpose,
        protected_share_entries=binding_share_entries,
    )


def _collect_future_units(task: TaskDescriptionV1, context: ForecastContext) -> list[_FutureUnit]:
    units: list[_FutureUnit] = []
    for idx, raw in enumerate(task.remaining_work_units):
        base_id = str(raw.get("work_unit_id") or raw.get("id") or f"rem-{idx}")
        count = max(1, int(raw.get("count", 1)))
        deps_raw = raw.get("dependencies", raw.get("depends_on", ()))
        deps = tuple(str(d) for d in deps_raw) if isinstance(deps_raw, (list, tuple)) else ()
        caps_raw = raw.get("required_capabilities", ())
        caps = tuple(str(c) for c in caps_raw) if isinstance(caps_raw, (list, tuple)) else ()
        tools_raw = raw.get("required_tools", ())
        tools = tuple(str(t) for t in tools_raw) if isinstance(tools_raw, (list, tuple)) else ()
        est_win_raw = raw.get("estimated_windows", {})
        est_win = (
            {str(k): float(v) for k, v in est_win_raw.items()}
            if isinstance(est_win_raw, Mapping)
            else {}
        )
        raw_draw = raw.get("estimated_draw")
        est_draw = float(raw_draw) if raw_draw is not None else None
        raw_parallel = raw.get("feasible_parallelism")
        parallel = int(raw_parallel) if raw_parallel is not None else None
        preferred_family = raw.get("preferred_family") or raw.get("model_family")

        for copy_idx in range(count):
            uid = base_id if count == 1 else f"{base_id}#{copy_idx}"
            units.append(
                _FutureUnit(
                    unit_id=uid,
                    project_id=str(raw.get("project_id") or task.project_id),
                    role=str(raw.get("role") or "implement"),
                    pool_id=str(raw["pool_id"]) if raw.get("pool_id") is not None else None,
                    candidate_id=str(raw["candidate_id"]) if raw.get("candidate_id") is not None else None,
                    preferred_family=str(preferred_family) if preferred_family is not None else None,
                    effort=str(raw.get("effort") or "medium"),
                    segment=str(raw["segment"]) if raw.get("segment") is not None else None,
                    risk=str(raw.get("risk") or "medium"),
                    priority=int(raw.get("priority", context.task_priority)),
                    estimated_draw=est_draw,
                    estimated_windows=est_win,
                    required_capabilities=caps,
                    required_tools=tools,
                    dependencies=deps,
                    feasible_parallelism=parallel,
                    is_competing=False,
                    base_unit_id=base_id,
                )
            )

    for comp in context.competing_workloads:
        count = max(1, comp.remaining_units)
        for copy_idx in range(count):
            uid = comp.workload_id if count == 1 else f"{comp.workload_id}#{copy_idx}"
            units.append(
                _FutureUnit(
                    unit_id=uid,
                    project_id=comp.project_id,
                    role=comp.role,
                    pool_id=comp.pool_id,
                    candidate_id=comp.candidate_id,
                    preferred_family=comp.preferred_family,
                    effort=comp.effort,
                    segment=comp.segment,
                    risk=comp.risk,
                    priority=comp.priority,
                    estimated_draw=comp.estimated_draw,
                    estimated_windows={},
                    required_capabilities=comp.required_capabilities,
                    required_tools=comp.required_tools,
                    dependencies=comp.dependencies,
                    feasible_parallelism=comp.feasible_parallelism,
                    is_competing=True,
                    base_unit_id=comp.workload_id,
                )
            )
    return units


def _compute_wave_indices(units: list[_FutureUnit]) -> list[int]:
    indices_by_id: dict[str, list[int]] = {}
    for i, u in enumerate(units):
        indices_by_id.setdefault(u.unit_id, []).append(i)
        if u.base_unit_id and u.base_unit_id != u.unit_id:
            indices_by_id.setdefault(u.base_unit_id, []).append(i)
    memo: dict[int, int] = {}

    def _wave(idx: int, visiting: set[int]) -> int:
        if idx in memo:
            return memo[idx]
        if idx in visiting:
            return 0
        visiting.add(idx)
        max_parent = -1
        for dep in units[idx].dependencies:
            for dep_idx in indices_by_id.get(dep, ()):
                if dep_idx == idx:
                    continue
                if (
                    units[dep_idx].unit_id != dep
                    and units[idx].base_unit_id
                    and units[dep_idx].base_unit_id == units[idx].base_unit_id
                ):
                    continue
                max_parent = max(max_parent, _wave(dep_idx, visiting))
        visiting.remove(idx)
        val = max_parent + 1
        memo[idx] = val
        return val

    return [_wave(i, set()) for i in range(len(units))]


def _unit_gate_policy(unit: _FutureUnit, policy: ProjectPolicyV1 | None) -> ProjectPolicyV1:
    if policy is not None:
        return replace(policy, strict_pin=None)
    return ProjectPolicyV1(
        policy_revision="forecast-default",
        project_id=unit.project_id,
        quality_floor_by_risk=dict(DEFAULT_QUALITY_FLOOR_BY_RISK),
    )


def _unit_to_task(
    unit: _FutureUnit,
    *,
    parent_task: TaskDescriptionV1,
    include_requirements: bool = True,
) -> TaskDescriptionV1:
    inherit_review_owner = unit.role == "final_review" and not unit.is_competing
    return TaskDescriptionV1(
        project_id=unit.project_id,
        job_id=unit.unit_id,
        work_unit_id=unit.unit_id,
        role=unit.role,
        domain=parent_task.domain,
        task_class=unit.role,
        risk=unit.risk,
        complexity="medium",
        uncertainty="low",
        required_capabilities=unit.required_capabilities if include_requirements else (),
        required_tools=unit.required_tools if include_requirements else (),
        privacy_level="standard",
        prior_owner_candidate_id=parent_task.prior_owner_candidate_id if inherit_review_owner else None,
        prior_owner_harness=parent_task.prior_owner_harness if inherit_review_owner else None,
        excluded_writers=parent_task.excluded_writers if inherit_review_owner else (),
    )


def _resolve_unit_pool_weights(
    *,
    unit: _FutureUnit,
    parent_task: TaskDescriptionV1,
    snapshot: SnapshotV1,
    priors: FamilyPriors,
    gate_engine: EligibilityGateEngine,
    policy: ProjectPolicyV1 | None,
    now: datetime.datetime,
) -> tuple[dict[str, float], bool]:
    known_pools = {p.pool_id for p in snapshot.pools}
    if unit.pool_id is not None:
        if unit.pool_id in known_pools:
            return {unit.pool_id: 1.0}, bool(unit.required_tools or unit.required_capabilities)
        return {}, False

    if unit.candidate_id is not None:
        cand = next((c for c in snapshot.candidates if c.candidate_id == unit.candidate_id), None)
        if cand is not None and cand.pool_id in known_pools:
            return {cand.pool_id: 1.0}, bool(unit.required_tools or unit.required_capabilities)
        return {}, False

    unit_policy = _unit_gate_policy(unit, policy)
    unit_task = _unit_to_task(unit, parent_task=parent_task, include_requirements=True)
    gate_meta = gate_engine.evaluate(unit_task, unit_policy, snapshot, now=now, priors=priors)
    allowed_ids = set(gate_meta.passing_candidate_ids)

    if unit.preferred_family is not None:
        fam_norm = unit.preferred_family.strip().lower()
        matching = [
            c
            for c in snapshot.candidates
            if c.candidate_id in allowed_ids
            and c.pool_id in known_pools
            and (c.identity.model_family.lower() == fam_norm or c.identity.requested_alias.lower() == fam_norm)
        ]
        if matching:
            pools = sorted({c.pool_id for c in matching})
            w = 1.0 / len(pools)
            return {pid: w for pid in pools}, bool(unit.required_tools or unit.required_capabilities)

    capable = [c for c in snapshot.candidates if c.candidate_id in allowed_ids and c.pool_id in known_pools]
    if not capable:
        return {}, False
    pools = sorted({c.pool_id for c in capable})
    is_scarce = False
    if unit.required_tools or unit.required_capabilities:
        unconstrained_task = _unit_to_task(unit, parent_task=parent_task, include_requirements=False)
        unconstrained_meta = gate_engine.evaluate(
            unconstrained_task, unit_policy, snapshot, now=now, priors=priors
        )
        unconstrained_ids = set(unconstrained_meta.passing_candidate_ids)
        all_allowed_pools = sorted(
            {c.pool_id for c in snapshot.candidates if c.candidate_id in unconstrained_ids and c.pool_id in known_pools}
        )
        is_scarce = len(pools) < max(1, len(all_allowed_pools))
    w = 1.0 / len(pools)
    return {pid: w for pid in pools}, is_scarce


def _resolve_unit_draw(
    *,
    unit: _FutureUnit,
    snapshot: SnapshotV1,
    priors: FamilyPriors,
    baselines: Mapping[str, _PoolBaseline],
    pool_id: str,
) -> float:
    if unit.estimated_draw is not None:
        return max(0.0, unit.estimated_draw)
    if unit.estimated_windows:
        b = baselines.get(pool_id)
        if b is not None and b.binding_window_id in unit.estimated_windows:
            return max(0.0, unit.estimated_windows[b.binding_window_id])
        return max(0.0, max(unit.estimated_windows.values()))

    seg = unit.segment
    if seg is None and unit.candidate_id is not None:
        cand = next((c for c in snapshot.candidates if c.candidate_id == unit.candidate_id), None)
        if cand is not None:
            seg = priors.segment_for(
                cand.identity.model_family,
                provider=cand.identity.provider,
                fallback=cand.segment_prior,
            )
    if seg is None and unit.preferred_family is not None:
        seg = priors.segment_for(unit.preferred_family)
    if seg is None:
        seg = DEFAULT_QUALITY_FLOOR_BY_RISK.get(unit.risk, "B")
    return _estimate_pool_draw(seg, unit.effort.strip().lower())


def _priority_weight(unit_priority: int, task_priority: int) -> float:
    delta = (unit_priority - task_priority) / 50.0
    return max(0.35, min(2.0, 1.0 + delta))


def _eligible_review_pools(
    task: TaskDescriptionV1,
    snapshot: SnapshotV1,
    all_pool_ids: tuple[str, ...],
    *,
    policy: ProjectPolicyV1 | None,
    priors: FamilyPriors,
    gate_engine: EligibilityGateEngine,
    now: datetime.datetime,
) -> tuple[str, ...]:
    review_policy = (
        replace(policy, strict_pin=None)
        if policy is not None
        else ProjectPolicyV1(
            policy_revision="forecast-default",
            project_id=task.project_id,
            quality_floor_by_risk=dict(DEFAULT_QUALITY_FLOOR_BY_RISK),
        )
    )
    review_task = TaskDescriptionV1(
        project_id=task.project_id,
        job_id=task.job_id,
        work_unit_id=f"{task.work_unit_id}:review",
        role="mandatory_review",
        domain=task.domain,
        task_class="review",
        risk=task.risk,
        complexity="medium",
        uncertainty="low",
        privacy_level="standard",
        independent_review_required=True,
        prior_owner_candidate_id=task.prior_owner_candidate_id,
        prior_owner_harness=task.prior_owner_harness,
        excluded_writers=task.excluded_writers,
    )
    gate_meta = gate_engine.evaluate(review_task, review_policy, snapshot, now=now, priors=priors)
    allowed_ids = set(gate_meta.passing_candidate_ids)
    eligible = sorted(
        {c.pool_id for c in snapshot.candidates if c.candidate_id in allowed_ids and c.pool_id in all_pool_ids}
    )
    return tuple(eligible) if eligible else all_pool_ids


def _resolve_task_protected_share(
    snapshot: SnapshotV1,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    context: ForecastContext,
    *,
    now: datetime.datetime,
) -> ProtectedShare | None:
    if context.parent_share_id is None:
        return None
    all_shares = {s.share_id: s for s in merge_protected_shares(snapshot)}
    share = all_shares.get(context.parent_share_id)
    if share is None or share.converted_hold_id is not None:
        return None
    if share.expires_at is not None and parse_utc(share.expires_at) <= now:
        return None
    if share.project_id is not None and share.project_id != task.project_id:
        return None
    if not role_matches_share(task.role, share.purpose):
        return None
    if policy.protected_share_ids and share.share_id not in policy.protected_share_ids:
        return None
    return share


def _estimate_pool_draw(segment: str, effort: str) -> float:
    base = _SEGMENT_DRAW.get(segment, 1.5)
    mult = _EFFORT_DRAW_MULTIPLIER.get(effort, 1.0)
    return base * mult


def _compute_bound_share_capacity(
    *,
    pool: PoolState,
    snapshot: SnapshotV1,
    bound_share: ProtectedShare,
    now: datetime.datetime,
) -> float | None:
    if bound_share.pool_id != pool.pool_id:
        return None
    entitlement_pools, _, entitlement_active_holds = entitlement_scope(pool, snapshot)
    shares = merge_protected_shares(snapshot, pool)
    avails: list[float] = []
    for window in pool.windows:
        if window.unit != bound_share.unit:
            continue
        reset_dt = parse_utc(window.resets_at) if window.resets_at is not None else None
        observed_dt = parse_utc(window.observed_at)
        if (
            window.freshness in {"missing", "expired", "stale"}
            or window.remaining is None
            or (reset_dt is not None and reset_dt <= now)
            or now > observed_dt + datetime.timedelta(seconds=window.validity_seconds)
        ):
            continue
        avail = window.remaining - pool.safety_margin
        for hold in entitlement_active_holds:
            avail -= hold.estimated_windows.get(window.window_id, 0.0)
        for share in shares:
            if share.share_id == bound_share.share_id:
                continue
            if share.unit != window.unit or share.converted_hold_id is not None:
                continue
            if share.expires_at is not None and parse_utc(share.expires_at) <= now:
                continue
            avail -= share.amount
        for ep in entitlement_pools:
            for alloc in ep.offline_allocations:
                if alloc.unit == window.unit and parse_utc(alloc.expires_at) > now:
                    avail -= max(0.0, alloc.amount - alloc.consumed)
        avails.append(avail)
    if not avails:
        return None
    return max(0.0, min(bound_share.amount, min(avails)))


def _score_candidate_with_forecast(
    *,
    candidate: CatalogCandidate,
    segment: str,
    floor: str,
    target_effort: str,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    usable_ratio: float,
    estimated_draw: float,
    pressure: PoolPressure | None,
    context: ForecastContext,
    predicted_elapsed_ms: int,
    uses_protected_share: bool,
    protected_share_capacity: float | None = None,
) -> tuple[float, bool]:
    distance = segment_distance(task, segment, floor)
    eff_diff = effort_rank(candidate.identity.effort) - effort_rank(target_effort)
    effort_penalty = abs(eff_diff) * 0.14 + (0.04 if eff_diff < 0 else 0.0)
    effort_down_bonus = (
        0.08
        if segment == "A" and candidate.identity.effort.strip().lower() == "low" and target_effort == "low"
        else 0.0
    )
    role_bonus = 0.25 if candidate.identity.role == task.role else 0.0
    cost_bonus = _COST_TIER_SCORES.get(candidate.cost_tier, 0.0)
    headroom_bonus = 0.30 * usable_ratio
    _, switch_penalty = compute_switch_penalty(candidate, task, policy)

    base_score = (
        1.0
        - (0.18 * distance)
        - effort_penalty
        + effort_down_bonus
        + role_bonus
        + cost_bonus
        + headroom_bonus
        - switch_penalty
    )

    pressure_penalty = 0.0
    post_demand_bonus = 0.0
    expiring_bonus = 0.0
    expiring_applied = False
    queue_penalty = 0.0
    protected_bonus = 0.35 if uses_protected_share else 0.0

    if pressure is not None:
        effective_demand = pressure.total_advisory_demand
        if pressure.scarce_tool_demand > 0.0 and not task.required_tools and not task.required_capabilities:
            effective_demand += 0.25 * pressure.scarce_tool_demand
        if uses_protected_share and protected_share_capacity is not None:
            non_protected_residual = max(0.0, pressure.usable_capacity - effective_demand)
            effective_capacity = protected_share_capacity + non_protected_residual
            marginal_pressure = (
                min(4.0, estimated_draw / max(effective_capacity, 1.0))
                if effective_capacity > _EPSILON or estimated_draw > 0.0
                else 0.0
            )
        else:
            marginal_pressure = (
                min(4.0, (effective_demand + estimated_draw) / max(pressure.usable_capacity, 1.0))
                if pressure.usable_capacity > _EPSILON or (effective_demand + estimated_draw) > 0.0
                else 0.0
            )
        pressure_penalty = 1.15 * marginal_pressure
        if pressure.concurrency_overflow > 0:
            pressure_penalty += min(0.25, 0.05 * pressure.concurrency_overflow)
        post_demand_bonus = 0.25 * pressure.post_demand_usable_ratio

        if (
            pressure.expiring_surplus > 0.0
            and pressure.seconds_until_reset is not None
            and 0.0 < pressure.seconds_until_reset <= context.expiring_horizon_seconds
            and predicted_elapsed_ms <= pressure.seconds_until_reset * 1000.0
        ):
            urgency = 1.0 - (pressure.seconds_until_reset / context.expiring_horizon_seconds)
            denom = pressure.binding_limit if (pressure.binding_limit is not None and pressure.binding_limit > 0.0) else 100.0
            surplus_ratio = min(1.0, pressure.expiring_surplus / denom)
            expiring_bonus = 0.35 * urgency * surplus_ratio
            expiring_applied = expiring_bonus > 0.0

        if pressure.queue_wait_seconds > 0.0:
            wait_sensitivity = 1.0 + max(0.0, (context.task_priority - 50) / 50.0)
            queue_penalty = min(0.75, (pressure.queue_wait_seconds / 600.0) * 0.35 * wait_sensitivity)

    total = base_score - pressure_penalty + post_demand_bonus + expiring_bonus - queue_penalty + protected_bonus
    return round(total, 6), expiring_applied


def _rank_evaluations(items: Sequence[_ForecastCandidateEval]) -> list[_ForecastCandidateEval]:
    return apply_near_tie_preferences(
        items,
        score_fn=lambda ev: ev.score if ev.score is not None else -1_000_000.0,
        preference_fn=lambda ev: ev.preference_index,
        key_fn=lambda ev: ev.candidate.candidate_id,
        delta=DEFAULT_NEAR_TIE_DELTA,
    )


def _determine_tie_break(
    *,
    ranked: list[_ForecastCandidateEval],
    evaluations: list[_ForecastCandidateEval],
    pressures: dict[str, PoolPressure],
) -> str:
    chosen = ranked[0]
    if chosen.preference_index is not None:
        if len(ranked) > 1 and ranked[1].preference_index == chosen.preference_index:
            if ranked[1].score == chosen.score:
                return f"ordered_preference:{chosen.preference_index}:lexicographic_candidate_id"
            return f"ordered_preference:{chosen.preference_index}:score"
        return f"ordered_preference:{chosen.preference_index}"
    if any(
        ev.qualifying_but_temporarily_unavailable
        and (
            "pool_concurrency_exhausted" in ev.temp_reasons
            or any(r.startswith("pool_window_exhausted:") for r in ev.temp_reasons)
        )
        for ev in evaluations
    ):
        return "immediate_fallback_over_wait"
    if chosen.expiring_applied:
        return "expiring_capacity"
    if len(ranked) > 1 and ranked[1].score == chosen.score:
        return "lexicographic_candidate_id"
    if any(
        (pressures.get(ev.candidate.pool_id) is not None and pressures[ev.candidate.pool_id].total_advisory_demand > 0.0)
        for ev in ranked
    ):
        return "pool_pressure"
    if any(ev.delivery is not None for ev in ranked):
        return "delivery_outcomes"
    return "score_unique"


def _build_alternatives(
    evaluations: list[_ForecastCandidateEval],
    *,
    selected_id: str | None,
) -> tuple[AlternativeOutcomeV1, ...]:
    eligible_others = _rank_evaluations(
        [ev for ev in evaluations if ev.eligible_now and ev.candidate.candidate_id != selected_id]
    )
    ineligible = sorted(
        (ev for ev in evaluations if not ev.eligible_now and ev.candidate.candidate_id != selected_id),
        key=lambda ev: ev.candidate.candidate_id,
    )
    out: list[AlternativeOutcomeV1] = []
    for ev in eligible_others:
        out.append(
            AlternativeOutcomeV1(
                candidate_id=ev.candidate.candidate_id,
                identity=ev.candidate.identity,
                eligible=True,
                score=ev.score,
                rejection_reasons=("ranked_below_selected",) if selected_id is not None else (),
            )
        )
    for ev in ineligible:
        out.append(
            AlternativeOutcomeV1(
                candidate_id=ev.candidate.candidate_id,
                identity=ev.candidate.identity,
                eligible=False,
                score=ev.score,
                rejection_reasons=ev.all_reasons,
            )
        )
    return tuple(out)


def _predict_quality_range(segment: str, effort: str, uncertainty: str) -> tuple[float, float]:
    lo, hi = _SEGMENT_QUALITY_RANGE.get(segment, (0.65, 0.80))
    eff_adj = (effort_rank(effort) - 2) * 0.02
    unc_widen = 0.04 if uncertainty in {"high", "unknown"} else (0.02 if uncertainty == "medium" else 0.0)
    return (round(max(0.05, lo + eff_adj - unc_widen), 3), round(min(0.99, hi + eff_adj), 3))


def _escalation_conditions(policy: ProjectPolicyV1, segment: str, effort: str) -> tuple[str, ...]:
    conditions = [
        "reasoning_failure_after_retry",
        f"max_escalation_steps:{policy.escalation_max_steps}",
    ]
    if policy.escalation_max_steps <= 0 or (segment == "S" and effort == "xhigh"):
        conditions.append("halt_and_escalate_to_human")
    else:
        if effort != "xhigh":
            conditions.append("escalate_effort_before_segment_upgrade")
        if segment != "S":
            conditions.append("escalate_segment_on_repeated_failure")
    return tuple(conditions)
