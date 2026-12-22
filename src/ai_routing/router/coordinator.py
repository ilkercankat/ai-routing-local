from __future__ import annotations

import datetime
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ai_routing.clock import Clock, parse_utc
from ai_routing.contracts.v1 import (
    CatalogCandidate,
    HoldRecord,
    PoolState,
    ProjectPolicyV1,
    ProtectedShare,
    ReserveRequest,
    ReserveResponse,
    RouteDecisionV1,
    SnapshotV1,
    TaskDescriptionV1,
)
from ai_routing.router._primitives import merge_protected_shares, role_matches_share
from ai_routing.router.forecast import (
    ForecastContext,
    ForecastRouteSelector,
    PoolPressure,
)
from ai_routing.router.gates import EligibilityGateEngine
from ai_routing.router.priors import FamilyPriors

_PERMANENT_REFUSAL_REASONS: frozenset[str] = frozenset({
    "missing_project_limit",
    "provider_not_allowed",
    "model_not_allowed",
    "paid_fallback_not_allowed",
    "auto_topup_not_allowed",
    "currency_mismatch",
    "unknown_paid_ceiling",
    "unknown_incremental_fee",
    "parent_share_unauthorized",
    "parent_share_role_mismatch",
    "parent_share_pool_mismatch",
    "unknown_parent_share",
    "parent_share_already_converted",
    "parent_share_expired",
    "parent_hold_unauthorized",
    "parent_hold_pool_mismatch",
    "unknown_parent_hold",
    "parent_hold_already_converted",
    "parent_hold_not_active",
    "uncertain_paid_call_pending",
})


class LedgerReservationClient(Protocol):
    def get_snapshot(self) -> SnapshotV1: ...

    def reserve(self, request: ReserveRequest | Mapping[str, Any]) -> ReserveResponse: ...


@dataclass(frozen=True)
class DispatchPlan:
    dispatched: bool
    outcome: str
    decision: RouteDecisionV1
    reservation: ReserveResponse | None
    hold: HoldRecord | None
    reason: str
    earliest_retry_at: str | None
    attempts: int
    refusal_history: tuple[str, ...] = ()
    pressures: dict[str, PoolPressure] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispatched": self.dispatched,
            "outcome": self.outcome,
            "decision": self.decision.to_dict(),
            "reservation": self.reservation.to_dict() if self.reservation is not None else None,
            "hold": self.hold.to_dict() if self.hold is not None else None,
            "reason": self.reason,
            "earliest_retry_at": self.earliest_retry_at,
            "attempts": self.attempts,
            "refusal_history": list(self.refusal_history),
            "pressures": {k: v.to_dict() for k, v in sorted(self.pressures.items())},
        }


class RouteReservationCoordinator:
    def __init__(
        self,
        ledger_client: LedgerReservationClient,
        *,
        selector: ForecastRouteSelector | None = None,
        clock: Clock | None = None,
        max_recompute_attempts: int = 3,
    ) -> None:
        if max_recompute_attempts < 0:
            raise ValueError("max_recompute_attempts must be non-negative")
        self._client = ledger_client
        self._selector = selector if selector is not None else ForecastRouteSelector(clock=clock)
        self._clock = clock
        self._max_recompute_attempts = max_recompute_attempts

    @property
    def selector(self) -> ForecastRouteSelector:
        return self._selector

    def plan_and_reserve(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        *,
        idempotency_key: str,
        context: ForecastContext | None = None,
        run_id: str | None = None,
        attempt: int = 1,
        priority: int | None = None,
        estimated_windows: Mapping[str, float] | None = None,
        max_incremental_fee_micros: int | None = None,
        currency: str | None = "USD",
        parent_hold_id: str | None = None,
        parent_share_id: str | None = None,
        lease_seconds: int = 300,
        priors: FamilyPriors | None = None,
    ) -> DispatchPlan:
        if not idempotency_key.strip():
            raise ValueError("idempotency_key must be non-empty")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")

        resolved_run_id = run_id if run_id is not None else task.job_id
        resolved_priority = (
            priority
            if priority is not None
            else (context.task_priority if context is not None else 50)
        )
        resolved_share_id = (
            parent_share_id
            if parent_share_id is not None
            else (context.parent_share_id if context is not None else None)
        )
        effective_ctx = (
            ForecastContext(
                competing_workloads=context.competing_workloads,
                task_priority=resolved_priority,
                pool_queue_waits_seconds=context.pool_queue_waits_seconds,
                expiring_horizon_seconds=context.expiring_horizon_seconds,
                step_duration_seconds=context.step_duration_seconds,
                max_parallelism=context.max_parallelism,
                promised_reviews=context.promised_reviews,
                projected_interactive_draw_by_pool=context.projected_interactive_draw_by_pool,
                burn_rate_per_hour_by_pool=context.burn_rate_per_hour_by_pool,
                parent_share_id=resolved_share_id,
                wait_for_protected_allocation=context.wait_for_protected_allocation,
            )
            if context is not None
            else ForecastContext(
                task_priority=resolved_priority,
                parent_share_id=resolved_share_id,
            )
        )

        used_denied_keys, existing_hold = self._probe_idempotency_history(idempotency_key)
        total_budget = 1 + self._max_recompute_attempts
        refusals: list[str] = []
        last_reserve_resp: ReserveResponse | None = None
        last_reserve_retry_at: str | None = None
        last_decision: RouteDecisionV1 | None = None
        last_pressures: dict[str, PoolPressure] = {}
        last_now: datetime.datetime | None = None

        for cycle_idx in range(total_budget):
            snapshot = self._client.get_snapshot()
            now = self._clock.now() if self._clock is not None else parse_utc(snapshot.generated_at)

            active_match = _find_matching_active_hold(
                snapshot,
                project_id=task.project_id,
                run_id=resolved_run_id,
                work_unit_id=task.work_unit_id,
                attempt=attempt,
            )
            if existing_hold is not None or active_match is not None:
                hold = active_match or existing_hold
                assert hold is not None
                candidate = next((c for c in snapshot.candidates if c.candidate_id == hold.candidate_id), None)
                compatible = (
                    active_match is not None and (existing_hold is None or existing_hold.hold_id == hold.hold_id)
                    and hold.role == task.role and hold.state in {"reserved", "started"}
                    and parse_utc(hold.lease_expires_at) > now
                    and candidate is not None and candidate.pool_id == hold.pool_id
                    and policy.strict_pin in (None, candidate.candidate_id)
                    and candidate.candidate_id in EligibilityGateEngine(priors=priors).evaluate(
                        task, policy, snapshot, now=now
                    ).passing_candidate_ids
                )
                outcome = "selected" if compatible else "decline"
                reason = f"existing_hold_reused:{hold.hold_id}" if compatible else "incompatible_existing_hold"
                decision = RouteDecisionV1(
                    decision_id=f"reuse:{hold.hold_id}", outcome=outcome, policy_revision=policy.policy_revision,
                    evidence_revision="existing_hold", snapshot_revision=snapshot.revision,
                    selected_candidate_id=hold.candidate_id if compatible else None,
                    selected_identity=candidate.identity if compatible and candidate else None,
                    selected_pool_id=hold.pool_id if compatible else None,
                    predicted_quality_range=None, predicted_elapsed_ms=None, predicted_tokens=None,
                    predicted_pool_draw=None, alternatives=(), escalation_conditions=(),
                    tie_break="existing_hold", reason=reason, earliest_retry_at=None, expires_at=hold.lease_expires_at,
                )
                return DispatchPlan(
                    dispatched=compatible, outcome=outcome, decision=decision,
                    reservation=ReserveResponse(
                        granted=True, current_revision=snapshot.revision, hold=hold,
                    ) if compatible else None,
                    hold=hold if compatible else None, reason=reason, earliest_retry_at=None,
                    attempts=cycle_idx + 1, refusal_history=tuple(refusals),
                )
            pressures = self._selector.forecast(
                task,
                snapshot,
                context=effective_ctx,
                policy=policy,
                clock=self._clock,
                priors=priors,
            )
            decision = self._selector.select(
                task,
                policy,
                snapshot,
                context=effective_ctx,
                clock=self._clock,
                priors=priors,
            )
            last_decision = decision
            last_pressures = pressures
            last_now = now

            if (
                decision.outcome != "selected"
                or decision.selected_candidate_id is None
                or decision.selected_identity is None
                or decision.selected_pool_id is None
            ):
                earliest_retry = _pick_earliest_retry(
                    decision.earliest_retry_at,
                    last_reserve_retry_at,
                    now=now,
                )
                return DispatchPlan(
                    dispatched=False,
                    outcome=decision.outcome,
                    decision=decision,
                    reservation=last_reserve_resp,
                    hold=None,
                    reason=decision.reason,
                    earliest_retry_at=earliest_retry,
                    attempts=cycle_idx + 1,
                    refusal_history=tuple(refusals),
                    pressures=pressures,
                )

            req_key = _next_unused_key(idempotency_key, used_denied_keys)
            request = _build_reserve_request(
                idempotency_key=req_key,
                task=task,
                policy=policy,
                snapshot=snapshot,
                decision=decision,
                run_id=resolved_run_id,
                attempt=attempt,
                priority=resolved_priority,
                estimated_windows=estimated_windows,
                max_incremental_fee_micros=max_incremental_fee_micros,
                currency=currency,
                parent_hold_id=parent_hold_id,
                parent_share_id=resolved_share_id,
                lease_seconds=lease_seconds,
                now=now,
            )
            resp = self._client.reserve(request)
            last_reserve_resp = resp
            if resp.granted and resp.hold is not None:
                return DispatchPlan(
                    dispatched=True,
                    outcome="selected",
                    decision=decision,
                    reservation=resp,
                    hold=resp.hold,
                    reason=decision.reason,
                    earliest_retry_at=None,
                    attempts=cycle_idx + 1,
                    refusal_history=tuple(refusals),
                    pressures=pressures,
                )

            used_denied_keys.add(req_key)
            refusal_reason = resp.reason or "reservation_refused"
            refusals.append(refusal_reason)
            if resp.earliest_retry_at is not None:
                last_reserve_retry_at = _pick_earliest_retry(
                    last_reserve_retry_at,
                    resp.earliest_retry_at,
                    now=now,
                )

            if refusal_reason in _PERMANENT_REFUSAL_REASONS:
                return DispatchPlan(
                    dispatched=False,
                    outcome="decline",
                    decision=decision,
                    reservation=resp,
                    hold=None,
                    reason=f"reservation_refused:{refusal_reason}",
                    earliest_retry_at=last_reserve_retry_at,
                    attempts=cycle_idx + 1,
                    refusal_history=tuple(refusals),
                    pressures=pressures,
                )

        assert last_decision is not None
        assert last_now is not None
        final_retry = _pick_earliest_retry(last_decision.earliest_retry_at, last_reserve_retry_at, now=last_now)
        final_outcome = "decline"
        if (
            final_retry is not None
            and policy.wait_max_minutes > 0
            and parse_utc(final_retry) - last_now <= datetime.timedelta(minutes=policy.wait_max_minutes)
        ):
            final_outcome = "wait"

        last_reason = refusals[-1] if refusals else "reservation_refused"
        return DispatchPlan(
            dispatched=False,
            outcome=final_outcome,
            decision=last_decision,
            reservation=last_reserve_resp,
            hold=None,
            reason=f"reservation_refused:{last_reason}",
            earliest_retry_at=final_retry,
            attempts=total_budget,
            refusal_history=tuple(refusals),
            pressures=last_pressures,
        )

    def _probe_idempotency_history(self, base_key: str) -> tuple[set[str], HoldRecord | None]:
        denied_keys: set[str] = set()
        lookup_fn = getattr(self._client, "lookup_hold_by_key", None)
        if not callable(lookup_fn):
            return denied_keys, None

        probe_idx = 0
        while True:
            candidate_key = base_key if probe_idx == 0 else f"{base_key}:r{probe_idx}"
            lookup = lookup_fn(candidate_key)
            if not getattr(lookup, "found", False):
                break
            if getattr(lookup, "reserve_granted", None) is True:
                hold = getattr(lookup, "hold", None)
                if isinstance(hold, HoldRecord):
                    return denied_keys, hold
            denied_keys.add(candidate_key)
            probe_idx += 1
        return denied_keys, None


def _next_unused_key(base_key: str, used_keys: set[str]) -> str:
    if base_key not in used_keys:
        return base_key
    idx = 1
    while True:
        candidate = f"{base_key}:r{idx}"
        if candidate not in used_keys:
            return candidate
        idx += 1


def _find_matching_active_hold(
    snapshot: SnapshotV1,
    *,
    project_id: str,
    run_id: str,
    work_unit_id: str,
    attempt: int,
) -> HoldRecord | None:
    for hold in snapshot.active_holds:
        if (
            hold.state in {"reserved", "started", "uncertain"}
            and hold.project_id == project_id
            and hold.run_id == run_id
            and hold.work_unit_id == work_unit_id
            and hold.attempt == attempt
        ):
            return hold
    return None


def _pick_earliest_retry(
    first: str | None,
    second: str | None,
    *,
    now: datetime.datetime,
) -> str | None:
    candidates: list[datetime.datetime] = []
    for raw in (first, second):
        if raw is None:
            continue
        dt = parse_utc(raw)
        if dt > now:
            candidates.append(dt)
    if not candidates:
        return first or second
    earliest = min(candidates)
    for raw in (first, second):
        if raw is not None and parse_utc(raw) == earliest:
            return raw
    return first or second


def _build_reserve_request(
    *,
    idempotency_key: str,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    snapshot: SnapshotV1,
    decision: RouteDecisionV1,
    run_id: str,
    attempt: int,
    priority: int,
    estimated_windows: Mapping[str, float] | None,
    max_incremental_fee_micros: int | None,
    currency: str | None,
    parent_hold_id: str | None,
    parent_share_id: str | None,
    lease_seconds: int,
    now: datetime.datetime,
) -> ReserveRequest:
    assert decision.selected_candidate_id is not None
    assert decision.selected_identity is not None
    assert decision.selected_pool_id is not None

    selected_pool: PoolState | None = next(
        (p for p in snapshot.pools if p.pool_id == decision.selected_pool_id),
        None,
    )
    selected_candidate: CatalogCandidate | None = next(
        (c for c in snapshot.candidates if c.candidate_id == decision.selected_candidate_id),
        None,
    )

    if estimated_windows is not None:
        req_windows = {str(k): float(v) for k, v in estimated_windows.items()}
    elif selected_pool is not None:
        draw = float(decision.predicted_pool_draw if decision.predicted_pool_draw is not None else 1.0)
        req_windows = {}
        for window in selected_pool.windows:
            amount = draw
            if window.unit == "percent":
                name = window.window_id.lower()
                minutes = {"daily": 1440, "weekly": 10080, "seven_day": 10080}.get(name)
                duration = re.fullmatch(r"([1-9][0-9]*)([mhdw])", name)
                if duration:
                    minutes = int(duration[1]) * {"m": 1, "h": 60, "d": 1440, "w": 10080}[duration[2]]
                if minutes:
                    amount = draw * 300 / minutes
            elif window.unit == "requests":
                amount = 1.0
            elif window.unit == "tokens":
                amount = float(decision.predicted_tokens or 1)
            elif window.unit == "usd_micros":
                amount = float(max_incremental_fee_micros or 0)
            req_windows[window.window_id] = amount
    else:
        req_windows = {}

    if max_incremental_fee_micros is not None:
        req_fee: int | None = max_incremental_fee_micros
    elif (
        (selected_candidate is not None and selected_candidate.cost_tier == "paid_api")
        or (selected_pool is not None and selected_pool.kind == "api_budget")
    ):
        req_fee = None
    else:
        req_fee = 0

    req_parent_share_id: str | None = None
    if parent_share_id is not None:
        share = _find_share(snapshot, selected_pool, parent_share_id)
        if (
            share is not None
            and share.pool_id == decision.selected_pool_id
            and share.converted_hold_id is None
            and (share.expires_at is None or parse_utc(share.expires_at) > now)
            and (share.project_id is None or share.project_id == task.project_id)
            and (share.run_id is None or share.run_id == run_id)
            and role_matches_share(task.role, share.purpose)
        ):
            req_parent_share_id = share.share_id

    return ReserveRequest(
        idempotency_key=idempotency_key,
        project_id=task.project_id,
        run_id=run_id,
        work_unit_id=task.work_unit_id,
        role=task.role,
        attempt=attempt,
        execution_identity=decision.selected_identity,
        pool_id=decision.selected_pool_id,
        candidate_id=decision.selected_candidate_id,
        priority=priority,
        policy_revision=policy.policy_revision,
        snapshot_revision=snapshot.revision,
        estimated_windows=req_windows,
        max_incremental_fee_micros=req_fee,
        currency=currency,
        parent_hold_id=parent_hold_id,
        parent_share_id=req_parent_share_id,
        lease_seconds=lease_seconds,
    )


def _find_share(
    snapshot: SnapshotV1,
    pool: PoolState | None,
    share_id: str,
) -> ProtectedShare | None:
    for share in merge_protected_shares(snapshot, pool):
        if share.share_id == share_id:
            return share
    return None
