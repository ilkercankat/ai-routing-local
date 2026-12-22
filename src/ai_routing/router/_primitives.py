from __future__ import annotations

import datetime
from collections.abc import Callable, Sequence
from typing import TypeVar

from ai_routing.clock import parse_utc
from ai_routing.contracts.v1 import (
    CatalogCandidate,
    HoldRecord,
    PoolState,
    ProjectPolicyV1,
    ProtectedShare,
    SnapshotV1,
    TaskDescriptionV1,
)

DEFAULT_NEAR_TIE_DELTA = 0.20
_EPSILON = 1e-12
_UNPREFERRED_RANK = 1_000_000
_ACTIVE_HOLD_STATES = frozenset({"reserved", "started", "uncertain"})

_T = TypeVar("_T")


def apply_near_tie_preferences(
    items: Sequence[_T],
    *,
    score_fn: Callable[[_T], float],
    preference_fn: Callable[[_T], int | None],
    key_fn: Callable[[_T], str],
    delta: float = DEFAULT_NEAR_TIE_DELTA,
) -> list[_T]:
    ordered = sorted(items, key=lambda item: (-score_fn(item), key_fn(item)))
    if len(ordered) < 2:
        return ordered
    best_score = score_fn(ordered[0])
    near_ties = [item for item in ordered if (best_score - score_fn(item)) <= delta + _EPSILON]
    if len(near_ties) < 2 or not any(preference_fn(item) is not None for item in near_ties):
        return ordered
    near_ties.sort(
        key=lambda item: (
            preference_fn(item) if preference_fn(item) is not None else _UNPREFERRED_RANK,
            -score_fn(item),
            key_fn(item),
        )
    )
    rest = [item for item in ordered if (best_score - score_fn(item)) > delta + _EPSILON]
    return near_ties + rest


def compute_switch_penalty(
    candidate: CatalogCandidate,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
) -> tuple[bool, float]:
    if task.independent_review_required or task.role.strip().lower() == "final_review":
        return False, 0.0
    weight = max(0.0, float(policy.switch_cost_weight))
    if task.prior_owner_candidate_id:
        if candidate.candidate_id == task.prior_owner_candidate_id:
            return True, 0.0
        if task.prior_owner_harness and candidate.identity.harness == task.prior_owner_harness:
            return False, round(weight * 0.5, 6)
        return False, round(weight, 6)
    if task.prior_owner_harness:
        if candidate.identity.harness == task.prior_owner_harness:
            return True, 0.0
        return False, round(weight * 0.8, 6)
    return False, 0.0


def role_matches_share(role: str, share_purpose: str) -> bool:
    norm_role = role.strip().lower()
    norm_purpose = share_purpose.strip().lower()
    if norm_purpose == "interactive":
        return norm_role == "interactive"
    if norm_purpose == "vekil":
        return norm_role == "vekil"
    if norm_purpose == "mandatory_review":
        return norm_role in {"mandatory_review", "review", "final_review"}
    if norm_purpose == "reserved":
        return norm_role == "reserved"
    return False


def entitlement_scope(
    pool: PoolState,
    snapshot: SnapshotV1,
) -> tuple[list[PoolState], set[str], list[HoldRecord]]:
    entitlement_pools = [p for p in snapshot.pools if p.entitlement_id == pool.entitlement_id]
    if not entitlement_pools:
        entitlement_pools = [pool]
    entitlement_pool_ids = {p.pool_id for p in entitlement_pools}
    entitlement_active_holds = [
        h
        for h in snapshot.active_holds
        if h.pool_id in entitlement_pool_ids and h.state in _ACTIVE_HOLD_STATES
    ]
    return entitlement_pools, entitlement_pool_ids, entitlement_active_holds


def merge_protected_shares(
    snapshot: SnapshotV1,
    pool: PoolState | None = None,
) -> tuple[ProtectedShare, ...]:
    shares: dict[str, ProtectedShare] = {}
    if pool is None:
        for ep in snapshot.pools:
            for share in ep.protected_shares:
                shares[share.share_id] = share
        for share in snapshot.protected_shares:
            shares[share.share_id] = share
    else:
        entitlement_pools, entitlement_pool_ids, _ = entitlement_scope(pool, snapshot)
        for ep in entitlement_pools:
            for share in ep.protected_shares:
                shares[share.share_id] = share
        for share in snapshot.protected_shares:
            if share.pool_id in entitlement_pool_ids:
                shares[share.share_id] = share
    return tuple(shares[share_id] for share_id in sorted(shares))


def check_context_issues(task: TaskDescriptionV1) -> tuple[str, ...]:
    issues: list[str] = []
    if task.metadata_contradictions:
        issues.append(f"contradictory metadata ({'; '.join(task.metadata_contradictions)})")
    if task.risk == "unknown" and task.complexity == "unknown" and task.uncertainty == "unknown":
        issues.append("missing critical context (risk, complexity, uncertainty are all unknown)")
    for field_name, value in (("role", task.role), ("domain", task.domain), ("task_class", task.task_class)):
        norm = value.strip().lower()
        if not norm or norm == "unknown":
            issues.append(f"missing critical field {field_name}")
    if task.risk == "low" and task.architecture_impact.strip().lower() in {"high", "critical"}:
        issues.append(
            f"contradictory metadata (risk=low contradicts architecture_impact={task.architecture_impact})"
        )
    if task.risk == "low" and task.blast_radius.strip().lower() in {"org", "global", "production"}:
        issues.append(f"contradictory metadata (risk=low contradicts blast_radius={task.blast_radius})")
    if task.offline_required:
        network_caps = sorted({"youtube_access"} & set(task.required_capabilities))
        if network_caps:
            issues.append(f"contradictory metadata (offline_required conflicts with {','.join(network_caps)})")
    return tuple(issues)


def earliest_lease_relief(
    holds: Sequence[HoldRecord],
    window_id: str,
    needed: float,
    *,
    now: datetime.datetime,
) -> datetime.datetime | None:
    if needed <= 0.0:
        return None
    expiring = sorted(
        (
            (parse_utc(h.lease_expires_at), float(h.estimated_windows.get(window_id, 0.0)))
            for h in holds
            if h.state == "reserved"
            and parse_utc(h.lease_expires_at) > now
            and h.estimated_windows.get(window_id, 0.0) > 0.0
        ),
        key=lambda item: item[0],
    )
    freed = 0.0
    for dt, amt in expiring:
        freed += amt
        if freed + _EPSILON >= needed:
            return dt
    return None


def assess_pool_availability(
    *,
    pool: PoolState,
    snapshot: SnapshotV1,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    estimated_draw: float,
    now: datetime.datetime,
    bound_share: ProtectedShare | None = None,
) -> tuple[float, list[str], datetime.datetime | None]:
    temp_reasons: list[str] = []
    retry_candidates: list[datetime.datetime] = []

    entitlement_pools, _, entitlement_active_holds = entitlement_scope(pool, snapshot)

    current_conc = sum(p.active_concurrency for p in entitlement_pools) + len(entitlement_active_holds)
    conc_limit = min((p.concurrency_limit for p in entitlement_pools), default=pool.concurrency_limit)
    if current_conc + 1 > conc_limit:
        temp_reasons.append("pool_concurrency_exhausted")
        for hold in entitlement_active_holds:
            if hold.state == "reserved":
                retry_candidates.append(parse_utc(hold.lease_expires_at))

    shares = merge_protected_shares(snapshot, pool)
    min_ratio = 1.0
    if not pool.windows:
        temp_reasons.append("pool_no_windows")
        return 0.0, temp_reasons, None

    for window in pool.windows:
        reset_dt = parse_utc(window.resets_at) if window.resets_at is not None else None
        if window.freshness in {"missing", "expired"} or (reset_dt is not None and reset_dt <= now):
            temp_reasons.append(
                f"window_{window.window_id}_expired"
                if reset_dt is not None and reset_dt <= now
                else f"window_{window.window_id}_{window.freshness}"
            )
            if reset_dt is not None and reset_dt > now:
                retry_candidates.append(reset_dt)
            min_ratio = 0.0
            continue
        observed_dt = parse_utc(window.observed_at)
        if window.freshness == "stale" or now > observed_dt + datetime.timedelta(seconds=window.validity_seconds):
            temp_reasons.append(f"window_{window.window_id}_stale")
            if reset_dt is not None and reset_dt > now:
                retry_candidates.append(reset_dt)
            min_ratio = 0.0
            continue
        if window.remaining is None:
            temp_reasons.append(f"window_{window.window_id}_unknown_remaining")
            if reset_dt is not None and reset_dt > now:
                retry_candidates.append(reset_dt)
            min_ratio = 0.0
            continue

        usable = window.remaining - pool.safety_margin
        for hold in entitlement_active_holds:
            usable -= hold.estimated_windows.get(window.window_id, 0.0)
        for share in shares:
            if share.unit != window.unit or share.converted_hold_id is not None:
                continue
            if share.expires_at is not None and parse_utc(share.expires_at) <= now:
                continue
            if bound_share is not None and share.share_id == bound_share.share_id:
                continue
            policy_allows_share = (not policy.protected_share_ids) or (share.share_id in policy.protected_share_ids)
            task_can_use_share = (
                policy_allows_share
                and role_matches_share(task.role, share.purpose)
                and (share.project_id is None or share.project_id == task.project_id)
            )
            if not task_can_use_share:
                usable -= share.amount
        for ep in entitlement_pools:
            for alloc in ep.offline_allocations:
                if alloc.unit == window.unit and parse_utc(alloc.expires_at) > now:
                    usable -= max(0.0, alloc.amount - alloc.consumed)

        if usable < estimated_draw or usable <= 0.0:
            temp_reasons.append(f"pool_window_exhausted:{window.window_id}")
            if reset_dt is not None and reset_dt > now:
                retry_candidates.append(reset_dt)
            deficit = max(0.0, estimated_draw - usable)
            lease_relief = earliest_lease_relief(entitlement_active_holds, window.window_id, deficit, now=now)
            if lease_relief is not None:
                retry_candidates.append(lease_relief)
            min_ratio = 0.0
        else:
            denom = window.limit if (window.limit is not None and window.limit > 0.0) else 100.0
            ratio = max(0.0, min(1.0, usable / denom))
            min_ratio = min(min_ratio, ratio)

    future_retries = [dt for dt in retry_candidates if dt > now]
    earliest_retry = min(future_retries) if future_retries else None
    return min_ratio, temp_reasons, earliest_retry
