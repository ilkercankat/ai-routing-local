from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ai_routing.clock import parse_utc
from ai_routing.contracts.v1 import CostBreakdown, SnapshotV1
from ai_routing.router.bayesian import PosteriorEstimate, hierarchical_beta_posterior


@dataclass(frozen=True)
class ExpiringReplayDecision:
    allowed: bool
    pool_id: str | None
    surplus_percent: float
    hours_until_reset: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "pool_id": self.pool_id,
            "surplus_percent": self.surplus_percent,
            "hours_until_reset": self.hours_until_reset,
            "reason": self.reason,
        }


def _pool_protected_amount(snapshot: SnapshotV1, pool_id: str) -> float:
    seen: set[str] = set()
    total = 0.0
    for share in snapshot.protected_shares:
        if share.pool_id == pool_id and share.unit == "percent" and share.converted_hold_id is None and share.share_id not in seen:
            seen.add(share.share_id)
            total += max(0.0, float(share.amount))
    for pool in snapshot.pools:
        if pool.pool_id != pool_id:
            continue
        for share in pool.protected_shares:
            if share.unit == "percent" and share.converted_hold_id is None and share.share_id not in seen:
                seen.add(share.share_id)
                total += max(0.0, float(share.amount))
    return total


def evaluate_expiring_replay_window(
    snapshot: SnapshotV1,
    *,
    now: datetime.datetime,
    system_idle: bool,
    max_hours_to_reset: float = 2.0,
    min_surplus_percent: float = 10.0,
) -> tuple[ExpiringReplayDecision, ...]:
    enabled_pools = {c.pool_id for c in snapshot.candidates if c.enabled}
    pools = sorted((p for p in snapshot.pools if p.pool_id in enabled_pools), key=lambda p: p.pool_id)
    if not system_idle or snapshot.active_holds or any(p.active_concurrency for p in snapshot.pools):
        return tuple(
            ExpiringReplayDecision(
                allowed=False,
                pool_id=pool.pool_id,
                surplus_percent=0.0,
                hours_until_reset=None,
                reason="system_not_idle: paired replay runs only when no active workload is running",
            )
            for pool in pools
        )

    decisions: list[ExpiringReplayDecision] = []
    for pool in pools:
        protected = _pool_protected_amount(snapshot, pool.pool_id)
        reserved_floor = protected + max(0.0, float(pool.safety_margin))

        best_candidate: tuple[float, float] | None = None
        has_fresh_window = False
        for win in pool.windows:
            if win.freshness != "fresh" or win.unit != "percent":
                continue
            try:
                age = (now - parse_utc(win.observed_at)).total_seconds()
            except ValueError:
                continue
            if win.validity_seconds <= 0 or not 0 <= age <= win.validity_seconds:
                continue
            has_fresh_window = True
            if win.resets_at is None:
                continue
            try:
                reset_dt = parse_utc(win.resets_at)
            except ValueError:
                continue
            hours_left = (reset_dt - now).total_seconds() / 3600.0
            if hours_left <= 0.0 or hours_left > max_hours_to_reset:
                continue
            if win.remaining is not None:
                rem = float(win.remaining)
            elif win.limit is not None and win.used is not None:
                rem = max(0.0, float(win.limit) - float(win.used))
            else:
                continue
            surplus = max(0.0, rem - reserved_floor)
            if best_candidate is None or hours_left < best_candidate[0]:
                best_candidate = (hours_left, surplus)

        if not has_fresh_window:
            decisions.append(
                ExpiringReplayDecision(
                    allowed=False,
                    pool_id=pool.pool_id,
                    surplus_percent=0.0,
                    hours_until_reset=None,
                    reason="no_fresh_window_reading",
                )
            )
            continue

        if best_candidate is None:
            decisions.append(
                ExpiringReplayDecision(
                    allowed=False,
                    pool_id=pool.pool_id,
                    surplus_percent=0.0,
                    hours_until_reset=None,
                    reason=f"no_window_resetting_within_{max_hours_to_reset:g}h",
                )
            )
            continue

        hours_left, surplus = best_candidate
        if surplus <= 0 or surplus < min_surplus_percent:
            decisions.append(
                ExpiringReplayDecision(
                    allowed=False,
                    pool_id=pool.pool_id,
                    surplus_percent=round(surplus, 4),
                    hours_until_reset=round(hours_left, 4),
                    reason=f"insufficient_expiring_surplus:{surplus:.2f}<{min_surplus_percent:.2f}",
                )
            )
        else:
            decisions.append(
                ExpiringReplayDecision(
                    allowed=True,
                    pool_id=pool.pool_id,
                    surplus_percent=round(surplus, 4),
                    hours_until_reset=round(hours_left, 4),
                    reason=f"expiring_surplus_ready:{surplus:.2f}pct_resets_in_{hours_left:.2f}h",
                )
            )

    return tuple(decisions)


@dataclass(frozen=True)
class PairedReplaySample:
    ticket_id: str
    risk: str
    incumbent_candidate_id: str
    challenger_candidate_id: str
    incumbent_accepted: bool
    challenger_accepted: bool
    incumbent_quota_draw: float
    challenger_quota_draw: float
    challenger_escaped_defect: bool = False
    challenger_weakened_test: bool = False
    incumbent_cost: CostBreakdown | None = None
    challenger_cost: CostBreakdown | None = None


@dataclass(frozen=True)
class PairedReplaySummary:
    sample_count: int
    both_pass: int
    challenger_only: int
    incumbent_only: int
    both_fail: int
    net_quota_savings: float
    disqualified: bool
    disqualification_reason: str | None
    posterior: PosteriorEstimate
    certified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "both_pass": self.both_pass,
            "challenger_only": self.challenger_only,
            "incumbent_only": self.incumbent_only,
            "both_fail": self.both_fail,
            "net_quota_savings": self.net_quota_savings,
            "disqualified": self.disqualified,
            "disqualification_reason": self.disqualification_reason,
            "posterior": self.posterior.to_dict(),
            "certified": self.certified,
        }


def _nonnegative_cost_savings(samples: Sequence[PairedReplaySample]) -> bool:
    if not any(item.incumbent_cost or item.challenger_cost for item in samples):
        return True
    savings: dict[tuple[str, str, str], int] = {}
    for item in samples:
        for cost, sign in ((item.incumbent_cost, 1), (item.challenger_cost, -1)):
            if cost is None or cost.amount_micros is None or not cost.currency or not cost.tariff_revision:
                return False
            key = (cost.funding_class, cost.currency, cost.tariff_revision)
            savings[key] = savings.get(key, 0) + sign * cost.amount_micros
    return all(value >= 0 for value in savings.values())


def summarize_paired_replay(
    samples: Sequence[PairedReplaySample],
    *,
    segment_prior_mean: float = 0.75,
    q_min: float = 0.75,
    confidence: float = 0.95,
    min_samples: int = 10,
) -> PairedReplaySummary:
    both_pass = 0
    challenger_only = 0
    incumbent_only = 0
    both_fail = 0
    net_savings = 0.0
    escaped_count = 0
    weakened_count = 0

    for item in samples:
        if item.incumbent_accepted and item.challenger_accepted:
            both_pass += 1
        elif item.challenger_accepted and not item.incumbent_accepted:
            challenger_only += 1
        elif item.incumbent_accepted and not item.challenger_accepted:
            incumbent_only += 1
        else:
            both_fail += 1
        net_savings += float(item.incumbent_quota_draw) - float(item.challenger_quota_draw)
        if item.challenger_escaped_defect:
            escaped_count += 1
        if item.challenger_weakened_test:
            weakened_count += 1

    challenger_successes = float(challenger_only)
    challenger_failures = float(incumbent_only)
    posterior = hierarchical_beta_posterior(
        segment_prior_mean=segment_prior_mean,
        candidate_successes=challenger_successes,
        candidate_failures=challenger_failures,
        q_min=q_min,
        confidence=confidence,
    )

    reasons: list[str] = []
    if escaped_count > 0:
        reasons.append(f"challenger_escaped_defect:{escaped_count}")
    if weakened_count > 0:
        reasons.append(f"challenger_weakened_test:{weakened_count}")
    disqualified = bool(reasons)
    disqualification_reason = "; ".join(reasons) if reasons else None
    certified = (
        not disqualified
        and challenger_only > incumbent_only
        and challenger_only + incumbent_only >= min_samples
        and net_savings >= 0
        and _nonnegative_cost_savings(samples)
        and posterior.p_above_floor >= confidence
    )
    return PairedReplaySummary(
        sample_count=len(samples),
        both_pass=both_pass,
        challenger_only=challenger_only,
        incumbent_only=incumbent_only,
        both_fail=both_fail,
        net_quota_savings=round(net_savings, 4),
        disqualified=disqualified,
        disqualification_reason=disqualification_reason,
        posterior=posterior,
        certified=certified,
    )
