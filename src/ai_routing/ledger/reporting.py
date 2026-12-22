from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ai_routing._compat import lazy_exports
from ai_routing.contracts.v1 import TokenBreakdown, UsageReceipt
from ai_routing.ledger.receipts import reconcile_receipt_records

OVERHEAD_ATTRIBUTION_KINDS = frozenset({"run_overhead", "overhead", "shared_overhead"})
NON_DELIVERABLE_ATTRIBUTION_KINDS = frozenset({"probe", "shadow", "classification", "teaching"})
DEFAULT_ACCEPTED_OUTCOMES = frozenset({"accepted"})

__all__ = [
    "CohortKey",
    "CohortReport",
    "DEFAULT_ACCEPTED_OUTCOMES",
    "DistributionStats",
    "FundingCostTotals",
    "LatencySummary",
    "NON_DELIVERABLE_ATTRIBUTION_KINDS",
    "OVERHEAD_ATTRIBUTION_KINDS",
    "RunTokenReport",
    "TokenReportEngine",
    "TokenTotals",
    "WorkUnitBreakdown",
    "compute_distribution",
    "deduplicate_receipts",
    "format_micros",
    "normalize_token_total",
    "render_turkish_report",
]


def normalize_token_total(tokens: TokenBreakdown) -> tuple[int | None, bool]:
    total = tokens.computed_total()
    return total, (tokens.partial_coverage or total is None)


def deduplicate_receipts(receipts: Sequence[UsageReceipt]) -> tuple[tuple[UsageReceipt, ...], int]:
    return reconcile_receipt_records(receipts)


def _linear_percentile(sorted_values: Sequence[float], percentile: int | float) -> float:
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    rank = (Fraction(str(percentile)) / Fraction(100)) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_values[lo])
    weight = rank - lo
    lo_val = Fraction(str(sorted_values[lo]))
    hi_val = Fraction(str(sorted_values[hi]))
    return float(lo_val + weight * (hi_val - lo_val))


@dataclass(frozen=True)
class DistributionStats:
    sample_count: int
    known_count: int
    unknown_count: int
    coverage_ratio: float
    mean: float | None
    median: float | None
    p90: float | None
    p95: float | None
    min_sample_size: int
    insufficient_data: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "known_count": self.known_count,
            "unknown_count": self.unknown_count,
            "coverage_ratio": self.coverage_ratio,
            "mean": self.mean,
            "median": self.median,
            "p90": self.p90,
            "p95": self.p95,
            "min_sample_size": self.min_sample_size,
            "insufficient_data": self.insufficient_data,
        }


def compute_distribution(
    values: Sequence[int | float | None],
    *,
    min_sample_size: int = 5,
) -> DistributionStats:
    sample_count = len(values)
    known = sorted(float(v) for v in values if v is not None)
    known_count = len(known)
    unknown_count = sample_count - known_count
    coverage_ratio = (known_count / sample_count) if sample_count > 0 else 0.0
    if known_count == 0:
        return DistributionStats(
            sample_count=sample_count,
            known_count=0,
            unknown_count=unknown_count,
            coverage_ratio=coverage_ratio,
            mean=None,
            median=None,
            p90=None,
            p95=None,
            min_sample_size=min_sample_size,
            insufficient_data=True,
        )
    return DistributionStats(
        sample_count=sample_count,
        known_count=known_count,
        unknown_count=unknown_count,
        coverage_ratio=coverage_ratio,
        mean=sum(known) / known_count,
        median=_linear_percentile(known, 50.0),
        p90=_linear_percentile(known, 90.0),
        p95=_linear_percentile(known, 95.0),
        min_sample_size=min_sample_size,
        insufficient_data=known_count < min_sample_size,
    )


@dataclass(frozen=True)
class TokenTotals:
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None
    reported_total: int | None
    total_tokens: int | None
    receipt_count: int
    known_total_count: int
    unknown_total_count: int
    coverage_ratio: float
    is_estimate: bool
    partial_coverage: bool
    unknown_field_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "reported_total": self.reported_total,
            "total_tokens": self.total_tokens,
            "receipt_count": self.receipt_count,
            "known_total_count": self.known_total_count,
            "unknown_total_count": self.unknown_total_count,
            "coverage_ratio": self.coverage_ratio,
            "is_estimate": self.is_estimate,
            "partial_coverage": self.partial_coverage,
            "unknown_field_counts": dict(sorted(self.unknown_field_counts.items())),
        }


@dataclass(frozen=True)
class LatencySummary:
    active_ms: int | None
    end_to_end_ms: int | None
    queue_ms: int | None
    first_response_ms: int | None
    mean_first_response_ms: float | None
    receipt_count: int
    known_active_count: int
    known_end_to_end_count: int
    known_queue_count: int
    known_first_response_count: int
    partial_coverage: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_ms": self.active_ms,
            "end_to_end_ms": self.end_to_end_ms,
            "queue_ms": self.queue_ms,
            "first_response_ms": self.first_response_ms,
            "mean_first_response_ms": self.mean_first_response_ms,
            "receipt_count": self.receipt_count,
            "known_active_count": self.known_active_count,
            "known_end_to_end_count": self.known_end_to_end_count,
            "known_queue_count": self.known_queue_count,
            "known_first_response_count": self.known_first_response_count,
            "partial_coverage": self.partial_coverage,
        }


@dataclass(frozen=True)
class FundingCostTotals:
    by_funding_class: dict[str, dict[str, int]]
    unknown_amount_counts: dict[str, int]
    hypothetical_api_equivalent_by_currency: dict[str, int]
    unknown_api_equivalent_count: int
    tariff_revisions: tuple[str, ...]

    def _amount_for(self, funding_class: str, currency: str) -> int:
        return self.by_funding_class.get(funding_class, {}).get(currency, 0)

    def cash_spend_micros(self, currency: str = "USD") -> int:
        return self._amount_for("cash_spend", currency)

    def subscription_micros(self, currency: str = "USD") -> int:
        return self._amount_for("subscription", currency)

    def included_credits_micros(self, currency: str = "USD") -> int:
        return self._amount_for("included_credits", currency)

    def free_allowance_micros(self, currency: str = "USD") -> int:
        return self._amount_for("free_allowance", currency)

    def hypothetical_api_equivalent_micros(self, currency: str = "USD") -> int:
        return self.hypothetical_api_equivalent_by_currency.get(currency, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "by_funding_class": {
                fc: dict(sorted(currencies.items()))
                for fc, currencies in sorted(self.by_funding_class.items())
            },
            "unknown_amount_counts": dict(sorted(self.unknown_amount_counts.items())),
            "hypothetical_api_equivalent_by_currency": dict(
                sorted(self.hypothetical_api_equivalent_by_currency.items())
            ),
            "unknown_api_equivalent_count": self.unknown_api_equivalent_count,
            "tariff_revisions": list(self.tariff_revisions),
        }


@dataclass(frozen=True)
class CohortKey:
    task_class: str
    model_family: str
    resolved_release: str
    harness: str
    effort: str
    role: str
    scoring_basis: str = "default"

    def label(self) -> str:
        base = (
            f"{self.task_class} | {self.model_family} ({self.resolved_release}) | "
            f"{self.harness} | {self.effort} | {self.role}"
        )
        if self.scoring_basis != "default":
            return f"{base} | {self.scoring_basis}"
        return base

    def sort_key(self) -> tuple[str, ...]:
        return (
            self.task_class,
            self.model_family,
            self.resolved_release,
            self.harness,
            self.effort,
            self.role,
            self.scoring_basis,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "task_class": self.task_class,
            "model_family": self.model_family,
            "resolved_release": self.resolved_release,
            "harness": self.harness,
            "effort": self.effort,
            "role": self.role,
            "scoring_basis": self.scoring_basis,
        }


@dataclass(frozen=True)
class CohortReport:
    cohort: CohortKey
    tokens: DistributionStats
    active_latency_ms: DistributionStats
    end_to_end_latency_ms: DistributionStats
    first_response_latency_ms: DistributionStats
    queue_latency_ms: DistributionStats
    token_totals: TokenTotals
    cost: FundingCostTotals
    accepted_count: int
    sample_count: int
    insufficient_data: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort": self.cohort.to_dict(),
            "tokens": self.tokens.to_dict(),
            "active_latency_ms": self.active_latency_ms.to_dict(),
            "end_to_end_latency_ms": self.end_to_end_latency_ms.to_dict(),
            "first_response_latency_ms": self.first_response_latency_ms.to_dict(),
            "queue_latency_ms": self.queue_latency_ms.to_dict(),
            "token_totals": self.token_totals.to_dict(),
            "cost": self.cost.to_dict(),
            "accepted_count": self.accepted_count,
            "sample_count": self.sample_count,
            "insufficient_data": self.insufficient_data,
        }


@dataclass(frozen=True)
class WorkUnitBreakdown:
    work_unit_id: str
    accepted: bool
    outcomes: tuple[str, ...]
    receipt_count: int
    tokens: TokenTotals
    tokens_by_attribution_kind: dict[str, TokenTotals]
    receipt_counts_by_attribution_kind: dict[str, int]
    latency: LatencySummary
    cost: FundingCostTotals
    receipt_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "work_unit_id": self.work_unit_id,
            "accepted": self.accepted,
            "outcomes": list(self.outcomes),
            "receipt_count": self.receipt_count,
            "tokens": self.tokens.to_dict(),
            "tokens_by_attribution_kind": {
                k: v.to_dict() for k, v in sorted(self.tokens_by_attribution_kind.items())
            },
            "receipt_counts_by_attribution_kind": dict(
                sorted(self.receipt_counts_by_attribution_kind.items())
            ),
            "latency": self.latency.to_dict(),
            "cost": self.cost.to_dict(),
            "receipt_ids": list(self.receipt_ids),
        }


@dataclass(frozen=True)
class RunTokenReport:
    run_id: str
    project_ids: tuple[str, ...]
    total_receipt_count: int
    deduplicated_receipt_count: int
    duplicate_receipt_count: int
    work_units: tuple[WorkUnitBreakdown, ...]
    direct_tokens: TokenTotals
    run_overhead_tokens: TokenTotals
    total_tokens: TokenTotals
    direct_latency: LatencySummary
    run_overhead_latency: LatencySummary
    total_latency: LatencySummary
    direct_cost: FundingCostTotals
    run_overhead_cost: FundingCostTotals
    total_cost: FundingCostTotals
    work_unit_count: int
    accepted_ticket_count: int
    unaccepted_ticket_count: int
    total_run_tokens_per_accepted_ticket: float | None
    direct_tokens_per_accepted_ticket: float | None
    cohorts: tuple[CohortReport, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "project_ids": list(self.project_ids),
            "total_receipt_count": self.total_receipt_count,
            "deduplicated_receipt_count": self.deduplicated_receipt_count,
            "duplicate_receipt_count": self.duplicate_receipt_count,
            "work_units": [wu.to_dict() for wu in self.work_units],
            "direct_tokens": self.direct_tokens.to_dict(),
            "run_overhead_tokens": self.run_overhead_tokens.to_dict(),
            "total_tokens": self.total_tokens.to_dict(),
            "direct_latency": self.direct_latency.to_dict(),
            "run_overhead_latency": self.run_overhead_latency.to_dict(),
            "total_latency": self.total_latency.to_dict(),
            "direct_cost": self.direct_cost.to_dict(),
            "run_overhead_cost": self.run_overhead_cost.to_dict(),
            "total_cost": self.total_cost.to_dict(),
            "work_unit_count": self.work_unit_count,
            "accepted_ticket_count": self.accepted_ticket_count,
            "unaccepted_ticket_count": self.unaccepted_ticket_count,
            "total_run_tokens_per_accepted_ticket": self.total_run_tokens_per_accepted_ticket,
            "direct_tokens_per_accepted_ticket": self.direct_tokens_per_accepted_ticket,
            "cohorts": [c.to_dict() for c in self.cohorts],
        }


def _sum_optional_ints(values: Sequence[int | None]) -> tuple[int | None, int]:
    acc = 0
    known = 0
    unknown = 0
    for val in values:
        if val is None:
            unknown += 1
        else:
            acc += val
            known += 1
    return (acc if known > 0 else None), unknown


def _origin_work_unit_id(receipt: UsageReceipt) -> str:
    if receipt.parent_work_unit_id is not None and receipt.parent_work_unit_id.strip():
        return receipt.parent_work_unit_id
    return receipt.work_unit_id


def _is_run_overhead(receipt: UsageReceipt) -> bool:
    return receipt.attribution_kind.strip().lower() in OVERHEAD_ATTRIBUTION_KINDS


class UsageAggregator:
    def __init__(
        self,
        *,
        min_sample_size: int = 5,
        accepted_outcomes: Collection[str] = DEFAULT_ACCEPTED_OUTCOMES,
    ) -> None:
        if min_sample_size < 1:
            raise ValueError("min_sample_size must be at least 1")
        self._min_sample_size = min_sample_size
        self._accepted_outcomes = frozenset(o.strip().lower() for o in accepted_outcomes)

    @property
    def min_sample_size(self) -> int:
        return self._min_sample_size

    def aggregate_tokens(self, receipts: Sequence[UsageReceipt]) -> TokenTotals:
        count = len(receipts)
        input_sum, input_unknown = _sum_optional_ints([r.tokens.input_tokens for r in receipts])
        output_sum, output_unknown = _sum_optional_ints([r.tokens.output_tokens for r in receipts])
        cache_read_sum, cache_read_unknown = _sum_optional_ints(
            [r.tokens.cache_read_tokens for r in receipts]
        )
        cache_write_sum, cache_write_unknown = _sum_optional_ints(
            [r.tokens.cache_write_tokens for r in receipts]
        )
        reasoning_sum, reasoning_unknown = _sum_optional_ints(
            [r.tokens.reasoning_tokens for r in receipts]
        )
        reported_sum, reported_unknown = _sum_optional_ints(
            [r.tokens.reported_total for r in receipts]
        )

        normalized_totals: list[int | None] = []
        any_estimate = False
        any_partial = False
        for receipt in receipts:
            eff_total, is_partial = normalize_token_total(receipt.tokens)
            normalized_totals.append(eff_total)
            if receipt.tokens.is_estimate:
                any_estimate = True
            if is_partial:
                any_partial = True

        total_sum, total_unknown = _sum_optional_ints(normalized_totals)
        known_total_count = count - total_unknown
        coverage_ratio = (known_total_count / count) if count > 0 else 0.0

        return TokenTotals(
            input_tokens=input_sum,
            output_tokens=output_sum,
            cache_read_tokens=cache_read_sum,
            cache_write_tokens=cache_write_sum,
            reasoning_tokens=reasoning_sum,
            reported_total=reported_sum,
            total_tokens=total_sum,
            receipt_count=count,
            known_total_count=known_total_count,
            unknown_total_count=total_unknown,
            coverage_ratio=coverage_ratio,
            is_estimate=any_estimate,
            partial_coverage=any_partial or total_unknown > 0,
            unknown_field_counts={
                "input_tokens": input_unknown,
                "output_tokens": output_unknown,
                "cache_read_tokens": cache_read_unknown,
                "cache_write_tokens": cache_write_unknown,
                "reasoning_tokens": reasoning_unknown,
                "reported_total": reported_unknown,
                "total_tokens": total_unknown,
            },
        )

    def aggregate_latency(self, receipts: Sequence[UsageReceipt]) -> LatencySummary:
        count = len(receipts)
        active_sum, active_unknown = _sum_optional_ints(
            [r.latency.execution_ms for r in receipts]
        )
        e2e_sum, e2e_unknown = _sum_optional_ints(
            [r.latency.end_to_end_ms for r in receipts]
        )
        queue_sum, queue_unknown = _sum_optional_ints(
            [r.latency.queue_ms for r in receipts]
        )
        first_sum, first_unknown = _sum_optional_ints(
            [r.latency.first_response_ms for r in receipts]
        )
        known_active = count - active_unknown
        known_e2e = count - e2e_unknown
        known_queue = count - queue_unknown
        known_first = count - first_unknown
        mean_first = (first_sum / known_first) if (first_sum is not None and known_first > 0) else None
        partial = count > 0 and (
            known_active < count
            or known_e2e < count
            or known_queue < count
            or known_first < count
        )
        return LatencySummary(
            active_ms=active_sum,
            end_to_end_ms=e2e_sum,
            queue_ms=queue_sum,
            first_response_ms=first_sum,
            mean_first_response_ms=mean_first,
            receipt_count=count,
            known_active_count=known_active,
            known_end_to_end_count=known_e2e,
            known_queue_count=known_queue,
            known_first_response_count=known_first,
            partial_coverage=partial,
        )

    def aggregate_cost(self, receipts: Sequence[UsageReceipt]) -> FundingCostTotals:
        by_class: dict[str, dict[str, int]] = {}
        unknown_amounts: dict[str, int] = {}
        api_equiv: dict[str, int] = {}
        unknown_api_equiv = 0
        tariffs: set[str] = set()

        for receipt in receipts:
            cost = receipt.cost
            currency = cost.currency or "UNKNOWN"
            if cost.tariff_revision is not None and cost.tariff_revision.strip():
                tariffs.add(cost.tariff_revision)
            if cost.amount_micros is None:
                unknown_amounts[cost.funding_class] = unknown_amounts.get(cost.funding_class, 0) + 1
            else:
                class_bucket = by_class.setdefault(cost.funding_class, {})
                class_bucket[currency] = class_bucket.get(currency, 0) + cost.amount_micros
            if cost.hypothetical_api_equivalent_micros is None:
                unknown_api_equiv += 1
            else:
                api_equiv[currency] = api_equiv.get(currency, 0) + cost.hypothetical_api_equivalent_micros

        return FundingCostTotals(
            by_funding_class=by_class,
            unknown_amount_counts=unknown_amounts,
            hypothetical_api_equivalent_by_currency=api_equiv,
            unknown_api_equivalent_count=unknown_api_equiv,
            tariff_revisions=tuple(sorted(tariffs)),
        )

def format_micros(amount_micros: int, currency: str) -> str:
    sign = "-" if amount_micros < 0 else ""
    abs_val = abs(amount_micros)
    whole = abs_val // 1_000_000
    frac = f"{abs_val % 1_000_000:06d}"
    trimmed = frac.rstrip("0")
    if len(trimmed) < 2:
        trimmed = frac[:2]
    return f"{sign}{whole}.{trimmed} {currency}"


if TYPE_CHECKING:
    from ai_routing.offline.reporting import (
        TokenReportEngine as TokenReportEngine,
        render_turkish_report as render_turkish_report,
    )

__getattr__ = lazy_exports(
    reporting=(
        "TokenReportEngine",
        "render_turkish_report",
    ),
)
