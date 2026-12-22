from __future__ import annotations

import datetime
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    CONTRACT_VERSION,
    FORBIDDEN_SENSITIVE_KEYS,
    ContractError,
    HoldRecord,
    PoolState,
    ProtectedShare,
    SensitiveDataError,
    SnapshotV1,
    UsageReceipt,
)
from ai_routing.ledger.litellm import (
    FundingClassLedgerSummary,
    reconcile_receipt_records,
    summarize_funding_classes,
)
from ai_routing.ledger.readings import (
    OutsideDeltaRecord,
    SubscriptionReadingsEngine,
    WindowCapacityState,
    evaluate_window_reading,
)
from ai_routing.ledger.reporting import (
    DistributionStats,
    LatencySummary,
    UsageAggregator,
    TokenTotals,
    compute_distribution,
    format_micros,
    normalize_token_total,
)
from ai_routing.ledger.store import LedgerStore

_FRESHNESS_RANK = {
    "fresh": 0,
    "stale": 1,
    "expired": 2,
    "missing": 3,
}
_CONFIDENCE_RANK = {
    "high": 0,
    "medium": 1,
    "low": 2,
    "unknown": 3,
}
_FRESHNESS_TR = {
    "fresh": "taze",
    "stale": "bayat",
    "expired": "süresi dolmuş",
    "missing": "eksik",
}

_EXTRA_FORBIDDEN_EXPORT_KEYS = frozenset({
    "file_path",
    "filepath",
    "local_path",
    "path",
    "cwd",
    "workdir",
    "working_dir",
    "repo_path",
    "media",
    "audio",
    "video",
    "image_bytes",
    "image_data",
    "raw_text",
    "content",
    "messages",
    "conversation",
    "diff",
    "patch",
    "code",
    "source_file",
    "auth_token",
    "private_key",
    "cookie",
    "authorization",
    "account_id",
})
EXPORT_FORBIDDEN_KEYS = FORBIDDEN_SENSITIVE_KEYS | _EXTRA_FORBIDDEN_EXPORT_KEYS

_CREDENTIAL_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._+/=-]{12,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|refresh[_-]?token)\s*[:=]\s*\S+"),
)
_PRIVATE_PATH_PATTERNS = (
    re.compile(r"(?i)\b[A-Z]:\\[^\s\"'<>|]+"),
    re.compile(r"(?i)\b[A-Z]:/[^\s\"'<>|]+"),
    re.compile(r"\\\\[^\\\s]+\\[^\\\s]+"),
    re.compile(r"(?:^|[\s'\"(])/(?:Users|home|root|var|etc|tmp|opt|mnt)/[^\s\"'<>|)]+"),
    re.compile(r"(?i)\bfile://[^\s\"'<>|]+"),
)
_MEDIA_PATTERNS = (
    re.compile(r"(?i)data:(?:image|audio|video|application)/[^;\s]+;base64,[A-Za-z0-9+/=]{8,}"),
    re.compile(r"(?i)\.(?:png|jpe?g|gif|webp|bmp|mp3|wav|ogg|flac|mp4|mkv|webm|mov|avi)\b"),
)
_SOURCE_PROMPT_TRANSCRIPT_PATTERNS = (
    re.compile(r"```"),
    re.compile(r"(?m)^\s*(?:def |class |import |from \S+ import |function |const |let |SELECT .+ FROM )"),
    re.compile(r"(?i)(?:^|\b)(?:user|assistant|system|speaker\s*\d*)\s*:\s*\S+"),
)


def _opaque_hash(raw: str) -> str:
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"opaque:{digest}"


def _contains_sensitive_text(value: str) -> str | None:
    if "\n" in value or "\r" in value:
        return "multiline_content"
    for pattern in _CREDENTIAL_PATTERNS:
        if pattern.search(value):
            return "credential"
    for pattern in _PRIVATE_PATH_PATTERNS:
        if pattern.search(value):
            return "private_path"
    for pattern in _MEDIA_PATTERNS:
        if pattern.search(value):
            return "media"
    for pattern in _SOURCE_PROMPT_TRANSCRIPT_PATTERNS:
        if pattern.search(value):
            return "source_prompt_or_transcript"
    return None


def _sanitize_scalar(value: str) -> tuple[str, int]:
    if _contains_sensitive_text(value) is not None:
        return _opaque_hash(value), 1
    return value, 0


def _sanitize_export_tree(obj: Any) -> tuple[Any, int]:
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        redacted = 0
        for key, value in obj.items():
            key_str = str(key)
            if key_str.strip().lower() in EXPORT_FORBIDDEN_KEYS:
                redacted += 1
                continue
            safe_key, key_red = _sanitize_scalar(key_str)
            safe_val, val_red = _sanitize_export_tree(value)
            cleaned[safe_key] = safe_val
            redacted += key_red + val_red
        return cleaned, redacted
    if isinstance(obj, list):
        items: list[Any] = []
        redacted = 0
        for item in obj:
            safe_item, item_red = _sanitize_export_tree(item)
            items.append(safe_item)
            redacted += item_red
        return items, redacted
    if isinstance(obj, tuple):
        items_t: list[Any] = []
        redacted = 0
        for item in obj:
            safe_item, item_red = _sanitize_export_tree(item)
            items_t.append(safe_item)
            redacted += item_red
        return items_t, redacted
    if isinstance(obj, str):
        return _sanitize_scalar(obj)
    return obj, 0


def assert_private_export_clean(payload: Any, path: str = "$") -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            if key_str.strip().lower() in EXPORT_FORBIDDEN_KEYS:
                raise SensitiveDataError(f"Forbidden export field {key_str!r} at {path}.{key_str}")
            key_issue = _contains_sensitive_text(key_str)
            if key_issue is not None:
                raise SensitiveDataError(f"Sensitive key ({key_issue}) at {path}.{key_str}")
            assert_private_export_clean(value, f"{path}.{key_str}")
        return
    if isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_private_export_clean(item, f"{path}[{idx}]")
        return
    if isinstance(payload, str):
        issue = _contains_sensitive_text(payload)
        if issue is not None:
            raise SensitiveDataError(f"Sensitive export value ({issue}) detected at {path}")


def _opt_str(data: Mapping[str, Any], key: str) -> str | None:
    raw = data.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ContractError(f"Expected string or null for {key!r}")
    stripped = raw.strip()
    return stripped if stripped else None


def _opt_int(data: Mapping[str, Any], key: str) -> int | None:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ContractError(f"Expected int or null for {key!r}")
    return int(raw)


def _opt_float(data: Mapping[str, Any], key: str) -> float | None:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ContractError(f"Expected number or null for {key!r}")
    return float(raw)


def _deduplicate_cross_client_receipts(
    receipts: Sequence[UsageReceipt],
) -> tuple[tuple[UsageReceipt, ...], int]:
    return reconcile_receipt_records(receipts)


@dataclass(frozen=True)
class UsageFilter:
    project_id: str | None = None
    run_id: str | None = None
    role: str | None = None
    task_class: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    resolved_release: str | None = None
    harness: str | None = None
    effort: str | None = None
    pool_id: str | None = None
    retention_days: int | None = None
    min_sample_size: int = 5

    def __post_init__(self) -> None:
        start_dt: datetime.datetime | None = None
        end_dt: datetime.datetime | None = None
        if self.period_start is not None:
            try:
                start_dt = parse_utc(self.period_start)
            except ValueError as exc:
                raise ContractError(f"Invalid period_start {self.period_start!r}") from exc
            object.__setattr__(self, "period_start", format_utc(start_dt))
        if self.period_end is not None:
            try:
                end_dt = parse_utc(self.period_end)
            except ValueError as exc:
                raise ContractError(f"Invalid period_end {self.period_end!r}") from exc
            object.__setattr__(self, "period_end", format_utc(end_dt))
        if start_dt is not None and end_dt is not None and start_dt > end_dt:
            raise ContractError("period_start must not be after period_end")
        if self.retention_days is not None and (isinstance(self.retention_days, bool) or self.retention_days <= 0):
            raise ContractError("retention_days must be a positive integer")
        if isinstance(self.min_sample_size, bool) or self.min_sample_size < 1:
            raise ContractError("min_sample_size must be at least 1")

    def matches_receipt(self, receipt: UsageReceipt) -> bool:
        if self.project_id is not None and receipt.project_id != self.project_id:
            return False
        if self.run_id is not None and receipt.run_id != self.run_id:
            return False
        if self.role is not None and receipt.role != self.role:
            return False
        if self.task_class is not None and receipt.task_class != self.task_class:
            return False
        if self.pool_id is not None and receipt.pool_id != self.pool_id:
            return False
        if self.resolved_release is not None:
            actual_rel = receipt.identity.resolved_release or "unknown"
            if actual_rel != self.resolved_release:
                return False
        if self.harness is not None and receipt.identity.harness != self.harness:
            return False
        if self.effort is not None and receipt.identity.effort != self.effort:
            return False
        obs_dt = parse_utc(receipt.observed_at)
        if self.period_start is not None and obs_dt < parse_utc(self.period_start):
            return False
        if self.period_end is not None and obs_dt > parse_utc(self.period_end):
            return False
        return True

    def matches_hold(self, hold: HoldRecord) -> bool:
        if self.project_id is not None and hold.project_id != self.project_id:
            return False
        if self.run_id is not None and hold.run_id != self.run_id:
            return False
        if self.role is not None and hold.role != self.role:
            return False
        if self.pool_id is not None and hold.pool_id != self.pool_id:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "run_id": self.run_id,
            "role": self.role,
            "task_class": self.task_class,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "resolved_release": self.resolved_release,
            "harness": self.harness,
            "effort": self.effort,
            "pool_id": self.pool_id,
            "retention_days": self.retention_days,
            "min_sample_size": self.min_sample_size,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UsageFilter:
        min_ss = _opt_int(data, "min_sample_size")
        return cls(
            project_id=_opt_str(data, "project_id"),
            run_id=_opt_str(data, "run_id"),
            role=_opt_str(data, "role"),
            task_class=_opt_str(data, "task_class"),
            period_start=_opt_str(data, "period_start"),
            period_end=_opt_str(data, "period_end"),
            resolved_release=_opt_str(data, "resolved_release"),
            harness=_opt_str(data, "harness"),
            effort=_opt_str(data, "effort"),
            pool_id=_opt_str(data, "pool_id"),
            retention_days=_opt_int(data, "retention_days"),
            min_sample_size=min_ss if min_ss is not None else 5,
        )


@dataclass(frozen=True)
class WindowObligationView:
    window_id: str
    unit: str
    reported_remaining: float | None
    effective_remaining: float | None
    limit: float | None
    used: float | None
    active_holds_reserved: float
    settled_since_reading: float
    protected_reserved: float
    offline_reserved: float
    safety_margin: float
    resets_at: str | None
    observed_at: str
    freshness: str
    confidence: str

    @classmethod
    def from_capacity_state(cls, state: WindowCapacityState) -> WindowObligationView:
        return cls(
            window_id=state.window_id,
            unit=state.unit,
            reported_remaining=state.reported_remaining,
            effective_remaining=state.effective_remaining,
            limit=state.limit,
            used=state.used,
            active_holds_reserved=state.active_holds_reserved,
            settled_since_reading=state.settled_since_reading,
            protected_reserved=state.protected_reserved,
            offline_reserved=state.offline_reserved,
            safety_margin=state.safety_margin,
            resets_at=state.resets_at,
            observed_at=state.observed_at,
            freshness=state.freshness,
            confidence=state.confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "unit": self.unit,
            "reported_remaining": self.reported_remaining,
            "effective_remaining": self.effective_remaining,
            "limit": self.limit,
            "used": self.used,
            "active_holds_reserved": self.active_holds_reserved,
            "settled_since_reading": self.settled_since_reading,
            "protected_reserved": self.protected_reserved,
            "offline_reserved": self.offline_reserved,
            "safety_margin": self.safety_margin,
            "resets_at": self.resets_at,
            "observed_at": self.observed_at,
            "freshness": self.freshness,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WindowObligationView:
        return cls(
            window_id=str(data["window_id"]),
            unit=str(data["unit"]),
            reported_remaining=_opt_float(data, "reported_remaining"),
            effective_remaining=_opt_float(data, "effective_remaining"),
            limit=_opt_float(data, "limit"),
            used=_opt_float(data, "used"),
            active_holds_reserved=float(data["active_holds_reserved"]),
            settled_since_reading=float(data["settled_since_reading"]),
            protected_reserved=float(data["protected_reserved"]),
            offline_reserved=float(data["offline_reserved"]),
            safety_margin=float(data["safety_margin"]),
            resets_at=_opt_str(data, "resets_at"),
            observed_at=str(data["observed_at"]),
            freshness=str(data["freshness"]),
            confidence=str(data["confidence"]),
        )


@dataclass(frozen=True)
class ProtectedShareView:
    share_id: str
    purpose: str
    project_id: str | None
    run_id: str | None
    amount: float
    unit: str
    converted: bool
    expires_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "share_id": self.share_id,
            "purpose": self.purpose,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "amount": self.amount,
            "unit": self.unit,
            "converted": self.converted,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtectedShareView:
        return cls(
            share_id=str(data["share_id"]),
            purpose=str(data["purpose"]),
            project_id=_opt_str(data, "project_id"),
            run_id=_opt_str(data, "run_id"),
            amount=float(data["amount"]),
            unit=str(data["unit"]),
            converted=bool(data["converted"]),
            expires_at=_opt_str(data, "expires_at"),
        )


@dataclass(frozen=True)
class PoolObligationView:
    pool_id: str
    entitlement_id: str
    provider: str
    kind: str
    authority: str
    windows: tuple[WindowObligationView, ...]
    overall_freshness: str
    overall_confidence: str
    stale: bool
    earliest_reset_at: str | None
    concurrency_limit: int
    active_concurrency: int
    active_hold_count: int
    reserved_hold_count: int
    started_hold_count: int
    uncertain_hold_count: int
    active_holds_by_window: dict[str, float]
    protected_shares: tuple[ProtectedShareView, ...]
    protected_total_by_unit: dict[str, float]
    outstanding_uncertain_bills_micros: dict[str, int]
    unknown_uncertain_bill_count: int
    unexplained_delta: float
    outside_delta_event_count: int
    outside_delta_by_window: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "entitlement_id": self.entitlement_id,
            "provider": self.provider,
            "kind": self.kind,
            "authority": self.authority,
            "windows": [w.to_dict() for w in self.windows],
            "overall_freshness": self.overall_freshness,
            "overall_confidence": self.overall_confidence,
            "stale": self.stale,
            "earliest_reset_at": self.earliest_reset_at,
            "concurrency_limit": self.concurrency_limit,
            "active_concurrency": self.active_concurrency,
            "active_hold_count": self.active_hold_count,
            "reserved_hold_count": self.reserved_hold_count,
            "started_hold_count": self.started_hold_count,
            "uncertain_hold_count": self.uncertain_hold_count,
            "active_holds_by_window": dict(sorted(self.active_holds_by_window.items())),
            "protected_shares": [s.to_dict() for s in self.protected_shares],
            "protected_total_by_unit": dict(sorted(self.protected_total_by_unit.items())),
            "outstanding_uncertain_bills_micros": dict(sorted(self.outstanding_uncertain_bills_micros.items())),
            "unknown_uncertain_bill_count": self.unknown_uncertain_bill_count,
            "unexplained_delta": self.unexplained_delta,
            "outside_delta_event_count": self.outside_delta_event_count,
            "outside_delta_by_window": dict(sorted(self.outside_delta_by_window.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PoolObligationView:
        return cls(
            pool_id=str(data["pool_id"]),
            entitlement_id=str(data["entitlement_id"]),
            provider=str(data["provider"]),
            kind=str(data["kind"]),
            authority=str(data["authority"]),
            windows=tuple(WindowObligationView.from_dict(w) for w in data.get("windows", ())),
            overall_freshness=str(data["overall_freshness"]),
            overall_confidence=str(data["overall_confidence"]),
            stale=bool(data["stale"]),
            earliest_reset_at=_opt_str(data, "earliest_reset_at"),
            concurrency_limit=int(data["concurrency_limit"]),
            active_concurrency=int(data["active_concurrency"]),
            active_hold_count=int(data["active_hold_count"]),
            reserved_hold_count=int(data["reserved_hold_count"]),
            started_hold_count=int(data["started_hold_count"]),
            uncertain_hold_count=int(data["uncertain_hold_count"]),
            active_holds_by_window={str(k): float(v) for k, v in data.get("active_holds_by_window", {}).items()},
            protected_shares=tuple(ProtectedShareView.from_dict(s) for s in data.get("protected_shares", ())),
            protected_total_by_unit={str(k): float(v) for k, v in data.get("protected_total_by_unit", {}).items()},
            outstanding_uncertain_bills_micros={
                str(k): int(v) for k, v in data.get("outstanding_uncertain_bills_micros", {}).items()
            },
            unknown_uncertain_bill_count=int(data["unknown_uncertain_bill_count"]),
            unexplained_delta=float(data["unexplained_delta"]),
            outside_delta_event_count=int(data["outside_delta_event_count"]),
            outside_delta_by_window={str(k): float(v) for k, v in data.get("outside_delta_by_window", {}).items()},
        )


@dataclass(frozen=True)
class MetricDistributionView:
    sample_count: int
    known_count: int
    unknown_count: int
    coverage_ratio: float
    missingness_rate: float
    mean: float | None
    median: float | None
    p90: float | None
    p95: float | None
    min_sample_size: int
    insufficient_data: bool

    @classmethod
    def from_distribution(cls, stats: DistributionStats) -> MetricDistributionView:
        missingness = (stats.unknown_count / stats.sample_count) if stats.sample_count > 0 else 0.0
        return cls(
            sample_count=stats.sample_count,
            known_count=stats.known_count,
            unknown_count=stats.unknown_count,
            coverage_ratio=stats.coverage_ratio,
            missingness_rate=missingness,
            mean=stats.mean,
            median=stats.median,
            p90=stats.p90,
            p95=stats.p95,
            min_sample_size=stats.min_sample_size,
            insufficient_data=stats.insufficient_data,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "known_count": self.known_count,
            "unknown_count": self.unknown_count,
            "coverage_ratio": self.coverage_ratio,
            "missingness_rate": self.missingness_rate,
            "mean": self.mean,
            "median": self.median,
            "p90": self.p90,
            "p95": self.p95,
            "min_sample_size": self.min_sample_size,
            "insufficient_data": self.insufficient_data,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetricDistributionView:
        return cls(
            sample_count=int(data["sample_count"]),
            known_count=int(data["known_count"]),
            unknown_count=int(data["unknown_count"]),
            coverage_ratio=float(data["coverage_ratio"]),
            missingness_rate=float(data["missingness_rate"]),
            mean=_opt_float(data, "mean"),
            median=_opt_float(data, "median"),
            p90=_opt_float(data, "p90"),
            p95=_opt_float(data, "p95"),
            min_sample_size=int(data["min_sample_size"]),
            insufficient_data=bool(data["insufficient_data"]),
        )


@dataclass(frozen=True)
class SeparatedCostView:
    real_cash_fees_micros: dict[str, int]
    subscription_usage_micros: dict[str, int]
    included_credits_micros: dict[str, int]
    free_allowance_micros: dict[str, int]
    hypothetical_api_estimates_micros: dict[str, int]
    unknown_amount_counts: dict[str, int]
    unknown_api_equivalent_count: int
    tariff_revisions: tuple[str, ...]
    receipt_counts_by_funding_class: dict[str, int] = field(default_factory=dict)
    buckets: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_funding_summary(
        cls,
        summary: FundingClassLedgerSummary,
        *,
        receipts: Sequence[UsageReceipt] = (),
    ) -> SeparatedCostView:
        real_cash: dict[str, int] = {}
        subscription: dict[str, int] = {}
        included_credits: dict[str, int] = {}
        free_allowance: dict[str, int] = {}
        hypothetical: dict[str, int] = {}
        unknown_amounts: dict[str, int] = {}
        unknown_hyp = 0
        tariffs: set[str] = set()
        for bucket in summary.buckets:
            cur = bucket.currency
            if bucket.cash_spend_micros:
                real_cash[cur] = real_cash.get(cur, 0) + bucket.cash_spend_micros
            if bucket.subscription_micros:
                subscription[cur] = subscription.get(cur, 0) + bucket.subscription_micros
            if bucket.included_credits_micros:
                included_credits[cur] = included_credits.get(cur, 0) + bucket.included_credits_micros
            if bucket.free_allowance_micros:
                free_allowance[cur] = free_allowance.get(cur, 0) + bucket.free_allowance_micros
            if bucket.hypothetical_api_equivalent_micros:
                hypothetical[cur] = hypothetical.get(cur, 0) + bucket.hypothetical_api_equivalent_micros
            for fc, cnt in bucket.unknown_amount_counts.items():
                unknown_amounts[fc] = unknown_amounts.get(fc, 0) + cnt
            unknown_hyp += bucket.unknown_api_equivalent_count
            if bucket.tariff_revision is not None and bucket.tariff_revision.strip():
                tariffs.add(bucket.tariff_revision)
        class_counts: dict[str, int] = {}
        if receipts:
            deduped, _ = _deduplicate_cross_client_receipts(receipts)
            for rec in deduped:
                fc = rec.cost.funding_class
                class_counts[fc] = class_counts.get(fc, 0) + 1
        return cls(
            real_cash_fees_micros=real_cash,
            subscription_usage_micros=subscription,
            included_credits_micros=included_credits,
            free_allowance_micros=free_allowance,
            hypothetical_api_estimates_micros=hypothetical,
            unknown_amount_counts=unknown_amounts,
            unknown_api_equivalent_count=unknown_hyp,
            tariff_revisions=tuple(sorted(tariffs)),
            receipt_counts_by_funding_class=class_counts,
            buckets=tuple(b.to_dict() for b in summary.buckets),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "real_cash_fees_micros": dict(sorted(self.real_cash_fees_micros.items())),
            "subscription_usage_micros": dict(sorted(self.subscription_usage_micros.items())),
            "included_credits_micros": dict(sorted(self.included_credits_micros.items())),
            "free_allowance_micros": dict(sorted(self.free_allowance_micros.items())),
            "hypothetical_api_estimates_micros": dict(sorted(self.hypothetical_api_estimates_micros.items())),
            "unknown_amount_counts": dict(sorted(self.unknown_amount_counts.items())),
            "unknown_api_equivalent_count": self.unknown_api_equivalent_count,
            "tariff_revisions": list(self.tariff_revisions),
            "receipt_counts_by_funding_class": dict(sorted(self.receipt_counts_by_funding_class.items())),
            "buckets": [dict(b) for b in self.buckets],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeparatedCostView:
        return cls(
            real_cash_fees_micros={str(k): int(v) for k, v in data.get("real_cash_fees_micros", {}).items()},
            subscription_usage_micros={str(k): int(v) for k, v in data.get("subscription_usage_micros", {}).items()},
            included_credits_micros={str(k): int(v) for k, v in data.get("included_credits_micros", {}).items()},
            free_allowance_micros={str(k): int(v) for k, v in data.get("free_allowance_micros", {}).items()},
            hypothetical_api_estimates_micros={
                str(k): int(v) for k, v in data.get("hypothetical_api_estimates_micros", {}).items()
            },
            unknown_amount_counts={str(k): int(v) for k, v in data.get("unknown_amount_counts", {}).items()},
            unknown_api_equivalent_count=int(data.get("unknown_api_equivalent_count", 0)),
            tariff_revisions=tuple(str(x) for x in data.get("tariff_revisions", ())),
            receipt_counts_by_funding_class={
                str(k): int(v) for k, v in data.get("receipt_counts_by_funding_class", {}).items()
            },
            buckets=tuple(dict(b) for b in data.get("buckets", ()) if isinstance(b, Mapping)),
        )


@dataclass(frozen=True)
class CohortComparisonView:
    task_class: str
    model_family: str
    resolved_release: str
    harness: str
    cli_version: str
    effort: str
    role: str
    policy_revision: str
    tariff_revision: str | None
    tariff_revisions: tuple[str, ...]
    scoring_basis: str
    sample_count: int
    accepted_count: int
    insufficient_data: bool
    tokens: MetricDistributionView
    execution_latency_ms: MetricDistributionView
    end_to_end_latency_ms: MetricDistributionView
    first_response_latency_ms: MetricDistributionView
    queue_latency_ms: MetricDistributionView
    total_tokens: int | None
    cost: SeparatedCostView

    def label(self) -> str:
        tariff_str = self.tariff_revision or (
            ",".join(self.tariff_revisions) if self.tariff_revisions else "unknown"
        )
        return (
            f"{self.task_class} | {self.model_family} ({self.resolved_release}) | "
            f"{self.harness}@{self.cli_version} | {self.effort} | {self.role} | "
            f"policy={self.policy_revision} | tariff={tariff_str}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_class": self.task_class,
            "model_family": self.model_family,
            "resolved_release": self.resolved_release,
            "harness": self.harness,
            "cli_version": self.cli_version,
            "effort": self.effort,
            "role": self.role,
            "policy_revision": self.policy_revision,
            "tariff_revision": self.tariff_revision,
            "tariff_revisions": list(self.tariff_revisions),
            "scoring_basis": self.scoring_basis,
            "sample_count": self.sample_count,
            "accepted_count": self.accepted_count,
            "insufficient_data": self.insufficient_data,
            "tokens": self.tokens.to_dict(),
            "execution_latency_ms": self.execution_latency_ms.to_dict(),
            "end_to_end_latency_ms": self.end_to_end_latency_ms.to_dict(),
            "first_response_latency_ms": self.first_response_latency_ms.to_dict(),
            "queue_latency_ms": self.queue_latency_ms.to_dict(),
            "total_tokens": self.total_tokens,
            "cost": self.cost.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CohortComparisonView:
        return cls(
            task_class=str(data["task_class"]),
            model_family=str(data["model_family"]),
            resolved_release=str(data["resolved_release"]),
            harness=str(data["harness"]),
            cli_version=str(data["cli_version"]),
            effort=str(data["effort"]),
            role=str(data["role"]),
            policy_revision=str(data["policy_revision"]),
            tariff_revision=_opt_str(data, "tariff_revision"),
            tariff_revisions=tuple(str(x) for x in data.get("tariff_revisions", ())),
            scoring_basis=str(data.get("scoring_basis", "default")),
            sample_count=int(data["sample_count"]),
            accepted_count=int(data["accepted_count"]),
            insufficient_data=bool(data["insufficient_data"]),
            tokens=MetricDistributionView.from_dict(data["tokens"]),
            execution_latency_ms=MetricDistributionView.from_dict(data["execution_latency_ms"]),
            end_to_end_latency_ms=MetricDistributionView.from_dict(data["end_to_end_latency_ms"]),
            first_response_latency_ms=MetricDistributionView.from_dict(data["first_response_latency_ms"]),
            queue_latency_ms=MetricDistributionView.from_dict(data["queue_latency_ms"]),
            total_tokens=_opt_int(data, "total_tokens"),
            cost=SeparatedCostView.from_dict(data["cost"]),
        )


@dataclass(frozen=True)
class GroupedUsageSummary:
    group_key: str
    receipt_count: int
    accepted_count: int
    total_tokens: int | None
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None
    cost: SeparatedCostView

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_key": self.group_key,
            "receipt_count": self.receipt_count,
            "accepted_count": self.accepted_count,
            "total_tokens": self.total_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost": self.cost.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroupedUsageSummary:
        return cls(
            group_key=str(data["group_key"]),
            receipt_count=int(data["receipt_count"]),
            accepted_count=int(data["accepted_count"]),
            total_tokens=_opt_int(data, "total_tokens"),
            input_tokens=_opt_int(data, "input_tokens"),
            output_tokens=_opt_int(data, "output_tokens"),
            cache_read_tokens=_opt_int(data, "cache_read_tokens"),
            cache_write_tokens=_opt_int(data, "cache_write_tokens"),
            reasoning_tokens=_opt_int(data, "reasoning_tokens"),
            cost=SeparatedCostView.from_dict(data["cost"]),
        )


def _token_totals_from_dict(data: Mapping[str, Any]) -> TokenTotals:
    return TokenTotals(
        input_tokens=_opt_int(data, "input_tokens"),
        output_tokens=_opt_int(data, "output_tokens"),
        cache_read_tokens=_opt_int(data, "cache_read_tokens"),
        cache_write_tokens=_opt_int(data, "cache_write_tokens"),
        reasoning_tokens=_opt_int(data, "reasoning_tokens"),
        reported_total=_opt_int(data, "reported_total"),
        total_tokens=_opt_int(data, "total_tokens"),
        receipt_count=int(data["receipt_count"]),
        known_total_count=int(data["known_total_count"]),
        unknown_total_count=int(data["unknown_total_count"]),
        coverage_ratio=float(data["coverage_ratio"]),
        is_estimate=bool(data["is_estimate"]),
        partial_coverage=bool(data["partial_coverage"]),
        unknown_field_counts={str(k): int(v) for k, v in data.get("unknown_field_counts", {}).items()},
    )


def _latency_summary_from_dict(data: Mapping[str, Any]) -> LatencySummary:
    return LatencySummary(
        active_ms=_opt_int(data, "active_ms"),
        end_to_end_ms=_opt_int(data, "end_to_end_ms"),
        queue_ms=_opt_int(data, "queue_ms"),
        first_response_ms=_opt_int(data, "first_response_ms"),
        mean_first_response_ms=_opt_float(data, "mean_first_response_ms"),
        receipt_count=int(data["receipt_count"]),
        known_active_count=int(data["known_active_count"]),
        known_end_to_end_count=int(data["known_end_to_end_count"]),
        known_queue_count=int(data["known_queue_count"]),
        known_first_response_count=int(data["known_first_response_count"]),
        partial_coverage=bool(data["partial_coverage"]),
    )


@dataclass(frozen=True)
class CrossProjectUsageView:
    generated_at: str
    snapshot_revision: int
    policy_revision: str
    filters: UsageFilter
    retention_days: int | None
    retention_cutoff: str | None
    retention_omitted_receipts: int
    raw_receipt_count: int
    deduplicated_receipt_count: int
    duplicate_receipt_count: int
    projects: tuple[str, ...]
    runs: tuple[str, ...]
    pools: tuple[PoolObligationView, ...]
    outstanding_uncertain_bills_micros: dict[str, int]
    unknown_uncertain_bill_count: int
    total_unexplained_delta: float
    tokens: TokenTotals
    latency: LatencySummary
    cost: SeparatedCostView
    by_project: tuple[GroupedUsageSummary, ...]
    cohorts: tuple[CohortComparisonView, ...]
    turkish_summary: str
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "snapshot_revision": self.snapshot_revision,
            "policy_revision": self.policy_revision,
            "filters": self.filters.to_dict(),
            "retention_days": self.retention_days,
            "retention_cutoff": self.retention_cutoff,
            "retention_omitted_receipts": self.retention_omitted_receipts,
            "raw_receipt_count": self.raw_receipt_count,
            "deduplicated_receipt_count": self.deduplicated_receipt_count,
            "duplicate_receipt_count": self.duplicate_receipt_count,
            "projects": list(self.projects),
            "runs": list(self.runs),
            "pools": [p.to_dict() for p in self.pools],
            "outstanding_uncertain_bills_micros": dict(sorted(self.outstanding_uncertain_bills_micros.items())),
            "unknown_uncertain_bill_count": self.unknown_uncertain_bill_count,
            "total_unexplained_delta": self.total_unexplained_delta,
            "tokens": self.tokens.to_dict(),
            "latency": self.latency.to_dict(),
            "cost": self.cost.to_dict(),
            "by_project": [g.to_dict() for g in self.by_project],
            "cohorts": [c.to_dict() for c in self.cohorts],
            "turkish_summary": self.turkish_summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CrossProjectUsageView:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            generated_at=str(data["generated_at"]),
            snapshot_revision=int(data["snapshot_revision"]),
            policy_revision=str(data["policy_revision"]),
            filters=UsageFilter.from_dict(data["filters"]),
            retention_days=_opt_int(data, "retention_days"),
            retention_cutoff=_opt_str(data, "retention_cutoff"),
            retention_omitted_receipts=int(data["retention_omitted_receipts"]),
            raw_receipt_count=int(data["raw_receipt_count"]),
            deduplicated_receipt_count=int(data["deduplicated_receipt_count"]),
            duplicate_receipt_count=int(data["duplicate_receipt_count"]),
            projects=tuple(str(x) for x in data.get("projects", ())),
            runs=tuple(str(x) for x in data.get("runs", ())),
            pools=tuple(PoolObligationView.from_dict(p) for p in data.get("pools", ())),
            outstanding_uncertain_bills_micros={
                str(k): int(v) for k, v in data.get("outstanding_uncertain_bills_micros", {}).items()
            },
            unknown_uncertain_bill_count=int(data["unknown_uncertain_bill_count"]),
            total_unexplained_delta=float(data["total_unexplained_delta"]),
            tokens=_token_totals_from_dict(data["tokens"]),
            latency=_latency_summary_from_dict(data["latency"]),
            cost=SeparatedCostView.from_dict(data["cost"]),
            by_project=tuple(GroupedUsageSummary.from_dict(g) for g in data.get("by_project", ())),
            cohorts=tuple(CohortComparisonView.from_dict(c) for c in data.get("cohorts", ())),
            turkish_summary=str(data["turkish_summary"]),
        )


@dataclass(frozen=True)
class PrivateExportPayload:
    generated_at: str
    snapshot_revision: int
    policy_revision: str
    retention_days: int | None
    retention_cutoff: str | None
    retention_omitted_receipts: int
    raw_receipt_count: int
    deduplicated_receipt_count: int
    duplicate_receipt_count: int
    redacted_field_count: int
    filters: dict[str, Any]
    pools: tuple[dict[str, Any], ...]
    totals: dict[str, Any]
    by_project: tuple[dict[str, Any], ...]
    by_model_release: tuple[dict[str, Any], ...]
    by_harness: tuple[dict[str, Any], ...]
    by_role: tuple[dict[str, Any], ...]
    by_task_class: tuple[dict[str, Any], ...]
    by_effort: tuple[dict[str, Any], ...]
    by_outcome: tuple[dict[str, Any], ...]
    cohorts: tuple[dict[str, Any], ...]
    opaque_ids_only: bool = True
    export_format: str = "private_aggregate_v1"
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "export_format": self.export_format,
            "generated_at": self.generated_at,
            "snapshot_revision": self.snapshot_revision,
            "policy_revision": self.policy_revision,
            "opaque_ids_only": self.opaque_ids_only,
            "retention_days": self.retention_days,
            "retention_cutoff": self.retention_cutoff,
            "retention_omitted_receipts": self.retention_omitted_receipts,
            "raw_receipt_count": self.raw_receipt_count,
            "deduplicated_receipt_count": self.deduplicated_receipt_count,
            "duplicate_receipt_count": self.duplicate_receipt_count,
            "redacted_field_count": self.redacted_field_count,
            "filters": dict(self.filters),
            "pools": [dict(p) for p in self.pools],
            "totals": dict(self.totals),
            "by_project": [dict(g) for g in self.by_project],
            "by_model_release": [dict(g) for g in self.by_model_release],
            "by_harness": [dict(g) for g in self.by_harness],
            "by_role": [dict(g) for g in self.by_role],
            "by_task_class": [dict(g) for g in self.by_task_class],
            "by_effort": [dict(g) for g in self.by_effort],
            "by_outcome": [dict(g) for g in self.by_outcome],
            "cohorts": [dict(c) for c in self.cohorts],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrivateExportPayload:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            export_format=str(data.get("export_format", "private_aggregate_v1")),
            generated_at=str(data["generated_at"]),
            snapshot_revision=int(data["snapshot_revision"]),
            policy_revision=str(data["policy_revision"]),
            opaque_ids_only=bool(data.get("opaque_ids_only", True)),
            retention_days=_opt_int(data, "retention_days"),
            retention_cutoff=_opt_str(data, "retention_cutoff"),
            retention_omitted_receipts=int(data["retention_omitted_receipts"]),
            raw_receipt_count=int(data["raw_receipt_count"]),
            deduplicated_receipt_count=int(data["deduplicated_receipt_count"]),
            duplicate_receipt_count=int(data["duplicate_receipt_count"]),
            redacted_field_count=int(data["redacted_field_count"]),
            filters=dict(data.get("filters", {})),
            pools=tuple(dict(p) for p in data.get("pools", ()) if isinstance(p, Mapping)),
            totals=dict(data.get("totals", {})),
            by_project=tuple(dict(g) for g in data.get("by_project", ()) if isinstance(g, Mapping)),
            by_model_release=tuple(dict(g) for g in data.get("by_model_release", ()) if isinstance(g, Mapping)),
            by_harness=tuple(dict(g) for g in data.get("by_harness", ()) if isinstance(g, Mapping)),
            by_role=tuple(dict(g) for g in data.get("by_role", ()) if isinstance(g, Mapping)),
            by_task_class=tuple(dict(g) for g in data.get("by_task_class", ()) if isinstance(g, Mapping)),
            by_effort=tuple(dict(g) for g in data.get("by_effort", ()) if isinstance(g, Mapping)),
            by_outcome=tuple(dict(g) for g in data.get("by_outcome", ()) if isinstance(g, Mapping)),
            cohorts=tuple(dict(c) for c in data.get("cohorts", ()) if isinstance(c, Mapping)),
        )


def _fmt_opt_float(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "bilinmiyor"
    return f"{val:.{decimals}f}"


def _fmt_pct(ratio: float) -> str:
    return f"%{ratio * 100.0:.1f}"


def _fmt_money_map(currencies: Mapping[str, int]) -> str:
    if not currencies:
        return "0.00"
    return ", ".join(format_micros(amt, cur) for cur, amt in sorted(currencies.items()))


def render_turkish_usage_view(view: CrossProjectUsageView) -> str:
    lines: list[str] = [
        f"Çapraz Proje Kullanım ve Yükümlülük Görünümü — Revizyon {view.snapshot_revision}",
        f"Oluşturulma: {view.generated_at} | Politika revizyonu: {view.policy_revision}",
    ]
    active_filters = [
        f"{k}={v}"
        for k, v in view.filters.to_dict().items()
        if v is not None and k not in {"min_sample_size", "retention_days"}
    ]
    lines.append(f"Filtreler: {', '.join(active_filters) if active_filters else 'tümü'}")
    if view.retention_days is not None:
        lines.append(
            f"Saklama penceresi: son {view.retention_days} gün "
            f"(kesim: {view.retention_cutoff}, elenen eski fiş: {view.retention_omitted_receipts})"
        )
    lines.append(
        f"Fişler: {view.deduplicated_receipt_count} tekil "
        f"(ham: {view.raw_receipt_count}, yinelenen elenen: {view.duplicate_receipt_count})"
    )

    lines.append("")
    lines.append("## Havuz Yükümlülükleri ve Sağlık Durumu")
    if not view.pools:
        lines.append("- Havuz kaydı yok")
    else:
        for pool in view.pools:
            fresh_tr = _FRESHNESS_TR.get(pool.overall_freshness, pool.overall_freshness)
            stale_flag = " [BAYAT/EKSİK UYARISI]" if pool.stale else ""
            reset_str = pool.earliest_reset_at or "bilinmiyor"
            lines.append(
                f"- Havuz {pool.pool_id} ({pool.provider}/{pool.kind}, yetki={pool.authority}) | "
                f"tazelik={fresh_tr}{stale_flag} | en erken sıfırlama={reset_str} | "
                f"aktif rezervasyon={pool.active_hold_count} "
                f"(ayrılmış={pool.reserved_hold_count}, başlamış={pool.started_hold_count}, belirsiz={pool.uncertain_hold_count})"
            )
            for win in pool.windows:
                win_fresh = _FRESHNESS_TR.get(win.freshness, win.freshness)
                lines.append(
                    f"  * Pencere {win.window_id} [{win.unit}]: "
                    f"bildirilen kalan={_fmt_opt_float(win.reported_remaining)}, "
                    f"etkin kalan={_fmt_opt_float(win.effective_remaining)}, "
                    f"rezerve={win.active_holds_reserved:.1f}, "
                    f"korumalı pay={win.protected_reserved:.1f}, "
                    f"sıfırlama={win.resets_at or 'bilinmiyor'}, "
                    f"tazelik={win_fresh}"
                )
            if pool.protected_shares:
                share_desc = ", ".join(
                    f"{s.purpose}:{s.amount:.1f} {s.unit}"
                    + (f" ({s.project_id})" if s.project_id else "")
                    for s in pool.protected_shares
                )
                lines.append(f"  * Korumalı paylar ({len(pool.protected_shares)}): {share_desc}")
            if pool.outstanding_uncertain_bills_micros or pool.unknown_uncertain_bill_count > 0:
                unknown_note = (
                    f", tutarı bilinmeyen: {pool.unknown_uncertain_bill_count}"
                    if pool.unknown_uncertain_bill_count > 0
                    else ""
                )
                lines.append(
                    f"  * Bekleyen belirsiz faturalar: "
                    f"{_fmt_money_map(pool.outstanding_uncertain_bills_micros)}{unknown_note}"
                )
            if pool.unexplained_delta > 0.0 or pool.outside_delta_event_count > 0:
                lines.append(
                    f"  * Açıklanamayan havuz dışı aktivite: {pool.unexplained_delta:.1f} "
                    f"(olay sayısı: {pool.outside_delta_event_count}, proje/işe birebir dağıtılmaz)"
                )

    lines.append("")
    lines.append("## Maliyet Özeti (Gerçek Ücretler ve Tahminler Ayrık)")
    lines.append(f"- Gerçek nakit harcama: {_fmt_money_map(view.cost.real_cash_fees_micros)}")
    lines.append(f"- Abonelik kullanımı: {_fmt_money_map(view.cost.subscription_usage_micros)}")
    if view.cost.included_credits_micros:
        lines.append(f"- Dahil krediler: {_fmt_money_map(view.cost.included_credits_micros)}")
    if view.cost.free_allowance_micros:
        lines.append(f"- Ücretsiz hak: {_fmt_money_map(view.cost.free_allowance_micros)}")
    lines.append(
        f"- Varsayımsal API tahmini (fatura dışı): "
        f"{_fmt_money_map(view.cost.hypothetical_api_estimates_micros)}"
    )
    if view.cost.tariff_revisions:
        lines.append(f"- Tarife revizyonları: {', '.join(view.cost.tariff_revisions)}")
    if view.outstanding_uncertain_bills_micros or view.unknown_uncertain_bill_count > 0:
        lines.append(
            f"- Toplam bekleyen belirsiz fatura tutarı: "
            f"{_fmt_money_map(view.outstanding_uncertain_bills_micros)}"
            + (
                f" (+{view.unknown_uncertain_bill_count} tutarı bilinmeyen)"
                if view.unknown_uncertain_bill_count > 0
                else ""
            )
        )
    if view.total_unexplained_delta > 0.0:
        lines.append(f"- Havuz düzeyi toplam açıklanamayan aktivite: {view.total_unexplained_delta:.1f}")

    lines.append("")
    lines.append("## Eşleştirilmiş Kohort Karşılaştırmaları")
    if not view.cohorts:
        lines.append("- Karşılaştırılabilir kohort verisi yok")
    else:
        for cohort in view.cohorts:
            warn = (
                f" [yetersiz veri: en az {cohort.tokens.min_sample_size} örneklem gerekli]"
                if cohort.insufficient_data
                else ""
            )
            lines.append(
                f"- {cohort.label()} | örneklem={cohort.sample_count} (kabul={cohort.accepted_count}){warn}"
            )
            lines.append(
                f"  * Token: eksiklik={_fmt_pct(cohort.tokens.missingness_rate)}, "
                f"ortalama={_fmt_opt_float(cohort.tokens.mean)}, "
                f"medyan={_fmt_opt_float(cohort.tokens.median)}, "
                f"P90={_fmt_opt_float(cohort.tokens.p90)}, "
                f"P95={_fmt_opt_float(cohort.tokens.p95)}"
            )
            lines.append(
                f"  * Gecikme (uçtan uca ms): eksiklik={_fmt_pct(cohort.end_to_end_latency_ms.missingness_rate)}, "
                f"ortalama={_fmt_opt_float(cohort.end_to_end_latency_ms.mean)}, "
                f"medyan={_fmt_opt_float(cohort.end_to_end_latency_ms.median)}, "
                f"P90={_fmt_opt_float(cohort.end_to_end_latency_ms.p90)}, "
                f"P95={_fmt_opt_float(cohort.end_to_end_latency_ms.p95)}"
            )
            lines.append(
                f"  * Maliyet (ayrık): gerçek nakit={_fmt_money_map(cohort.cost.real_cash_fees_micros)} | "
                f"abonelik={_fmt_money_map(cohort.cost.subscription_usage_micros)} | "
                f"varsayımsal API tahmini={_fmt_money_map(cohort.cost.hypothetical_api_estimates_micros)}"
            )

    return "\n".join(lines)


class UsageViewEngine:
    def __init__(
        self,
        store: LedgerStore,
        readings: SubscriptionReadingsEngine,
        *,
        clock: Clock | None = None,
        default_retention_days: int = 90,
        default_min_sample_size: int = 5,
    ) -> None:
        if default_retention_days <= 0:
            raise ContractError("default_retention_days must be positive")
        if default_min_sample_size < 1:
            raise ContractError("default_min_sample_size must be at least 1")
        self._store = store
        self._readings = readings
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._default_retention_days = default_retention_days
        self._default_min_sample_size = default_min_sample_size

    @property
    def default_retention_days(self) -> int:
        return self._default_retention_days

    def _parse_filter(self, filters: UsageFilter | Mapping[str, Any] | None) -> UsageFilter:
        if filters is None:
            return UsageFilter(min_sample_size=self._default_min_sample_size)
        if isinstance(filters, UsageFilter):
            return filters
        return UsageFilter.from_dict(filters)

    def _load_hold_policy_revisions(self) -> dict[str, str]:
        with self._store.transaction(write=False) as conn:
            rows = conn.execute("SELECT hold_id, policy_revision FROM holds").fetchall()
            return {str(row["hold_id"]): str(row["policy_revision"]) for row in rows}

    def _effective_window_holds(self, holds: Sequence[HoldRecord]) -> dict[str, float]:
        by_id = {h.hold_id: h for h in holds}
        totals: dict[str, float] = {}
        for hold in holds:
            for window_id, amt in hold.estimated_windows.items():
                if hold.parent_hold_id is not None and hold.parent_hold_id in by_id:
                    parent_amt = by_id[hold.parent_hold_id].estimated_windows.get(window_id, 0.0)
                    delta = max(0.0, amt - parent_amt)
                else:
                    delta = amt
                totals[window_id] = totals.get(window_id, 0.0) + delta
        return totals

    def _build_pool_views(
        self,
        *,
        pools: Sequence[PoolState],
        all_active_holds: Sequence[HoldRecord],
        all_protected_shares: Sequence[ProtectedShare],
        outside_deltas: Sequence[OutsideDeltaRecord],
        filters: UsageFilter,
        now: datetime.datetime,
        retention_cutoff: datetime.datetime | None,
    ) -> tuple[PoolObligationView, ...]:
        pool_views: list[PoolObligationView] = []
        for pool in pools:
            if filters.pool_id is not None and pool.pool_id != filters.pool_id:
                continue

            capacity = self._readings.evaluate_pool_capacity(pool.pool_id, now=now)
            window_views = tuple(WindowObligationView.from_capacity_state(w) for w in capacity.windows)
            if not window_views and pool.windows:
                evaluated = [evaluate_window_reading(w, now) for w in pool.windows]
                overall_fresh = max(
                    (w.freshness for w in evaluated),
                    key=lambda f: _FRESHNESS_RANK.get(f, 99),
                    default="missing",
                )
                overall_conf = max(
                    (w.confidence for w in evaluated),
                    key=lambda c: _CONFIDENCE_RANK.get(c, 99),
                    default="unknown",
                )
            else:
                overall_fresh = capacity.freshness
                overall_conf = capacity.confidence

            reset_dts = [
                parse_utc(w.resets_at)
                for w in window_views
                if w.resets_at is not None and parse_utc(w.resets_at) > now
            ]
            earliest_reset = format_utc(min(reset_dts)) if reset_dts else None

            pool_holds = [
                h for h in all_active_holds
                if h.pool_id == pool.pool_id and filters.matches_hold(h)
            ]
            reserved_cnt = sum(1 for h in pool_holds if h.state == "reserved")
            started_cnt = sum(1 for h in pool_holds if h.state == "started")
            uncertain_holds = [h for h in pool_holds if h.state == "uncertain"]
            uncertain_cnt = len(uncertain_holds)

            uncertain_bills: dict[str, int] = {}
            unknown_uncertain = 0
            for hold in uncertain_holds:
                if hold.max_incremental_fee_micros is None:
                    unknown_uncertain += 1
                elif hold.max_incremental_fee_micros > 0:
                    cur = hold.currency or "UNKNOWN"
                    uncertain_bills[cur] = uncertain_bills.get(cur, 0) + hold.max_incremental_fee_micros

            share_map: dict[str, ProtectedShare] = {}
            for s in pool.protected_shares:
                share_map[s.share_id] = s
            for s in all_protected_shares:
                if s.pool_id == pool.pool_id:
                    share_map[s.share_id] = s

            share_views: list[ProtectedShareView] = []
            protected_totals: dict[str, float] = {}
            for share in sorted(share_map.values(), key=lambda s: s.share_id):
                if share.expires_at is not None and parse_utc(share.expires_at) <= now:
                    continue
                if filters.project_id is not None and share.project_id is not None and share.project_id != filters.project_id:
                    continue
                if filters.run_id is not None and share.run_id is not None and share.run_id != filters.run_id:
                    continue
                converted = share.converted_hold_id is not None
                share_views.append(
                    ProtectedShareView(
                        share_id=share.share_id,
                        purpose=share.purpose,
                        project_id=share.project_id,
                        run_id=share.run_id,
                        amount=share.amount,
                        unit=share.unit,
                        converted=converted,
                        expires_at=share.expires_at,
                    )
                )
                if not converted:
                    protected_totals[share.unit] = protected_totals.get(share.unit, 0.0) + share.amount

            pool_outside = [
                d for d in outside_deltas
                if d.pool_id == pool.pool_id
                and (retention_cutoff is None or parse_utc(d.observed_at) >= retention_cutoff)
                and (filters.period_start is None or parse_utc(d.observed_at) >= parse_utc(filters.period_start))
                and (filters.period_end is None or parse_utc(d.observed_at) <= parse_utc(filters.period_end))
            ]
            outside_by_window: dict[str, float] = {}
            for rec in pool_outside:
                for wid, val in rec.window_deltas.items():
                    outside_by_window[wid] = round(outside_by_window.get(wid, 0.0) + val, 6)

            pool_views.append(
                PoolObligationView(
                    pool_id=pool.pool_id,
                    entitlement_id=pool.entitlement_id,
                    provider=pool.provider,
                    kind=pool.kind,
                    authority=pool.authority,
                    windows=window_views,
                    overall_freshness=overall_fresh,
                    overall_confidence=overall_conf,
                    stale=overall_fresh in {"stale", "expired", "missing"},
                    earliest_reset_at=earliest_reset,
                    concurrency_limit=pool.concurrency_limit,
                    active_concurrency=sum(
                        1 for h in all_active_holds if h.pool_id == pool.pool_id and h.state in {"started", "uncertain"}
                    ),
                    active_hold_count=len(pool_holds),
                    reserved_hold_count=reserved_cnt,
                    started_hold_count=started_cnt,
                    uncertain_hold_count=uncertain_cnt,
                    active_holds_by_window=self._effective_window_holds(pool_holds),
                    protected_shares=tuple(share_views),
                    protected_total_by_unit=protected_totals,
                    outstanding_uncertain_bills_micros=uncertain_bills,
                    unknown_uncertain_bill_count=unknown_uncertain,
                    unexplained_delta=round(pool.unexplained_delta, 6),
                    outside_delta_event_count=len(pool_outside),
                    outside_delta_by_window=outside_by_window,
                )
            )
        return tuple(pool_views)

    def _build_grouped_summaries(
        self,
        receipts: Sequence[UsageReceipt],
        key_fn: Any,
        report_engine: UsageAggregator,
    ) -> tuple[GroupedUsageSummary, ...]:
        grouped: dict[str, list[UsageReceipt]] = {}
        for receipt in receipts:
            gkey = str(key_fn(receipt))
            grouped.setdefault(gkey, []).append(receipt)
        results: list[GroupedUsageSummary] = []
        for gkey in sorted(grouped.keys()):
            items = grouped[gkey]
            tok = report_engine.aggregate_tokens(items)
            cost_view = SeparatedCostView.from_funding_summary(
                summarize_funding_classes(items), receipts=items
            )
            accepted = sum(1 for r in items if r.outcome.strip().lower() == "accepted")
            results.append(
                GroupedUsageSummary(
                    group_key=gkey,
                    receipt_count=len(items),
                    accepted_count=accepted,
                    total_tokens=tok.total_tokens,
                    input_tokens=tok.input_tokens,
                    output_tokens=tok.output_tokens,
                    cache_read_tokens=tok.cache_read_tokens,
                    cache_write_tokens=tok.cache_write_tokens,
                    reasoning_tokens=tok.reasoning_tokens,
                    cost=cost_view,
                )
            )
        return tuple(results)

    def _build_cohorts(
        self,
        receipts: Sequence[UsageReceipt],
        *,
        hold_policy_map: Mapping[str, str],
        default_policy_revision: str,
        min_sample_size: int,
        scoring_basis_by_receipt: Mapping[str, str] | None,
        report_engine: UsageAggregator,
    ) -> tuple[CohortComparisonView, ...]:
        grouped: dict[tuple[str, str, str, str, str, str, str, str, str], list[UsageReceipt]] = {}
        for receipt in receipts:
            policy_rev = (
                hold_policy_map.get(receipt.hold_id, default_policy_revision)
                if receipt.hold_id is not None
                else default_policy_revision
            )
            basis = (
                scoring_basis_by_receipt.get(receipt.receipt_id, "default")
                if scoring_basis_by_receipt is not None
                else "default"
            )
            key = (
                receipt.task_class,
                receipt.identity.model_family,
                receipt.identity.resolved_release or "unknown",
                receipt.identity.harness,
                receipt.identity.cli_version or "unknown",
                receipt.identity.effort,
                receipt.role,
                policy_rev,
                basis,
            )
            grouped.setdefault(key, []).append(receipt)

        cohorts: list[CohortComparisonView] = []
        for key in sorted(grouped.keys()):
            items = grouped[key]
            (
                task_class,
                model_family,
                resolved_release,
                harness,
                cli_version,
                effort,
                role,
                policy_rev,
                basis,
            ) = key
            tok_values = [normalize_token_total(r.tokens)[0] for r in items]
            tok_dist = MetricDistributionView.from_distribution(
                compute_distribution(tok_values, min_sample_size=min_sample_size)
            )
            exec_dist = MetricDistributionView.from_distribution(
                compute_distribution([r.latency.execution_ms for r in items], min_sample_size=min_sample_size)
            )
            e2e_dist = MetricDistributionView.from_distribution(
                compute_distribution([r.latency.end_to_end_ms for r in items], min_sample_size=min_sample_size)
            )
            first_dist = MetricDistributionView.from_distribution(
                compute_distribution([r.latency.first_response_ms for r in items], min_sample_size=min_sample_size)
            )
            queue_dist = MetricDistributionView.from_distribution(
                compute_distribution([r.latency.queue_ms for r in items], min_sample_size=min_sample_size)
            )
            tok_totals = report_engine.aggregate_tokens(items)
            cost_view = SeparatedCostView.from_funding_summary(
                summarize_funding_classes(items), receipts=items
            )
            single_tariff = cost_view.tariff_revisions[0] if len(cost_view.tariff_revisions) == 1 else None
            accepted = sum(1 for r in items if r.outcome.strip().lower() == "accepted")
            cohorts.append(
                CohortComparisonView(
                    task_class=task_class,
                    model_family=model_family,
                    resolved_release=resolved_release,
                    harness=harness,
                    cli_version=cli_version,
                    effort=effort,
                    role=role,
                    policy_revision=policy_rev,
                    tariff_revision=single_tariff,
                    tariff_revisions=cost_view.tariff_revisions,
                    scoring_basis=basis,
                    sample_count=len(items),
                    accepted_count=accepted,
                    insufficient_data=tok_dist.insufficient_data or e2e_dist.insufficient_data,
                    tokens=tok_dist,
                    execution_latency_ms=exec_dist,
                    end_to_end_latency_ms=e2e_dist,
                    first_response_latency_ms=first_dist,
                    queue_latency_ms=queue_dist,
                    total_tokens=tok_totals.total_tokens,
                    cost=cost_view,
                )
            )
        return tuple(cohorts)

    def _load_stored_receipts_sanitized(
        self,
        filters: UsageFilter,
    ) -> tuple[tuple[UsageReceipt, ...], int]:
        clauses: list[str] = []
        params: list[str] = []
        if filters.project_id is not None:
            clauses.append("project_id = ?")
            params.append(filters.project_id)
        if filters.pool_id is not None:
            clauses.append("pool_id = ?")
            params.append(filters.pool_id)
        if filters.run_id is not None:
            clauses.append("run_id = ?")
            params.append(filters.run_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        receipts: list[UsageReceipt] = []
        redacted_on_load = 0
        with self._store.transaction(write=False) as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM receipts {where_sql} ORDER BY observed_at, receipt_id",
                params,
            ).fetchall()
            for row in rows:
                raw_dict = json.loads(str(row["payload_json"]))
                try:
                    receipts.append(UsageReceipt.from_dict(raw_dict, strict_write=False))
                except SensitiveDataError:
                    cleaned, count = _sanitize_export_tree(raw_dict)
                    assert isinstance(cleaned, dict)
                    redacted_on_load += count
                    receipts.append(UsageReceipt.from_dict(cleaned, strict_write=False))
        return tuple(receipts), redacted_on_load

    def _collect_filtered_receipts(
        self,
        *,
        filters: UsageFilter,
        extra_receipts: Sequence[UsageReceipt],
        now: datetime.datetime,
    ) -> tuple[tuple[UsageReceipt, ...], int, int, int, int | None, datetime.datetime | None, int]:
        stored, load_redacted = self._load_stored_receipts_sanitized(filters)
        combined = [*stored, *extra_receipts]
        retention_days = (
            filters.retention_days if filters.retention_days is not None else self._default_retention_days
        )
        retention_cutoff = now - datetime.timedelta(days=retention_days)

        matched_before_retention = [r for r in combined if filters.matches_receipt(r)]
        deduped_all, duplicate_count = _deduplicate_cross_client_receipts(matched_before_retention)

        retained: list[UsageReceipt] = []
        omitted_by_retention = 0
        for receipt in deduped_all:
            if parse_utc(receipt.observed_at) < retention_cutoff:
                omitted_by_retention += 1
            else:
                retained.append(receipt)

        return (
            tuple(retained),
            len(matched_before_retention),
            duplicate_count,
            omitted_by_retention,
            retention_days,
            retention_cutoff,
            load_redacted,
        )

    def build_usage_view(
        self,
        filters: UsageFilter | Mapping[str, Any] | None = None,
        *,
        snapshot: SnapshotV1 | None = None,
        extra_receipts: Sequence[UsageReceipt] = (),
        scoring_basis_by_receipt: Mapping[str, str] | None = None,
    ) -> CrossProjectUsageView:
        parsed_filter = self._parse_filter(filters)
        now = self._clock.now()
        state = snapshot or self._store.get_catalog_state()
        outside_deltas = self._readings.list_outside_deltas(pool_id=parsed_filter.pool_id)
        hold_policy_map = self._load_hold_policy_revisions()

        (
            retained_receipts,
            raw_count,
            duplicate_count,
            retention_omitted,
            retention_days,
            retention_cutoff,
            _,
        ) = self._collect_filtered_receipts(
            filters=parsed_filter,
            extra_receipts=extra_receipts,
            now=now,
        )

        pool_views = self._build_pool_views(
            pools=state.pools,
            all_active_holds=state.active_holds,
            all_protected_shares=state.protected_shares,
            outside_deltas=outside_deltas,
            filters=parsed_filter,
            now=now,
            retention_cutoff=retention_cutoff,
        )

        total_uncertain: dict[str, int] = {}
        total_unknown_uncertain = 0
        total_unexplained = 0.0
        for pview in pool_views:
            for cur, amt in pview.outstanding_uncertain_bills_micros.items():
                total_uncertain[cur] = total_uncertain.get(cur, 0) + amt
            total_unknown_uncertain += pview.unknown_uncertain_bill_count
            total_unexplained = round(total_unexplained + pview.unexplained_delta, 6)

        report_engine = UsageAggregator(min_sample_size=parsed_filter.min_sample_size)
        tokens_summary = report_engine.aggregate_tokens(retained_receipts)
        latency_summary = report_engine.aggregate_latency(retained_receipts)
        cost_view = SeparatedCostView.from_funding_summary(
            summarize_funding_classes(retained_receipts), receipts=retained_receipts
        )
        by_project = self._build_grouped_summaries(
            retained_receipts, lambda r: r.project_id, report_engine
        )
        cohorts = self._build_cohorts(
            retained_receipts,
            hold_policy_map=hold_policy_map,
            default_policy_revision=state.policy_revision,
            min_sample_size=parsed_filter.min_sample_size,
            scoring_basis_by_receipt=scoring_basis_by_receipt,
            report_engine=report_engine,
        )

        projects = tuple(sorted({r.project_id for r in retained_receipts}))
        runs = tuple(sorted({r.run_id for r in retained_receipts}))

        draft = CrossProjectUsageView(
            generated_at=format_utc(now),
            snapshot_revision=state.revision,
            policy_revision=state.policy_revision,
            filters=parsed_filter,
            retention_days=retention_days,
            retention_cutoff=format_utc(retention_cutoff) if retention_cutoff is not None else None,
            retention_omitted_receipts=retention_omitted,
            raw_receipt_count=raw_count,
            deduplicated_receipt_count=len(retained_receipts),
            duplicate_receipt_count=duplicate_count,
            projects=projects,
            runs=runs,
            pools=pool_views,
            outstanding_uncertain_bills_micros=total_uncertain,
            unknown_uncertain_bill_count=total_unknown_uncertain,
            total_unexplained_delta=total_unexplained,
            tokens=tokens_summary,
            latency=latency_summary,
            cost=cost_view,
            by_project=by_project,
            cohorts=cohorts,
            turkish_summary="",
        )
        rendered = render_turkish_usage_view(draft)
        return CrossProjectUsageView(
            generated_at=draft.generated_at,
            snapshot_revision=draft.snapshot_revision,
            policy_revision=draft.policy_revision,
            filters=draft.filters,
            retention_days=draft.retention_days,
            retention_cutoff=draft.retention_cutoff,
            retention_omitted_receipts=draft.retention_omitted_receipts,
            raw_receipt_count=draft.raw_receipt_count,
            deduplicated_receipt_count=draft.deduplicated_receipt_count,
            duplicate_receipt_count=draft.duplicate_receipt_count,
            projects=draft.projects,
            runs=draft.runs,
            pools=draft.pools,
            outstanding_uncertain_bills_micros=draft.outstanding_uncertain_bills_micros,
            unknown_uncertain_bill_count=draft.unknown_uncertain_bill_count,
            total_unexplained_delta=draft.total_unexplained_delta,
            tokens=draft.tokens,
            latency=draft.latency,
            cost=draft.cost,
            by_project=draft.by_project,
            cohorts=draft.cohorts,
            turkish_summary=rendered,
        )

    def prune_expired_records(self, *, retention_days: int | None = None) -> int:
        days = retention_days if retention_days is not None else self._default_retention_days
        if type(days) is not int or days <= 0:
            raise ContractError("retention_days must be a positive integer")
        now = self._clock.now()
        try:
            cutoff = now - datetime.timedelta(days=days)
        except OverflowError as exc:
            raise ContractError("retention_days is too large") from exc
        with self._store.transaction(write=True) as conn:
            # Referenced receipts remain necessary for settlement and replay idempotency.
            rows = conn.execute("""
                SELECT receipt_id, observed_at FROM receipts WHERE receipt_id NOT IN (
                    SELECT receipt_id FROM holds WHERE receipt_id IS NOT NULL
                    UNION SELECT receipt_id FROM hold_settlements
                    UNION SELECT receipt_id FROM hold_adjustments WHERE receipt_id IS NOT NULL
                    UNION SELECT receipt_id FROM mirrored_obligations WHERE receipt_id IS NOT NULL
                    UNION SELECT receipt_id FROM offline_replayed_receipts
                    UNION SELECT receipt_id FROM gateway_events
                )
            """)
            expired = [row[0] for row in rows if parse_utc(row[1]) < cutoff]
            for start in range(0, len(expired), 500):
                batch = expired[start:start + 500]
                placeholders = ",".join("?" for _ in batch)
                conn.execute(f"DELETE FROM receipts WHERE receipt_id IN ({placeholders})", batch)
            delta_count = self._readings.prune_outside_deltas(conn, cutoff)
            revision = int(self._store.read_meta(conn)["snapshot_revision"])
            if expired or delta_count:
                revision += 1
                self._store.write_meta(conn, "snapshot_revision", str(revision))
            self._store.write_audit_event(
                conn, event_type="usage_pruned", actor="service", entity_type="usage",
                entity_id="retention", revision=revision, created_at=format_utc(now),
                detail={"retention_days": days, "receipts": len(expired), "outside_deltas": delta_count},
            )
            return len(expired) + delta_count

    def export_usage(
        self,
        filters: UsageFilter | Mapping[str, Any] | None = None,
        *,
        extra_receipts: Sequence[UsageReceipt] = (),
        scoring_basis_by_receipt: Mapping[str, str] | None = None,
    ) -> PrivateExportPayload:
        parsed_filter = self._parse_filter(filters)

        now = self._clock.now()
        state = self._store.get_catalog_state()
        outside_deltas = self._readings.list_outside_deltas(pool_id=parsed_filter.pool_id)
        hold_policy_map = self._load_hold_policy_revisions()

        (
            retained_receipts,
            raw_count,
            duplicate_count,
            retention_omitted,
            retention_days,
            retention_cutoff,
            load_redacted,
        ) = self._collect_filtered_receipts(
            filters=parsed_filter,
            extra_receipts=extra_receipts,
            now=now,
        )

        pool_views = self._build_pool_views(
            pools=state.pools,
            all_active_holds=state.active_holds,
            all_protected_shares=state.protected_shares,
            outside_deltas=outside_deltas,
            filters=parsed_filter,
            now=now,
            retention_cutoff=retention_cutoff,
        )

        total_uncertain: dict[str, int] = {}
        total_unknown_uncertain = 0
        total_unexplained = 0.0
        for pview in pool_views:
            for cur, amt in pview.outstanding_uncertain_bills_micros.items():
                total_uncertain[cur] = total_uncertain.get(cur, 0) + amt
            total_unknown_uncertain += pview.unknown_uncertain_bill_count
            total_unexplained = round(total_unexplained + pview.unexplained_delta, 6)

        report_engine = UsageAggregator(min_sample_size=parsed_filter.min_sample_size)
        tokens_summary = report_engine.aggregate_tokens(retained_receipts)
        latency_summary = report_engine.aggregate_latency(retained_receipts)
        cost_view = SeparatedCostView.from_funding_summary(
            summarize_funding_classes(retained_receipts), receipts=retained_receipts
        )

        by_project = self._build_grouped_summaries(
            retained_receipts, lambda r: r.project_id, report_engine
        )
        by_model_release = self._build_grouped_summaries(
            retained_receipts,
            lambda r: f"{r.identity.model_family}:{r.identity.resolved_release or 'unknown'}",
            report_engine,
        )
        by_harness = self._build_grouped_summaries(
            retained_receipts, lambda r: r.identity.harness, report_engine
        )
        by_role = self._build_grouped_summaries(
            retained_receipts, lambda r: r.role, report_engine
        )
        by_task_class = self._build_grouped_summaries(
            retained_receipts, lambda r: r.task_class, report_engine
        )
        by_effort = self._build_grouped_summaries(
            retained_receipts, lambda r: r.identity.effort, report_engine
        )
        by_outcome = self._build_grouped_summaries(
            retained_receipts, lambda r: r.outcome, report_engine
        )
        cohorts = self._build_cohorts(
            retained_receipts,
            hold_policy_map=hold_policy_map,
            default_policy_revision=state.policy_revision,
            min_sample_size=parsed_filter.min_sample_size,
            scoring_basis_by_receipt=scoring_basis_by_receipt,
            report_engine=report_engine,
        )

        raw_export = {
            "filters": parsed_filter.to_dict(),
            "pools": [p.to_dict() for p in pool_views],
            "totals": {
                "tokens": tokens_summary.to_dict(),
                "latency": latency_summary.to_dict(),
                "cost": cost_view.to_dict(),
                "outstanding_uncertain_bills_micros": dict(sorted(total_uncertain.items())),
                "unknown_uncertain_bill_count": total_unknown_uncertain,
                "total_unexplained_delta": total_unexplained,
            },
            "by_project": [g.to_dict() for g in by_project],
            "by_model_release": [g.to_dict() for g in by_model_release],
            "by_harness": [g.to_dict() for g in by_harness],
            "by_role": [g.to_dict() for g in by_role],
            "by_task_class": [g.to_dict() for g in by_task_class],
            "by_effort": [g.to_dict() for g in by_effort],
            "by_outcome": [g.to_dict() for g in by_outcome],
            "cohorts": [c.to_dict() for c in cohorts],
        }
        sanitized_obj, redacted_count = _sanitize_export_tree(raw_export)
        assert isinstance(sanitized_obj, dict)

        payload = PrivateExportPayload(
            generated_at=format_utc(now),
            snapshot_revision=state.revision,
            policy_revision=state.policy_revision,
            retention_days=retention_days,
            retention_cutoff=format_utc(retention_cutoff) if retention_cutoff is not None else None,
            retention_omitted_receipts=retention_omitted,
            raw_receipt_count=raw_count,
            deduplicated_receipt_count=len(retained_receipts),
            duplicate_receipt_count=duplicate_count,
            redacted_field_count=redacted_count + load_redacted,
            filters=dict(sanitized_obj["filters"]),
            pools=tuple(sanitized_obj["pools"]),
            totals=dict(sanitized_obj["totals"]),
            by_project=tuple(sanitized_obj["by_project"]),
            by_model_release=tuple(sanitized_obj["by_model_release"]),
            by_harness=tuple(sanitized_obj["by_harness"]),
            by_role=tuple(sanitized_obj["by_role"]),
            by_task_class=tuple(sanitized_obj["by_task_class"]),
            by_effort=tuple(sanitized_obj["by_effort"]),
            by_outcome=tuple(sanitized_obj["by_outcome"]),
            cohorts=tuple(sanitized_obj["cohorts"]),
        )
        serialized = payload.to_dict()
        assert_private_export_clean(serialized)
        return payload
