from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

from ai_routing._compat import lazy_exports
from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_FUNDING_CLASSES,
    CONTRACT_VERSION,
    ContractError,
    CostBreakdown,
    ExecutionIdentity,
    HoldRecord,
    LatencyBreakdown,
    ReserveRequest,
    TokenBreakdown,
    UsageReceipt,
    assert_no_sensitive_payload,
    assert_write_schema_version,
    canonical_payload_hash,
)
from ai_routing.ledger.cutover import LocalSpendingDecision
from ai_routing.ledger.errors import HoldNotFoundError, IdempotencyConflictError
from ai_routing.ledger.receipts import (
    reconcile_receipt_records as reconcile_receipt_records,
    should_supersede_receipt,
    store_receipt_in_tx,
)
from ai_routing.ledger.recovery import HoldLifecycleEngine, SettlementResult, UsageAdjustment
from ai_routing.ledger.store import LedgerStore
if TYPE_CHECKING:
    from ai_routing.ledger.client import LedgerClient

_EPSILON = 1e-12
_DEFAULT_NATIVE_CLI_HARNESSES = ("claude", "codex", "agy")


class _AllTariffsType:
    pass


_ALL_TARIFFS = _AllTariffsType()


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"Expected non-empty string for {name!r}")
    return value


def _require_opt_non_neg_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"Expected non-negative int or None for {name!r}")
    return int(value)


@dataclass(frozen=True)
class LiteLLMPolicy:
    approved_providers: tuple[str, ...] = ()
    approved_fallback_providers: tuple[str, ...] = ()
    approved_models: tuple[str, ...] = ()
    allow_paid_fallback: bool = False
    allow_auto_topup: bool = False
    account_budgets_micros: Mapping[str, int] = field(default_factory=dict)
    project_cash_limits_micros: Mapping[str, int] = field(default_factory=dict)
    max_call_fee_micros: int | None = None
    currency: str = "USD"
    allowed_tariff_revisions: tuple[str, ...] = ()
    require_tariff_revision: bool = False
    native_cli_harnesses: tuple[str, ...] = _DEFAULT_NATIVE_CLI_HARNESSES
    policy_revision: str = "policy-v1.0"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.currency, "currency")
        _require_non_empty_str(self.policy_revision, "policy_revision")
        _require_opt_non_neg_int(self.max_call_fee_micros, "max_call_fee_micros")
        cleaned_acct: dict[str, int] = {}
        for acct_id, limit in self.account_budgets_micros.items():
            val = _require_opt_non_neg_int(limit, f"account_budgets_micros[{acct_id!r}]")
            if val is None:
                raise ContractError(f"account_budgets_micros[{acct_id!r}] must be an integer")
            cleaned_acct[_require_non_empty_str(acct_id, "account_id")] = val
        cleaned_proj: dict[str, int] = {}
        for proj_id, limit in self.project_cash_limits_micros.items():
            val = _require_opt_non_neg_int(limit, f"project_cash_limits_micros[{proj_id!r}]")
            if val is None:
                raise ContractError(f"project_cash_limits_micros[{proj_id!r}] must be an integer")
            cleaned_proj[_require_non_empty_str(proj_id, "project_id")] = val
        object.__setattr__(self, "account_budgets_micros", cleaned_acct)
        object.__setattr__(self, "project_cash_limits_micros", cleaned_proj)


@dataclass(frozen=True)
class LiteLLMCallRequest:
    idempotency_key: str
    attempt_id: str
    project_id: str
    run_id: str
    work_unit_id: str
    pool_id: str
    candidate_id: str
    execution_identity: ExecutionIdentity
    snapshot_revision: int | None = None
    estimated_windows: dict[str, float] = field(default_factory=dict)
    max_incremental_fee_micros: int | None = None
    currency: str | None = "USD"
    tariff_revision: str | None = None
    funding_class: str = "cash_spend"
    role: str = "implement"
    task_class: str = "api_call"
    attribution_kind: str = "direct"
    parent_work_unit_id: str | None = None
    priority: int = 50
    policy_revision: str | None = None
    lease_seconds: int = 300
    fallback_providers: tuple[str, ...] = ()
    is_fallback: bool = False
    auto_topup_requested: bool = False
    allow_auto_topup: bool = False
    native_cli_session: bool = False
    auth_mode: str = "gateway_api"
    parent_hold_id: str | None = None
    parent_share_id: str | None = None
    queued_at: str | None = None
    attempt: int = 1
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str(self.idempotency_key, "idempotency_key")
        _require_non_empty_str(self.attempt_id, "attempt_id")
        _require_non_empty_str(self.project_id, "project_id")
        _require_non_empty_str(self.run_id, "run_id")
        _require_non_empty_str(self.work_unit_id, "work_unit_id")
        _require_non_empty_str(self.pool_id, "pool_id")
        _require_non_empty_str(self.candidate_id, "candidate_id")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt <= 0:
            raise ContractError("attempt must be a positive integer")
        if self.funding_class not in ALLOWED_FUNDING_CLASSES:
            raise ContractError(f"Unsupported funding_class {self.funding_class!r}")
        _require_opt_non_neg_int(self.max_incremental_fee_micros, "max_incremental_fee_micros")
        if isinstance(self.lease_seconds, bool) or self.lease_seconds <= 0:
            raise ContractError("lease_seconds must be positive")
        for window_id, amt in self.estimated_windows.items():
            if isinstance(amt, bool) or not isinstance(amt, (int, float)) or float(amt) < 0.0:
                raise ContractError(f"estimated_windows[{window_id!r}] must be non-negative")
        assert_no_sensitive_payload(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "idempotency_key": self.idempotency_key,
            "attempt_id": self.attempt_id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "work_unit_id": self.work_unit_id,
            "pool_id": self.pool_id,
            "candidate_id": self.candidate_id,
            "execution_identity": self.execution_identity.to_dict(),
            "snapshot_revision": self.snapshot_revision,
            "estimated_windows": dict(sorted(self.estimated_windows.items())),
            "max_incremental_fee_micros": self.max_incremental_fee_micros,
            "currency": self.currency,
            "tariff_revision": self.tariff_revision,
            "funding_class": self.funding_class,
            "role": self.role,
            "task_class": self.task_class,
            "attribution_kind": self.attribution_kind,
            "parent_work_unit_id": self.parent_work_unit_id,
            "priority": self.priority,
            "policy_revision": self.policy_revision,
            "lease_seconds": self.lease_seconds,
            "fallback_providers": list(self.fallback_providers),
            "is_fallback": self.is_fallback,
            "auto_topup_requested": self.auto_topup_requested,
            "allow_auto_topup": self.allow_auto_topup,
            "native_cli_session": self.native_cli_session,
            "auth_mode": self.auth_mode,
            "parent_hold_id": self.parent_hold_id,
            "parent_share_id": self.parent_share_id,
            "queued_at": self.queued_at,
            "attempt": self.attempt,
        }


@dataclass(frozen=True)
class SimulatedProviderResponse:
    provider_receipt_id: str
    tokens: TokenBreakdown
    amount_micros: int | None
    currency: str | None = "USD"
    tariff_revision: str | None = None
    funding_class: str | None = None
    hypothetical_api_equivalent_micros: int | None = None
    latency: LatencyBreakdown = field(default_factory=LatencyBreakdown)
    actual_windows: dict[str, float] | None = None
    outcome: str = "accepted"
    is_provisional_estimate: bool = False
    settle_on_client: bool = True
    observed_at: str | None = None
    source: str = "litellm-gateway"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.provider_receipt_id, "provider_receipt_id")
        _require_opt_non_neg_int(self.amount_micros, "amount_micros")
        _require_opt_non_neg_int(
            self.hypothetical_api_equivalent_micros,
            "hypothetical_api_equivalent_micros",
        )
        if self.funding_class is not None and self.funding_class not in ALLOWED_FUNDING_CLASSES:
            raise ContractError(f"Unsupported funding_class {self.funding_class!r}")


@dataclass(frozen=True)
class LiteLLMGatewayEvent:
    event_id: str
    idempotency_key: str
    attempt_id: str
    provider_receipt_id: str
    project_id: str
    run_id: str
    work_unit_id: str
    pool_id: str
    identity: ExecutionIdentity
    tokens: TokenBreakdown
    cost: CostBreakdown
    latency: LatencyBreakdown = field(default_factory=LatencyBreakdown)
    observed_at: str = ""
    hold_id: str | None = None
    parent_work_unit_id: str | None = None
    role: str = "implement"
    task_class: str = "api_call"
    attribution_kind: str = "direct"
    outcome: str = "accepted"
    actual_windows: dict[str, float] | None = None
    event_kind: str = "gateway_invoice"
    reason: str = "gateway_invoice_reconciled"
    source: str = "litellm-gateway"
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        _require_non_empty_str(self.event_id, "event_id")
        _require_non_empty_str(self.idempotency_key, "idempotency_key")
        _require_non_empty_str(self.attempt_id, "attempt_id")
        _require_non_empty_str(self.provider_receipt_id, "provider_receipt_id")
        _require_non_empty_str(self.project_id, "project_id")
        _require_non_empty_str(self.run_id, "run_id")
        _require_non_empty_str(self.work_unit_id, "work_unit_id")
        _require_non_empty_str(self.pool_id, "pool_id")
        _require_non_empty_str(self.cost.currency, "cost.currency")
        _require_opt_non_neg_int(self.cost.amount_micros, "cost.amount_micros")
        if self.cost.funding_class == "cash_spend" and self.cost.amount_micros is None:
            raise ContractError("cash_spend gateway event requires integer cost.amount_micros")
        _require_opt_non_neg_int(
            self.cost.hypothetical_api_equivalent_micros,
            "cost.hypothetical_api_equivalent_micros",
        )
        if self.actual_windows is not None:
            for window_id, amt in self.actual_windows.items():
                if isinstance(amt, bool) or not isinstance(amt, (int, float)) or float(amt) < 0.0:
                    raise ContractError(f"actual_windows[{window_id!r}] must be non-negative")
        assert_no_sensitive_payload(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "idempotency_key": self.idempotency_key,
            "attempt_id": self.attempt_id,
            "provider_receipt_id": self.provider_receipt_id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "work_unit_id": self.work_unit_id,
            "pool_id": self.pool_id,
            "identity": self.identity.to_dict(),
            "tokens": self.tokens.to_dict(),
            "cost": self.cost.to_dict(),
            "latency": self.latency.to_dict(),
            "observed_at": self.observed_at,
            "hold_id": self.hold_id,
            "parent_work_unit_id": self.parent_work_unit_id,
            "role": self.role,
            "task_class": self.task_class,
            "attribution_kind": self.attribution_kind,
            "outcome": self.outcome,
            "actual_windows": dict(sorted(self.actual_windows.items())) if self.actual_windows is not None else None,
            "event_kind": self.event_kind,
            "reason": self.reason,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict_write: bool = True) -> LiteLLMGatewayEvent:
        if strict_write:
            assert_write_schema_version(data)
        assert_no_sensitive_payload(data)
        raw_identity = data.get("identity")
        raw_cost = data.get("cost")
        raw_tokens = data.get("tokens", {})
        raw_latency = data.get("latency", {})
        if not isinstance(raw_identity, Mapping) or not isinstance(raw_cost, Mapping):
            raise ContractError("LiteLLMGatewayEvent requires identity and cost mappings")
        if not isinstance(raw_tokens, Mapping) or not isinstance(raw_latency, Mapping):
            raise ContractError("LiteLLMGatewayEvent tokens and latency must be mappings")
        raw_windows = data.get("actual_windows")
        parsed_windows: dict[str, float] | None = None
        if raw_windows is not None:
            if not isinstance(raw_windows, Mapping):
                raise ContractError("LiteLLMGatewayEvent.actual_windows must be a mapping or null")
            parsed_windows = {str(k): float(v) for k, v in raw_windows.items()}
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            event_id=_require_non_empty_str(data.get("event_id"), "event_id"),
            idempotency_key=_require_non_empty_str(data.get("idempotency_key"), "idempotency_key"),
            attempt_id=_require_non_empty_str(data.get("attempt_id"), "attempt_id"),
            provider_receipt_id=_require_non_empty_str(data.get("provider_receipt_id"), "provider_receipt_id"),
            project_id=_require_non_empty_str(data.get("project_id"), "project_id"),
            run_id=_require_non_empty_str(data.get("run_id"), "run_id"),
            work_unit_id=_require_non_empty_str(data.get("work_unit_id"), "work_unit_id"),
            pool_id=_require_non_empty_str(data.get("pool_id"), "pool_id"),
            identity=ExecutionIdentity.from_dict(raw_identity),
            tokens=TokenBreakdown.from_dict(raw_tokens),
            cost=CostBreakdown.from_dict(raw_cost),
            latency=LatencyBreakdown.from_dict(raw_latency),
            observed_at=str(data.get("observed_at", "")),
            hold_id=str(data["hold_id"]) if data.get("hold_id") is not None else None,
            parent_work_unit_id=(
                str(data["parent_work_unit_id"]) if data.get("parent_work_unit_id") is not None else None
            ),
            role=str(data.get("role", "implement")),
            task_class=str(data.get("task_class", "api_call")),
            attribution_kind=str(data.get("attribution_kind", "direct")),
            outcome=str(data.get("outcome", "accepted")),
            actual_windows=parsed_windows,
            event_kind=str(data.get("event_kind", "gateway_invoice")),
            reason=str(data.get("reason", "gateway_invoice_reconciled")),
            source=str(data.get("source", "litellm-gateway")),
        )

    def to_usage_receipt(
        self,
        *,
        hold_id: str | None,
        observed_at: str,
        receipt_id: str | None = None,
    ) -> UsageReceipt:
        return UsageReceipt(
            receipt_id=receipt_id or f"rcpt-gw-{self.event_id}",
            idempotency_key=f"gateway:{self.idempotency_key}",
            attempt_id=self.attempt_id,
            provider_receipt_id=self.provider_receipt_id,
            project_id=self.project_id,
            run_id=self.run_id,
            work_unit_id=self.work_unit_id,
            parent_work_unit_id=self.parent_work_unit_id,
            role=self.role,
            task_class=self.task_class,
            attribution_kind=self.attribution_kind,
            outcome=self.outcome,
            identity=self.identity,
            pool_id=self.pool_id,
            hold_id=hold_id,
            tokens=self.tokens,
            cost=self.cost,
            latency=self.latency,
            observed_at=observed_at,
            source=self.source,
            schema_version=CONTRACT_VERSION,
        )


@dataclass(frozen=True)
class GatewayReconciliationResult:
    event_id: str
    attempt_id: str
    provider_receipt_id: str
    status: str
    duplicate: bool
    idempotent: bool
    hold: HoldRecord | None
    receipt: UsageReceipt
    adjustment: UsageAdjustment | None
    final_amount_micros: int | None
    delta_fee_micros: int
    currency: str | None
    tariff_revision: str | None
    overrun: bool = False
    overrun_reasons: tuple[str, ...] = ()
    suspended_scopes: tuple[str, ...] = ()
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "attempt_id": self.attempt_id,
            "provider_receipt_id": self.provider_receipt_id,
            "status": self.status,
            "duplicate": self.duplicate,
            "idempotent": self.idempotent,
            "hold": self.hold.to_dict() if self.hold is not None else None,
            "receipt": self.receipt.to_dict(),
            "adjustment": self.adjustment.to_dict() if self.adjustment is not None else None,
            "final_amount_micros": self.final_amount_micros,
            "delta_fee_micros": self.delta_fee_micros,
            "currency": self.currency,
            "tariff_revision": self.tariff_revision,
            "overrun": self.overrun,
            "overrun_reasons": list(self.overrun_reasons),
            "suspended_scopes": list(self.suspended_scopes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GatewayReconciliationResult:
        raw_hold = data.get("hold")
        raw_receipt = data.get("receipt")
        raw_adj = data.get("adjustment")
        if not isinstance(raw_receipt, Mapping):
            raise ContractError("GatewayReconciliationResult requires receipt mapping")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            event_id=str(data["event_id"]),
            attempt_id=str(data["attempt_id"]),
            provider_receipt_id=str(data["provider_receipt_id"]),
            status=str(data["status"]),
            duplicate=bool(data["duplicate"]),
            idempotent=bool(data["idempotent"]),
            hold=HoldRecord.from_dict(raw_hold) if isinstance(raw_hold, Mapping) else None,
            receipt=UsageReceipt.from_dict(raw_receipt, strict_write=False),
            adjustment=UsageAdjustment.from_dict(raw_adj) if isinstance(raw_adj, Mapping) else None,
            final_amount_micros=(
                int(data["final_amount_micros"]) if data.get("final_amount_micros") is not None else None
            ),
            delta_fee_micros=int(data["delta_fee_micros"]),
            currency=str(data["currency"]) if data.get("currency") is not None else None,
            tariff_revision=str(data["tariff_revision"]) if data.get("tariff_revision") is not None else None,
            overrun=bool(data.get("overrun", False)),
            overrun_reasons=tuple(str(x) for x in data.get("overrun_reasons", ())),
            suspended_scopes=tuple(str(x) for x in data.get("suspended_scopes", ())),
        )


class GatewayReconciliationEngine:
    """Transactional gateway invoice reconciliation and deduplication by (attempt_id, provider_receipt_id)."""

    def __init__(
        self,
        store: LedgerStore,
        recovery: HoldLifecycleEngine,
        *,
        clock: Clock | None = None,
    ) -> None:
        self._store = store
        self._recovery = recovery
        self._clock: Clock = clock if clock is not None else SystemClock()

    def record_gateway_event(
        self,
        event: LiteLLMGatewayEvent | Mapping[str, Any],
        *,
        actor: str = "litellm-gateway",
    ) -> GatewayReconciliationResult:
        if isinstance(event, LiteLLMGatewayEvent):
            raw = event.to_dict()
            assert_write_schema_version(raw)
            assert_no_sensitive_payload(raw)
            parsed = event
        else:
            parsed = LiteLLMGatewayEvent.from_dict(event, strict_write=True)

        payload_hash = canonical_payload_hash(parsed.to_dict())

        with self._store.transaction(write=True) as conn:
            now_iso = self._clock.now_iso()
            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))

            existing_idem = conn.execute(
                "SELECT payload_hash, result_json FROM gateway_events WHERE idempotency_key = ?",
                (parsed.idempotency_key,),
            ).fetchone()
            if existing_idem is not None:
                if str(existing_idem["payload_hash"]) != payload_hash:
                    raise IdempotencyConflictError(
                        f"Gateway event idempotency_key {parsed.idempotency_key!r} conflicts with prior payload"
                    )
                stored_res = GatewayReconciliationResult.from_dict(json.loads(str(existing_idem["result_json"])))
                return replace(stored_res, duplicate=True, idempotent=True, delta_fee_micros=0)

            existing_evt = conn.execute(
                "SELECT payload_hash, result_json FROM gateway_events WHERE event_id = ?",
                (parsed.event_id,),
            ).fetchone()
            if existing_evt is not None:
                if str(existing_evt["payload_hash"]) != payload_hash:
                    raise IdempotencyConflictError(
                        f"Gateway event_id {parsed.event_id!r} conflicts with prior payload"
                    )
                stored_res = GatewayReconciliationResult.from_dict(json.loads(str(existing_evt["result_json"])))
                return replace(stored_res, duplicate=True, idempotent=True, delta_fee_micros=0)

            limit_row = conn.execute(
                "SELECT * FROM project_limits WHERE project_id = ?",
                (parsed.project_id,),
            ).fetchone()
            if limit_row is not None:
                limit = self._store.row_to_project_limit(limit_row)
                if parsed.cost.currency != limit.currency:
                    raise ContractError(
                        f"Currency mismatch: event currency {parsed.cost.currency!r} does not match project currency {limit.currency!r}"
                    )

            cand_row = conn.execute(
                "SELECT * FROM candidates WHERE pool_id = ? AND requested_alias = ? LIMIT 1",
                (parsed.pool_id, parsed.identity.requested_alias),
            ).fetchone()
            if cand_row is not None:
                cand = self._store.row_to_candidate(cand_row)
                if cand.currency is not None and cand.currency != parsed.cost.currency:
                    raise ContractError(
                        f"Currency mismatch: event currency {parsed.cost.currency!r} does not match candidate currency {cand.currency!r}"
                    )

            pair_rows = conn.execute(
                """
                SELECT receipt_id, hold_id, payload_json FROM receipts
                WHERE attempt_id = ? AND provider_receipt_id = ?
                ORDER BY observed_at DESC, created_at DESC, rowid DESC
                """,
                (parsed.attempt_id, parsed.provider_receipt_id),
            ).fetchall()
            pair_receipts = [
                UsageReceipt.from_dict(json.loads(str(r["payload_json"])), strict_write=False)
                for r in pair_rows
            ]
            for existing_rcpt in pair_receipts:
                if (
                    existing_rcpt.cost.currency is not None
                    and existing_rcpt.cost.currency != parsed.cost.currency
                ) or (
                    existing_rcpt.cost.funding_class == "cash_spend"
                    and parsed.cost.funding_class == "cash_spend"
                    and existing_rcpt.cost.currency != parsed.cost.currency
                ):
                    raise ContractError(
                        f"Currency mismatch: event currency {parsed.cost.currency!r} "
                        f"does not match existing receipt currency {existing_rcpt.cost.currency!r}"
                    )

            resolved_hold_id = self._resolve_hold_id(conn, parsed, pair_rows)
            observed_iso = (
                format_utc(parse_utc(parsed.observed_at))
                if parsed.observed_at.strip()
                else now_iso
            )
            gw_receipt = parsed.to_usage_receipt(hold_id=resolved_hold_id, observed_at=observed_iso)

            result = (
                self._reconcile_with_hold(
                    conn,
                    hold_id=resolved_hold_id,
                    event=parsed,
                    gw_receipt=gw_receipt,
                    actor=actor,
                )
                if resolved_hold_id is not None
                else self._reconcile_standalone(
                    conn,
                    event=parsed,
                    gw_receipt=gw_receipt,
                    pair_receipts=pair_receipts,
                    now_iso=now_iso,
                    revision=revision,
                    actor=actor,
                )
            )

            conn.execute(
                """
                INSERT INTO gateway_events(
                    event_id, idempotency_key, payload_hash, attempt_id,
                    provider_receipt_id, receipt_id, hold_id, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parsed.event_id,
                    parsed.idempotency_key,
                    payload_hash,
                    parsed.attempt_id,
                    parsed.provider_receipt_id,
                    result.receipt.receipt_id,
                    result.hold.hold_id if result.hold is not None else None,
                    json.dumps(result.to_dict(), sort_keys=True, separators=(",", ":")),
                    now_iso,
                ),
            )
            self._store.write_audit_event(
                conn,
                event_type="gateway_event_processed",
                actor=actor,
                entity_type="gateway_event",
                entity_id=parsed.event_id,
                revision=revision,
                detail={
                    "attempt_id": parsed.attempt_id,
                    "provider_receipt_id": parsed.provider_receipt_id,
                    "status": result.status,
                    "duplicate": result.duplicate,
                    "final_amount_micros": result.final_amount_micros,
                    "currency": result.currency,
                    "tariff_revision": result.tariff_revision,
                },
                created_at=now_iso,
            )
            return result

    def _resolve_hold_id(
        self,
        conn: sqlite3.Connection,
        event: LiteLLMGatewayEvent,
        pair_rows: Sequence[sqlite3.Row],
    ) -> str | None:
        if event.hold_id is not None:
            return event.hold_id
        for row in pair_rows:
            if row["hold_id"] is not None:
                return str(row["hold_id"])
        attempt_row = conn.execute(
            """
            SELECT hold_id FROM receipts
            WHERE attempt_id = ? AND hold_id IS NOT NULL
            ORDER BY observed_at DESC, created_at DESC, rowid DESC LIMIT 1
            """,
            (event.attempt_id,),
        ).fetchone()
        if attempt_row is not None and attempt_row["hold_id"] is not None:
            return str(attempt_row["hold_id"])
        open_holds = conn.execute(
            """
            SELECT hold_id, state FROM holds
            WHERE project_id = ? AND run_id = ? AND work_unit_id = ? AND pool_id = ?
              AND state IN ('started', 'uncertain', 'reserved')
            ORDER BY CASE state WHEN 'started' THEN 0 WHEN 'uncertain' THEN 1 ELSE 2 END, created_at
            """,
            (event.project_id, event.run_id, event.work_unit_id, event.pool_id),
        ).fetchall()
        if len(open_holds) == 1:
            return str(open_holds[0]["hold_id"])
        return None

    def _reconcile_with_hold(
        self,
        conn: sqlite3.Connection,
        *,
        hold_id: str,
        event: LiteLLMGatewayEvent,
        gw_receipt: UsageReceipt,
        actor: str,
    ) -> GatewayReconciliationResult:
        hold_row = conn.execute("SELECT * FROM holds WHERE hold_id = ?", (hold_id,)).fetchone()
        if hold_row is None:
            raise HoldNotFoundError(f"Unknown hold {hold_id!r}")
        hold = self._store.row_to_hold(hold_row)
        if hold.currency is not None and hold.currency != event.cost.currency:
            raise ContractError(
                f"Currency mismatch: event currency {event.cost.currency!r} does not match hold currency {hold.currency!r}"
            )
        if (
            event.cost.funding_class == "cash_spend"
            and (hold.max_incremental_fee_micros or 0) > 0
            and (hold.currency is None or not hold.currency.strip())
        ):
            raise ContractError(
                f"Currency mismatch: hold {hold.hold_id!r} is missing currency for cash_spend event"
            )

        if hold.state == "settled":
            settlement_row = conn.execute(
                "SELECT receipt_id, currency, windows_json FROM hold_settlements WHERE hold_id = ?",
                (hold.hold_id,),
            ).fetchone()
            if settlement_row is not None:
                if (
                    settlement_row["currency"] is not None
                    and str(settlement_row["currency"]) != event.cost.currency
                ):
                    raise ContractError(
                        f"Currency mismatch: event currency {event.cost.currency!r} "
                        f"does not match settled currency {settlement_row['currency']!r}"
                    )
                prev_windows = {
                    str(k): float(v) for k, v in json.loads(str(settlement_row["windows_json"])).items()
                }
                windows_match = event.actual_windows is None or event.actual_windows == prev_windows
                cur_rcpt_row = conn.execute(
                    "SELECT payload_json FROM receipts WHERE receipt_id = ?",
                    (str(settlement_row["receipt_id"]),),
                ).fetchone()
                if cur_rcpt_row is not None:
                    cur_rcpt = UsageReceipt.from_dict(json.loads(str(cur_rcpt_row["payload_json"])), strict_write=False)
                    if (
                        windows_match
                        and cur_rcpt.attempt_id == gw_receipt.attempt_id
                        and cur_rcpt.provider_receipt_id == gw_receipt.provider_receipt_id
                        and cur_rcpt.cost == gw_receipt.cost
                        and cur_rcpt.tokens == gw_receipt.tokens
                    ):
                        return GatewayReconciliationResult(
                            event_id=event.event_id,
                            attempt_id=event.attempt_id,
                            provider_receipt_id=event.provider_receipt_id,
                            status="duplicate",
                            duplicate=True,
                            idempotent=True,
                            hold=hold,
                            receipt=cur_rcpt,
                            adjustment=None,
                            final_amount_micros=cur_rcpt.cost.amount_micros,
                            delta_fee_micros=0,
                            currency=cur_rcpt.cost.currency,
                            tariff_revision=cur_rcpt.cost.tariff_revision,
                        )

        rec = self._recovery.reconcile_hold_in_conn(
            conn,
            hold_id,
            late_receipt=gw_receipt,
            reason=event.reason,
            actual_windows=event.actual_windows,
            actor=actor,
        )
        final_rcpt = rec.receipt or gw_receipt
        if rec.idempotent:
            return GatewayReconciliationResult(
                event_id=event.event_id,
                attempt_id=event.attempt_id,
                provider_receipt_id=event.provider_receipt_id,
                status="duplicate",
                duplicate=True,
                idempotent=True,
                hold=rec.hold,
                receipt=final_rcpt,
                adjustment=rec.adjustment,
                final_amount_micros=final_rcpt.cost.amount_micros,
                delta_fee_micros=0,
                currency=final_rcpt.cost.currency,
                tariff_revision=final_rcpt.cost.tariff_revision,
                overrun=rec.overrun,
                overrun_reasons=rec.overrun_reasons,
                suspended_scopes=rec.suspended_scopes,
            )
        delta_fee = rec.adjustment.delta_fee_micros if rec.adjustment is not None else 0
        status = "settled" if hold.state in {"reserved", "started", "uncertain"} else "adjusted"
        return GatewayReconciliationResult(
            event_id=event.event_id,
            attempt_id=event.attempt_id,
            provider_receipt_id=event.provider_receipt_id,
            status=status,
            duplicate=False,
            idempotent=False,
            hold=rec.hold,
            receipt=final_rcpt,
            adjustment=rec.adjustment,
            final_amount_micros=final_rcpt.cost.amount_micros,
            delta_fee_micros=delta_fee,
            currency=final_rcpt.cost.currency,
            tariff_revision=final_rcpt.cost.tariff_revision,
            overrun=rec.overrun,
            overrun_reasons=rec.overrun_reasons,
            suspended_scopes=rec.suspended_scopes,
        )

    def _reconcile_standalone(
        self,
        conn: sqlite3.Connection,
        *,
        event: LiteLLMGatewayEvent,
        gw_receipt: UsageReceipt,
        pair_receipts: Sequence[UsageReceipt],
        now_iso: str,
        revision: int,
        actor: str,
    ) -> GatewayReconciliationResult:
        if not pair_receipts:
            stored, existed = store_receipt_in_tx(
                self._store,
                conn,
                receipt=gw_receipt,
                hold_id=None,
                recorded_at=now_iso,
                revision=revision,
                actor=actor,
                allow_supersede_for_provider=True,
            )
            fee = (
                stored.cost.amount_micros
                if stored.cost.funding_class == "cash_spend" and stored.cost.amount_micros is not None
                else 0
            )
            return GatewayReconciliationResult(
                event_id=event.event_id,
                attempt_id=event.attempt_id,
                provider_receipt_id=event.provider_receipt_id,
                status="duplicate" if existed else "recorded",
                duplicate=existed,
                idempotent=existed,
                hold=None,
                receipt=stored,
                adjustment=None,
                final_amount_micros=stored.cost.amount_micros,
                delta_fee_micros=0 if existed else fee,
                currency=stored.cost.currency,
                tariff_revision=stored.cost.tariff_revision,
            )

        best_existing = reconcile_receipt_records(pair_receipts)[0][0]
        if best_existing.cost == gw_receipt.cost and best_existing.tokens == gw_receipt.tokens:
            return GatewayReconciliationResult(
                event_id=event.event_id,
                attempt_id=event.attempt_id,
                provider_receipt_id=event.provider_receipt_id,
                status="duplicate",
                duplicate=True,
                idempotent=True,
                hold=None,
                receipt=best_existing,
                adjustment=None,
                final_amount_micros=best_existing.cost.amount_micros,
                delta_fee_micros=0,
                currency=best_existing.cost.currency,
                tariff_revision=best_existing.cost.tariff_revision,
            )

        if not should_supersede_receipt(best_existing, gw_receipt):
            return GatewayReconciliationResult(
                event_id=event.event_id,
                attempt_id=event.attempt_id,
                provider_receipt_id=event.provider_receipt_id,
                status="ignored_stale",
                duplicate=True,
                idempotent=True,
                hold=None,
                receipt=best_existing,
                adjustment=None,
                final_amount_micros=best_existing.cost.amount_micros,
                delta_fee_micros=0,
                currency=best_existing.cost.currency,
                tariff_revision=best_existing.cost.tariff_revision,
            )

        stored, existed = store_receipt_in_tx(
            self._store,
            conn,
            receipt=gw_receipt,
            hold_id=None,
            recorded_at=now_iso,
            revision=revision,
            actor=actor,
            allow_supersede_for_provider=True,
        )
        if existed:
            return GatewayReconciliationResult(
                event_id=event.event_id,
                attempt_id=event.attempt_id,
                provider_receipt_id=event.provider_receipt_id,
                status="duplicate",
                duplicate=True,
                idempotent=True,
                hold=None,
                receipt=stored,
                adjustment=None,
                final_amount_micros=stored.cost.amount_micros,
                delta_fee_micros=0,
                currency=stored.cost.currency,
                tariff_revision=stored.cost.tariff_revision,
            )
        old_fee = (
            best_existing.cost.amount_micros
            if best_existing.cost.funding_class == "cash_spend" and best_existing.cost.amount_micros is not None
            else 0
        )
        new_fee = (
            stored.cost.amount_micros
            if stored.cost.funding_class == "cash_spend" and stored.cost.amount_micros is not None
            else 0
        )
        delta_fee = new_fee - old_fee
        self._store.write_audit_event(
            conn,
            event_type="gateway_receipt_adjusted",
            actor=actor,
            entity_type="receipt",
            entity_id=stored.receipt_id,
            revision=revision,
            detail={
                "previous_receipt_id": best_existing.receipt_id,
                "attempt_id": event.attempt_id,
                "provider_receipt_id": event.provider_receipt_id,
                "delta_fee_micros": delta_fee,
                "currency": stored.cost.currency,
                "tariff_revision": stored.cost.tariff_revision,
            },
            created_at=now_iso,
        )
        return GatewayReconciliationResult(
            event_id=event.event_id,
            attempt_id=event.attempt_id,
            provider_receipt_id=event.provider_receipt_id,
            status="adjusted",
            duplicate=False,
            idempotent=False,
            hold=None,
            receipt=stored,
            adjustment=None,
            final_amount_micros=stored.cost.amount_micros,
            delta_fee_micros=delta_fee,
            currency=stored.cost.currency,
            tariff_revision=stored.cost.tariff_revision,
        )


@dataclass(frozen=True)
class LiteLLMDispatchResult:
    allowed: bool
    granted: bool
    dispatched: bool
    reason: str | None = None
    hold: HoldRecord | None = None
    released_hold: HoldRecord | None = None
    receipt: UsageReceipt | None = None
    settlement: SettlementResult | None = None
    provider_response: SimulatedProviderResponse | None = None
    routed_via_gateway: bool = False
    native_auth_preserved: bool = True
    earliest_retry_at: str | None = None


class LocalSpendingCheck(Protocol):
    def __call__(
        self,
        request: ReserveRequest,
        hold: HoldRecord,
    ) -> LocalSpendingDecision | tuple[bool, str | None] | bool: ...


GatewayProviderFn = Callable[[LiteLLMCallRequest, HoldRecord], SimulatedProviderResponse]


@dataclass(frozen=True)
class FundingClassBucket:
    currency: str
    tariff_revision: str | None
    free_allowance_micros: int = 0
    included_credits_micros: int = 0
    subscription_micros: int = 0
    cash_spend_micros: int = 0
    hypothetical_api_equivalent_micros: int = 0
    unknown_amount_counts: dict[str, int] = field(default_factory=dict)
    unknown_api_equivalent_count: int = 0
    receipt_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "tariff_revision": self.tariff_revision,
            "free_allowance_micros": self.free_allowance_micros,
            "included_credits_micros": self.included_credits_micros,
            "subscription_micros": self.subscription_micros,
            "cash_spend_micros": self.cash_spend_micros,
            "hypothetical_api_equivalent_micros": self.hypothetical_api_equivalent_micros,
            "unknown_amount_counts": dict(sorted(self.unknown_amount_counts.items())),
            "unknown_api_equivalent_count": self.unknown_api_equivalent_count,
            "receipt_count": self.receipt_count,
        }


@dataclass(frozen=True)
class FundingClassLedgerSummary:
    receipt_count: int
    deduplicated_receipt_count: int
    duplicate_count: int
    buckets: tuple[FundingClassBucket, ...]
    by_currency_and_tariff: dict[tuple[str, str | None], FundingClassBucket]

    def bucket(self, currency: str = "USD", tariff_revision: str | None = None) -> FundingClassBucket | None:
        return self.by_currency_and_tariff.get((currency, tariff_revision))

    def _sum_field(
        self,
        attr: str,
        currency: str,
        tariff_revision: str | None | _AllTariffsType,
    ) -> int:
        if not isinstance(tariff_revision, _AllTariffsType):
            bucket = self.by_currency_and_tariff.get((currency, tariff_revision))
            return int(getattr(bucket, attr)) if bucket is not None else 0
        return sum(
            int(getattr(b, attr))
            for b in self.buckets
            if b.currency == currency
        )

    def free_allowance_micros(
        self,
        currency: str = "USD",
        tariff_revision: str | None | _AllTariffsType = _ALL_TARIFFS,
    ) -> int:
        return self._sum_field("free_allowance_micros", currency, tariff_revision)

    def included_credits_micros(
        self,
        currency: str = "USD",
        tariff_revision: str | None | _AllTariffsType = _ALL_TARIFFS,
    ) -> int:
        return self._sum_field("included_credits_micros", currency, tariff_revision)

    def subscription_micros(
        self,
        currency: str = "USD",
        tariff_revision: str | None | _AllTariffsType = _ALL_TARIFFS,
    ) -> int:
        return self._sum_field("subscription_micros", currency, tariff_revision)

    def cash_spend_micros(
        self,
        currency: str = "USD",
        tariff_revision: str | None | _AllTariffsType = _ALL_TARIFFS,
    ) -> int:
        return self._sum_field("cash_spend_micros", currency, tariff_revision)

    def hypothetical_api_equivalent_micros(
        self,
        currency: str = "USD",
        tariff_revision: str | None | _AllTariffsType = _ALL_TARIFFS,
    ) -> int:
        return self._sum_field("hypothetical_api_equivalent_micros", currency, tariff_revision)

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_count": self.receipt_count,
            "deduplicated_receipt_count": self.deduplicated_receipt_count,
            "duplicate_count": self.duplicate_count,
            "buckets": [b.to_dict() for b in self.buckets],
        }


def summarize_funding_classes(receipts: Sequence[UsageReceipt]) -> FundingClassLedgerSummary:
    """Aggregate deduplicated receipts with strict separation by funding class, currency, and tariff."""
    deduped, duplicates = reconcile_receipt_records(receipts)
    accum: dict[tuple[str, str | None], dict[str, Any]] = {}

    for receipt in deduped:
        cost = receipt.cost
        currency = cost.currency or "UNKNOWN"
        key = (currency, cost.tariff_revision)
        entry = accum.get(key)
        if entry is None:
            entry = {
                "free_allowance": 0,
                "included_credits": 0,
                "subscription": 0,
                "cash_spend": 0,
                "hypothetical": 0,
                "unknown_amounts": {},
                "unknown_hypothetical": 0,
                "count": 0,
            }
            accum[key] = entry
        entry["count"] += 1
        if cost.amount_micros is None:
            unknowns: dict[str, int] = entry["unknown_amounts"]
            unknowns[cost.funding_class] = unknowns.get(cost.funding_class, 0) + 1
        else:
            entry[cost.funding_class] += cost.amount_micros
        if cost.hypothetical_api_equivalent_micros is None:
            entry["unknown_hypothetical"] += 1
        else:
            entry["hypothetical"] += cost.hypothetical_api_equivalent_micros

    buckets: list[FundingClassBucket] = []
    by_key: dict[tuple[str, str | None], FundingClassBucket] = {}
    for currency, tariff_rev in sorted(accum.keys(), key=lambda item: (item[0], item[1] or "")):
        entry = accum[(currency, tariff_rev)]
        bucket = FundingClassBucket(
            currency=currency,
            tariff_revision=tariff_rev,
            free_allowance_micros=int(entry["free_allowance"]),
            included_credits_micros=int(entry["included_credits"]),
            subscription_micros=int(entry["subscription"]),
            cash_spend_micros=int(entry["cash_spend"]),
            hypothetical_api_equivalent_micros=int(entry["hypothetical"]),
            unknown_amount_counts=dict(entry["unknown_amounts"]),
            unknown_api_equivalent_count=int(entry["unknown_hypothetical"]),
            receipt_count=int(entry["count"]),
        )
        buckets.append(bucket)
        by_key[(currency, tariff_rev)] = bucket

    return FundingClassLedgerSummary(
        receipt_count=len(receipts),
        deduplicated_receipt_count=len(deduped),
        duplicate_count=duplicates,
        buckets=tuple(buckets),
        by_currency_and_tariff=by_key,
    )


if TYPE_CHECKING:
    from ai_routing.offline.litellm import (
        LiteLLMAdapter as LiteLLMAdapter,
    )

__getattr__ = lazy_exports(
    litellm=(
        "LiteLLMAdapter",
    ),
)
