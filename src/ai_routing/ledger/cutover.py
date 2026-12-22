from __future__ import annotations

import datetime
import json
import math
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from ai_routing._compat import lazy_exports
from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_AUTHORITIES,
    ALLOWED_UNITS,
    CONTRACT_VERSION,
    ContractError,
    HoldRecord,
    OfflineAllocation,
    PoolState,
    ProtectedShare,
    ReserveResponse,
    UsageReceipt,
    assert_no_sensitive_payload,
    assert_write_schema_version,
    canonical_payload_hash,
)
from ai_routing.ledger.capabilities import _UNSET, _UnsetType
from ai_routing.ledger.errors import HoldNotFoundError, HoldStateError, IdempotencyConflictError
from ai_routing.ledger.receipts import require_cash_currency, store_receipt_in_tx
from ai_routing.ledger.recovery import (
    effective_fee_sum,
    effective_window_sum,
    activate_suspension,
    active_overrun_suspension_reason,
    settled_window_sum,
    sweep_expired_holds_in_conn,
)
from ai_routing.ledger.store import LedgerStore

_EPSILON = 1e-12
_ACTIVE_HOLD_STATES = ("reserved", "started", "uncertain")
_OPEN_OBLIGATION_STATES = frozenset({"open", "reserved", "started", "uncertain"})
_RECONCILED_OBLIGATION_STATES = frozenset({"reconciled", "settled", "released"})
_ALLOWED_OBLIGATION_STATES = _OPEN_OBLIGATION_STATES | _RECONCILED_OBLIGATION_STATES


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"Expected non-empty string for {name!r}")
    return value


def _validate_non_neg_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0.0:
        raise ContractError(f"Expected non-negative number for {name!r}")
    return float(value)


@dataclass(frozen=True)
class MirroredObligation:
    obligation_id: str
    client_id: str
    project_id: str
    pool_id: str
    run_id: str = ""
    work_unit_id: str = ""
    amount: float = 0.0
    unit: str = "percent"
    estimated_windows: dict[str, float] = field(default_factory=dict)
    fee_micros: int = 0
    state: str = "open"
    observed_at: str = ""
    reconciled_at: str | None = None
    receipt_id: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.obligation_id.strip():
            raise ContractError("MirroredObligation.obligation_id must not be empty")
        if not self.client_id.strip():
            raise ContractError("MirroredObligation.client_id must not be empty")
        if not self.project_id.strip():
            raise ContractError("MirroredObligation.project_id must not be empty")
        if not self.pool_id.strip():
            raise ContractError("MirroredObligation.pool_id must not be empty")
        if self.unit not in ALLOWED_UNITS:
            raise ContractError(f"Unsupported unit {self.unit!r}")
        if self.state not in _ALLOWED_OBLIGATION_STATES:
            raise ContractError(f"Unsupported mirrored obligation state {self.state!r}")
        if self.amount < 0.0:
            raise ContractError("MirroredObligation.amount must be non-negative")
        if self.fee_micros < 0:
            raise ContractError("MirroredObligation.fee_micros must be non-negative")

    @property
    def is_reconciled(self) -> bool:
        return self.state in _RECONCILED_OBLIGATION_STATES

    def to_dict(self) -> dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "client_id": self.client_id,
            "project_id": self.project_id,
            "pool_id": self.pool_id,
            "run_id": self.run_id,
            "work_unit_id": self.work_unit_id,
            "amount": self.amount,
            "unit": self.unit,
            "estimated_windows": dict(sorted(self.estimated_windows.items())),
            "fee_micros": self.fee_micros,
            "state": self.state,
            "observed_at": self.observed_at,
            "reconciled_at": self.reconciled_at,
            "receipt_id": self.receipt_id,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_pool_id: str | None = None) -> MirroredObligation:
        raw_pool = data.get("pool_id", default_pool_id)
        pool_id = _validate_non_empty_str(raw_pool, "pool_id")
        project_id = _validate_non_empty_str(data.get("project_id", data.get("client_id")), "project_id")
        client_id = _validate_non_empty_str(data.get("client_id", project_id), "client_id")
        raw_windows = data.get("estimated_windows", {})
        if not isinstance(raw_windows, Mapping):
            raise ContractError("MirroredObligation.estimated_windows must be a mapping")
        est_windows = {str(k): _validate_non_neg_float(v, f"estimated_windows[{k!r}]") for k, v in raw_windows.items()}
        fee_raw = data.get("fee_micros", 0)
        if isinstance(fee_raw, bool) or not isinstance(fee_raw, int) or fee_raw < 0:
            raise ContractError("MirroredObligation.fee_micros must be a non-negative int")
        return cls(
            obligation_id=_validate_non_empty_str(data.get("obligation_id"), "obligation_id"),
            client_id=client_id,
            project_id=project_id,
            pool_id=pool_id,
            run_id=str(data.get("run_id", "")),
            work_unit_id=str(data.get("work_unit_id", "")),
            amount=_validate_non_neg_float(data.get("amount", 0.0), "amount"),
            unit=str(data.get("unit", "percent")),
            estimated_windows=est_windows,
            fee_micros=fee_raw,
            state=str(data.get("state", "open")),
            observed_at=str(data.get("observed_at", "")),
            reconciled_at=str(data["reconciled_at"]) if data.get("reconciled_at") is not None else None,
            receipt_id=str(data["receipt_id"]) if data.get("receipt_id") is not None else None,
            reason=str(data["reason"]) if data.get("reason") is not None else None,
        )


@dataclass(frozen=True)
class MirrorObligationsResult:
    pool_id: str
    authority: str
    mirrored_count: int
    open_obligation_ids: tuple[str, ...]
    grants_made: int
    obligations: tuple[MirroredObligation, ...]
    snapshot_revision: int
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pool_id": self.pool_id,
            "authority": self.authority,
            "mirrored_count": self.mirrored_count,
            "open_obligation_ids": list(self.open_obligation_ids),
            "grants_made": self.grants_made,
            "obligations": [o.to_dict() for o in self.obligations],
            "snapshot_revision": self.snapshot_revision,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MirrorObligationsResult:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            pool_id=str(data["pool_id"]),
            authority=str(data["authority"]),
            mirrored_count=int(data["mirrored_count"]),
            open_obligation_ids=tuple(str(x) for x in data.get("open_obligation_ids", ())),
            grants_made=int(data["grants_made"]),
            obligations=tuple(MirroredObligation.from_dict(item) for item in data.get("obligations", ())),
            snapshot_revision=int(data["snapshot_revision"]),
        )


@dataclass(frozen=True)
class AuthorityStatus:
    pool_id: str
    entitlement_id: str
    authority: str
    active_authorities: tuple[str, ...]
    mirrored_open_count: int
    mirrored_reconciled_count: int
    open_shared_holds_count: int
    uncertain_shared_holds_count: int
    active_offline_allocations_count: int
    snapshot_revision: int
    updated_at: str
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pool_id": self.pool_id,
            "entitlement_id": self.entitlement_id,
            "authority": self.authority,
            "active_authorities": list(self.active_authorities),
            "mirrored_open_count": self.mirrored_open_count,
            "mirrored_reconciled_count": self.mirrored_reconciled_count,
            "open_shared_holds_count": self.open_shared_holds_count,
            "uncertain_shared_holds_count": self.uncertain_shared_holds_count,
            "active_offline_allocations_count": self.active_offline_allocations_count,
            "snapshot_revision": self.snapshot_revision,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AuthorityStatus:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            pool_id=str(data["pool_id"]),
            entitlement_id=str(data["entitlement_id"]),
            authority=str(data["authority"]),
            active_authorities=tuple(str(x) for x in data.get("active_authorities", ())),
            mirrored_open_count=int(data["mirrored_open_count"]),
            mirrored_reconciled_count=int(data["mirrored_reconciled_count"]),
            open_shared_holds_count=int(data["open_shared_holds_count"]),
            uncertain_shared_holds_count=int(data["uncertain_shared_holds_count"]),
            active_offline_allocations_count=int(data["active_offline_allocations_count"]),
            snapshot_revision=int(data["snapshot_revision"]),
            updated_at=str(data["updated_at"]),
        )


@dataclass(frozen=True)
class CutoverResult:
    pool_id: str
    previous_authority: str
    current_authority: str
    target_authority: str
    switched: bool
    reason: str | None = None
    snapshot_revision: int = 0
    unreconciled_obligation_ids: tuple[str, ...] = ()
    unreconciled_hold_ids: tuple[str, ...] = ()
    active_offline_allocation_ids: tuple[str, ...] = ()
    budget_increased: bool = False
    status: AuthorityStatus | None = None
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pool_id": self.pool_id,
            "previous_authority": self.previous_authority,
            "current_authority": self.current_authority,
            "target_authority": self.target_authority,
            "switched": self.switched,
            "reason": self.reason,
            "snapshot_revision": self.snapshot_revision,
            "unreconciled_obligation_ids": list(self.unreconciled_obligation_ids),
            "unreconciled_hold_ids": list(self.unreconciled_hold_ids),
            "active_offline_allocation_ids": list(self.active_offline_allocation_ids),
            "budget_increased": self.budget_increased,
            "status": self.status.to_dict() if self.status is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CutoverResult:
        raw_status = data.get("status")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            pool_id=str(data["pool_id"]),
            previous_authority=str(data["previous_authority"]),
            current_authority=str(data["current_authority"]),
            target_authority=str(data["target_authority"]),
            switched=bool(data["switched"]),
            reason=str(data["reason"]) if data.get("reason") is not None else None,
            snapshot_revision=int(data.get("snapshot_revision", 0)),
            unreconciled_obligation_ids=tuple(str(x) for x in data.get("unreconciled_obligation_ids", ())),
            unreconciled_hold_ids=tuple(str(x) for x in data.get("unreconciled_hold_ids", ())),
            active_offline_allocation_ids=tuple(str(x) for x in data.get("active_offline_allocation_ids", ())),
            budget_increased=bool(data.get("budget_increased", False)),
            status=AuthorityStatus.from_dict(raw_status) if isinstance(raw_status, Mapping) else None,
        )


class CutoverAndOfflineEngine:
    """Authority cutover migration and exclusive offline allocation engine."""

    def __init__(self, store: LedgerStore, *, clock: Clock | None = None) -> None:
        self._store = store
        self._clock: Clock = clock if clock is not None else SystemClock()

    def mirror_open_obligations(
        self,
        pool_id: str,
        obligations: Sequence[MirroredObligation | Mapping[str, Any]],
        *,
        actor: str = "service",
    ) -> MirrorObligationsResult:
        clean_pool_id = _validate_non_empty_str(pool_id, "pool_id")
        now_iso = self._clock.now_iso()
        parsed_list: list[MirroredObligation] = []
        for item in obligations:
            if isinstance(item, MirroredObligation):
                assert_no_sensitive_payload(item.to_dict())
                parsed = item
            else:
                assert_no_sensitive_payload(item)
                parsed = MirroredObligation.from_dict(item, default_pool_id=clean_pool_id)
            if parsed.pool_id != clean_pool_id:
                raise ContractError(
                    f"MirroredObligation {parsed.obligation_id!r} pool_id {parsed.pool_id!r} "
                    f"does not match target {clean_pool_id!r}"
                )
            if not parsed.observed_at:
                parsed = replace(parsed, observed_at=now_iso)
            else:
                parsed = replace(parsed, observed_at=format_utc(parse_utc(parsed.observed_at)))
            if parsed.is_reconciled and parsed.reconciled_at is None:
                parsed = replace(parsed, reconciled_at=now_iso)
            parsed_list.append(parsed)

        with self._store.transaction(write=True) as conn:
            pool_row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (clean_pool_id,)).fetchone()
            if pool_row is None:
                raise ContractError(f"Unknown pool {clean_pool_id!r}")
            pool = self._store.row_to_pool(conn, pool_row)
            if pool.authority != "mirror":
                raise HoldStateError(
                    f"Pool {clean_pool_id!r} must be in 'mirror' authority to mirror obligations "
                    f"(current: {pool.authority!r})"
                )

            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
            for ob in parsed_list:
                ob_hash = canonical_payload_hash(
                    {
                        "obligation_id": ob.obligation_id,
                        "client_id": ob.client_id,
                        "project_id": ob.project_id,
                        "pool_id": ob.pool_id,
                        "run_id": ob.run_id,
                        "work_unit_id": ob.work_unit_id,
                        "amount": ob.amount,
                        "unit": ob.unit,
                        "estimated_windows": dict(sorted(ob.estimated_windows.items())),
                        "fee_micros": ob.fee_micros,
                    }
                )
                existing_row = conn.execute(
                    "SELECT * FROM mirrored_obligations WHERE pool_id = ? AND obligation_id = ?",
                    (clean_pool_id, ob.obligation_id),
                ).fetchone()
                if existing_row is not None:
                    existing = self._row_to_mirrored_obligation(existing_row)
                    if str(existing_row["payload_hash"]) != ob_hash:
                        raise IdempotencyConflictError(
                            f"Mirrored obligation {ob.obligation_id!r} already exists with different attributes"
                        )
                    if existing.is_reconciled and not ob.is_reconciled:
                        raise HoldStateError(
                            f"Mirrored obligation {ob.obligation_id!r} is already reconciled in state {existing.state!r}"
                        )
                self._upsert_mirrored_obligation(conn, ob, ob_hash)

            self._store.write_audit_event(
                conn,
                event_type="mirrored_obligations_recorded",
                actor=actor,
                entity_type="pool",
                entity_id=clean_pool_id,
                revision=revision,
                detail={
                    "mirrored_count": len(parsed_list),
                    "grants_made": 0,
                    "obligation_ids": [o.obligation_id for o in parsed_list],
                },
                created_at=now_iso,
            )

            all_rows = conn.execute(
                "SELECT * FROM mirrored_obligations WHERE pool_id = ? ORDER BY observed_at, obligation_id",
                (clean_pool_id,),
            ).fetchall()
            all_obs = tuple(self._row_to_mirrored_obligation(r) for r in all_rows)
            open_ids = tuple(o.obligation_id for o in all_obs if not o.is_reconciled)
            return MirrorObligationsResult(
                pool_id=clean_pool_id,
                authority=pool.authority,
                mirrored_count=len(parsed_list),
                open_obligation_ids=open_ids,
                grants_made=0,
                obligations=tuple(parsed_list),
                snapshot_revision=revision,
            )

    def reconcile_mirrored_obligation(
        self,
        pool_id: str,
        obligation_id: str,
        *,
        receipt: UsageReceipt | Mapping[str, Any] | None = None,
        confirmed_unused: bool = False,
        reason: str = "",
        actor: str = "service",
    ) -> MirroredObligation:
        clean_pool_id = _validate_non_empty_str(pool_id, "pool_id")
        clean_ob_id = _validate_non_empty_str(obligation_id, "obligation_id")
        if confirmed_unused and receipt is not None:
            raise ContractError("Provide either confirmed_unused=True or receipt, not both")
        if not confirmed_unused and receipt is None:
            raise ContractError("reconcile_mirrored_obligation requires confirmed_unused=True or receipt")
        assert_no_sensitive_payload({"pool_id": clean_pool_id, "obligation_id": clean_ob_id, "reason": reason})

        parsed_receipt: UsageReceipt | None = None
        if receipt is not None:
            if isinstance(receipt, UsageReceipt):
                raw = receipt.to_dict()
                assert_write_schema_version(raw)
                assert_no_sensitive_payload(raw)
                parsed_receipt = receipt
            else:
                assert_write_schema_version(receipt)
                assert_no_sensitive_payload(receipt)
                parsed_receipt = UsageReceipt.from_dict(receipt, strict_write=True)

        with self._store.transaction(write=True) as conn:
            now_iso = self._clock.now_iso()
            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
            row = conn.execute(
                "SELECT * FROM mirrored_obligations WHERE pool_id = ? AND obligation_id = ?",
                (clean_pool_id, clean_ob_id),
            ).fetchone()
            if row is None:
                raise HoldNotFoundError(
                    f"Unknown mirrored obligation {clean_ob_id!r} on pool {clean_pool_id!r}"
                )
            ob = self._row_to_mirrored_obligation(row)
            ob_hash = str(row["payload_hash"])

            if ob.is_reconciled:
                if confirmed_unused and ob.state == "released":
                    return ob
                if parsed_receipt is not None and ob.state == "settled" and ob.receipt_id == parsed_receipt.receipt_id:
                    return ob
                raise HoldStateError(
                    f"Mirrored obligation {clean_ob_id!r} already reconciled in state {ob.state!r}"
                )

            if confirmed_unused:
                updated = replace(
                    ob,
                    state="released",
                    reconciled_at=now_iso,
                    reason=reason or "confirmed_unused",
                )
            else:
                assert parsed_receipt is not None
                if parsed_receipt.project_id != ob.project_id:
                    raise ContractError(
                        f"Receipt project_id {parsed_receipt.project_id!r} does not match obligation project_id {ob.project_id!r}"
                    )
                if parsed_receipt.pool_id != clean_pool_id:
                    raise ContractError(
                        f"Receipt pool_id {parsed_receipt.pool_id!r} does not match pool_id {clean_pool_id!r}"
                    )
                stored_receipt, _ = store_receipt_in_tx(
                    self._store,
                    conn,
                    receipt=parsed_receipt,
                    hold_id=None,
                    recorded_at=now_iso,
                    revision=revision,
                    actor=actor,
                )
                updated = replace(
                    ob,
                    state="settled",
                    reconciled_at=now_iso,
                    receipt_id=stored_receipt.receipt_id,
                    reason=reason or "settled_before_cutover",
                )

            self._upsert_mirrored_obligation(conn, updated, ob_hash)
            self._store.write_audit_event(
                conn,
                event_type="mirrored_obligation_reconciled",
                actor=actor,
                entity_type="mirrored_obligation",
                entity_id=clean_ob_id,
                revision=revision,
                detail={
                    "pool_id": clean_pool_id,
                    "state": updated.state,
                    "receipt_id": updated.receipt_id,
                    "reason": updated.reason,
                },
                created_at=now_iso,
            )
            return updated

    def get_authority_status(self, pool_id: str) -> AuthorityStatus:
        clean_pool_id = _validate_non_empty_str(pool_id, "pool_id")
        with self._store.transaction(write=False) as conn:
            return self._build_authority_status(conn, clean_pool_id, updated_at=self._clock.now_iso())

    def allocate_offline(
        self,
        pool_id: str,
        worker_id: str,
        project_id: str,
        amount: float,
        unit: str,
        ttl_seconds: int,
        *,
        idempotency_key: str | None = None,
        currency: str | None | _UnsetType = _UNSET,
        actor: str = "service",
    ) -> OfflineAllocation:
        clean_pool_id = _validate_non_empty_str(pool_id, "pool_id")
        clean_worker_id = _validate_non_empty_str(worker_id, "worker_id")
        clean_project_id = _validate_non_empty_str(project_id, "project_id")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(float(amount)) or float(amount) <= 0.0:
            raise ContractError("Offline allocation amount must be a positive finite number")
        alloc_amount = float(amount)
        if unit not in ALLOWED_UNITS:
            raise ContractError(f"Unsupported unit {unit!r}")
        if unit == "usd_micros":
            if isinstance(currency, _UnsetType):
                raise ContractError("Currency is required for cash_spend offline allocation")
            require_cash_currency(currency, context="cash_spend offline allocation")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
            raise ContractError("ttl_seconds must be a positive integer")
        if idempotency_key is not None and not idempotency_key.strip():
            raise ContractError("idempotency_key must not be empty when provided")
        assert_no_sensitive_payload(
            {
                "pool_id": clean_pool_id,
                "worker_id": clean_worker_id,
                "project_id": clean_project_id,
                "unit": unit,
                "idempotency_key": idempotency_key,
            }
        )
        hash_payload: dict[str, Any] = {
            "pool_id": clean_pool_id,
            "worker_id": clean_worker_id,
            "project_id": clean_project_id,
            "amount": alloc_amount,
            "unit": unit,
            "ttl_seconds": ttl_seconds,
        }
        if not isinstance(currency, _UnsetType):
            hash_payload["currency"] = currency
        req_hash = canonical_payload_hash(hash_payload)

        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            current_rev = int(self._store.read_meta(conn).get("snapshot_revision", "0"))

            if idempotency_key is not None:
                existing_idem = conn.execute(
                    "SELECT * FROM offline_allocations WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing_idem is not None:
                    if str(existing_idem["payload_hash"] or "") != req_hash:
                        raise IdempotencyConflictError(
                            f"Offline allocation idempotency_key {idempotency_key!r} conflicts with prior payload"
                        )
                    return OfflineAllocation(
                        allocation_id=str(existing_idem["allocation_id"]),
                        pool_id=str(existing_idem["pool_id"]),
                        worker_id=str(existing_idem["worker_id"]),
                        project_id=str(existing_idem["project_id"]),
                        amount=float(existing_idem["allocated_amount"]),
                        unit=str(existing_idem["unit"]),
                        consumed=float(existing_idem["consumed_amount"]),
                        expires_at=str(existing_idem["expires_at"]),
                        exclusive=bool(existing_idem["exclusive"]),
                    )

            sweep_expired_holds_in_conn(
                self._store,
                conn,
                now=now,
                now_iso=now_iso,
                revision=current_rev,
                actor=actor,
            )

            pool_row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (clean_pool_id,)).fetchone()
            if pool_row is None:
                raise ContractError(f"Unknown pool {clean_pool_id!r}")
            pool = self._store.row_to_pool(conn, pool_row)

            if pool.authority != "shared":
                raise HoldStateError(
                    f"Cannot allocate offline capacity from pool {clean_pool_id!r} in authority {pool.authority!r} (pool_not_shared_authority)"
                )

            entitlement_pools = tuple(
                self._store.row_to_pool(conn, r)
                for r in conn.execute(
                    "SELECT * FROM pools WHERE entitlement_id = ? ORDER BY sort_order, pool_id",
                    (pool.entitlement_id,),
                ).fetchall()
            )
            entitlement_pool_ids = tuple(p.pool_id for p in entitlement_pools)
            active_holds = self._load_active_holds(conn, entitlement_pool_ids)
            protected_shares = self._load_protected_shares(conn, entitlement_pools)

            limit_row = conn.execute(
                "SELECT * FROM project_limits WHERE project_id = ?",
                (clean_project_id,),
            ).fetchone()
            if limit_row is None:
                raise ContractError(f"Missing project_limit for {clean_project_id!r}")
            limit = self._store.row_to_project_limit(limit_row)

            if limit.allowed_providers and pool.provider not in limit.allowed_providers:
                raise HoldStateError(f"Provider {pool.provider!r} is not allowed for project {clean_project_id!r}")

            is_paid_pool = pool.kind == "api_budget" or unit == "usd_micros"
            overrun_reason = active_overrun_suspension_reason(
                self._store,
                conn,
                pool=pool,
                entitlement_pool_ids=entitlement_pool_ids,
                project_id=clean_project_id,
                is_paid_request=is_paid_pool,
            )
            if overrun_reason is not None:
                raise HoldStateError(overrun_reason)

            if unit == "usd_micros":
                if limit.max_cash_micros is None:
                    raise HoldStateError("unknown_paid_ceiling")
                if not isinstance(currency, _UnsetType):
                    alloc_currency = require_cash_currency(currency, context="cash_spend offline allocation")
                    if alloc_currency != limit.currency:
                        raise ContractError(
                            f"Currency mismatch: allocation currency {alloc_currency!r} "
                            f"does not match project currency {limit.currency!r}"
                        )
                spent_cash = self._store.project_cash_spent(conn, clean_project_id, limit.currency)
                proj_holds = conn.execute(
                    "SELECT * FROM holds WHERE project_id = ? AND state IN (?, ?, ?)",
                    (clean_project_id, *_ACTIVE_HOLD_STATES),
                ).fetchall()
                reserved_cash = effective_fee_sum([
                    self._store.row_to_hold(r) for r in proj_holds if r["currency"] == limit.currency
                ])
                offline_cash = self._store.active_offline_cash_micros(conn, project_id=clean_project_id, now=now)
                if spent_cash + reserved_cash + offline_cash + int(round(alloc_amount)) > limit.max_cash_micros:
                    raise HoldStateError("cash_budget_exceeded")

            matching_windows = [w for w in pool.windows if w.unit == unit]
            if not matching_windows and not (unit == "usd_micros" and pool.kind == "api_budget" and not pool.windows):
                raise ContractError(f"Pool {clean_pool_id!r} has no window in unit {unit!r}")

            for window in matching_windows:
                if window.freshness == "missing" or window.remaining is None:
                    raise HoldStateError("window_remaining_unknown")
                if window.resets_at is not None and now >= parse_utc(window.resets_at):
                    raise HoldStateError("window_reading_expired")

                if window.freshness == "expired":
                    raise HoldStateError("window_reading_expired")
                if window.freshness == "stale" or now > parse_utc(window.observed_at) + datetime.timedelta(
                    seconds=window.validity_seconds
                ):
                    raise HoldStateError("window_reading_stale")
                active_sum = effective_window_sum(active_holds, window.window_id)
                settled_sum = settled_window_sum(self._store, conn, entitlement_pool_ids, window.window_id)
                protected_sum = sum(
                    share.amount
                    for share in protected_shares.values()
                    if share.unit == window.unit
                    and share.converted_hold_id is None
                    and (share.expires_at is None or now < parse_utc(share.expires_at))
                )
                offline_sum = self._store.active_offline_unit_sum(
                    entitlement_pools,
                    unit=window.unit,
                    now=now,
                )
                usable = window.remaining - pool.safety_margin - active_sum - settled_sum - protected_sum - offline_sum
                if usable + _EPSILON < alloc_amount:
                    raise HoldStateError("insufficient_window_capacity")

                if pool.pool_id in limit.pool_caps:
                    cap = limit.pool_caps[pool.pool_id]
                    proj_holds = [h for h in active_holds if h.project_id == clean_project_id]
                    settled_cap = settled_window_sum(
                        self._store,
                        conn,
                        entitlement_pool_ids,
                        window.window_id,
                        project_id=clean_project_id,
                    )
                    offline_cap = self._store.active_offline_unit_sum(
                        entitlement_pools,
                        unit=window.unit,
                        now=now,
                        project_id=clean_project_id,
                    )
                    used_cap = effective_window_sum(proj_holds, window.window_id) + settled_cap + offline_cap
                    if used_cap + alloc_amount > cap + _EPSILON:
                        raise HoldStateError("project_pool_cap_exceeded")

            expires_at = format_utc(now + datetime.timedelta(seconds=ttl_seconds))
            allocation = OfflineAllocation(
                allocation_id=f"off-{uuid.uuid4().hex[:16]}",
                pool_id=pool.pool_id,
                worker_id=clean_worker_id,
                project_id=clean_project_id,
                amount=alloc_amount,
                unit=unit,
                consumed=0.0,
                expires_at=expires_at,
                exclusive=True,
            )
            reading_seq = self._store.get_pool_reading_seq(conn, pool.pool_id)
            conn.execute(
                """
                INSERT INTO offline_allocations(
                    allocation_id, pool_id, entitlement_id, worker_id, project_id,
                    allocated_amount, unit, consumed_amount, released_amount,
                    expires_at, exclusive, status, reading_seq_at_alloc,
                    idempotency_key, payload_hash, created_at, reconciled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, ?, 1, 'active', ?, ?, ?, ?, NULL)
                """,
                (
                    allocation.allocation_id,
                    pool.pool_id,
                    pool.entitlement_id,
                    clean_worker_id,
                    clean_project_id,
                    alloc_amount,
                    unit,
                    expires_at,
                    reading_seq,
                    idempotency_key,
                    req_hash,
                    now_iso,
                ),
            )
            next_rev = current_rev + 1
            self._store.write_meta(conn, "snapshot_revision", str(next_rev))
            self._store.write_audit_event(
                conn,
                event_type="offline_allocation_created",
                actor=actor,
                entity_type="offline_allocation",
                entity_id=allocation.allocation_id,
                revision=next_rev,
                detail={
                    "pool_id": pool.pool_id,
                    "worker_id": clean_worker_id,
                    "project_id": clean_project_id,
                    "amount": alloc_amount,
                    "unit": unit,
                    "expires_at": expires_at,
                },
                created_at=now_iso,
            )
            return allocation

    def _load_active_holds(self, conn: sqlite3.Connection, pool_ids: tuple[str, ...]) -> tuple[HoldRecord, ...]:
        if not pool_ids:
            return ()
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT * FROM holds WHERE pool_id IN ({placeholders}) AND state IN (?, ?, ?) ORDER BY created_at, hold_id",
            (*pool_ids, *_ACTIVE_HOLD_STATES),
        ).fetchall()
        return tuple(self._store.row_to_hold(r) for r in rows)

    def _load_protected_shares(
        self,
        conn: sqlite3.Connection,
        entitlement_pools: tuple[PoolState, ...],
    ) -> dict[str, ProtectedShare]:
        pool_ids = tuple(p.pool_id for p in entitlement_pools)
        shares: dict[str, ProtectedShare] = {}
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT * FROM protected_shares WHERE pool_id IN ({placeholders}) ORDER BY sort_order, share_id",
            pool_ids,
        ).fetchall()
        for row in rows:
            share = self._store.row_to_protected_share(row)
            shares[share.share_id] = share
        return shares

    def replay_offline_receipts(
        self,
        allocation_id: str,
        receipts: Sequence[OfflineConsumptionReceipt | UsageReceipt | Mapping[str, Any]],
        *,
        release_unused: bool = True,
        actor: str = "worker",
    ) -> OfflineReplayResult:
        clean_alloc_id = _validate_non_empty_str(allocation_id, "allocation_id")

        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            current_rev = int(self._store.read_meta(conn).get("snapshot_revision", "0"))

            alloc_row = conn.execute(
                "SELECT * FROM offline_allocations WHERE allocation_id = ?",
                (clean_alloc_id,),
            ).fetchone()
            if alloc_row is None:
                raise HoldNotFoundError(f"Unknown offline allocation {clean_alloc_id!r}")

            alloc_pool_id = str(alloc_row["pool_id"])
            alloc_worker_id = str(alloc_row["worker_id"])
            alloc_project_id = str(alloc_row["project_id"])
            allocated_amount = float(alloc_row["allocated_amount"])
            alloc_unit = str(alloc_row["unit"])
            prev_consumed = float(alloc_row["consumed_amount"])
            prev_released = float(alloc_row["released_amount"])
            prev_status = str(alloc_row["status"])
            reading_seq_at_alloc = int(alloc_row["reading_seq_at_alloc"])

            pool_row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (alloc_pool_id,)).fetchone()
            if pool_row is None:
                raise ContractError(f"Unknown pool {alloc_pool_id!r}")
            pool = self._store.row_to_pool(conn, pool_row)
            current_seq = self._store.get_pool_reading_seq(conn, pool.pool_id)

            parsed_items = [
                self._parse_replay_item(
                    item,
                    allocation_id=clean_alloc_id,
                    alloc_unit=alloc_unit,
                    worker_id=alloc_worker_id,
                    alloc_project_id=alloc_project_id,
                    alloc_pool_id=alloc_pool_id,
                )
                for item in receipts
            ]

            newly_applied_count = 0
            duplicate_count = 0
            newly_consumed = 0.0
            replayed_ids: list[str] = []

            limit_row = conn.execute(
                "SELECT currency FROM project_limits WHERE project_id = ?",
                (alloc_project_id,),
            ).fetchone()
            project_currency = str(limit_row["currency"]) if limit_row is not None else None
            for usage_receipt, item_amount, item_windows, owner in parsed_items:
                if alloc_unit == "usd_micros" or usage_receipt.cost.funding_class == "cash_spend":
                    rcpt_curr = require_cash_currency(
                        usage_receipt.cost.currency,
                        context="cash_spend offline receipt",
                    )
                    if project_currency is not None and rcpt_curr != project_currency:
                        raise ContractError(
                            f"Currency mismatch: receipt currency {rcpt_curr!r} "
                            f"does not match project currency {project_currency!r}"
                        )
                if usage_receipt.source.startswith("offline-wallet:"):
                    owner = usage_receipt.source.removeprefix("offline-wallet:")
                if owner != alloc_worker_id:
                    raise ContractError("Offline receipt worker_id does not match allocation")
                item_hash = canonical_payload_hash(
                    {
                        "receipt": self._comparable_receipt_dict(usage_receipt),
                        "amount": item_amount,
                        "window_usage": dict(sorted(item_windows.items())),
                    }
                )
                existing_replay = conn.execute(
                    """
                    SELECT receipt_id, payload_hash FROM offline_replayed_receipts
                    WHERE allocation_id = ? AND (receipt_id = ? OR idempotency_key = ?)
                    """,
                    (clean_alloc_id, usage_receipt.receipt_id, usage_receipt.idempotency_key),
                ).fetchone()
                if existing_replay is not None:
                    if str(existing_replay["payload_hash"]) != item_hash:
                        raise IdempotencyConflictError(
                            f"Offline replay receipt {usage_receipt.receipt_id!r} conflicts with prior payload"
                        )
                    duplicate_count += 1
                    rid = str(existing_replay["receipt_id"])
                    if rid not in replayed_ids:
                        replayed_ids.append(rid)
                    continue

                stored_receipt, already_in_receipts = store_receipt_in_tx(
                    self._store,
                    conn,
                    receipt=usage_receipt,
                    hold_id=None,
                    recorded_at=now_iso,
                    revision=current_rev,
                    actor=actor,
                )
                if already_in_receipts:
                    already_settled = conn.execute(
                        "SELECT 1 FROM hold_settlements WHERE receipt_id = ? LIMIT 1",
                        (stored_receipt.receipt_id,),
                    ).fetchone()
                    if already_settled is not None:
                        duplicate_count += 1
                        if stored_receipt.receipt_id not in replayed_ids:
                            replayed_ids.append(stored_receipt.receipt_id)
                        continue

                effective_windows = (
                    item_windows
                    if item_windows
                    else {w.window_id: item_amount for w in pool.windows if w.unit == alloc_unit}
                )
                receipt_obs_dt = parse_utc(stored_receipt.observed_at)
                absorbed = {
                    w.window_id for w in pool.windows
                    if self._store.get_window_reading_seq(conn, pool.pool_id, w.window_id) > reading_seq_at_alloc
                    and parse_utc(w.observed_at) >= receipt_obs_dt
                }
                pending_windows = {k: v for k, v in effective_windows.items() if k not in absorbed}

                fee_micros = (
                    stored_receipt.cost.amount_micros
                    if stored_receipt.cost.funding_class == "cash_spend" and stored_receipt.cost.amount_micros is not None
                    else 0
                )
                conn.execute(
                    """
                    INSERT INTO hold_settlements(
                        hold_id, pool_id, project_id, receipt_id, fee_micros, currency,
                        windows_json, pool_reading_seq, overrun, settled_via, settled_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'offline_replay', ?)
                    """,
                    (
                        f"offline:{clean_alloc_id}:{stored_receipt.receipt_id}",
                        pool.pool_id,
                        alloc_project_id,
                        stored_receipt.receipt_id,
                        fee_micros,
                        stored_receipt.cost.currency,
                        json.dumps(dict(sorted(pending_windows.items())), separators=(",", ":")),
                        current_seq,
                        1 if (prev_consumed + newly_consumed + item_amount > allocated_amount + _EPSILON) else 0,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO offline_replayed_receipts(
                        allocation_id, receipt_id, idempotency_key, payload_hash,
                        consumed_amount, window_usage_json, replayed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_alloc_id,
                        stored_receipt.receipt_id,
                        stored_receipt.idempotency_key,
                        item_hash,
                        item_amount,
                        json.dumps(dict(sorted(effective_windows.items())), separators=(",", ":")),
                        now_iso,
                    ),
                )
                newly_consumed += item_amount
                newly_applied_count += 1
                replayed_ids.append(stored_receipt.receipt_id)

            total_consumed = round(prev_consumed + newly_consumed, 6)
            overrun = total_consumed > allocated_amount + _EPSILON
            if overrun and newly_applied_count:
                activate_suspension(
                    conn, scope="pool", entitlement_id=pool.entitlement_id, pool_id=pool.pool_id,
                    project_id=None, window_id=None, reason="pool_overrun_suspended",
                    hold_id=f"offline:{clean_alloc_id}", pool_reading_seq=current_seq, created_at=now_iso,
                )
            should_release = release_unused or prev_status == "reconciled"
            new_status = "reconciled" if should_release else prev_status
            unused_released = round(max(0.0, allocated_amount - total_consumed), 6) if should_release else prev_released
            new_exclusive = 0 if should_release else int(alloc_row["exclusive"])
            reconciled_at = (
                str(alloc_row["reconciled_at"])
                if alloc_row["reconciled_at"] is not None
                else (now_iso if should_release else None)
            )

            mutated = newly_applied_count > 0 or new_status != prev_status
            if mutated:
                conn.execute(
                    """
                    UPDATE offline_allocations
                    SET consumed_amount = ?,
                        released_amount = ?,
                        exclusive = ?,
                        status = ?,
                        reconciled_at = ?
                    WHERE allocation_id = ?
                    """,
                    (
                        total_consumed,
                        unused_released,
                        new_exclusive,
                        new_status,
                        reconciled_at,
                        clean_alloc_id,
                    ),
                )
                next_rev = current_rev + 1
                self._store.write_meta(conn, "snapshot_revision", str(next_rev))
                self._store.write_audit_event(
                    conn,
                    event_type="offline_receipts_replayed",
                    actor=actor,
                    entity_type="offline_allocation",
                    entity_id=clean_alloc_id,
                    revision=next_rev,
                    detail={
                        "pool_id": alloc_pool_id,
                        "worker_id": alloc_worker_id,
                        "newly_applied_count": newly_applied_count,
                        "duplicate_count": duplicate_count,
                        "total_consumed": total_consumed,
                        "unused_released": unused_released,
                        "status": new_status,
                        "overrun": overrun,
                    },
                    created_at=now_iso,
                )
            else:
                next_rev = current_rev

            return OfflineReplayResult(
                allocation_id=clean_alloc_id,
                pool_id=alloc_pool_id,
                worker_id=alloc_worker_id,
                project_id=alloc_project_id,
                allocated_amount=allocated_amount,
                newly_applied_count=newly_applied_count,
                duplicate_count=duplicate_count,
                total_consumed=total_consumed,
                unused_released=unused_released,
                unit=alloc_unit,
                overrun=overrun,
                status=new_status,
                idempotent=not mutated,
                replayed_receipt_ids=tuple(replayed_ids),
                snapshot_revision=next_rev,
            )

    def _parse_replay_item(
        self,
        item: OfflineConsumptionReceipt | UsageReceipt | Mapping[str, Any],
        *,
        allocation_id: str,
        alloc_unit: str,
        worker_id: str,
        alloc_project_id: str,
        alloc_pool_id: str,
    ) -> tuple[UsageReceipt, float, dict[str, float], str | None]:
        window_usage: dict[str, float] = {}
        explicit_amount: float | None = None

        owner = item.worker_id if isinstance(item, OfflineConsumptionReceipt) else (
            item.get("worker_id") if isinstance(item, Mapping) else None
        )
        if owner is not None and owner != worker_id:
            raise ContractError("Offline receipt worker_id does not match allocation")
        if isinstance(item, OfflineConsumptionReceipt):
            assert_no_sensitive_payload(item.to_dict())
            if item.allocation_id != allocation_id:
                raise ContractError(
                    f"OfflineConsumptionReceipt allocation_id {item.allocation_id!r} does not match {allocation_id!r}"
                )
            usage_receipt = item.receipt
            explicit_amount = item.amount
            window_usage = dict(item.window_usage)
        elif isinstance(item, UsageReceipt):
            assert_write_schema_version(item.to_dict())
            assert_no_sensitive_payload(item.to_dict())
            usage_receipt = item
        elif isinstance(item, Mapping):
            assert_no_sensitive_payload(item)
            if "receipt" in item and isinstance(item["receipt"], Mapping):
                parsed_entry = OfflineConsumptionReceipt.from_dict(item)
                if parsed_entry.allocation_id != allocation_id:
                    raise ContractError(
                        f"OfflineConsumptionReceipt allocation_id {parsed_entry.allocation_id!r} does not match {allocation_id!r}"
                    )
                usage_receipt = parsed_entry.receipt
                explicit_amount = parsed_entry.amount
                window_usage = dict(parsed_entry.window_usage)
            else:
                assert_write_schema_version(item)
                usage_receipt = UsageReceipt.from_dict(item, strict_write=True)
                if "consumed_amount" in item:
                    explicit_amount = _validate_non_neg_float(item["consumed_amount"], "consumed_amount")
                elif "amount" in item:
                    explicit_amount = _validate_non_neg_float(item["amount"], "amount")
                if "window_usage" in item and isinstance(item["window_usage"], Mapping):
                    window_usage = {
                        str(k): _validate_non_neg_float(v, f"window_usage[{k!r}]")
                        for k, v in item["window_usage"].items()
                    }
        else:
            raise ContractError(f"Unsupported offline replay item type {type(item).__name__}")

        if usage_receipt.project_id != alloc_project_id:
            raise ContractError(
                f"Offline receipt project_id {usage_receipt.project_id!r} does not match allocation project {alloc_project_id!r}"
            )
        if usage_receipt.pool_id != alloc_pool_id:
            raise ContractError(
                f"Offline receipt pool_id {usage_receipt.pool_id!r} does not match allocation pool {alloc_pool_id!r}"
            )

        if explicit_amount is None:
            if window_usage:
                explicit_amount = max(window_usage.values())
            elif alloc_unit == "usd_micros":
                if usage_receipt.cost.amount_micros is None:
                    raise ContractError("Offline usd_micros receipt must specify cost.amount_micros or amount")
                explicit_amount = float(usage_receipt.cost.amount_micros)
            elif alloc_unit == "tokens":
                total_tokens = usage_receipt.tokens.computed_total()
                if total_tokens is None:
                    raise ContractError("Offline tokens receipt must specify token counts or amount")
                explicit_amount = float(total_tokens)
            elif alloc_unit == "requests":
                explicit_amount = 1.0
            else:
                raise ContractError(
                    f"Offline receipt in unit {alloc_unit!r} requires explicit consumed amount or OfflineConsumptionReceipt"
                )

        return usage_receipt, explicit_amount, window_usage, owner

    def _comparable_receipt_dict(self, receipt: UsageReceipt) -> dict[str, Any]:
        raw = receipt.to_dict()
        raw["hold_id"] = None
        return raw

    def cutover_pool(
        self,
        pool_id: str,
        target_authority: str,
        *,
        allow_budget_increase: bool = False,
        actor: str = "service",
    ) -> CutoverResult:
        clean_pool_id = _validate_non_empty_str(pool_id, "pool_id")
        if target_authority not in ALLOWED_AUTHORITIES:
            raise ContractError(f"Unsupported pool authority {target_authority!r}")

        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            pool_row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (clean_pool_id,)).fetchone()
            if pool_row is None:
                raise ContractError(f"Unknown pool {clean_pool_id!r}")
            pool = self._store.row_to_pool(conn, pool_row)
            current_rev = int(self._store.read_meta(conn).get("snapshot_revision", "0"))

            sweep_expired_holds_in_conn(
                self._store,
                conn,
                now=now,
                now_iso=now_iso,
                revision=current_rev,
                actor=actor,
            )

            previous_authority = pool.authority
            if allow_budget_increase:
                return self._refuse_cutover(
                    conn,
                    pool_id=clean_pool_id,
                    previous_authority=previous_authority,
                    target_authority=target_authority,
                    reason="automatic_budget_increase_forbidden",
                    revision=current_rev,
                    now_iso=now_iso,
                    actor=actor,
                )

            siblings = tuple(row["pool_id"] for row in conn.execute(
                "SELECT pool_id FROM pools WHERE entitlement_id=? ORDER BY pool_id", (pool.entitlement_id,)
            ))
            open_ob_ids = tuple(i for pid in siblings for i in self._open_obligation_ids(conn, pid))
            open_hold_ids = tuple(i for pid in siblings for i in self._open_hold_ids(conn, pid))
            active_offline_ids = tuple(i for pid in siblings for i in self._active_offline_allocation_ids(conn, pid))

            if target_authority == "shared" and (open_ob_ids or open_hold_ids):
                return self._refuse_cutover(
                    conn,
                    pool_id=clean_pool_id,
                    previous_authority=previous_authority,
                    target_authority=target_authority,
                    reason="unreconciled_holds_present",
                    revision=current_rev,
                    now_iso=now_iso,
                    actor=actor,
                    unreconciled_obligation_ids=open_ob_ids,
                    unreconciled_hold_ids=open_hold_ids,
                )
            if target_authority in {"local", "mirror"} and (open_hold_ids or active_offline_ids):
                return self._refuse_cutover(
                    conn,
                    pool_id=clean_pool_id,
                    previous_authority=previous_authority,
                    target_authority=target_authority,
                    reason="unreconciled_shared_holds_present",
                    revision=current_rev,
                    now_iso=now_iso,
                    actor=actor,
                    unreconciled_hold_ids=open_hold_ids,
                    active_offline_allocation_ids=active_offline_ids,
                )
            if target_authority == "local" and open_ob_ids:
                return self._refuse_cutover(
                    conn,
                    pool_id=clean_pool_id,
                    previous_authority=previous_authority,
                    target_authority=target_authority,
                    reason="unreconciled_holds_present",
                    revision=current_rev,
                    now_iso=now_iso,
                    actor=actor,
                    unreconciled_obligation_ids=open_ob_ids,
                )

            if target_authority == previous_authority and not conn.execute(
                "SELECT 1 FROM pools WHERE entitlement_id=? AND authority<>?", (pool.entitlement_id, target_authority)
            ).fetchone():
                status = self._build_authority_status(conn, clean_pool_id, updated_at=now_iso)
                return CutoverResult(
                    pool_id=clean_pool_id,
                    previous_authority=previous_authority,
                    current_authority=previous_authority,
                    target_authority=target_authority,
                    switched=True,
                    reason=None,
                    snapshot_revision=current_rev,
                    budget_increased=False,
                    status=status,
                )

            conn.execute(
                "UPDATE pools SET authority=? WHERE entitlement_id=?", (target_authority, pool.entitlement_id)
            )
            next_rev = current_rev + 1
            self._store.write_meta(conn, "snapshot_revision", str(next_rev))
            self._store.write_audit_event(
                conn,
                event_type="pool_authority_switched",
                actor=actor,
                entity_type="pool",
                entity_id=clean_pool_id,
                revision=next_rev,
                detail={
                    "previous_authority": previous_authority,
                    "current_authority": target_authority,
                    "budget_increased": False,
                },
                created_at=now_iso,
            )
            status = self._build_authority_status(conn, clean_pool_id, updated_at=now_iso)
            return CutoverResult(
                pool_id=clean_pool_id,
                previous_authority=previous_authority,
                current_authority=target_authority,
                target_authority=target_authority,
                switched=True,
                reason=None,
                snapshot_revision=next_rev,
                budget_increased=False,
                status=status,
            )

    def _refuse_cutover(
        self,
        conn: sqlite3.Connection,
        *,
        pool_id: str,
        previous_authority: str,
        target_authority: str,
        reason: str,
        revision: int,
        now_iso: str,
        actor: str,
        unreconciled_obligation_ids: tuple[str, ...] = (),
        unreconciled_hold_ids: tuple[str, ...] = (),
        active_offline_allocation_ids: tuple[str, ...] = (),
    ) -> CutoverResult:
        status = self._build_authority_status(conn, pool_id, updated_at=now_iso)
        self._store.write_audit_event(
            conn,
            event_type="pool_cutover_refused",
            actor=actor,
            entity_type="pool",
            entity_id=pool_id,
            revision=revision,
            detail={
                "previous_authority": previous_authority,
                "target_authority": target_authority,
                "reason": reason,
                "unreconciled_obligation_ids": list(unreconciled_obligation_ids),
                "unreconciled_hold_ids": list(unreconciled_hold_ids),
                "active_offline_allocation_ids": list(active_offline_allocation_ids),
            },
            created_at=now_iso,
        )
        return CutoverResult(
            pool_id=pool_id,
            previous_authority=previous_authority,
            current_authority=previous_authority,
            target_authority=target_authority,
            switched=False,
            reason=reason,
            snapshot_revision=revision,
            unreconciled_obligation_ids=unreconciled_obligation_ids,
            unreconciled_hold_ids=unreconciled_hold_ids,
            active_offline_allocation_ids=active_offline_allocation_ids,
            budget_increased=False,
            status=status,
        )

    def _upsert_mirrored_obligation(
        self,
        conn: sqlite3.Connection,
        ob: MirroredObligation,
        payload_hash: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO mirrored_obligations(
                pool_id, obligation_id, client_id, project_id, run_id, work_unit_id,
                amount, unit, estimated_windows_json, fee_micros, state,
                observed_at, reconciled_at, receipt_id, reason, payload_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pool_id, obligation_id) DO UPDATE SET
                state = excluded.state,
                reconciled_at = COALESCE(excluded.reconciled_at, mirrored_obligations.reconciled_at),
                receipt_id = COALESCE(excluded.receipt_id, mirrored_obligations.receipt_id),
                reason = COALESCE(excluded.reason, mirrored_obligations.reason)
            """,
            (
                ob.pool_id,
                ob.obligation_id,
                ob.client_id,
                ob.project_id,
                ob.run_id,
                ob.work_unit_id,
                ob.amount,
                ob.unit,
                json.dumps(dict(sorted(ob.estimated_windows.items())), separators=(",", ":")),
                ob.fee_micros,
                ob.state,
                ob.observed_at,
                ob.reconciled_at,
                ob.receipt_id,
                ob.reason,
                payload_hash,
            ),
        )

    def _row_to_mirrored_obligation(self, row: sqlite3.Row) -> MirroredObligation:
        return MirroredObligation(
            obligation_id=str(row["obligation_id"]),
            client_id=str(row["client_id"]),
            project_id=str(row["project_id"]),
            pool_id=str(row["pool_id"]),
            run_id=str(row["run_id"]),
            work_unit_id=str(row["work_unit_id"]),
            amount=float(row["amount"]),
            unit=str(row["unit"]),
            estimated_windows={
                str(k): float(v) for k, v in json.loads(str(row["estimated_windows_json"])).items()
            },
            fee_micros=int(row["fee_micros"]),
            state=str(row["state"]),
            observed_at=str(row["observed_at"]),
            reconciled_at=str(row["reconciled_at"]) if row["reconciled_at"] is not None else None,
            receipt_id=str(row["receipt_id"]) if row["receipt_id"] is not None else None,
            reason=str(row["reason"]) if row["reason"] is not None else None,
        )

    def _open_obligation_ids(self, conn: sqlite3.Connection, pool_id: str) -> tuple[str, ...]:
        placeholders = ",".join("?" for _ in _OPEN_OBLIGATION_STATES)
        rows = conn.execute(
            f"SELECT obligation_id FROM mirrored_obligations WHERE pool_id = ? AND state IN ({placeholders}) ORDER BY obligation_id",
            (pool_id, *sorted(_OPEN_OBLIGATION_STATES)),
        ).fetchall()
        return tuple(str(r["obligation_id"]) for r in rows)

    def _open_hold_ids(self, conn: sqlite3.Connection, pool_id: str) -> tuple[str, ...]:
        placeholders = ",".join("?" for _ in _ACTIVE_HOLD_STATES)
        rows = conn.execute(
            f"SELECT hold_id FROM holds WHERE pool_id = ? AND state IN ({placeholders}) ORDER BY hold_id",
            (pool_id, *_ACTIVE_HOLD_STATES),
        ).fetchall()
        return tuple(str(r["hold_id"]) for r in rows)

    def _active_offline_allocation_ids(self, conn: sqlite3.Connection, pool_id: str) -> tuple[str, ...]:
        rows = conn.execute(
            "SELECT allocation_id, expires_at FROM offline_allocations WHERE pool_id = ? AND status = 'active' ORDER BY allocation_id",
            (pool_id,),
        ).fetchall()
        return tuple(str(r["allocation_id"]) for r in rows if parse_utc(r["expires_at"]) > self._clock.now())

    def _build_authority_status(
        self,
        conn: sqlite3.Connection,
        pool_id: str,
        *,
        updated_at: str,
    ) -> AuthorityStatus:
        pool_row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (pool_id,)).fetchone()
        if pool_row is None:
            raise ContractError(f"Unknown pool {pool_id!r}")
        pool = self._store.row_to_pool(conn, pool_row)
        revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
        ob_rows = conn.execute(
            "SELECT state FROM mirrored_obligations WHERE pool_id = ?",
            (pool_id,),
        ).fetchall()
        open_ob_count = sum(1 for r in ob_rows if str(r["state"]) in _OPEN_OBLIGATION_STATES)
        reconciled_ob_count = sum(1 for r in ob_rows if str(r["state"]) in _RECONCILED_OBLIGATION_STATES)

        hold_rows = conn.execute(
            "SELECT state FROM holds WHERE pool_id = ? AND state IN (?, ?, ?)",
            (pool_id, *_ACTIVE_HOLD_STATES),
        ).fetchall()
        open_holds = len(hold_rows)
        uncertain_holds = sum(1 for r in hold_rows if str(r["state"]) == "uncertain")
        active_offline = len(self._active_offline_allocation_ids(conn, pool_id))
        return AuthorityStatus(
            pool_id=pool.pool_id,
            entitlement_id=pool.entitlement_id,
            authority=pool.authority,
            active_authorities=(pool.authority,),
            mirrored_open_count=open_ob_count,
            mirrored_reconciled_count=reconciled_ob_count,
            open_shared_holds_count=open_holds,
            uncertain_shared_holds_count=uncertain_holds,
            active_offline_allocations_count=active_offline,
            snapshot_revision=revision,
            updated_at=updated_at,
        )


@dataclass(frozen=True)
class LocalSpendingDecision:
    allowed: bool
    reason: str | None = None
    estimated_fee_micros: int = 0
    project_spent_micros: int = 0
    run_spent_micros: int = 0
    daily_spent_micros: int = 0


@dataclass(frozen=True)
class GuardedReserveResult:
    allowed: bool
    granted: bool
    reason: str | None
    hold: HoldRecord | None
    released_hold: HoldRecord | None
    reserve_response: ReserveResponse


@dataclass(frozen=True)
class OfflineConsumptionReceipt:
    allocation_id: str
    worker_id: str
    amount: float
    unit: str
    window_usage: dict[str, float]
    receipt: UsageReceipt
    recorded_at: str
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "allocation_id": self.allocation_id,
            "worker_id": self.worker_id,
            "amount": self.amount,
            "unit": self.unit,
            "window_usage": dict(sorted(self.window_usage.items())),
            "receipt": self.receipt.to_dict(),
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OfflineConsumptionReceipt:
        raw_receipt = data.get("receipt")
        if not isinstance(raw_receipt, Mapping):
            raise ContractError("OfflineConsumptionReceipt requires 'receipt' mapping")
        raw_windows = data.get("window_usage", {})
        if not isinstance(raw_windows, Mapping):
            raise ContractError("OfflineConsumptionReceipt.window_usage must be a mapping")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            allocation_id=_validate_non_empty_str(data.get("allocation_id"), "allocation_id"),
            worker_id=_validate_non_empty_str(data.get("worker_id"), "worker_id"),
            amount=_validate_non_neg_float(data.get("amount"), "amount"),
            unit=_validate_non_empty_str(data.get("unit"), "unit"),
            window_usage={
                str(k): _validate_non_neg_float(v, f"window_usage[{k!r}]")
                for k, v in raw_windows.items()
            },
            receipt=UsageReceipt.from_dict(raw_receipt, strict_write=False),
            recorded_at=str(data.get("recorded_at", "")),
        )


@dataclass(frozen=True)
class OfflineReplayResult:
    allocation_id: str
    pool_id: str
    worker_id: str
    project_id: str
    allocated_amount: float
    newly_applied_count: int
    duplicate_count: int
    total_consumed: float
    unused_released: float
    unit: str
    overrun: bool
    status: str
    idempotent: bool
    replayed_receipt_ids: tuple[str, ...]
    snapshot_revision: int
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "allocation_id": self.allocation_id,
            "pool_id": self.pool_id,
            "worker_id": self.worker_id,
            "project_id": self.project_id,
            "allocated_amount": self.allocated_amount,
            "newly_applied_count": self.newly_applied_count,
            "duplicate_count": self.duplicate_count,
            "total_consumed": self.total_consumed,
            "unused_released": self.unused_released,
            "unit": self.unit,
            "overrun": self.overrun,
            "status": self.status,
            "idempotent": self.idempotent,
            "replayed_receipt_ids": list(self.replayed_receipt_ids),
            "snapshot_revision": self.snapshot_revision,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OfflineReplayResult:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            allocation_id=str(data["allocation_id"]),
            pool_id=str(data["pool_id"]),
            worker_id=str(data["worker_id"]),
            project_id=str(data["project_id"]),
            allocated_amount=float(data["allocated_amount"]),
            newly_applied_count=int(data["newly_applied_count"]),
            duplicate_count=int(data["duplicate_count"]),
            total_consumed=float(data["total_consumed"]),
            unused_released=float(data["unused_released"]),
            unit=str(data["unit"]),
            overrun=bool(data["overrun"]),
            status=str(data["status"]),
            idempotent=bool(data["idempotent"]),
            replayed_receipt_ids=tuple(str(x) for x in data.get("replayed_receipt_ids", ())),
            snapshot_revision=int(data["snapshot_revision"]),
        )


@dataclass(frozen=True)
class OfflineConsumeResult:
    granted: bool
    queued: bool
    reason: str | None
    allocation_id: str | None
    worker_id: str
    consumed_amount: float
    total_consumed: float
    remaining: float
    receipt: OfflineConsumptionReceipt | None = None
    usage_receipt: UsageReceipt | None = None
    idempotent: bool = False


if TYPE_CHECKING:
    from ai_routing.offline.cutover import (
        LocalProjectSpendingGuard as LocalProjectSpendingGuard,
        OfflineWorkerWallet as OfflineWorkerWallet,
    )

__getattr__ = lazy_exports(
    cutover=(
        "LocalProjectSpendingGuard",
        "OfflineWorkerWallet",
    ),
)
