from __future__ import annotations

import datetime
import json
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    CONTRACT_VERSION,
    ContractError,
    HoldRecord,
    PoolState,
    ProjectLimit,
    ReserveResponse,
    UsageReceipt,
    assert_no_sensitive_payload,
    assert_write_schema_version,
    canonical_payload_hash,
)
from ai_routing.ledger.errors import (
    HoldNotFoundError,
    HoldStateError,
    IdempotencyConflictError,
)
from ai_routing.ledger.receipts import (
    require_cash_currency,
    should_supersede_receipt,
    store_receipt_in_tx,
)
from ai_routing.ledger.store import LedgerStore

_EPSILON = 1e-12
_ACTIVE_HOLD_STATES = ("reserved", "started", "uncertain")


@dataclass(frozen=True)
class UsageAdjustment:
    adjustment_id: str
    hold_id: str
    idempotency_key: str
    receipt_id: str | None
    provider_receipt_id: str | None
    project_id: str
    pool_id: str
    kind: str
    delta_fee_micros: int
    currency: str | None
    delta_windows: dict[str, float]
    overrun: bool
    reason: str
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "adjustment_id": self.adjustment_id,
            "hold_id": self.hold_id,
            "idempotency_key": self.idempotency_key,
            "receipt_id": self.receipt_id,
            "provider_receipt_id": self.provider_receipt_id,
            "project_id": self.project_id,
            "pool_id": self.pool_id,
            "kind": self.kind,
            "delta_fee_micros": self.delta_fee_micros,
            "currency": self.currency,
            "delta_windows": dict(sorted(self.delta_windows.items())),
            "overrun": self.overrun,
            "reason": self.reason,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UsageAdjustment:
        raw_windows = data.get("delta_windows", {})
        if not isinstance(raw_windows, Mapping):
            raise ContractError("UsageAdjustment.delta_windows must be a mapping")
        return cls(
            adjustment_id=str(data["adjustment_id"]),
            hold_id=str(data["hold_id"]),
            idempotency_key=str(data["idempotency_key"]),
            receipt_id=str(data["receipt_id"]) if data.get("receipt_id") is not None else None,
            provider_receipt_id=(
                str(data["provider_receipt_id"]) if data.get("provider_receipt_id") is not None else None
            ),
            project_id=str(data["project_id"]),
            pool_id=str(data["pool_id"]),
            kind=str(data["kind"]),
            delta_fee_micros=int(data["delta_fee_micros"]),
            currency=str(data["currency"]) if data.get("currency") is not None else None,
            delta_windows={str(k): float(v) for k, v in raw_windows.items()},
            overrun=bool(data["overrun"]),
            reason=str(data.get("reason", "")),
            recorded_at=str(data["recorded_at"]),
        )


@dataclass(frozen=True)
class SweepResult:
    released_hold_ids: tuple[str, ...]
    uncertain_hold_ids: tuple[str, ...]
    swept_at: str
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "released_hold_ids": list(self.released_hold_ids),
            "uncertain_hold_ids": list(self.uncertain_hold_ids),
            "swept_at": self.swept_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SweepResult:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            released_hold_ids=tuple(str(x) for x in data.get("released_hold_ids", ())),
            uncertain_hold_ids=tuple(str(x) for x in data.get("uncertain_hold_ids", ())),
            swept_at=str(data["swept_at"]),
        )


@dataclass(frozen=True)
class HoldLookupResult:
    found: bool
    idempotency_key: str
    state: str | None
    hold: HoldRecord | None = None
    receipt: UsageReceipt | None = None
    overrun: bool = False
    adjustments: tuple[UsageAdjustment, ...] = ()
    reserve_granted: bool | None = None
    denial_reason: str | None = None
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "found": self.found,
            "idempotency_key": self.idempotency_key,
            "state": self.state,
            "hold": self.hold.to_dict() if self.hold is not None else None,
            "receipt": self.receipt.to_dict() if self.receipt is not None else None,
            "overrun": self.overrun,
            "adjustments": [adj.to_dict() for adj in self.adjustments],
            "reserve_granted": self.reserve_granted,
            "denial_reason": self.denial_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HoldLookupResult:
        raw_hold = data.get("hold")
        raw_receipt = data.get("receipt")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            found=bool(data["found"]),
            idempotency_key=str(data["idempotency_key"]),
            state=str(data["state"]) if data.get("state") is not None else None,
            hold=HoldRecord.from_dict(raw_hold) if isinstance(raw_hold, Mapping) else None,
            receipt=(
                UsageReceipt.from_dict(raw_receipt, strict_write=False)
                if isinstance(raw_receipt, Mapping)
                else None
            ),
            overrun=bool(data.get("overrun", False)),
            adjustments=tuple(UsageAdjustment.from_dict(item) for item in data.get("adjustments", ())),
            reserve_granted=(
                bool(data["reserve_granted"]) if data.get("reserve_granted") is not None else None
            ),
            denial_reason=str(data["denial_reason"]) if data.get("denial_reason") is not None else None,
        )


@dataclass(frozen=True)
class SettlementResult:
    hold: HoldRecord
    receipt: UsageReceipt
    actual_windows: dict[str, float]
    overrun: bool
    overrun_reasons: tuple[str, ...]
    suspended_scopes: tuple[str, ...]
    idempotent: bool
    adjustment: UsageAdjustment | None = None
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hold": self.hold.to_dict(),
            "receipt": self.receipt.to_dict(),
            "actual_windows": dict(sorted(self.actual_windows.items())),
            "overrun": self.overrun,
            "overrun_reasons": list(self.overrun_reasons),
            "suspended_scopes": list(self.suspended_scopes),
            "idempotent": self.idempotent,
            "adjustment": self.adjustment.to_dict() if self.adjustment is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SettlementResult:
        raw_hold = data.get("hold")
        raw_receipt = data.get("receipt")
        raw_adj = data.get("adjustment")
        raw_win = data.get("actual_windows", {})
        if not isinstance(raw_hold, Mapping) or not isinstance(raw_receipt, Mapping):
            raise ContractError("SettlementResult requires hold and receipt mappings")
        if not isinstance(raw_win, Mapping):
            raise ContractError("SettlementResult.actual_windows must be a mapping")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            hold=HoldRecord.from_dict(raw_hold),
            receipt=UsageReceipt.from_dict(raw_receipt, strict_write=False),
            actual_windows={str(k): float(v) for k, v in raw_win.items()},
            overrun=bool(data["overrun"]),
            overrun_reasons=tuple(str(x) for x in data.get("overrun_reasons", ())),
            suspended_scopes=tuple(str(x) for x in data.get("suspended_scopes", ())),
            idempotent=bool(data["idempotent"]),
            adjustment=UsageAdjustment.from_dict(raw_adj) if isinstance(raw_adj, Mapping) else None,
        )


@dataclass(frozen=True)
class ReconciliationResult:
    hold: HoldRecord
    receipt: UsageReceipt | None
    adjustment: UsageAdjustment | None
    overrun: bool
    overrun_reasons: tuple[str, ...]
    suspended_scopes: tuple[str, ...]
    idempotent: bool
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hold": self.hold.to_dict(),
            "receipt": self.receipt.to_dict() if self.receipt is not None else None,
            "adjustment": self.adjustment.to_dict() if self.adjustment is not None else None,
            "overrun": self.overrun,
            "overrun_reasons": list(self.overrun_reasons),
            "suspended_scopes": list(self.suspended_scopes),
            "idempotent": self.idempotent,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReconciliationResult:
        raw_hold = data.get("hold")
        raw_receipt = data.get("receipt")
        raw_adj = data.get("adjustment")
        if not isinstance(raw_hold, Mapping):
            raise ContractError("ReconciliationResult requires hold mapping")
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            hold=HoldRecord.from_dict(raw_hold),
            receipt=(
                UsageReceipt.from_dict(raw_receipt, strict_write=False)
                if isinstance(raw_receipt, Mapping)
                else None
            ),
            adjustment=UsageAdjustment.from_dict(raw_adj) if isinstance(raw_adj, Mapping) else None,
            overrun=bool(data["overrun"]),
            overrun_reasons=tuple(str(x) for x in data.get("overrun_reasons", ())),
            suspended_scopes=tuple(str(x) for x in data.get("suspended_scopes", ())),
            idempotent=bool(data["idempotent"]),
        )


def has_expired_holds(conn: sqlite3.Connection, *, now: datetime.datetime) -> bool:
    rows = conn.execute(
        "SELECT lease_expires_at FROM holds WHERE state IN ('reserved', 'started')"
    ).fetchall()
    return any(parse_utc(str(row["lease_expires_at"])) <= now for row in rows)


def _expire_single_hold_in_conn(
    store: LedgerStore,
    conn: sqlite3.Connection,
    *,
    hold_id: str,
    state: str,
    lease_expires_at: str,
    revision: int,
    now_iso: str,
    actor: str = "system",
) -> str:
    if state == "reserved":
        conn.execute("UPDATE holds SET state = 'released' WHERE hold_id = ?", (hold_id,))
        store.write_audit_event(
            conn,
            event_type="hold_lease_expired",
            actor=actor,
            entity_type="hold",
            entity_id=hold_id,
            revision=revision,
            detail={"expired_at": lease_expires_at, "previous_state": "reserved"},
            created_at=now_iso,
        )
        return "released"
    conn.execute("UPDATE holds SET state = 'uncertain' WHERE hold_id = ?", (hold_id,))
    store.write_audit_event(
        conn,
        event_type="hold_marked_uncertain",
        actor=actor,
        entity_type="hold",
        entity_id=hold_id,
        revision=revision,
        detail={"expired_at": lease_expires_at, "previous_state": "started"},
        created_at=now_iso,
    )
    return "uncertain"


def sweep_expired_holds_in_conn(
    store: LedgerStore,
    conn: sqlite3.Connection,
    *,
    now: datetime.datetime,
    now_iso: str,
    revision: int,
    actor: str = "system",
) -> SweepResult:
    rows = conn.execute(
        "SELECT hold_id, state, lease_expires_at FROM holds WHERE state IN ('reserved', 'started') ORDER BY created_at, hold_id"
    ).fetchall()
    released_ids: list[str] = []
    uncertain_ids: list[str] = []
    for row in rows:
        lease_expires_at = str(row["lease_expires_at"])
        if parse_utc(lease_expires_at) > now:
            continue
        hold_id = str(row["hold_id"])
        new_state = _expire_single_hold_in_conn(
            store,
            conn,
            hold_id=hold_id,
            state=str(row["state"]),
            lease_expires_at=lease_expires_at,
            revision=revision,
            now_iso=now_iso,
            actor=actor,
        )
        if new_state == "released":
            released_ids.append(hold_id)
        else:
            uncertain_ids.append(hold_id)
    return SweepResult(
        released_hold_ids=tuple(released_ids),
        uncertain_hold_ids=tuple(uncertain_ids),
        swept_at=now_iso,
    )


def settled_window_sum(
    store: LedgerStore,
    conn: sqlite3.Connection,
    pool_ids: Sequence[str],
    window_id: str,
    *,
    project_id: str | None = None,
) -> float:
    if not pool_ids:
        return 0.0
    placeholders = ",".join("?" for _ in pool_ids)
    params: list[Any] = list(pool_ids)
    project_clause = ""
    if project_id is not None:
        project_clause = " AND project_id = ?"
        params.append(project_id)
    rows = conn.execute(
        f"SELECT pool_id, windows_json, pool_reading_seq FROM hold_settlements WHERE pool_id IN ({placeholders}){project_clause}",
        params,
    ).fetchall()
    reading_seqs = {pid: store.get_window_reading_seq(conn, pid, window_id) for pid in pool_ids}
    total = 0.0
    for row in rows:
        pid = str(row["pool_id"])
        if int(row["pool_reading_seq"]) < reading_seqs.get(pid, 1):
            continue
        windows = json.loads(str(row["windows_json"]))
        total += float(windows.get(window_id, 0.0))
    return total


def active_overrun_suspension_reason(
    store: LedgerStore,
    conn: sqlite3.Connection,
    *,
    pool: PoolState,
    entitlement_pool_ids: Sequence[str],
    project_id: str,
    is_paid_request: bool,
) -> str | None:
    reading_seqs = {pid: store.get_pool_reading_seq(conn, pid) for pid in entitlement_pool_ids}
    rows = conn.execute(
        "SELECT scope, entitlement_id, pool_id, project_id, reason, pool_reading_seq FROM overrun_suspensions WHERE active = 1"
    ).fetchall()
    entitlement_set = set(entitlement_pool_ids)
    for row in rows:
        scope = str(row["scope"])
        row_pool_id = str(row["pool_id"]) if row["pool_id"] is not None else None
        row_seq = int(row["pool_reading_seq"]) if row["pool_reading_seq"] is not None else None
        if scope == "pool":
            matches_entitlement = row["entitlement_id"] == pool.entitlement_id or (
                row_pool_id is not None and row_pool_id in entitlement_set
            )
            if matches_entitlement and (
                row_pool_id is None or row_seq is None or row_seq == reading_seqs.get(row_pool_id, 1)
            ):
                return str(row["reason"])
        elif scope == "project_pool":
            if (
                row["project_id"] == project_id
                and row_pool_id is not None
                and row_pool_id in entitlement_set
                and (row_seq is None or row_seq == reading_seqs.get(row_pool_id, 1))
            ):
                return str(row["reason"])
        elif scope == "cash" and is_paid_request and row["project_id"] == project_id:
            return str(row["reason"])
    return None


def effective_window_sum(holds: Sequence[HoldRecord], window_id: str) -> float:
    by_id = {h.hold_id: h for h in holds}
    total = 0.0
    for hold in holds:
        amt = hold.estimated_windows.get(window_id, 0.0)
        if hold.parent_hold_id is not None and hold.parent_hold_id in by_id:
            parent_amt = by_id[hold.parent_hold_id].estimated_windows.get(window_id, 0.0)
            total += max(0.0, amt - parent_amt)
        else:
            total += amt
    return total

def effective_fee_sum(holds: Sequence[HoldRecord]) -> int:
    by_id = {h.hold_id: h for h in holds}
    total = 0
    for hold in holds:
        fee = hold.max_incremental_fee_micros or 0
        if hold.parent_hold_id is not None and hold.parent_hold_id in by_id:
            parent_fee = by_id[hold.parent_hold_id].max_incremental_fee_micros or 0
            total += max(0, fee - parent_fee)
        else:
            total += fee
    return total


def activate_suspension(
    conn: sqlite3.Connection,
    *,
    scope: str,
    entitlement_id: str | None,
    pool_id: str | None,
    project_id: str | None,
    window_id: str | None,
    reason: str,
    hold_id: str,
    pool_reading_seq: int | None,
    created_at: str,
) -> None:
    existing = conn.execute(
        """
        SELECT suspension_id FROM overrun_suspensions
        WHERE active = 1
          AND scope = ?
          AND COALESCE(pool_id, '') = COALESCE(?, '')
          AND COALESCE(project_id, '') = COALESCE(?, '')
          AND COALESCE(window_id, '') = COALESCE(?, '')
        """,
        (scope, pool_id, project_id, window_id),
    ).fetchone()
    if existing is not None:
        conn.execute(
            "UPDATE overrun_suspensions SET hold_id = ?, pool_reading_seq = ? WHERE suspension_id = ?",
            (hold_id, pool_reading_seq, str(existing["suspension_id"])),
        )
        return
    conn.execute(
        """
        INSERT INTO overrun_suspensions(
            suspension_id, scope, entitlement_id, pool_id, project_id,
            window_id, reason, hold_id, pool_reading_seq, active, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
        """,
        (
            f"susp-{uuid.uuid4().hex[:16]}",
            scope,
            entitlement_id,
            pool_id,
            project_id,
            window_id,
            reason,
            hold_id,
            pool_reading_seq,
            created_at,
        ),
    )


class HoldLifecycleEngine:
    """Transactional hold lifecycle and crash recovery engine."""

    def __init__(self, store: LedgerStore, *, clock: Clock | None = None) -> None:
        self._store = store
        self._clock: Clock = clock if clock is not None else SystemClock()

    def sweep_expired_holds(self, *, actor: str = "system") -> SweepResult:
        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
            return sweep_expired_holds_in_conn(
                self._store,
                conn,
                now=now,
                now_iso=now_iso,
                revision=revision,
                actor=actor,
            )

    def start_hold(
        self,
        hold_id: str,
        *,
        idempotency_key: str | None = None,
        actor: str = "service",
    ) -> HoldRecord:
        if idempotency_key is not None:
            if not idempotency_key.strip():
                raise ContractError("idempotency_key must not be empty")
            assert_no_sensitive_payload({"hold_id": hold_id, "idempotency_key": idempotency_key})

        rejection_message: str | None = None
        result: HoldRecord | None = None
        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))

            if idempotency_key is not None:
                idem_row = conn.execute(
                    "SELECT hold_id FROM hold_operation_idempotency WHERE operation = 'start' AND idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if idem_row is not None and str(idem_row["hold_id"]) != hold_id:
                    raise IdempotencyConflictError(
                        f"Start idempotency_key {idempotency_key!r} already bound to hold {idem_row['hold_id']!r}"
                    )

            hold = self._load_hold(conn, hold_id)
            if hold.state == "reserved":
                if parse_utc(hold.lease_expires_at) <= now:
                    _expire_single_hold_in_conn(
                        self._store,
                        conn,
                        hold_id=hold_id,
                        state="reserved",
                        lease_expires_at=hold.lease_expires_at,
                        revision=revision,
                        now_iso=now_iso,
                    )
                    rejection_message = f"Hold {hold_id!r} expired before dispatch and was released"
                else:
                    conn.execute(
                        "UPDATE holds SET state = 'started', started_at = ? WHERE hold_id = ?",
                        (now_iso, hold_id),
                    )
                    if idempotency_key is not None:
                        self._record_operation_key(conn, "start", idempotency_key, hold_id, now_iso)
                    self._store.write_audit_event(
                        conn,
                        event_type="hold_started",
                        actor=actor,
                        entity_type="hold",
                        entity_id=hold_id,
                        revision=revision,
                        detail={"pool_id": hold.pool_id, "project_id": hold.project_id},
                        created_at=now_iso,
                    )
                    result = replace(hold, state="started", started_at=now_iso)
            elif hold.state == "started":
                if parse_utc(hold.lease_expires_at) <= now:
                    _expire_single_hold_in_conn(
                        self._store,
                        conn,
                        hold_id=hold_id,
                        state="started",
                        lease_expires_at=hold.lease_expires_at,
                        revision=revision,
                        now_iso=now_iso,
                    )
                    rejection_message = f"Started hold {hold_id!r} lease expired and is now uncertain"
                else:
                    if idempotency_key is not None:
                        self._record_operation_key(conn, "start", idempotency_key, hold_id, now_iso)
                    result = hold
            else:
                raise HoldStateError(f"Cannot start hold {hold_id!r} in state {hold.state!r}")

        if rejection_message is not None:
            raise HoldStateError(rejection_message)
        assert result is not None
        return result

    def renew_hold(
        self,
        hold_id: str,
        *,
        extend_seconds: int,
        idempotency_key: str,
        actor: str = "service",
    ) -> HoldRecord:
        if type(extend_seconds) is not int or not 1 <= extend_seconds <= 86400:
            raise ContractError("extend_seconds must be between 1 and 86400")
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ContractError("idempotency_key must not be empty")
        assert_no_sensitive_payload({"hold_id": hold_id, "idempotency_key": idempotency_key})
        digest = canonical_payload_hash({"hold_id": hold_id, "extend_seconds": extend_seconds})

        rejection_message: str | None = None
        result: HoldRecord | None = None
        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
            hold = self._load_hold(conn, hold_id)
            prior = conn.execute(
                "SELECT payload_hash FROM hold_operation_idempotency WHERE operation='renew' AND idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if prior is not None:
                if prior["payload_hash"] != digest:
                    raise IdempotencyConflictError("Conflicting renewal request")
                return hold

            if hold.state not in {"reserved", "started"}:
                raise HoldStateError(f"Cannot renew hold {hold_id!r} in state {hold.state!r}")

            if parse_utc(hold.lease_expires_at) <= now:
                new_state = _expire_single_hold_in_conn(
                    self._store,
                    conn,
                    hold_id=hold_id,
                    state=hold.state,
                    lease_expires_at=hold.lease_expires_at,
                    revision=revision,
                    now_iso=now_iso,
                )
                if new_state == "released":
                    rejection_message = f"Cannot renew expired unstarted hold {hold_id!r}"
                else:
                    rejection_message = f"Cannot renew expired started hold {hold_id!r}; marked uncertain"
            else:
                new_expires_at = format_utc(
                    parse_utc(hold.lease_expires_at) + datetime.timedelta(seconds=extend_seconds)
                )
                conn.execute(
                    "UPDATE holds SET lease_expires_at = ? WHERE hold_id = ?",
                    (new_expires_at, hold_id),
                )
                self._store.write_audit_event(
                    conn,
                    event_type="hold_renewed",
                    actor=actor,
                    entity_type="hold",
                    entity_id=hold_id,
                    revision=revision,
                    detail={
                        "previous_lease_expires_at": hold.lease_expires_at,
                        "new_lease_expires_at": new_expires_at,
                        "extend_seconds": extend_seconds,
                    },
                    created_at=now_iso,
                )
                conn.execute(
                    "INSERT INTO hold_operation_idempotency(operation, idempotency_key, hold_id, payload_hash, created_at)"
                    " VALUES ('renew', ?, ?, ?, ?)",
                    (idempotency_key, hold_id, digest, now_iso),
                )
                result = replace(hold, lease_expires_at=new_expires_at)

        if rejection_message is not None:
            raise HoldStateError(rejection_message)
        assert result is not None
        return result

    def release_hold(
        self,
        hold_id: str,
        *,
        reason: str,
        actor: str = "service",
    ) -> HoldRecord:
        assert_no_sensitive_payload({"hold_id": hold_id, "reason": reason})

        rejection_message: str | None = None
        result: HoldRecord | None = None
        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
            hold = self._load_hold(conn, hold_id)

            if hold.state == "reserved":
                conn.execute("UPDATE holds SET state = 'released' WHERE hold_id = ?", (hold_id,))
                self._store.write_audit_event(
                    conn,
                    event_type="hold_released",
                    actor=actor,
                    entity_type="hold",
                    entity_id=hold_id,
                    revision=revision,
                    detail={
                        "reason": reason,
                        "was_expired": parse_utc(hold.lease_expires_at) <= now,
                    },
                    created_at=now_iso,
                )
                result = replace(hold, state="released")
            elif hold.state == "released":
                result = hold
            elif hold.state == "started":
                conn.execute("UPDATE holds SET state = 'uncertain' WHERE hold_id = ?", (hold_id,))
                self._store.write_audit_event(
                    conn,
                    event_type="hold_marked_uncertain",
                    actor=actor,
                    entity_type="hold",
                    entity_id=hold_id,
                    revision=revision,
                    detail={
                        "previous_state": "started",
                        "reason": reason,
                        "release_rejected": True,
                    },
                    created_at=now_iso,
                )
                rejection_message = (
                    f"Cannot release started hold {hold_id!r} without reconciliation; marked uncertain"
                )
            elif hold.state == "uncertain":
                raise HoldStateError(
                    f"Cannot release uncertain hold {hold_id!r} without reconciliation"
                )
            else:
                raise HoldStateError(f"Cannot release hold {hold_id!r} in state {hold.state!r}")

        if rejection_message is not None:
            raise HoldStateError(rejection_message)
        assert result is not None
        return result

    def settle_hold(
        self,
        hold_id: str,
        receipt: UsageReceipt | Mapping[str, Any],
        *,
        actual_windows: Mapping[str, float] | None = None,
        actor: str = "service",
    ) -> SettlementResult:
        parsed_receipt = self._parse_receipt(receipt)
        normalized_windows = self._validate_actual_windows(actual_windows)

        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
            hold = self._load_hold(conn, hold_id)
            self._validate_receipt_matches_hold(conn, parsed_receipt, hold)

            if hold.state == "released":
                raise HoldStateError(f"Cannot settle already-released hold {hold_id!r}")

            if hold.state == "settled":
                return self._handle_duplicate_or_late_settle(
                    conn,
                    hold=hold,
                    incoming_receipt=parsed_receipt,
                    incoming_windows=normalized_windows,
                    revision=revision,
                    now_iso=now_iso,
                    actor=actor,
                )

            return self._settle_unsettled_hold_in_conn(
                conn,
                hold=hold,
                receipt=parsed_receipt,
                actual_windows=normalized_windows,
                settled_via="settle",
                adjustment_key_prefix="settle",
                adjustment_kind="settlement",
                reason="initial_settlement",
                audit_event_type="hold_settled",
                revision=revision,
                now=now,
                now_iso=now_iso,
                actor=actor,
            )

    def reconcile_hold(
        self,
        hold_id: str,
        *,
        late_receipt: UsageReceipt | Mapping[str, Any] | None = None,
        confirmed_unused: bool = False,
        reason: str = "",
        actual_windows: Mapping[str, float] | None = None,
        actor: str = "service",
    ) -> ReconciliationResult:
        if confirmed_unused and late_receipt is not None:
            raise ContractError("Provide either confirmed_unused=True or late_receipt, not both")
        if not confirmed_unused and late_receipt is None:
            raise ContractError("reconcile_hold requires confirmed_unused=True or late_receipt")
        assert_no_sensitive_payload({"hold_id": hold_id, "reason": reason})

        parsed_receipt = self._parse_receipt(late_receipt) if late_receipt is not None else None
        normalized_windows = self._validate_actual_windows(actual_windows)

        with self._store.transaction(write=True) as conn:
            return self.reconcile_hold_in_conn(
                conn,
                hold_id,
                late_receipt=parsed_receipt,
                confirmed_unused=confirmed_unused,
                reason=reason,
                actual_windows=normalized_windows,
                actor=actor,
            )

    def reconcile_hold_in_conn(
        self,
        conn: sqlite3.Connection,
        hold_id: str,
        *,
        late_receipt: UsageReceipt | Mapping[str, Any] | None = None,
        confirmed_unused: bool = False,
        reason: str = "",
        actual_windows: Mapping[str, float] | None = None,
        actor: str = "service",
    ) -> ReconciliationResult:
        if confirmed_unused and late_receipt is not None:
            raise ContractError("Provide either confirmed_unused=True or late_receipt, not both")
        if not confirmed_unused and late_receipt is None:
            raise ContractError("reconcile_hold requires confirmed_unused=True or late_receipt")
        assert_no_sensitive_payload({"hold_id": hold_id, "reason": reason})

        parsed_receipt = self._parse_receipt(late_receipt) if late_receipt is not None else None
        normalized_windows = self._validate_actual_windows(actual_windows)
        now = self._clock.now()
        now_iso = format_utc(now)
        revision = int(self._store.read_meta(conn).get("snapshot_revision", "0"))
        hold = self._load_hold(conn, hold_id)

        if confirmed_unused:
            return self._reconcile_confirmed_unused(
                conn,
                hold=hold,
                reason=reason,
                revision=revision,
                now_iso=now_iso,
                actor=actor,
            )

        assert parsed_receipt is not None
        self._validate_receipt_matches_hold(conn, parsed_receipt, hold)

        if hold.state == "released":
            raise HoldStateError(f"Cannot reconcile already-released hold {hold_id!r} with a receipt")

        if hold.state in {"reserved", "started", "uncertain"}:
            return self._reconcile_unsettled_with_late_receipt(
                conn,
                hold=hold,
                late_receipt=parsed_receipt,
                actual_windows=normalized_windows,
                reason=reason,
                revision=revision,
                now=now,
                now_iso=now_iso,
                actor=actor,
            )

        return self._reconcile_settled_with_late_receipt(
            conn,
            hold=hold,
            late_receipt=parsed_receipt,
            actual_windows=normalized_windows,
            reason=reason,
            revision=revision,
            now=now,
            now_iso=now_iso,
            actor=actor,
        )

    def lookup_hold_by_key(self, idempotency_key: str) -> HoldLookupResult:
        if not idempotency_key.strip():
            raise ContractError("idempotency_key must not be empty")

        now = self._clock.now()
        with self._store.transaction(write=False) as conn:
            needs_sweep = has_expired_holds(conn, now=now)

        if needs_sweep:
            self.sweep_expired_holds()

        with self._store.transaction(write=False) as conn:
            hold_row = conn.execute(
                "SELECT * FROM holds WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if hold_row is not None:
                hold = self._store.row_to_hold(hold_row)
                receipt = self._load_receipt_by_id(conn, hold.receipt_id) if hold.receipt_id is not None else None
                adjustments = self._load_adjustments(conn, hold_id=hold.hold_id)
                settlement_row = conn.execute(
                    "SELECT overrun FROM hold_settlements WHERE hold_id = ?",
                    (hold.hold_id,),
                ).fetchone()
                overrun = bool(settlement_row["overrun"]) if settlement_row is not None else any(
                    adj.overrun for adj in adjustments
                )
                return HoldLookupResult(
                    found=True,
                    idempotency_key=idempotency_key,
                    state=hold.state,
                    hold=hold,
                    receipt=receipt,
                    overrun=overrun,
                    adjustments=adjustments,
                    reserve_granted=True,
                )

            idem_row = conn.execute(
                "SELECT response_json FROM reserve_idempotency WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if idem_row is not None:
                resp = ReserveResponse.from_dict(json.loads(str(idem_row["response_json"])))
                return HoldLookupResult(
                    found=True,
                    idempotency_key=idempotency_key,
                    state=resp.hold.state if resp.hold is not None else None,
                    hold=resp.hold,
                    reserve_granted=resp.granted,
                    denial_reason=resp.reason,
                )

            return HoldLookupResult(
                found=False,
                idempotency_key=idempotency_key,
                state=None,
            )

    def list_adjustments(
        self,
        *,
        hold_id: str | None = None,
        project_id: str | None = None,
        pool_id: str | None = None,
    ) -> tuple[UsageAdjustment, ...]:
        with self._store.transaction(write=False) as conn:
            return self._load_adjustments(conn, hold_id=hold_id, project_id=project_id, pool_id=pool_id)

    def list_audit_events(
        self,
        *,
        entity_id: str | None = None,
        event_type: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        return self._store.list_audit_events(entity_id=entity_id, event_type=event_type)

    def _reconcile_confirmed_unused(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        reason: str,
        revision: int,
        now_iso: str,
        actor: str,
    ) -> ReconciliationResult:
        if hold.state == "settled":
            raise HoldStateError(f"Cannot confirm already-settled hold {hold.hold_id!r} as unused")
        if hold.state == "released":
            existing_adj = self._find_latest_adjustment(conn, hold.hold_id, kind="confirmed_unused_release")
            return ReconciliationResult(
                hold=hold,
                receipt=None,
                adjustment=existing_adj,
                overrun=False,
                overrun_reasons=(),
                suspended_scopes=(),
                idempotent=True,
            )

        conn.execute("UPDATE holds SET state = 'released' WHERE hold_id = ?", (hold.hold_id,))
        updated_hold = replace(hold, state="released")
        adj = self._insert_adjustment(
            conn,
            hold=updated_hold,
            idempotency_key=f"unused:{hold.hold_id}",
            receipt=None,
            kind="confirmed_unused_release",
            delta_fee_micros=0,
            delta_windows={},
            overrun=False,
            reason=reason or "confirmed_unused",
            recorded_at=now_iso,
        )
        self._store.write_audit_event(
            conn,
            event_type="hold_reconciled_unused",
            actor=actor,
            entity_type="hold",
            entity_id=hold.hold_id,
            revision=revision,
            detail={"previous_state": hold.state, "reason": reason or "confirmed_unused"},
            created_at=now_iso,
        )
        return ReconciliationResult(
            hold=updated_hold,
            receipt=None,
            adjustment=adj,
            overrun=False,
            overrun_reasons=(),
            suspended_scopes=(),
            idempotent=False,
        )

    def _settle_unsettled_hold_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        receipt: UsageReceipt,
        actual_windows: dict[str, float] | None,
        settled_via: str,
        adjustment_key_prefix: str,
        adjustment_kind: str,
        reason: str,
        audit_event_type: str,
        revision: int,
        now: datetime.datetime,
        now_iso: str,
        actor: str,
    ) -> SettlementResult:
        effective_windows = (
            actual_windows if actual_windows is not None else dict(hold.estimated_windows)
        )
        stored_receipt, _ = store_receipt_in_tx(
            self._store,
            conn,
            receipt=receipt,
            hold_id=hold.hold_id,
            recorded_at=now_iso,
            revision=revision,
            actor=actor,
            allow_supersede_for_provider=True,
        )
        fee_micros = self._cash_fee_micros(stored_receipt)
        pool_reading_seq = self._store.get_pool_reading_seq(conn, hold.pool_id)

        conn.execute(
            """
            UPDATE holds
            SET state = 'settled',
                started_at = COALESCE(started_at, ?),
                settled_at = ?,
                receipt_id = ?
            WHERE hold_id = ?
            """,
            (now_iso, now_iso, stored_receipt.receipt_id, hold.hold_id),
        )
        updated_hold = replace(
            hold,
            state="settled",
            started_at=hold.started_at or now_iso,
            settled_at=now_iso,
            receipt_id=stored_receipt.receipt_id,
        )
        conn.execute(
            """
            INSERT INTO hold_settlements(
                hold_id, pool_id, project_id, receipt_id, fee_micros, currency,
                windows_json, pool_reading_seq, overrun, settled_via, settled_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                hold.hold_id,
                hold.pool_id,
                hold.project_id,
                stored_receipt.receipt_id,
                fee_micros,
                stored_receipt.cost.currency,
                json.dumps(dict(sorted(effective_windows.items())), separators=(",", ":")),
                pool_reading_seq,
                settled_via,
                now_iso,
            ),
        )
        overrun_reasons, suspended_scopes = self._evaluate_overruns_and_suspensions(
            conn,
            hold=updated_hold,
            receipt=stored_receipt,
            actual_windows=effective_windows,
            pool_reading_seq=pool_reading_seq,
            now=now,
            now_iso=now_iso,
            revision=revision,
            actor=actor,
        )
        overrun = bool(overrun_reasons)
        conn.execute(
            "UPDATE hold_settlements SET overrun = ? WHERE hold_id = ?",
            (1 if overrun else 0, hold.hold_id),
        )
        adj = self._insert_adjustment(
            conn,
            hold=updated_hold,
            idempotency_key=f"{adjustment_key_prefix}:{hold.hold_id}:{stored_receipt.idempotency_key}",
            receipt=stored_receipt,
            kind=adjustment_kind,
            delta_fee_micros=fee_micros,
            delta_windows=effective_windows,
            overrun=overrun,
            reason=reason,
            recorded_at=now_iso,
            payload_hash=self._receipt_adjustment_hash(stored_receipt, effective_windows),
        )
        detail: dict[str, Any] = {
            "receipt_id": stored_receipt.receipt_id,
            "fee_micros": fee_micros,
            "overrun": overrun,
            "overrun_reasons": list(overrun_reasons),
        }
        if settled_via == "reconcile":
            detail["previous_state"] = hold.state
            detail["reason"] = reason
        self._store.write_audit_event(
            conn,
            event_type=audit_event_type,
            actor=actor,
            entity_type="hold",
            entity_id=hold.hold_id,
            revision=revision,
            detail=detail,
            created_at=now_iso,
        )
        return SettlementResult(
            hold=updated_hold,
            receipt=stored_receipt,
            actual_windows=effective_windows,
            overrun=overrun,
            overrun_reasons=overrun_reasons,
            suspended_scopes=suspended_scopes,
            idempotent=False,
            adjustment=adj,
        )

    def _reconcile_unsettled_with_late_receipt(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        late_receipt: UsageReceipt,
        actual_windows: dict[str, float] | None,
        reason: str,
        revision: int,
        now: datetime.datetime,
        now_iso: str,
        actor: str,
    ) -> ReconciliationResult:
        settled = self._settle_unsettled_hold_in_conn(
            conn,
            hold=hold,
            receipt=late_receipt,
            actual_windows=actual_windows,
            settled_via="reconcile",
            adjustment_key_prefix="reconcile",
            adjustment_kind="late_receipt_settlement",
            reason=reason or "late_receipt_settlement",
            audit_event_type="hold_reconciled_with_receipt",
            revision=revision,
            now=now,
            now_iso=now_iso,
            actor=actor,
        )
        return ReconciliationResult(
            hold=settled.hold,
            receipt=settled.receipt,
            adjustment=settled.adjustment,
            overrun=settled.overrun,
            overrun_reasons=settled.overrun_reasons,
            suspended_scopes=settled.suspended_scopes,
            idempotent=False,
        )

    def _reconcile_settled_with_late_receipt(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        late_receipt: UsageReceipt,
        actual_windows: dict[str, float] | None,
        reason: str,
        revision: int,
        now: datetime.datetime,
        now_iso: str,
        actor: str,
    ) -> ReconciliationResult:
        settlement_row = conn.execute(
            "SELECT * FROM hold_settlements WHERE hold_id = ?",
            (hold.hold_id,),
        ).fetchone()
        assert settlement_row is not None
        prev_receipt_id = str(settlement_row["receipt_id"])
        prev_receipt = self._load_receipt_by_id(conn, prev_receipt_id)
        prev_fee = int(settlement_row["fee_micros"])
        prev_windows = {
            str(k): float(v) for k, v in json.loads(str(settlement_row["windows_json"])).items()
        }
        pool_reading_seq = self._store.get_pool_reading_seq(conn, hold.pool_id)
        if (
            late_receipt.cost.funding_class == "cash_spend"
            and settlement_row["currency"] is not None
            and late_receipt.cost.currency != str(settlement_row["currency"])
        ):
            raise ContractError(
                f"Currency mismatch: late receipt currency {late_receipt.cost.currency!r} "
                f"does not match settled currency {settlement_row['currency']!r}"
            )

        new_windows = actual_windows if actual_windows is not None else prev_windows
        adj_key = f"reconcile:{hold.hold_id}:{late_receipt.idempotency_key}"
        adj_hash = self._receipt_adjustment_hash(late_receipt, new_windows)
        existing_adj_row = conn.execute(
            "SELECT * FROM hold_adjustments WHERE idempotency_key = ?",
            (adj_key,),
        ).fetchone()
        if existing_adj_row is not None:
            if str(existing_adj_row["payload_hash"]) != adj_hash:
                raise IdempotencyConflictError(
                    f"Reconcile idempotency_key {late_receipt.idempotency_key!r} conflicts with prior payload"
                )
            existing_adj = self._row_to_adjustment(existing_adj_row)
            return ReconciliationResult(
                hold=hold,
                receipt=prev_receipt,
                adjustment=existing_adj,
                overrun=bool(settlement_row["overrun"]),
                overrun_reasons=(),
                suspended_scopes=self._active_suspension_scopes(conn),
                idempotent=True,
            )

        if self._is_same_or_duplicate_receipt(
            prev_receipt,
            late_receipt,
            prev_windows=prev_windows,
            new_windows=actual_windows,
        ):
            latest_adj = self._find_latest_adjustment(conn, hold.hold_id)
            return ReconciliationResult(
                hold=hold,
                receipt=prev_receipt,
                adjustment=latest_adj,
                overrun=bool(settlement_row["overrun"]),
                overrun_reasons=(),
                suspended_scopes=self._active_suspension_scopes(conn),
                idempotent=True,
            )

        windows_only_update = (
            prev_receipt is not None
            and not (not prev_receipt.tokens.is_estimate and late_receipt.tokens.is_estimate)
            and prev_receipt.cost == late_receipt.cost
            and prev_receipt.tokens == late_receipt.tokens
            and actual_windows is not None
            and actual_windows != prev_windows
        )
        if (
            prev_receipt is not None
            and not windows_only_update
            and not should_supersede_receipt(prev_receipt, late_receipt)
        ):
            self._store.write_audit_event(
                conn,
                event_type="out_of_order_late_receipt_ignored",
                actor=actor,
                entity_type="hold",
                entity_id=hold.hold_id,
                revision=revision,
                detail={
                    "ignored_receipt_id": late_receipt.receipt_id,
                    "current_receipt_id": prev_receipt.receipt_id,
                },
                created_at=now_iso,
            )
            return ReconciliationResult(
                hold=hold,
                receipt=prev_receipt,
                adjustment=self._find_latest_adjustment(conn, hold.hold_id),
                overrun=bool(settlement_row["overrun"]),
                overrun_reasons=(),
                suspended_scopes=self._active_suspension_scopes(conn),
                idempotent=True,
            )

        stored_receipt, _ = store_receipt_in_tx(
            self._store,
            conn,
            receipt=late_receipt,
            hold_id=hold.hold_id,
            recorded_at=now_iso,
            revision=revision,
            actor=actor,
            allow_supersede_for_provider=True,
        )
        new_fee = self._cash_fee_micros(stored_receipt)
        delta_fee = new_fee - prev_fee
        all_keys = set(prev_windows) | set(new_windows)
        delta_windows = {
            k: new_windows.get(k, 0.0) - prev_windows.get(k, 0.0)
            for k in sorted(all_keys)
            if abs(new_windows.get(k, 0.0) - prev_windows.get(k, 0.0)) > _EPSILON
        }

        conn.execute(
            "UPDATE holds SET receipt_id = ? WHERE hold_id = ?",
            (stored_receipt.receipt_id, hold.hold_id),
        )
        updated_hold = replace(hold, receipt_id=stored_receipt.receipt_id)
        conn.execute(
            """
            UPDATE hold_settlements
            SET receipt_id = ?,
                fee_micros = ?,
                currency = ?,
                windows_json = ?,
                pool_reading_seq = ?,
                settled_via = 'reconcile'
            WHERE hold_id = ?
            """,
            (
                stored_receipt.receipt_id,
                new_fee,
                stored_receipt.cost.currency,
                json.dumps(dict(sorted(new_windows.items())), separators=(",", ":")),
                pool_reading_seq,
                hold.hold_id,
            ),
        )
        overrun_reasons, suspended_scopes = self._evaluate_overruns_and_suspensions(
            conn,
            hold=updated_hold,
            receipt=stored_receipt,
            actual_windows=new_windows,
            pool_reading_seq=pool_reading_seq,
            now=now,
            now_iso=now_iso,
            revision=revision,
            actor=actor,
        )
        overrun = bool(overrun_reasons)
        conn.execute(
            "UPDATE hold_settlements SET overrun = ? WHERE hold_id = ?",
            (1 if overrun else 0, hold.hold_id),
        )
        adj = self._insert_adjustment(
            conn,
            hold=updated_hold,
            idempotency_key=adj_key,
            receipt=stored_receipt,
            kind="late_receipt_adjustment",
            delta_fee_micros=delta_fee,
            delta_windows=delta_windows,
            overrun=overrun,
            reason=reason or "late_receipt_adjustment",
            recorded_at=now_iso,
            payload_hash=adj_hash,
        )
        self._store.write_audit_event(
            conn,
            event_type="hold_late_receipt_adjusted",
            actor=actor,
            entity_type="hold",
            entity_id=hold.hold_id,
            revision=revision,
            detail={
                "previous_receipt_id": prev_receipt_id,
                "new_receipt_id": stored_receipt.receipt_id,
                "delta_fee_micros": delta_fee,
                "delta_windows": delta_windows,
                "overrun": overrun,
                "reason": reason or "late_receipt_adjustment",
            },
            created_at=now_iso,
        )
        return ReconciliationResult(
            hold=updated_hold,
            receipt=stored_receipt,
            adjustment=adj,
            overrun=overrun,
            overrun_reasons=overrun_reasons,
            suspended_scopes=suspended_scopes,
            idempotent=False,
        )

    def _handle_duplicate_or_late_settle(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        incoming_receipt: UsageReceipt,
        incoming_windows: dict[str, float] | None,
        revision: int,
        now_iso: str,
        actor: str,
    ) -> SettlementResult:
        settlement_row = conn.execute(
            "SELECT * FROM hold_settlements WHERE hold_id = ?",
            (hold.hold_id,),
        ).fetchone()
        assert settlement_row is not None
        current_receipt = self._load_receipt_by_id(conn, str(settlement_row["receipt_id"]))
        assert current_receipt is not None
        current_windows = {
            str(k): float(v) for k, v in json.loads(str(settlement_row["windows_json"])).items()
        }
        existing_adj = self._find_latest_adjustment(conn, hold.hold_id)

        if incoming_receipt.idempotency_key == current_receipt.idempotency_key:
            if canonical_payload_hash(self._comparable_receipt_dict(incoming_receipt)) != canonical_payload_hash(
                self._comparable_receipt_dict(current_receipt)
            ):
                raise IdempotencyConflictError(
                    f"Settle receipt idempotency_key {incoming_receipt.idempotency_key!r} conflicts with existing receipt"
                )
            return SettlementResult(
                hold=hold,
                receipt=current_receipt,
                actual_windows=current_windows,
                overrun=bool(settlement_row["overrun"]),
                overrun_reasons=(),
                suspended_scopes=self._active_suspension_scopes(conn),
                idempotent=True,
                adjustment=existing_adj,
            )

        if self._is_same_or_duplicate_receipt(
            current_receipt,
            incoming_receipt,
            prev_windows=current_windows,
            new_windows=incoming_windows,
        ):
            return SettlementResult(
                hold=hold,
                receipt=current_receipt,
                actual_windows=current_windows,
                overrun=bool(settlement_row["overrun"]),
                overrun_reasons=(),
                suspended_scopes=self._active_suspension_scopes(conn),
                idempotent=True,
                adjustment=existing_adj,
            )

        self._store.write_audit_event(
            conn,
            event_type="out_of_order_settlement_ignored",
            actor=actor,
            entity_type="hold",
            entity_id=hold.hold_id,
            revision=revision,
            detail={
                "ignored_receipt_id": incoming_receipt.receipt_id,
                "current_receipt_id": current_receipt.receipt_id,
                "settled_via": str(settlement_row["settled_via"]),
            },
            created_at=now_iso,
        )
        return SettlementResult(
            hold=hold,
            receipt=current_receipt,
            actual_windows=current_windows,
            overrun=bool(settlement_row["overrun"]),
            overrun_reasons=(),
            suspended_scopes=self._active_suspension_scopes(conn),
            idempotent=True,
            adjustment=existing_adj,
        )

    def _evaluate_overruns_and_suspensions(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        receipt: UsageReceipt,
        actual_windows: Mapping[str, float],
        pool_reading_seq: int,
        now: datetime.datetime,
        now_iso: str,
        revision: int,
        actor: str,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        overrun_reasons: list[str] = []
        suspended_scopes: list[str] = []

        actual_fee = self._cash_fee_micros(receipt)
        if hold.max_incremental_fee_micros is not None and actual_fee > hold.max_incremental_fee_micros:
            overrun_reasons.append("fee_exceeded_estimate")

        if any(
            amt > hold.estimated_windows.get(window_id, 0.0) + _EPSILON
            for window_id, amt in actual_windows.items()
        ):
            overrun_reasons.append("window_exceeded_estimate")

        limit_row = conn.execute(
            "SELECT * FROM project_limits WHERE project_id = ?",
            (hold.project_id,),
        ).fetchone()
        limit: ProjectLimit | None = (
            self._store.row_to_project_limit(limit_row) if limit_row is not None else None
        )

        if limit is not None and limit.max_cash_micros is not None:
            spent_cash = self._store.project_cash_spent(conn, hold.project_id, limit.currency)
            if spent_cash > limit.max_cash_micros:
                overrun_reasons.append("cash_ceiling_overdrawn")
                activate_suspension(
                    conn,
                    scope="cash",
                    entitlement_id=None,
                    pool_id=None,
                    project_id=hold.project_id,
                    window_id=None,
                    reason="cash_overrun_suspended",
                    hold_id=hold.hold_id,
                    pool_reading_seq=None,
                    created_at=now_iso,
                )
                suspended_scopes.append(f"cash:{hold.project_id}")
            else:
                self._clear_suspension(
                    conn,
                    scope="cash",
                    project_id=hold.project_id,
                    cleared_at=now_iso,
                )

        pool_row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (hold.pool_id,)).fetchone()
        if pool_row is not None:
            pool = self._store.row_to_pool(conn, pool_row)
            entitlement_pools = tuple(
                self._store.row_to_pool(conn, r)
                for r in conn.execute(
                    "SELECT * FROM pools WHERE entitlement_id = ? ORDER BY sort_order, pool_id",
                    (pool.entitlement_id,),
                ).fetchall()
            )
            entitlement_pool_ids = tuple(p.pool_id for p in entitlement_pools)
            active_holds = tuple(
                self._store.row_to_hold(r)
                for r in conn.execute(
                    f"SELECT * FROM holds WHERE pool_id IN ({','.join('?' for _ in entitlement_pool_ids)}) AND state IN (?, ?, ?)",
                    (*entitlement_pool_ids, *_ACTIVE_HOLD_STATES),
                ).fetchall()
            )

            for window in pool.windows:
                if window.freshness == "missing" or window.remaining is None:
                    continue
                if window.resets_at is not None and now >= parse_utc(window.resets_at):
                    continue
                active_sum = effective_window_sum(active_holds, window.window_id)
                settled_sum = settled_window_sum(
                    self._store,
                    conn,
                    entitlement_pool_ids,
                    window.window_id,
                )
                offline_sum = sum(
                    max(0.0, alloc.amount - alloc.consumed)
                    for p in entitlement_pools
                    for alloc in p.offline_allocations
                    if alloc.exclusive and alloc.unit == window.unit and now < parse_utc(alloc.expires_at)
                )
                usable_raw = window.remaining - pool.safety_margin - active_sum - settled_sum - offline_sum
                if usable_raw < -_EPSILON:
                    if "pool_window_overdrawn" not in overrun_reasons:
                        overrun_reasons.append("pool_window_overdrawn")
                    activate_suspension(
                        conn,
                        scope="pool",
                        entitlement_id=pool.entitlement_id,
                        pool_id=pool.pool_id,
                        project_id=None,
                        window_id=window.window_id,
                        reason="pool_overrun_suspended",
                        hold_id=hold.hold_id,
                        pool_reading_seq=pool_reading_seq,
                        created_at=now_iso,
                    )
                    scope_label = f"pool:{pool.pool_id}"
                    if scope_label not in suspended_scopes:
                        suspended_scopes.append(scope_label)
                else:
                    self._clear_suspension(
                        conn,
                        scope="pool",
                        pool_id=pool.pool_id,
                        window_id=window.window_id,
                        cleared_at=now_iso,
                    )

            if limit is not None and pool.pool_id in limit.pool_caps:
                cap = limit.pool_caps[pool.pool_id]
                proj_active = [h for h in active_holds if h.project_id == hold.project_id]
                window_keys = sorted({*actual_windows.keys(), *(w.window_id for w in pool.windows)})
                for w_id in window_keys:
                    proj_active_sum = effective_window_sum(proj_active, w_id)
                    proj_settled_sum = settled_window_sum(
                        self._store,
                        conn,
                        entitlement_pool_ids,
                        w_id,
                        project_id=hold.project_id,
                    )
                    proj_offline = sum(
                        self._store.active_offline_unit_sum(
                            entitlement_pools, unit=w.unit, now=now, project_id=hold.project_id
                        )
                        for w in pool.windows if w.window_id == w_id
                    )
                    if proj_active_sum + proj_settled_sum + proj_offline > cap + _EPSILON:
                        if "project_pool_cap_overdrawn" not in overrun_reasons:
                            overrun_reasons.append("project_pool_cap_overdrawn")
                        activate_suspension(
                            conn,
                            scope="project_pool",
                            entitlement_id=pool.entitlement_id,
                            pool_id=pool.pool_id,
                            project_id=hold.project_id,
                            window_id=w_id,
                            reason="project_pool_overrun_suspended",
                            hold_id=hold.hold_id,
                            pool_reading_seq=pool_reading_seq,
                            created_at=now_iso,
                        )
                        scope_label = f"project_pool:{hold.project_id}:{pool.pool_id}"
                        if scope_label not in suspended_scopes:
                            suspended_scopes.append(scope_label)
                    else:
                        self._clear_suspension(
                            conn,
                            scope="project_pool",
                            pool_id=pool.pool_id,
                            project_id=hold.project_id,
                            window_id=w_id,
                            cleared_at=now_iso,
                        )

        if overrun_reasons:
            self._store.write_audit_event(
                conn,
                event_type="hold_overrun_recorded",
                actor=actor,
                entity_type="hold",
                entity_id=hold.hold_id,
                revision=revision,
                detail={
                    "overrun_reasons": overrun_reasons,
                    "suspended_scopes": suspended_scopes,
                    "actual_fee_micros": actual_fee,
                    "actual_windows": dict(sorted(actual_windows.items())),
                },
                created_at=now_iso,
            )
        return tuple(overrun_reasons), tuple(suspended_scopes)

    def _clear_suspension(
        self,
        conn: sqlite3.Connection,
        *,
        scope: str,
        pool_id: str | None = None,
        project_id: str | None = None,
        window_id: str | None = None,
        cleared_at: str,
    ) -> None:
        clauses = ["active = 1", "scope = ?"]
        params: list[Any] = [scope]
        if pool_id is not None:
            clauses.append("pool_id = ?")
            params.append(pool_id)
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if window_id is not None:
            clauses.append("window_id = ?")
            params.append(window_id)
        conn.execute(
            f"UPDATE overrun_suspensions SET active = 0, cleared_at = ? WHERE {' AND '.join(clauses)}",
            [cleared_at, *params],
        )

    def _active_suspension_scopes(self, conn: sqlite3.Connection) -> tuple[str, ...]:
        rows = conn.execute(
            "SELECT scope, pool_id, project_id FROM overrun_suspensions WHERE active = 1 ORDER BY created_at"
        ).fetchall()
        scopes: list[str] = []
        for row in rows:
            scope = str(row["scope"])
            if scope == "cash":
                label = f"cash:{row['project_id']}"
            elif scope == "pool":
                label = f"pool:{row['pool_id']}"
            else:
                label = f"project_pool:{row['project_id']}:{row['pool_id']}"
            if label not in scopes:
                scopes.append(label)
        return tuple(scopes)

    def _insert_adjustment(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        idempotency_key: str,
        receipt: UsageReceipt | None,
        kind: str,
        delta_fee_micros: int,
        delta_windows: Mapping[str, float],
        overrun: bool,
        reason: str,
        recorded_at: str,
        payload_hash: str | None = None,
    ) -> UsageAdjustment:
        adj_id = f"adj-{uuid.uuid4().hex[:16]}"
        effective_hash = payload_hash or canonical_payload_hash(
            {
                "hold_id": hold.hold_id,
                "receipt_id": receipt.receipt_id if receipt is not None else None,
                "kind": kind,
                "delta_fee_micros": delta_fee_micros,
                "delta_windows": dict(sorted(delta_windows.items())),
            }
        )
        currency = receipt.cost.currency if receipt is not None else hold.currency
        conn.execute(
            """
            INSERT INTO hold_adjustments(
                adjustment_id, hold_id, idempotency_key, payload_hash,
                receipt_id, provider_receipt_id, project_id, pool_id,
                kind, delta_fee_micros, currency, delta_windows_json,
                overrun, reason, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                adj_id,
                hold.hold_id,
                idempotency_key,
                effective_hash,
                receipt.receipt_id if receipt is not None else None,
                receipt.provider_receipt_id if receipt is not None else None,
                hold.project_id,
                hold.pool_id,
                kind,
                delta_fee_micros,
                currency,
                json.dumps(dict(sorted(delta_windows.items())), separators=(",", ":")),
                1 if overrun else 0,
                reason,
                recorded_at,
            ),
        )
        return UsageAdjustment(
            adjustment_id=adj_id,
            hold_id=hold.hold_id,
            idempotency_key=idempotency_key,
            receipt_id=receipt.receipt_id if receipt is not None else None,
            provider_receipt_id=receipt.provider_receipt_id if receipt is not None else None,
            project_id=hold.project_id,
            pool_id=hold.pool_id,
            kind=kind,
            delta_fee_micros=delta_fee_micros,
            currency=currency,
            delta_windows=dict(sorted(delta_windows.items())),
            overrun=overrun,
            reason=reason,
            recorded_at=recorded_at,
        )

    def _parse_receipt(self, receipt: UsageReceipt | Mapping[str, Any]) -> UsageReceipt:
        if isinstance(receipt, UsageReceipt):
            raw = receipt.to_dict()
            assert_write_schema_version(raw)
            assert_no_sensitive_payload(raw)
            return receipt
        assert_write_schema_version(receipt)
        assert_no_sensitive_payload(receipt)
        return UsageReceipt.from_dict(receipt, strict_write=True)

    def _validate_actual_windows(
        self,
        actual_windows: Mapping[str, float] | None,
    ) -> dict[str, float] | None:
        if actual_windows is None:
            return None
        out: dict[str, float] = {}
        for window_id, amt in actual_windows.items():
            if isinstance(amt, bool) or not isinstance(amt, (int, float)) or float(amt) < 0.0:
                raise ContractError(f"actual_windows[{window_id!r}] must be a non-negative number")
            out[str(window_id)] = float(amt)
        return out

    def _validate_receipt_matches_hold(
        self,
        conn: sqlite3.Connection,
        receipt: UsageReceipt,
        hold: HoldRecord,
    ) -> None:
        if receipt.hold_id is not None and receipt.hold_id != hold.hold_id:
            raise ContractError(
                f"Receipt hold_id {receipt.hold_id!r} does not match target hold {hold.hold_id!r}"
            )
        if receipt.project_id != hold.project_id:
            raise ContractError(
                f"Receipt project_id {receipt.project_id!r} does not match hold project_id {hold.project_id!r}"
            )
        if receipt.pool_id != hold.pool_id:
            raise ContractError(
                f"Receipt pool_id {receipt.pool_id!r} does not match hold pool_id {hold.pool_id!r}"
            )
        if receipt.cost.funding_class == "cash_spend":
            curr = require_cash_currency(receipt.cost.currency, context="cash_spend receipt")
            if hold.currency is not None:
                if curr != hold.currency:
                    raise ContractError(
                        f"Currency mismatch: receipt currency {curr!r} does not match hold currency {hold.currency!r}"
                    )
            else:
                pool_row = conn.execute("SELECT kind FROM pools WHERE pool_id = ?", (hold.pool_id,)).fetchone()
                cand_row = conn.execute(
                    "SELECT cost_tier FROM candidates WHERE candidate_id = ?",
                    (hold.candidate_id,),
                ).fetchone()
                is_paid_hold = (
                    (hold.max_incremental_fee_micros is not None and hold.max_incremental_fee_micros > 0)
                    or (pool_row is not None and str(pool_row["kind"]) == "api_budget")
                    or (cand_row is not None and str(cand_row["cost_tier"]) == "paid_api")
                )
                if is_paid_hold:
                    raise ContractError(
                        f"Currency mismatch: hold {hold.hold_id!r} is missing currency for cash_spend settlement"
                    )
            limit_row = conn.execute(
                "SELECT currency FROM project_limits WHERE project_id = ?",
                (hold.project_id,),
            ).fetchone()
            if limit_row is not None and curr != str(limit_row["currency"]):
                raise ContractError(
                    f"Currency mismatch: receipt currency {curr!r} does not match project currency {limit_row['currency']!r}"
                )
        elif (
            hold.currency is not None
            and receipt.cost.currency is not None
            and receipt.cost.currency != hold.currency
        ):
            raise ContractError(
                f"Currency mismatch: receipt currency {receipt.cost.currency!r} does not match hold currency {hold.currency!r}"
            )

    def _cash_fee_micros(self, receipt: UsageReceipt) -> int:
        if receipt.cost.funding_class == "cash_spend" and receipt.cost.amount_micros is not None:
            return receipt.cost.amount_micros
        return 0

    def _comparable_receipt_dict(self, receipt: UsageReceipt) -> dict[str, Any]:
        raw = receipt.to_dict()
        raw["hold_id"] = None
        return raw

    def _receipt_adjustment_hash(
        self,
        receipt: UsageReceipt,
        actual_windows: dict[str, float] | None,
    ) -> str:
        return canonical_payload_hash(
            {
                "receipt": self._comparable_receipt_dict(receipt),
                "actual_windows": dict(sorted(actual_windows.items())) if actual_windows is not None else None,
            }
        )

    def _is_same_or_duplicate_receipt(
        self,
        existing: UsageReceipt | None,
        incoming: UsageReceipt,
        *,
        prev_windows: dict[str, float],
        new_windows: dict[str, float] | None,
    ) -> bool:
        if existing is None:
            return False
        windows_match = new_windows is None or new_windows == prev_windows
        if existing.receipt_id == incoming.receipt_id and windows_match:
            return True
        if (
            existing.provider_receipt_id is not None
            and incoming.provider_receipt_id == existing.provider_receipt_id
            and incoming.attempt_id == existing.attempt_id
            and incoming.cost == existing.cost
            and incoming.tokens == existing.tokens
            and windows_match
        ):
            return True
        return False

    def _load_hold(self, conn: sqlite3.Connection, hold_id: str) -> HoldRecord:
        row = conn.execute("SELECT * FROM holds WHERE hold_id = ?", (hold_id,)).fetchone()
        if row is None:
            raise HoldNotFoundError(f"Unknown hold {hold_id!r}")
        return self._store.row_to_hold(row)

    def _load_receipt_by_id(self, conn: sqlite3.Connection, receipt_id: str) -> UsageReceipt | None:
        row = conn.execute(
            "SELECT payload_json FROM receipts WHERE receipt_id = ?",
            (receipt_id,),
        ).fetchone()
        if row is None:
            return None
        return UsageReceipt.from_dict(json.loads(str(row["payload_json"])), strict_write=False)

    def _find_latest_adjustment(
        self,
        conn: sqlite3.Connection,
        hold_id: str,
        *,
        kind: str | None = None,
    ) -> UsageAdjustment | None:
        if kind is not None:
            row = conn.execute(
                "SELECT * FROM hold_adjustments WHERE hold_id = ? AND kind = ? ORDER BY recorded_at DESC, adjustment_id DESC LIMIT 1",
                (hold_id, kind),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM hold_adjustments WHERE hold_id = ? ORDER BY recorded_at DESC, adjustment_id DESC LIMIT 1",
                (hold_id,),
            ).fetchone()
        return self._row_to_adjustment(row) if row is not None else None

    def _record_operation_key(
        self,
        conn: sqlite3.Connection,
        operation: str,
        idempotency_key: str,
        hold_id: str,
        created_at: str,
    ) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO hold_operation_idempotency(
                operation, idempotency_key, hold_id, payload_hash, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                operation,
                idempotency_key,
                hold_id,
                canonical_payload_hash({"operation": operation, "hold_id": hold_id}),
                created_at,
            ),
        )

    def _load_adjustments(
        self,
        conn: sqlite3.Connection,
        *,
        hold_id: str | None = None,
        project_id: str | None = None,
        pool_id: str | None = None,
    ) -> tuple[UsageAdjustment, ...]:
        clauses: list[str] = []
        params: list[str] = []
        if hold_id is not None:
            clauses.append("hold_id = ?")
            params.append(hold_id)
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if pool_id is not None:
            clauses.append("pool_id = ?")
            params.append(pool_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM hold_adjustments {where_sql} ORDER BY recorded_at, adjustment_id",
            params,
        ).fetchall()
        return tuple(self._row_to_adjustment(row) for row in rows)

    def _row_to_adjustment(self, row: sqlite3.Row) -> UsageAdjustment:
        return UsageAdjustment(
            adjustment_id=str(row["adjustment_id"]),
            hold_id=str(row["hold_id"]),
            idempotency_key=str(row["idempotency_key"]),
            receipt_id=str(row["receipt_id"]) if row["receipt_id"] is not None else None,
            provider_receipt_id=(
                str(row["provider_receipt_id"]) if row["provider_receipt_id"] is not None else None
            ),
            project_id=str(row["project_id"]),
            pool_id=str(row["pool_id"]),
            kind=str(row["kind"]),
            delta_fee_micros=int(row["delta_fee_micros"]),
            currency=str(row["currency"]) if row["currency"] is not None else None,
            delta_windows={
                str(k): float(v) for k, v in json.loads(str(row["delta_windows_json"])).items()
            },
            overrun=bool(row["overrun"]),
            reason=str(row["reason"]),
            recorded_at=str(row["recorded_at"]),
        )
