from __future__ import annotations

import datetime
import json
import sqlite3
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from ai_routing.clock import Clock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    CatalogCandidate,
    ContractError,
    HoldRecord,
    PoolState,
    ProjectLimit,
    ProtectedShare,
    ReserveRequest,
    ReserveResponse,
    assert_no_sensitive_payload,
    assert_write_schema_version,
)
from ai_routing.ledger.errors import IdempotencyConflictError
from ai_routing.ledger.recovery import (
    effective_fee_sum,
    effective_window_sum,
    active_overrun_suspension_reason,
    settled_window_sum,
    sweep_expired_holds_in_conn,
)
from ai_routing.ledger.store import LedgerStore

_ACTIVE_HOLD_STATES = ("reserved", "started", "uncertain")
_EPSILON = 1e-12


def effective_priority(
    priority: int,
    queued_at: datetime.datetime | str,
    now: datetime.datetime | str,
    *,
    aging_half_life_seconds: float = 300.0,
) -> float:
    """Compute effective priority with monotonic aging strictly within a priority class."""
    if aging_half_life_seconds <= 0:
        raise ValueError("aging_half_life_seconds must be positive")
    queued_dt = parse_utc(queued_at) if isinstance(queued_at, str) else queued_at.astimezone(datetime.UTC)
    now_dt = parse_utc(now) if isinstance(now, str) else now.astimezone(datetime.UTC)
    age_seconds = max(0.0, (now_dt - queued_dt).total_seconds())
    within_class_boost = age_seconds / (age_seconds + aging_half_life_seconds)
    return float(priority) + within_class_boost


def rank_queued_requests(
    requests: Sequence[ReserveRequest],
    now: datetime.datetime | str,
    *,
    aging_half_life_seconds: float = 300.0,
) -> tuple[ReserveRequest, ...]:
    """Order queued reservation requests by priority class and oldest wait time first."""
    now_dt = parse_utc(now) if isinstance(now, str) else now.astimezone(datetime.UTC)
    now_iso = format_utc(now_dt)

    def _sort_key(req: ReserveRequest) -> tuple[float, datetime.datetime, str]:
        queued_str = req.queued_at if req.queued_at is not None else now_iso
        queued_dt = parse_utc(queued_str)
        score = effective_priority(
            req.priority,
            queued_dt,
            now_dt,
            aging_half_life_seconds=aging_half_life_seconds,
        )
        return (-score, queued_dt, req.idempotency_key)

    return tuple(sorted(requests, key=_sort_key))


class ReservationEngine:
    """Atomic SQLite-backed reservation and protected-share engine."""

    def __init__(self, store: LedgerStore, *, clock: Clock) -> None:
        self._store = store
        self._clock = clock

    def reserve(
        self,
        request: ReserveRequest | Mapping[str, Any],
        *,
        actor: str = "service",
        allow_stale: bool = False,
    ) -> ReserveResponse:
        parsed = self._parse_reserve_request(request)
        payload_hash = parsed.payload_hash()

        with self._store.transaction(write=True) as conn:
            now = self._clock.now()
            now_iso = format_utc(now)
            meta = self._store.read_meta(conn)
            current_revision = int(meta.get("snapshot_revision", "0"))

            replayed = self._check_idempotency(
                conn,
                idempotency_key=parsed.idempotency_key,
                payload_hash=payload_hash,
                current_revision=current_revision,
            )
            if replayed is not None:
                return replayed

            sweep_expired_holds_in_conn(
                self._store,
                conn,
                now=now,
                now_iso=now_iso,
                revision=current_revision,
            )

            def _deny(reason: str, earliest_retry_at: str | None = None) -> ReserveResponse:
                return self._deny_and_record(
                    conn,
                    idempotency_key=parsed.idempotency_key,
                    payload_hash=payload_hash,
                    current_revision=current_revision,
                    reason=reason,
                    earliest_retry_at=earliest_retry_at,
                    now_iso=now_iso,
                )

            if parsed.snapshot_revision != current_revision:
                return _deny("stale_snapshot_revision")

            candidate, pool = self._resolve_candidate_and_pool(conn, parsed)
            if candidate is None:
                return _deny("unknown_candidate")
            if not candidate.enabled:
                return _deny("candidate_disabled")
            if candidate.lifecycle in {"deprecated", "retired"}:
                return _deny("candidate_retired")
            if pool is None:
                return _deny("unknown_pool")
            if self._is_pool_mismatch(conn, parsed.pool_id, pool):
                return _deny("pool_mismatch")
            if pool.authority != "shared":
                return _deny("pool_not_shared_authority")

            uncertain_denial = self._check_uncertain_paid_call(
                conn,
                parsed=parsed,
                pool=pool,
                candidate=candidate,
            )
            if uncertain_denial is not None:
                return _deny(uncertain_denial)

            entitlement_pools = self._load_entitlement_pools(conn, pool.entitlement_id)
            entitlement_pool_ids = tuple(p.pool_id for p in entitlement_pools)
            active_holds = self._load_active_holds(conn, entitlement_pool_ids)
            protected_shares = self._load_protected_shares(conn, entitlement_pools)

            target_share, share_error = self._resolve_parent_share(
                conn,
                parsed=parsed,
                entitlement_pool_ids=entitlement_pool_ids,
                protected_shares=protected_shares,
                now=now,
            )
            if share_error is not None:
                return _deny(share_error)

            parent_hold, hold_error = self._resolve_parent_hold(
                conn,
                parsed=parsed,
                entitlement_pool_ids=entitlement_pool_ids,
            )
            if hold_error is not None:
                return _deny(hold_error)

            effective_active_holds = (
                tuple(h for h in active_holds if h.hold_id != parent_hold.hold_id)
                if parent_hold is not None and parent_hold.state == "reserved"
                else active_holds
            )

            limit_denial = self._check_project_limits(
                conn,
                parsed=parsed,
                pool=pool,
                candidate=candidate,
                entitlement_pool_ids=entitlement_pool_ids,
                active_holds=effective_active_holds,
                parent_hold=parent_hold,
                now=now,
            )
            if limit_denial is not None:
                return _deny(*limit_denial)

            is_paid_req = (
                candidate.cost_tier == "paid_api"
                or pool.kind == "api_budget"
                or (parsed.max_incremental_fee_micros or 0) > 0
            )
            overrun_reason = active_overrun_suspension_reason(
                self._store,
                conn,
                pool=pool,
                entitlement_pool_ids=entitlement_pool_ids,
                project_id=parsed.project_id,
                is_paid_request=is_paid_req,
            )
            if overrun_reason is not None:
                return _deny(overrun_reason)

            conc_denial = self._check_concurrency(
                entitlement_pools=entitlement_pools,
                active_holds=effective_active_holds,
                now=now,
            )
            if conc_denial is not None:
                return _deny(*conc_denial)

            window_denial = self._check_windows(
                conn,
                parsed=parsed,
                pool=pool,
                entitlement_pools=entitlement_pools,
                entitlement_pool_ids=entitlement_pool_ids,
                active_holds=effective_active_holds,
                protected_shares=protected_shares,
                target_share=target_share,
                parent_hold=parent_hold,
                now=now,
                allow_stale=allow_stale,
            )
            if window_denial is not None:
                return _deny(*window_denial)

            queued_at_iso = format_utc(parse_utc(parsed.queued_at)) if parsed.queued_at is not None else now_iso
            lease_expires_iso = format_utc(now + datetime.timedelta(seconds=parsed.lease_seconds))
            hold = HoldRecord(
                hold_id=f"hold-{uuid.uuid4().hex[:16]}",
                idempotency_key=parsed.idempotency_key,
                payload_hash=payload_hash,
                project_id=parsed.project_id,
                run_id=parsed.run_id,
                work_unit_id=parsed.work_unit_id,
                role=parsed.role,
                attempt=parsed.attempt,
                pool_id=pool.pool_id,
                candidate_id=candidate.candidate_id,
                priority=parsed.priority,
                queued_at=queued_at_iso,
                policy_revision=parsed.policy_revision,
                snapshot_revision=current_revision,
                estimated_windows=dict(sorted(parsed.estimated_windows.items())),
                max_incremental_fee_micros=parsed.max_incremental_fee_micros,
                currency=parsed.currency,
                parent_hold_id=parsed.parent_hold_id,
                parent_share_id=parsed.parent_share_id,
                state="reserved",
                created_at=now_iso,
                lease_expires_at=lease_expires_iso,
            )
            self._store.insert_hold(conn, hold)
            self._apply_parent_conversions(
                conn,
                hold=hold,
                target_share=target_share,
                parent_hold=parent_hold,
                entitlement_pools=entitlement_pools,
                revision=current_revision,
                now_iso=now_iso,
            )
            self._store.write_audit_event(
                conn,
                event_type="hold_reserved",
                actor=actor,
                entity_type="hold",
                entity_id=hold.hold_id,
                revision=current_revision,
                detail={
                    "project_id": hold.project_id,
                    "pool_id": hold.pool_id,
                    "candidate_id": hold.candidate_id,
                },
                created_at=now_iso,
            )
            response = ReserveResponse(
                granted=True,
                current_revision=current_revision,
                hold=hold,
            )
            self._record_idempotency(conn, parsed.idempotency_key, payload_hash, response, now_iso)
            return response

    def register_protected_share(
        self,
        share: ProtectedShare | Mapping[str, Any],
        *,
        actor: str = "service",
    ) -> ProtectedShare:
        parsed = self._parse_protected_share(share)
        with self._store.transaction(write=True) as conn:
            now_iso = self._clock.now_iso()
            pool_row = conn.execute(
                "SELECT pool_id FROM pools WHERE pool_id = ?",
                (parsed.pool_id,),
            ).fetchone()
            if pool_row is None:
                raise ContractError(f"ProtectedShare {parsed.share_id!r} references unknown pool {parsed.pool_id!r}")

            existing_row = conn.execute(
                "SELECT * FROM protected_shares WHERE share_id = ?",
                (parsed.share_id,),
            ).fetchone()
            if existing_row is not None:
                existing = self._store.row_to_protected_share(existing_row)
                if existing == parsed:
                    return existing
                raise IdempotencyConflictError(
                    f"ProtectedShare {parsed.share_id!r} already exists with different attributes"
                )

            meta = self._store.read_meta(conn)
            next_rev = int(meta.get("snapshot_revision", "0")) + 1
            sort_order = self._store.next_sort_order(conn, "protected_shares")
            self._store.upsert_protected_share(conn, parsed, sort_order)
            self._store.write_meta(conn, "snapshot_revision", str(next_rev))
            self._store.write_audit_event(
                conn,
                event_type="protected_share_registered",
                actor=actor,
                entity_type="protected_share",
                entity_id=parsed.share_id,
                revision=next_rev,
                detail={
                    "pool_id": parsed.pool_id,
                    "purpose": parsed.purpose,
                    "amount": parsed.amount,
                },
                created_at=now_iso,
            )
            return parsed

    def _deny_and_record(
        self,
        conn: sqlite3.Connection,
        *,
        idempotency_key: str,
        payload_hash: str,
        current_revision: int,
        reason: str,
        now_iso: str,
        earliest_retry_at: str | None = None,
    ) -> ReserveResponse:
        denied = ReserveResponse(
            granted=False,
            current_revision=current_revision,
            reason=reason,
            earliest_retry_at=earliest_retry_at,
        )
        if reason not in {"stale_snapshot_revision", "insufficient_window_capacity", "concurrency_limit_reached"}:
            self._record_idempotency(conn, idempotency_key, payload_hash, denied, now_iso)
        return denied

    def _parse_reserve_request(self, request: ReserveRequest | Mapping[str, Any]) -> ReserveRequest:
        if isinstance(request, ReserveRequest):
            raw = request.to_dict()
            assert_write_schema_version(raw)
            assert_no_sensitive_payload(raw)
            parsed = request
        else:
            assert_write_schema_version(request)
            assert_no_sensitive_payload(request)
            parsed = ReserveRequest.from_dict(request)
        if parsed.lease_seconds <= 0:
            raise ContractError("lease_seconds must be positive")
        for window_id, amount in parsed.estimated_windows.items():
            if amount < 0:
                raise ContractError(f"estimated_windows[{window_id!r}] must be non-negative")
        if parsed.max_incremental_fee_micros is not None and parsed.max_incremental_fee_micros < 0:
            raise ContractError("max_incremental_fee_micros must be non-negative")
        return parsed

    def _parse_protected_share(self, share: ProtectedShare | Mapping[str, Any]) -> ProtectedShare:
        if isinstance(share, ProtectedShare):
            assert_no_sensitive_payload(share.to_dict())
            parsed = share
        else:
            assert_no_sensitive_payload(share)
            if "schema_version" in share:
                assert_write_schema_version(share)
            parsed = ProtectedShare.from_dict(share)
        if parsed.amount <= 0:
            raise ContractError("ProtectedShare.amount must be positive")
        if parsed.expires_at is not None:
            parsed = replace(parsed, expires_at=format_utc(parse_utc(parsed.expires_at)))
        return parsed

    def _check_idempotency(
        self,
        conn: sqlite3.Connection,
        *,
        idempotency_key: str,
        payload_hash: str,
        current_revision: int,
    ) -> ReserveResponse | None:
        existing_row = conn.execute(
            "SELECT payload_hash, response_json FROM reserve_idempotency WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing_row is not None:
            if str(existing_row["payload_hash"]) == payload_hash:
                return ReserveResponse.from_dict(json.loads(str(existing_row["response_json"])))
            raise IdempotencyConflictError(
                f"Idempotency key {idempotency_key!r} already used with a different payload"
            )

        hold_row = conn.execute(
            "SELECT * FROM holds WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if hold_row is not None:
            hold = self._store.row_to_hold(hold_row)
            if hold.payload_hash == payload_hash:
                return ReserveResponse(
                    granted=True,
                    current_revision=current_revision,
                    hold=hold,
                )
            raise IdempotencyConflictError(
                f"Idempotency key {idempotency_key!r} already used with a different payload"
            )
        return None

    def _record_idempotency(
        self,
        conn: sqlite3.Connection,
        idempotency_key: str,
        payload_hash: str,
        response: ReserveResponse,
        created_at: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO reserve_idempotency(idempotency_key, payload_hash, response_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                idempotency_key,
                payload_hash,
                json.dumps(response.to_dict(), sort_keys=True, separators=(",", ":")),
                created_at,
            ),
        )

    def _resolve_candidate_and_pool(
        self,
        conn: sqlite3.Connection,
        request: ReserveRequest,
    ) -> tuple[CatalogCandidate | None, PoolState | None]:
        cand_row = conn.execute(
            "SELECT * FROM candidates WHERE candidate_id = ?",
            (request.candidate_id,),
        ).fetchone()
        candidate = self._store.row_to_candidate(cand_row) if cand_row is not None else None

        identity = request.execution_identity
        if candidate is None and request.candidate_id == identity.requested_alias:
            matches = [
                c for c in (
                    self._store.row_to_candidate(row) for row in conn.execute(
                        "SELECT * FROM candidates WHERE requested_alias = ?", (request.candidate_id,)
                    )
                )
                if c.identity.harness == identity.harness and c.identity.effort == identity.effort
                and c.identity.provider == identity.provider and c.identity.model_family == identity.model_family
            ]
            if len(matches) == 1:
                candidate = matches[0]

        if candidate is None:
            return None, None

        pool_row = conn.execute(
            "SELECT * FROM pools WHERE pool_id = ?",
            (candidate.pool_id,),
        ).fetchone()
        pool = self._store.row_to_pool(conn, pool_row) if pool_row is not None else None
        return candidate, pool

    def _is_pool_mismatch(self, conn: sqlite3.Connection, requested_pool_id: str, resolved_pool: PoolState) -> bool:
        if requested_pool_id == resolved_pool.pool_id:
            return False
        other_row = conn.execute(
            "SELECT entitlement_id FROM pools WHERE pool_id = ?",
            (requested_pool_id,),
        ).fetchone()
        if other_row is None:
            return True
        return str(other_row["entitlement_id"]) != resolved_pool.entitlement_id

    def _load_entitlement_pools(self, conn: sqlite3.Connection, entitlement_id: str) -> tuple[PoolState, ...]:
        rows = conn.execute(
            "SELECT * FROM pools WHERE entitlement_id = ? ORDER BY sort_order, pool_id",
            (entitlement_id,),
        ).fetchall()
        return tuple(self._store.row_to_pool(conn, r) for r in rows)

    def _load_active_holds(
        self,
        conn: sqlite3.Connection,
        pool_ids: tuple[str, ...],
    ) -> tuple[HoldRecord, ...]:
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

    def _resolve_parent_share(
        self,
        conn: sqlite3.Connection,
        *,
        parsed: ReserveRequest,
        entitlement_pool_ids: tuple[str, ...],
        protected_shares: Mapping[str, ProtectedShare],
        now: datetime.datetime,
    ) -> tuple[ProtectedShare | None, str | None]:
        if parsed.parent_share_id is None:
            return None, None
        share = protected_shares.get(parsed.parent_share_id)
        if share is None:
            other = conn.execute(
                "SELECT pool_id FROM protected_shares WHERE share_id = ?",
                (parsed.parent_share_id,),
            ).fetchone()
            if other is not None and str(other["pool_id"]) not in entitlement_pool_ids:
                return None, "parent_share_pool_mismatch"
            return None, "unknown_parent_share"
        if share.expires_at is not None and now >= parse_utc(share.expires_at):
            return None, "parent_share_expired"
        if share.convertible_once and share.converted_hold_id is not None:
            return None, "parent_share_already_converted"
        if share.project_id is not None and parsed.project_id != share.project_id:
            return None, "parent_share_unauthorized"
        if share.run_id is not None and parsed.run_id != share.run_id:
            return None, "parent_share_unauthorized"
        if not self._role_matches_share_purpose(parsed.role, share.purpose):
            return None, "parent_share_role_mismatch"
        return share, None

    def _role_matches_share_purpose(self, role: str, purpose: str) -> bool:
        if purpose == "interactive":
            return role == "interactive"
        if purpose == "vekil":
            return role == "vekil"
        if purpose == "mandatory_review":
            return role in {"mandatory_review", "review"}
        return True

    def _resolve_parent_hold(
        self,
        conn: sqlite3.Connection,
        *,
        parsed: ReserveRequest,
        entitlement_pool_ids: tuple[str, ...],
    ) -> tuple[HoldRecord | None, str | None]:
        if parsed.parent_hold_id is None:
            return None, None
        row = conn.execute(
            "SELECT * FROM holds WHERE hold_id = ?",
            (parsed.parent_hold_id,),
        ).fetchone()
        if row is None:
            return None, "unknown_parent_hold"
        parent_hold = self._store.row_to_hold(row)
        if parent_hold.pool_id not in entitlement_pool_ids:
            return None, "parent_hold_pool_mismatch"
        if parent_hold.project_id != parsed.project_id or parent_hold.run_id != parsed.run_id:
            return None, "parent_hold_unauthorized"
        converted_row = conn.execute(
            "SELECT 1 FROM holds WHERE parent_hold_id = ? LIMIT 1",
            (parent_hold.hold_id,),
        ).fetchone()
        if converted_row is not None:
            return None, "parent_hold_already_converted"
        if parent_hold.state not in {"reserved", "started"}:
            return None, "parent_hold_not_active"
        return parent_hold, None

    def _apply_parent_conversions(
        self,
        conn: sqlite3.Connection,
        *,
        hold: HoldRecord,
        target_share: ProtectedShare | None,
        parent_hold: HoldRecord | None,
        entitlement_pools: tuple[PoolState, ...],
        revision: int,
        now_iso: str,
    ) -> None:
        if target_share is not None and target_share.convertible_once:
            updated_share = replace(target_share, converted_hold_id=hold.hold_id)
            existing = conn.execute(
                "SELECT sort_order FROM protected_shares WHERE share_id = ?",
                (updated_share.share_id,),
            ).fetchone()
            sort_order = (
                int(existing["sort_order"])
                if existing is not None
                else self._store.next_sort_order(conn, "protected_shares")
            )
            self._store.upsert_protected_share(conn, updated_share, sort_order)
            self._store.write_audit_event(
                conn,
                event_type="protected_share_converted",
                actor="service",
                entity_type="protected_share",
                entity_id=updated_share.share_id,
                revision=revision,
                detail={"converted_hold_id": hold.hold_id},
                created_at=now_iso,
            )

        if parent_hold is not None and parent_hold.state == "reserved":
            conn.execute("UPDATE holds SET state = 'released' WHERE hold_id = ?", (parent_hold.hold_id,))
            self._store.write_audit_event(
                conn,
                event_type="parent_hold_converted",
                actor="service",
                entity_type="hold",
                entity_id=parent_hold.hold_id,
                revision=revision,
                detail={"child_hold_id": hold.hold_id},
                created_at=now_iso,
            )

    def _check_uncertain_paid_call(
        self,
        conn: sqlite3.Connection,
        *,
        parsed: ReserveRequest,
        pool: PoolState,
        candidate: CatalogCandidate,
    ) -> str | None:
        is_paid_req = (
            candidate.cost_tier == "paid_api"
            or pool.kind == "api_budget"
            or (parsed.max_incremental_fee_micros or 0) > 0
        )
        if not is_paid_req:
            return None
        rows = conn.execute(
            """
            SELECT * FROM holds
            WHERE state = 'uncertain'
              AND project_id = ?
              AND run_id = ?
              AND work_unit_id = ?
            """,
            (parsed.project_id, parsed.run_id, parsed.work_unit_id),
        ).fetchall()
        for row in rows:
            hold = self._store.row_to_hold(row)
            if (hold.max_incremental_fee_micros or 0) > 0:
                return "uncertain_paid_call_pending"
            hold_pool = conn.execute("SELECT kind FROM pools WHERE pool_id = ?", (hold.pool_id,)).fetchone()
            if hold_pool is not None and str(hold_pool["kind"]) == "api_budget":
                return "uncertain_paid_call_pending"
            hold_cand = conn.execute(
                "SELECT cost_tier FROM candidates WHERE candidate_id = ?",
                (hold.candidate_id,),
            ).fetchone()
            if hold_cand is not None and str(hold_cand["cost_tier"]) == "paid_api":
                return "uncertain_paid_call_pending"
        return None

    def _check_project_limits(
        self,
        conn: sqlite3.Connection,
        *,
        parsed: ReserveRequest,
        pool: PoolState,
        candidate: CatalogCandidate,
        entitlement_pool_ids: tuple[str, ...],
        active_holds: tuple[HoldRecord, ...],
        parent_hold: HoldRecord | None,
        now: datetime.datetime,
    ) -> tuple[str, str | None] | None:
        limit_row = conn.execute(
            "SELECT * FROM project_limits WHERE project_id = ?",
            (parsed.project_id,),
        ).fetchone()
        if limit_row is None:
            return ("missing_project_limit", None)
        limit: ProjectLimit = self._store.row_to_project_limit(limit_row)

        if limit.allowed_providers:
            if pool.provider not in limit.allowed_providers or candidate.identity.provider not in limit.allowed_providers:
                return ("provider_not_allowed", None)

        if limit.allowed_models:
            allowed = limit.allowed_models
            if not (
                candidate.candidate_id in allowed
                or candidate.identity.requested_alias in allowed
                or candidate.identity.model_family in allowed
            ):
                return ("model_not_allowed", None)

        if parsed.role == "auto_topup" and not limit.allow_auto_topup:
            return ("auto_topup_not_allowed", None)

        fee = parsed.max_incremental_fee_micros
        is_paid_target = candidate.cost_tier == "paid_api" or pool.kind == "api_budget"
        is_paid_fallback = (
            parsed.role in {"paid_fallback", "fallback"} and (is_paid_target or (fee or 0) > 0)
        ) or (
            pool.kind != "api_budget" and (candidate.cost_tier == "paid_api" or (fee or 0) > 0)
        )
        if is_paid_fallback and not limit.allow_paid_fallback:
            return ("paid_fallback_not_allowed", None)

        if is_paid_target or (fee or 0) > 0:
            if limit.max_cash_micros is None:
                return ("unknown_paid_ceiling", None)
            if fee is None:
                return ("unknown_incremental_fee", None)
            if parsed.currency is None or not parsed.currency.strip():
                return ("currency_mismatch", None)
            if parsed.currency != limit.currency:
                return ("currency_mismatch", None)
            if candidate.currency is not None and parsed.currency != candidate.currency:
                return ("currency_mismatch", None)
            if limit.max_cash_micros <= 0:
                return ("cash_budget_exceeded", None)

            spent_cash = self._project_cash_spent(conn, parsed.project_id, limit.currency)
            cash_susp = conn.execute(
                "SELECT reason FROM overrun_suspensions WHERE active = 1 AND scope = 'cash' AND project_id = ? LIMIT 1",
                (parsed.project_id,),
            ).fetchone()
            if cash_susp is not None:
                return (str(cash_susp["reason"]), None)
            proj_fee_holds = [
                h
                for h in self._load_project_active_holds(conn, parsed.project_id)
                if (h.max_incremental_fee_micros or 0) > 0
                and h.currency == limit.currency
                and not (parent_hold is not None and parent_hold.state == "reserved" and h.hold_id == parent_hold.hold_id)
            ]
            parent_fee_credit = (
                (parent_hold.max_incremental_fee_micros or 0)
                if parent_hold is not None and parent_hold.state == "started"
                else 0
            )
            effective_fee = max(0, fee - parent_fee_credit)
            offline_cash = self._store.active_offline_cash_micros(conn, project_id=parsed.project_id, now=now)
            reserved_cash = effective_fee_sum(proj_fee_holds) + offline_cash
            if spent_cash + reserved_cash + effective_fee > limit.max_cash_micros:
                cash_deficit = float(spent_cash + reserved_cash + effective_fee - limit.max_cash_micros)
                retry_at = self._earliest_lease_relief_amount(
                    proj_fee_holds,
                    amount_getter=lambda h: float(h.max_incremental_fee_micros or 0),
                    needed=cash_deficit,
                    now=now,
                )
                return ("cash_budget_exceeded", retry_at)

        if pool.pool_id in limit.pool_caps:
            proj_pool_susp = conn.execute(
                """
                SELECT reason, pool_reading_seq FROM overrun_suspensions
                WHERE active = 1 AND scope = 'project_pool' AND project_id = ? AND pool_id = ?
                LIMIT 1
                """,
                (parsed.project_id, pool.pool_id),
            ).fetchone()
            if proj_pool_susp is not None:
                seq = proj_pool_susp["pool_reading_seq"]
                if seq is None or int(seq) == self._store.get_pool_reading_seq(conn, pool.pool_id):
                    return (str(proj_pool_susp["reason"]), None)
            cap = limit.pool_caps[pool.pool_id]
            proj_holds = [h for h in active_holds if h.project_id == parsed.project_id]
            entitlement_pools = self._load_entitlement_pools(conn, pool.entitlement_id)
            window_units = {w.window_id: w.unit for w in pool.windows}
            for window_id, req_amt in parsed.estimated_windows.items():
                parent_credit = (
                    parent_hold.estimated_windows.get(window_id, 0.0)
                    if parent_hold is not None and parent_hold.state == "started"
                    else 0.0
                )
                effective_req = max(0.0, req_amt - parent_credit)
                settled_cap = settled_window_sum(
                    self._store,
                    conn,
                    entitlement_pool_ids,
                    window_id,
                    project_id=parsed.project_id,
                )
                win_unit = window_units.get(window_id)
                offline_cap = (
                    self._store.active_offline_unit_sum(
                        entitlement_pools,
                        unit=win_unit,
                        now=now,
                        project_id=parsed.project_id,
                    )
                    if win_unit is not None
                    else 0.0
                )
                used_cap = effective_window_sum(proj_holds, window_id) + settled_cap + offline_cap
                if used_cap + effective_req > cap + _EPSILON:
                    cap_deficit = used_cap + effective_req - cap
                    retry_at = self._earliest_lease_relief_amount(
                        proj_holds,
                        amount_getter=self._window_amount_getter(window_id),
                        needed=cap_deficit,
                        now=now,
                    )
                    return ("project_pool_cap_exceeded", retry_at)
        return None

    def _project_cash_spent(self, conn: sqlite3.Connection, project_id: str, currency: str) -> int:
        return self._store.project_cash_spent(conn, project_id, currency)

    def _load_project_active_holds(self, conn: sqlite3.Connection, project_id: str) -> tuple[HoldRecord, ...]:
        rows = conn.execute(
            "SELECT * FROM holds WHERE project_id = ? AND state IN (?, ?, ?) ORDER BY created_at, hold_id",
            (project_id, *_ACTIVE_HOLD_STATES),
        ).fetchall()
        return tuple(self._store.row_to_hold(r) for r in rows)

    def _check_concurrency(
        self,
        *,
        entitlement_pools: tuple[PoolState, ...],
        active_holds: tuple[HoldRecord, ...],
        now: datetime.datetime,
    ) -> tuple[str, str | None] | None:
        current_concurrency = sum(p.active_concurrency for p in entitlement_pools) + len(active_holds)
        concurrency_limit = min(p.concurrency_limit for p in entitlement_pools)
        if current_concurrency + 1 > concurrency_limit:
            retry_at = self._earliest_lease_relief_slots(active_holds, needed_slots=1, now=now)
            return ("concurrency_limit_reached", retry_at)
        return None

    def _check_windows(
        self,
        conn: sqlite3.Connection,
        *,
        parsed: ReserveRequest,
        pool: PoolState,
        entitlement_pools: tuple[PoolState, ...],
        entitlement_pool_ids: tuple[str, ...],
        active_holds: tuple[HoldRecord, ...],
        protected_shares: Mapping[str, ProtectedShare],
        target_share: ProtectedShare | None,
        parent_hold: HoldRecord | None,
        now: datetime.datetime,
        allow_stale: bool = False,
    ) -> tuple[str, str | None] | None:
        failing_retry_dts: list[datetime.datetime | None] = []
        blocked_by_protected = False
        hard_error_reason: str | None = None

        for window in pool.windows:
            if window.freshness == "missing" or window.remaining is None:
                return ("window_remaining_unknown", None)
            if window.freshness == "expired" or (window.resets_at is not None and now >= parse_utc(window.resets_at)):
                return ("window_reading_expired", None)
            observed_dt = parse_utc(window.observed_at)
            is_stale = (
                window.freshness == "stale"
                or now > observed_dt + datetime.timedelta(seconds=window.validity_seconds)
            )
            if is_stale and not allow_stale:
                return ("stale_window_reading", None)

            raw_req = parsed.estimated_windows.get(window.window_id, 0.0)
            parent_credit = (
                parent_hold.estimated_windows.get(window.window_id, 0.0)
                if parent_hold is not None and parent_hold.state == "started"
                else 0.0
            )
            req_amt = max(0.0, raw_req - parent_credit)
            active_sum = effective_window_sum(active_holds, window.window_id)
            settled_sum = settled_window_sum(
                self._store,
                conn,
                entitlement_pool_ids,
                window.window_id,
            )
            protected_sum = sum(
                share.amount
                for share in protected_shares.values()
                if share.unit == window.unit
                and share.converted_hold_id is None
                and (share.expires_at is None or now < parse_utc(share.expires_at))
                and not (target_share is not None and share.share_id == target_share.share_id)
                and not (share.purpose == "interactive" and parsed.role == "interactive")
            )
            offline_sum = sum(
                max(0.0, alloc.amount - alloc.consumed)
                for p in entitlement_pools
                for alloc in p.offline_allocations
                if alloc.exclusive and alloc.unit == window.unit and now < parse_utc(alloc.expires_at)
            )

            usable = window.remaining - pool.safety_margin - active_sum - settled_sum - protected_sum - offline_sum
            covered_by_parent = parent_hold is not None and parent_hold.state == "started" and raw_req > 0.0
            passes = (
                (usable + _EPSILON >= req_amt)
                if (req_amt > 0.0 or covered_by_parent)
                else (usable > _EPSILON)
            )
            if passes:
                continue

            usable_without_shares = usable + protected_sum
            passes_without_shares = (
                (usable_without_shares + _EPSILON >= req_amt)
                if req_amt > 0.0
                else (usable_without_shares > _EPSILON)
            )
            if protected_sum > 0.0 and passes_without_shares:
                blocked_by_protected = True
            else:
                hard_error_reason = "insufficient_window_capacity"

            deficit = (req_amt - usable) if req_amt > 0.0 else (_EPSILON - usable)
            reset_dt = parse_utc(window.resets_at) if window.resets_at is not None and parse_utc(window.resets_at) > now else None
            lease_relief_iso = self._earliest_lease_relief_amount(
                active_holds,
                amount_getter=self._window_amount_getter(window.window_id),
                needed=deficit,
                now=now,
            )
            lease_relief_dt = parse_utc(lease_relief_iso) if lease_relief_iso is not None else None
            candidates = [dt for dt in (reset_dt, lease_relief_dt) if dt is not None]
            failing_retry_dts.append(min(candidates) if candidates else None)

        if not failing_retry_dts:
            return None

        reason = (
            "protected_share_reserved"
            if blocked_by_protected and hard_error_reason is None
            else (hard_error_reason or "insufficient_window_capacity")
        )
        known_dts = [dt for dt in failing_retry_dts if dt is not None]
        retry_at = format_utc(max(known_dts)) if len(known_dts) == len(failing_retry_dts) else None
        return (reason, retry_at)

    def _earliest_lease_relief_slots(
        self,
        holds: Sequence[HoldRecord],
        *,
        needed_slots: int,
        now: datetime.datetime,
    ) -> str | None:
        expiring = sorted(
            (
                parse_utc(h.lease_expires_at)
                for h in holds
                if h.state == "reserved" and parse_utc(h.lease_expires_at) > now
            )
        )
        if len(expiring) < needed_slots:
            return None
        return format_utc(expiring[needed_slots - 1])

    def _window_amount_getter(self, window_id: str) -> Callable[[HoldRecord], float]:
        def _get(hold: HoldRecord) -> float:
            return hold.estimated_windows.get(window_id, 0.0)

        return _get

    def _earliest_lease_relief_amount(
        self,
        holds: Sequence[HoldRecord],
        *,
        amount_getter: Callable[[HoldRecord], float],
        needed: float,
        now: datetime.datetime,
    ) -> str | None:
        if needed <= 0.0:
            return format_utc(now)
        expiring = sorted(
            (
                (parse_utc(h.lease_expires_at), float(amount_getter(h)))
                for h in holds
                if h.state == "reserved" and parse_utc(h.lease_expires_at) > now and float(amount_getter(h)) > 0.0
            ),
            key=lambda item: item[0],
        )
        freed = 0.0
        for expiry_dt, amt in expiring:
            freed += amt
            if freed + _EPSILON >= needed:
                return format_utc(expiry_dt)
        return None
