from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ContractError,
    CostBreakdown,
    ExecutionIdentity,
    HoldRecord,
    LatencyBreakdown,
    OfflineAllocation,
    ReserveRequest,
    ReserveResponse,
    TokenBreakdown,
    UsageReceipt,
    assert_no_sensitive_payload,
    canonical_payload_hash,
)
from ai_routing.ledger.errors import IdempotencyConflictError
from ai_routing.ledger.receipts import validate_monetary_cost
from ai_routing.ledger.recovery import SettlementResult
from ai_routing.ledger.cutover import (
    GuardedReserveResult,
    LocalSpendingDecision,
    OfflineConsumeResult,
    OfflineConsumptionReceipt,
    _EPSILON,
    _validate_non_empty_str,
    _validate_non_neg_float,
)


class LocalProjectSpendingGuard:
    """Client-side tighter project spending guard that releases unused shared holds on refusal."""

    def __init__(
        self,
        *,
        project_id: str,
        max_per_run_micros: int | None = None,
        max_per_day_micros: int | None = None,
        max_per_project_micros: int | None = None,
        max_call_fee_micros: int | None = None,
        allowed_providers: Sequence[str] = (),
        allowed_models: Sequence[str] = (),
        allow_paid_calls: bool = True,
        currency: str = "USD",
        clock: Clock | None = None,
    ) -> None:
        self._project_id = _validate_non_empty_str(project_id, "project_id")
        for label, val in (
            ("max_per_run_micros", max_per_run_micros),
            ("max_per_day_micros", max_per_day_micros),
            ("max_per_project_micros", max_per_project_micros),
            ("max_call_fee_micros", max_call_fee_micros),
        ):
            if val is not None and (isinstance(val, bool) or val < 0):
                raise ContractError(f"{label} must be a non-negative integer or None")
        self._max_per_run_micros = max_per_run_micros
        self._max_per_day_micros = max_per_day_micros
        self._max_per_project_micros = max_per_project_micros
        self._max_call_fee_micros = max_call_fee_micros
        self._allowed_providers = tuple(allowed_providers)
        self._allowed_models = tuple(allowed_models)
        self._allow_paid_calls = allow_paid_calls
        self._currency = _validate_non_empty_str(currency, "currency")
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._spent_by_run: dict[str, int] = {}
        self._spent_by_day: dict[str, int] = {}
        self._total_spent_micros = 0

    @property
    def project_id(self) -> str:
        return self._project_id

    @property
    def total_spent_micros(self) -> int:
        return self._total_spent_micros

    def run_spent_micros(self, run_id: str) -> int:
        return self._spent_by_run.get(run_id, 0)

    def daily_spent_micros(self, utc_day: str | None = None) -> int:
        key = utc_day if utc_day is not None else self._clock.now().strftime("%Y-%m-%d")
        return self._spent_by_day.get(key, 0)

    def record_spend(
        self,
        run_id: str,
        amount_micros: int,
        *,
        observed_at: str | None = None,
        currency: str | None = None,
    ) -> None:
        if isinstance(amount_micros, bool) or amount_micros < 0:
            raise ContractError("amount_micros must be a non-negative integer")
        if currency is not None and currency != self._currency:
            raise ContractError(f"Currency {currency!r} does not match guard currency {self._currency!r}")
        dt = parse_utc(observed_at) if observed_at is not None else self._clock.now()
        day_key = dt.strftime("%Y-%m-%d")
        self._spent_by_run[run_id] = self._spent_by_run.get(run_id, 0) + amount_micros
        self._spent_by_day[day_key] = self._spent_by_day.get(day_key, 0) + amount_micros
        self._total_spent_micros += amount_micros

    def check_request(
        self,
        request: ReserveRequest | Mapping[str, Any],
        *,
        estimated_fee_micros: int | None = None,
    ) -> LocalSpendingDecision:
        parsed = request if isinstance(request, ReserveRequest) else ReserveRequest.from_dict(request)
        if estimated_fee_micros is not None and (isinstance(estimated_fee_micros, bool) or estimated_fee_micros < 0):
            raise ContractError("estimated_fee_micros must be non-negative")
        effective_fee = (
            estimated_fee_micros
            if estimated_fee_micros is not None
            else (parsed.max_incremental_fee_micros or 0)
        )
        day_key = self._clock.now().strftime("%Y-%m-%d")
        run_spent = self._spent_by_run.get(parsed.run_id, 0)
        day_spent = self._spent_by_day.get(day_key, 0)

        def _refuse(reason: str) -> LocalSpendingDecision:
            return LocalSpendingDecision(
                allowed=False,
                reason=reason,
                estimated_fee_micros=effective_fee,
                project_spent_micros=self._total_spent_micros,
                run_spent_micros=run_spent,
                daily_spent_micros=day_spent,
            )

        if parsed.project_id != self._project_id:
            return _refuse("local_project_mismatch")
        if not self._allow_paid_calls and effective_fee > 0:
            return _refuse("local_paid_calls_not_allowed")
        if effective_fee > 0 and parsed.currency != self._currency:
            return _refuse("local_currency_mismatch")
        if self._allowed_providers and parsed.execution_identity.provider not in self._allowed_providers:
            return _refuse("local_provider_not_allowed")
        if self._allowed_models:
            ident = parsed.execution_identity
            if not (
                parsed.candidate_id in self._allowed_models
                or ident.requested_alias in self._allowed_models
                or ident.model_family in self._allowed_models
            ):
                return _refuse("local_model_not_allowed")
        if self._max_call_fee_micros is not None and effective_fee > self._max_call_fee_micros:
            return _refuse("local_call_ceiling_exceeded")
        if self._max_per_run_micros is not None and run_spent + effective_fee > self._max_per_run_micros:
            return _refuse("local_run_budget_exceeded")
        if self._max_per_day_micros is not None and day_spent + effective_fee > self._max_per_day_micros:
            return _refuse("local_daily_budget_exceeded")
        if self._max_per_project_micros is not None and self._total_spent_micros + effective_fee > self._max_per_project_micros:
            return _refuse("local_project_budget_exceeded")

        return LocalSpendingDecision(
            allowed=True,
            reason=None,
            estimated_fee_micros=effective_fee,
            project_spent_micros=self._total_spent_micros,
            run_spent_micros=run_spent,
            daily_spent_micros=day_spent,
        )

    def evaluate_and_release_if_refused(
        self,
        client: Any,
        reserve_response: ReserveResponse,
        request: ReserveRequest | Mapping[str, Any],
        *,
        estimated_fee_micros: int | None = None,
    ) -> GuardedReserveResult:
        if not reserve_response.granted or reserve_response.hold is None:
            return GuardedReserveResult(
                allowed=False,
                granted=False,
                reason=reserve_response.reason,
                hold=None,
                released_hold=None,
                reserve_response=reserve_response,
            )
        decision = self.check_request(request, estimated_fee_micros=estimated_fee_micros)
        if not decision.allowed:
            released: HoldRecord = client.release_hold(
                reserve_response.hold.hold_id,
                reason=decision.reason or "local_spending_rule_refused",
            )
            return GuardedReserveResult(
                allowed=False,
                granted=False,
                reason=decision.reason,
                hold=None,
                released_hold=released,
                reserve_response=reserve_response,
            )
        return GuardedReserveResult(
            allowed=True,
            granted=True,
            reason=None,
            hold=reserve_response.hold,
            released_hold=None,
            reserve_response=reserve_response,
        )

    def reserve_with_guard(
        self,
        client: Any,
        request: ReserveRequest | Mapping[str, Any],
        *,
        estimated_fee_micros: int | None = None,
    ) -> GuardedReserveResult:
        reserve_response: ReserveResponse = client.reserve(request)
        return self.evaluate_and_release_if_refused(
            client,
            reserve_response,
            request,
            estimated_fee_micros=estimated_fee_micros,
        )

    def settle_with_guard(
        self,
        client: Any,
        hold_id: str,
        receipt: UsageReceipt | Mapping[str, Any],
        *,
        actual_windows: Mapping[str, float] | None = None,
    ) -> SettlementResult:
        settled: SettlementResult = client.settle_hold(hold_id, receipt, actual_windows=actual_windows)
        if (
            not settled.idempotent
            and settled.receipt.cost.funding_class == "cash_spend"
            and settled.receipt.cost.amount_micros is not None
        ):
            self.record_spend(
                settled.receipt.run_id,
                settled.receipt.cost.amount_micros,
                observed_at=settled.receipt.observed_at,
                currency=settled.receipt.cost.currency,
            )
        return settled


class OfflineWorkerWallet:
    """Durable disk-backed offline worker wallet bound to one exclusive OfflineAllocation."""

    def __init__(
        self,
        wallet_path: str | Path,
        worker_id: str,
        allocation: OfflineAllocation | Mapping[str, Any] | None = None,
        *,
        cached_balance: float | None = None,
        currency: str | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._wallet_path = Path(wallet_path)
        self._wallet_path.parent.mkdir(parents=True, exist_ok=True)
        self._worker_id = _validate_non_empty_str(worker_id, "worker_id")
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._lock = threading.RLock()
        self._cached_balance = cached_balance
        self._currency = currency

        parsed_alloc: OfflineAllocation | None = None
        if allocation is not None:
            parsed_alloc = (
                allocation if isinstance(allocation, OfflineAllocation) else OfflineAllocation.from_dict(allocation)
            )

        self._initialize_db(parsed_alloc)
        self._passed_allocation = parsed_alloc

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self._wallet_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _initialize_db(self, passed_alloc: OfflineAllocation | None) -> None:
        with self._lock:
            conn = self._open_conn()
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS wallet_allocation (
                        slot_id INTEGER PRIMARY KEY CHECK (slot_id = 1),
                        allocation_id TEXT NOT NULL,
                        worker_id TEXT NOT NULL,
                        allocation_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS wallet_consumptions (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        idempotency_key TEXT NOT NULL UNIQUE,
                        payload_hash TEXT NOT NULL,
                        receipt_id TEXT NOT NULL UNIQUE,
                        amount REAL NOT NULL,
                        entry_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS wallet_queued (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        idempotency_key TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        detail_json TEXT NOT NULL,
                        queued_at TEXT NOT NULL
                    )
                    """
                )
                if passed_alloc is not None and passed_alloc.exclusive and passed_alloc.worker_id == self._worker_id:
                    existing = conn.execute("SELECT * FROM wallet_allocation WHERE slot_id = 1").fetchone()
                    if existing is None:
                        conn.execute(
                            """
                            INSERT INTO wallet_allocation(slot_id, allocation_id, worker_id, allocation_json, created_at)
                            VALUES (1, ?, ?, ?, ?)
                            """,
                            (
                                passed_alloc.allocation_id,
                                passed_alloc.worker_id,
                                json.dumps(passed_alloc.to_dict(), sort_keys=True, separators=(",", ":")),
                                self._clock.now_iso(),
                            ),
                        )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def __enter__(self) -> OfflineWorkerWallet:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        return

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def allocation(self) -> OfflineAllocation | None:
        if self._passed_allocation is not None:
            return self._passed_allocation
        with self._lock:
            conn = self._open_conn()
            try:
                row = conn.execute("SELECT allocation_json FROM wallet_allocation WHERE slot_id = 1").fetchone()
                if row is None:
                    return None
                return OfflineAllocation.from_dict(json.loads(str(row["allocation_json"])))
            finally:
                conn.close()

    @property
    def consumed(self) -> float:
        with self._lock:
            conn = self._open_conn()
            try:
                alloc_row = conn.execute("SELECT worker_id FROM wallet_allocation WHERE slot_id = 1").fetchone()
                if alloc_row is not None and str(alloc_row["worker_id"]) != self._worker_id:
                    return 0.0
                if self._passed_allocation is not None and self._passed_allocation.worker_id != self._worker_id:
                    return 0.0
                row = conn.execute("SELECT COALESCE(SUM(amount), 0.0) AS total FROM wallet_consumptions").fetchone()
                return float(row["total"]) if row is not None else 0.0
            finally:
                conn.close()

    @property
    def remaining(self) -> float:
        alloc = self.allocation
        if alloc is None or not alloc.exclusive or alloc.worker_id != self._worker_id:
            return 0.0
        return max(0.0, alloc.amount - self.consumed)

    def receipts(self) -> tuple[OfflineConsumptionReceipt, ...]:
        with self._lock:
            conn = self._open_conn()
            try:
                rows = conn.execute("SELECT entry_json FROM wallet_consumptions ORDER BY seq").fetchall()
                return tuple(
                    OfflineConsumptionReceipt.from_dict(json.loads(str(r["entry_json"])))
                    for r in rows
                )
            finally:
                conn.close()

    def usage_receipts(self) -> tuple[UsageReceipt, ...]:
        return tuple(entry.receipt for entry in self.receipts())

    def queued_requests(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            conn = self._open_conn()
            try:
                rows = conn.execute("SELECT * FROM wallet_queued ORDER BY seq").fetchall()
                return tuple(
                    {
                        "seq": int(r["seq"]),
                        "idempotency_key": str(r["idempotency_key"]),
                        "reason": str(r["reason"]),
                        "detail": json.loads(str(r["detail_json"])),
                        "queued_at": str(r["queued_at"]),
                    }
                    for r in rows
                )
            finally:
                conn.close()

    def consume(
        self,
        amount: float,
        *,
        idempotency_key: str,
        run_id: str = "offline-run",
        work_unit_id: str = "offline-wu",
        attempt_id: str | None = None,
        receipt_id: str | None = None,
        provider_receipt_id: str | None = None,
        role: str = "implement",
        task_class: str = "offline",
        attribution_kind: str = "direct",
        outcome: str = "success",
        identity: ExecutionIdentity | Mapping[str, Any] | None = None,
        tokens: TokenBreakdown | Mapping[str, Any] | None = None,
        cost: CostBreakdown | Mapping[str, Any] | None = None,
        latency: LatencyBreakdown | Mapping[str, Any] | None = None,
        window_usage: Mapping[str, float] | None = None,
        project_id: str | None = None,
        pool_id: str | None = None,
        receipt: UsageReceipt | Mapping[str, Any] | None = None,
    ) -> OfflineConsumeResult:
        clean_idem = _validate_non_empty_str(idempotency_key, "idempotency_key")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(float(amount)) or float(amount) <= 0.0:
            raise ContractError("Consume amount must be a positive finite number")
        req_amount = float(amount)
        assert_no_sensitive_payload(
            {
                "idempotency_key": clean_idem,
                "run_id": run_id,
                "work_unit_id": work_unit_id,
                "role": role,
                "task_class": task_class,
            }
        )

        with self._lock:
            now = self._clock.now()
            now_iso = format_utc(now)
            conn = self._open_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                stored_row = conn.execute("SELECT * FROM wallet_allocation WHERE slot_id = 1").fetchone()
                stored_alloc = (
                    OfflineAllocation.from_dict(json.loads(str(stored_row["allocation_json"])))
                    if stored_row is not None
                    else None
                )
                effective_alloc = self._passed_allocation if self._passed_allocation is not None else stored_alloc

                def _refuse_and_queue(reason: str, alloc_id: str | None, cur_consumed: float, cur_rem: float) -> OfflineConsumeResult:
                    conn.execute(
                        """
                        INSERT INTO wallet_queued(idempotency_key, reason, detail_json, queued_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            clean_idem,
                            reason,
                            json.dumps(
                                {
                                    "worker_id": self._worker_id,
                                    "allocation_id": alloc_id,
                                    "amount": req_amount,
                                    "cached_balance_present": self._cached_balance is not None,
                                },
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                            now_iso,
                        ),
                    )
                    conn.execute("COMMIT")
                    return OfflineConsumeResult(
                        granted=False,
                        queued=True,
                        reason=reason,
                        allocation_id=alloc_id,
                        worker_id=self._worker_id,
                        consumed_amount=0.0,
                        total_consumed=cur_consumed,
                        remaining=cur_rem,
                    )

                if effective_alloc is None:
                    return _refuse_and_queue("no_exclusive_offline_allocation", None, 0.0, 0.0)
                if not effective_alloc.exclusive:
                    return _refuse_and_queue("offline_allocation_not_exclusive", effective_alloc.allocation_id, 0.0, 0.0)
                if effective_alloc.worker_id != self._worker_id or (
                    stored_alloc is not None and stored_alloc.worker_id != self._worker_id
                ):
                    return _refuse_and_queue("offline_worker_mismatch", effective_alloc.allocation_id, 0.0, 0.0)
                if stored_alloc is not None and stored_alloc.allocation_id != effective_alloc.allocation_id:
                    return _refuse_and_queue("offline_allocation_mismatch", effective_alloc.allocation_id, 0.0, 0.0)

                total_row = conn.execute("SELECT COALESCE(SUM(amount), 0.0) AS total FROM wallet_consumptions").fetchone()
                cur_consumed = float(total_row["total"]) if total_row is not None else 0.0
                cur_remaining = max(0.0, effective_alloc.amount - cur_consumed)

                if project_id is not None and project_id != effective_alloc.project_id:
                    return _refuse_and_queue(
                        "offline_allocation_project_mismatch",
                        effective_alloc.allocation_id,
                        cur_consumed,
                        cur_remaining,
                    )
                if pool_id is not None and pool_id != effective_alloc.pool_id:
                    return _refuse_and_queue(
                        "offline_allocation_pool_mismatch",
                        effective_alloc.allocation_id,
                        cur_consumed,
                        cur_remaining,
                    )

                req_payload_hash = canonical_payload_hash(
                    {
                        "allocation_id": effective_alloc.allocation_id,
                        "worker_id": self._worker_id,
                        "amount": req_amount,
                        "run_id": run_id,
                        "work_unit_id": work_unit_id,
                    }
                )
                existing_row = conn.execute(
                    "SELECT payload_hash, entry_json FROM wallet_consumptions WHERE idempotency_key = ?",
                    (clean_idem,),
                ).fetchone()
                if existing_row is not None:
                    if str(existing_row["payload_hash"]) != req_payload_hash:
                        raise IdempotencyConflictError(
                            f"Offline consumption idempotency_key {clean_idem!r} conflicts with prior payload"
                        )
                    prev_entry = OfflineConsumptionReceipt.from_dict(json.loads(str(existing_row["entry_json"])))
                    conn.execute("COMMIT")
                    return OfflineConsumeResult(
                        granted=True,
                        queued=False,
                        reason=None,
                        allocation_id=effective_alloc.allocation_id,
                        worker_id=self._worker_id,
                        consumed_amount=prev_entry.amount,
                        total_consumed=cur_consumed,
                        remaining=cur_remaining,
                        receipt=prev_entry,
                        usage_receipt=prev_entry.receipt,
                        idempotent=True,
                    )

                if now >= parse_utc(effective_alloc.expires_at):
                    return _refuse_and_queue(
                        "offline_allocation_expired",
                        effective_alloc.allocation_id,
                        cur_consumed,
                        cur_remaining,
                    )
                if cur_consumed + req_amount > effective_alloc.amount + _EPSILON:
                    return _refuse_and_queue(
                        "offline_allocation_exhausted",
                        effective_alloc.allocation_id,
                        cur_consumed,
                        cur_remaining,
                    )

                usage_receipt = self._build_usage_receipt(
                    effective_alloc=effective_alloc,
                    req_amount=req_amount,
                    idempotency_key=clean_idem,
                    run_id=run_id,
                    work_unit_id=work_unit_id,
                    attempt_id=attempt_id,
                    receipt_id=receipt_id,
                    provider_receipt_id=provider_receipt_id,
                    role=role,
                    task_class=task_class,
                    attribution_kind=attribution_kind,
                    outcome=outcome,
                    identity=identity,
                    tokens=tokens,
                    cost=cost,
                    latency=latency,
                    now_iso=now_iso,
                    receipt=receipt,
                )
                normalized_windows = (
                    {str(k): _validate_non_neg_float(v, f"window_usage[{k!r}]") for k, v in window_usage.items()}
                    if window_usage is not None
                    else {}
                )
                entry = OfflineConsumptionReceipt(
                    allocation_id=effective_alloc.allocation_id,
                    worker_id=self._worker_id,
                    amount=req_amount,
                    unit=effective_alloc.unit,
                    window_usage=normalized_windows,
                    receipt=usage_receipt,
                    recorded_at=now_iso,
                )
                conn.execute(
                    """
                    INSERT INTO wallet_consumptions(
                        idempotency_key, payload_hash, receipt_id, amount, entry_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_idem,
                        req_payload_hash,
                        usage_receipt.receipt_id,
                        req_amount,
                        json.dumps(entry.to_dict(), sort_keys=True, separators=(",", ":")),
                        now_iso,
                    ),
                )
                conn.execute("COMMIT")
                new_consumed = cur_consumed + req_amount
                new_remaining = max(0.0, effective_alloc.amount - new_consumed)
                return OfflineConsumeResult(
                    granted=True,
                    queued=False,
                    reason=None,
                    allocation_id=effective_alloc.allocation_id,
                    worker_id=self._worker_id,
                    consumed_amount=req_amount,
                    total_consumed=new_consumed,
                    remaining=new_remaining,
                    receipt=entry,
                    usage_receipt=usage_receipt,
                    idempotent=False,
                )
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def _build_usage_receipt(
        self,
        *,
        effective_alloc: OfflineAllocation,
        req_amount: float,
        idempotency_key: str,
        run_id: str,
        work_unit_id: str,
        attempt_id: str | None,
        receipt_id: str | None,
        provider_receipt_id: str | None,
        role: str,
        task_class: str,
        attribution_kind: str,
        outcome: str,
        identity: ExecutionIdentity | Mapping[str, Any] | None,
        tokens: TokenBreakdown | Mapping[str, Any] | None,
        cost: CostBreakdown | Mapping[str, Any] | None,
        latency: LatencyBreakdown | Mapping[str, Any] | None,
        now_iso: str,
        receipt: UsageReceipt | Mapping[str, Any] | None,
    ) -> UsageReceipt:
        if receipt is not None:
            parsed = (
                receipt
                if isinstance(receipt, UsageReceipt)
                else UsageReceipt.from_dict(receipt, strict_write=True)
            )
            assert_no_sensitive_payload(parsed.to_dict())
            if parsed.project_id != effective_alloc.project_id:
                raise ContractError("Offline receipt project_id does not match allocation")
            if parsed.pool_id != effective_alloc.pool_id:
                raise ContractError("Offline receipt pool_id does not match allocation")
            return parsed

        parsed_identity = (
            identity
            if isinstance(identity, ExecutionIdentity)
            else (
                ExecutionIdentity.from_dict(identity)
                if identity is not None
                else ExecutionIdentity(
                    provider="offline",
                    model_family="offline-allocated",
                    requested_alias="offline-allocated",
                    resolved_release=None,
                    harness="worker-wallet",
                    cli_version=None,
                    effort="medium",
                    role=role,
                )
            )
        )
        parsed_tokens = (
            tokens
            if isinstance(tokens, TokenBreakdown)
            else (
                TokenBreakdown.from_dict(tokens)
                if tokens is not None
                else TokenBreakdown(
                    reported_total=int(round(req_amount)) if effective_alloc.unit == "tokens" else None,
                )
            )
        )
        if cost is not None:
            parsed_cost = cost if isinstance(cost, CostBreakdown) else CostBreakdown.from_dict(cost)
        elif effective_alloc.unit == "usd_micros":
            raise ContractError("Offline monetary receipts require cost with currency and tariff_revision")
        else:
            parsed_cost = CostBreakdown(
                funding_class="subscription",
                amount_micros=None,
                currency=self._currency,
            )
        validate_monetary_cost(parsed_cost)
        parsed_latency = (
            latency
            if isinstance(latency, LatencyBreakdown)
            else (LatencyBreakdown.from_dict(latency) if latency is not None else LatencyBreakdown())
        )
        eff_receipt_id = receipt_id or f"offrcpt-{uuid.uuid4().hex[:16]}"
        eff_attempt_id = attempt_id or f"offatt-{uuid.uuid4().hex[:12]}"
        return UsageReceipt(
            receipt_id=eff_receipt_id,
            idempotency_key=f"offline:{effective_alloc.allocation_id}:{idempotency_key}",
            attempt_id=eff_attempt_id,
            provider_receipt_id=provider_receipt_id,
            project_id=effective_alloc.project_id,
            run_id=run_id,
            work_unit_id=work_unit_id,
            parent_work_unit_id=None,
            role=role,
            task_class=task_class,
            attribution_kind=attribution_kind,
            outcome=outcome,
            identity=parsed_identity,
            pool_id=effective_alloc.pool_id,
            hold_id=None,
            tokens=parsed_tokens,
            cost=parsed_cost,
            latency=parsed_latency,
            observed_at=now_iso,
            source=f"offline-wallet:{self._worker_id}",
        )
