from __future__ import annotations

import datetime
import json
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from ai_routing.clock import parse_utc
from ai_routing.contracts.v1 import (
    ContractError,
    CostBreakdown,
    UsageReceipt,
    canonical_payload_hash,
)
from ai_routing.ledger.errors import IdempotencyConflictError

if TYPE_CHECKING:
    from ai_routing.ledger.store import LedgerStore

__all__ = [
    "receipt_priority_key",
    "reconcile_receipt_records",
    "require_cash_currency",
    "should_supersede_receipt",
    "store_receipt_in_tx",
    "validate_currency_pair",
    "validate_monetary_cost",
]


def receipt_priority_key(receipt: UsageReceipt) -> tuple[int, int, datetime.datetime, str]:
    non_estimate_rank = 1 if not receipt.tokens.is_estimate else 0
    gateway_rank = 1 if "gateway" in receipt.source.lower() or "litellm" in receipt.source.lower() else 0
    return (non_estimate_rank, gateway_rank, parse_utc(receipt.observed_at), receipt.receipt_id)


def should_supersede_receipt(existing: UsageReceipt, incoming: UsageReceipt) -> bool:
    if not existing.tokens.is_estimate and incoming.tokens.is_estimate:
        return False
    if existing.tokens.is_estimate and not incoming.tokens.is_estimate:
        return True
    return parse_utc(incoming.observed_at) >= parse_utc(existing.observed_at)


def require_cash_currency(currency: str | None, *, context: str) -> str:
    if currency is None or not currency.strip():
        raise ContractError(f"Currency is required for {context}")
    return currency


def validate_monetary_cost(cost: CostBreakdown) -> None:
    if cost.amount_micros is not None or cost.hypothetical_api_equivalent_micros is not None:
        require_cash_currency(cost.currency, context="monetary receipt")
        if not (cost.tariff_revision or "").strip():
            raise ContractError("tariff_revision is required for monetary receipts")


def validate_currency_pair(
    existing: UsageReceipt,
    incoming: UsageReceipt,
    *,
    context: str,
) -> None:
    if existing.project_id != incoming.project_id:
        raise ContractError("Receipt project mismatch")
    ex_curr = existing.cost.currency
    in_curr = incoming.cost.currency
    if ex_curr is not None and in_curr is not None and ex_curr != in_curr:
        raise ContractError(f"Currency mismatch for {context}: {ex_curr!r} vs {in_curr!r}")
    if (
        existing.cost.funding_class == "cash_spend"
        and incoming.cost.funding_class == "cash_spend"
        and ex_curr != in_curr
    ):
        raise ContractError(f"Currency mismatch for {context}: {ex_curr!r} vs {in_curr!r}")


def _comparable_receipt_dict(receipt: UsageReceipt) -> dict[str, object]:
    raw = receipt.to_dict()
    raw["hold_id"] = None
    return raw


def _provider_id_of(receipt: UsageReceipt) -> str | None:
    prov = receipt.provider_receipt_id
    if prov is None or not prov.strip():
        return None
    return prov


def reconcile_receipt_records(receipts: Sequence[UsageReceipt]) -> tuple[tuple[UsageReceipt, ...], int]:
    """Deduplicate receipts canonically by idempotency_key, receipt_id, and (attempt_id, provider_receipt_id)."""
    def winners(rows: Sequence[UsageReceipt], key: Callable[[UsageReceipt], object]) -> list[UsageReceipt]:
        selected: dict[object, UsageReceipt] = {}
        for row in rows:
            identity = key(row)
            previous = selected.get(identity)
            if previous is not None:
                validate_currency_pair(previous, row, context=f"receipt {identity!r}")
                if receipt_priority_key(previous) >= receipt_priority_key(row):
                    continue
            selected[identity] = row
        return list(selected.values())

    by_key = winners(receipts, lambda row: row.idempotency_key)
    by_id = winners(by_key, lambda row: row.receipt_id)
    stage3 = winners(
        by_id,
        lambda row: (row.attempt_id, row.provider_receipt_id) if _provider_id_of(row) else row.receipt_id,
    )
    duplicates = len(receipts) - len(stage3)

    finalized_by_attempt: dict[tuple[str, str, str, str], UsageReceipt] = {}
    for receipt in stage3:
        if receipt.tokens.is_estimate:
            continue
        attempt_key = (receipt.project_id, receipt.run_id, receipt.work_unit_id, receipt.attempt_id)
        prev = finalized_by_attempt.get(attempt_key)
        if prev is None or receipt_priority_key(receipt) > receipt_priority_key(prev):
            finalized_by_attempt[attempt_key] = receipt

    resolved: list[UsageReceipt] = []
    for receipt in stage3:
        if receipt.tokens.is_estimate and _provider_id_of(receipt) is None:
            attempt_key = (receipt.project_id, receipt.run_id, receipt.work_unit_id, receipt.attempt_id)
            finalized = finalized_by_attempt.get(attempt_key)
            if finalized is not None:
                validate_currency_pair(finalized, receipt, context=f"attempt {receipt.attempt_id!r}")
                duplicates += 1
                continue
        resolved.append(receipt)

    resolved.sort(key=lambda r: (parse_utc(r.observed_at), r.receipt_id))
    return tuple(resolved), duplicates


def store_receipt_in_tx(
    store: LedgerStore,
    conn: sqlite3.Connection,
    *,
    receipt: UsageReceipt,
    hold_id: str | None,
    recorded_at: str,
    revision: int | None,
    actor: str = "service",
    allow_supersede_for_provider: bool = False,
) -> tuple[UsageReceipt, bool]:
    """Store one receipt inside an active write transaction with canonical dedup and finality checks."""
    stored = receipt if receipt.hold_id is not None or hold_id is None else replace(receipt, hold_id=hold_id)
    if stored.cost.funding_class == "cash_spend":
        currency = require_cash_currency(stored.cost.currency, context="cash_spend receipt")
        limit = conn.execute(
            "SELECT currency FROM project_limits WHERE project_id = ?", (stored.project_id,)
        ).fetchone()
        if limit is not None and currency != limit["currency"]:
            raise ContractError("Currency mismatch with project limit")
    validate_monetary_cost(stored.cost)

    canonical_dict = stored.to_dict()
    payload_hash = canonical_payload_hash(canonical_dict)
    comp_hash = canonical_payload_hash(_comparable_receipt_dict(stored))

    existing_idem = conn.execute(
        "SELECT receipt_id, payload_hash, payload_json FROM receipts WHERE idempotency_key = ?",
        (stored.idempotency_key,),
    ).fetchone()
    if existing_idem is not None:
        existing = UsageReceipt.from_dict(json.loads(str(existing_idem["payload_json"])), strict_write=False)
        if str(existing_idem["payload_hash"]) == payload_hash or canonical_payload_hash(
            _comparable_receipt_dict(existing)
        ) == comp_hash:
            return existing, True
        raise IdempotencyConflictError(
            f"Idempotency key {stored.idempotency_key!r} already used with a different payload"
        )

    existing_id = conn.execute(
        "SELECT idempotency_key, payload_json FROM receipts WHERE receipt_id = ?",
        (stored.receipt_id,),
    ).fetchone()
    if existing_id is not None:
        existing = UsageReceipt.from_dict(json.loads(str(existing_id["payload_json"])), strict_write=False)
        if canonical_payload_hash(_comparable_receipt_dict(existing)) == comp_hash:
            return existing, True
        raise IdempotencyConflictError(
            f"Receipt ID {stored.receipt_id!r} already exists under a different idempotency_key"
        )

    prov_id = _provider_id_of(stored)
    if prov_id is not None:
        pair_rows = conn.execute(
            """
            SELECT payload_json FROM receipts
            WHERE provider_receipt_id = ? AND attempt_id = ?
            ORDER BY observed_at DESC, created_at DESC, rowid DESC
            """,
            (prov_id, stored.attempt_id),
        ).fetchall()
        if pair_rows:
            pair_receipts = [
                UsageReceipt.from_dict(json.loads(str(row["payload_json"])), strict_write=False)
                for row in pair_rows
            ]
            for existing_rcpt in pair_receipts:
                validate_currency_pair(
                    existing_rcpt,
                    stored,
                    context=f"attempt {stored.attempt_id!r}, provider_receipt {prov_id!r}",
                )
            best_existing = reconcile_receipt_records(pair_receipts)[0][0]
            if best_existing.cost == stored.cost and best_existing.tokens == stored.tokens:
                return best_existing, True
            if not allow_supersede_for_provider or not should_supersede_receipt(best_existing, stored):
                return best_existing, True

    conn.execute(
        """
        INSERT INTO receipts(
            receipt_id, schema_version, idempotency_key, payload_hash,
            attempt_id, provider_receipt_id, project_id, run_id,
            work_unit_id, pool_id, hold_id, observed_at, payload_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            stored.receipt_id,
            stored.schema_version,
            stored.idempotency_key,
            payload_hash,
            stored.attempt_id,
            stored.provider_receipt_id,
            stored.project_id,
            stored.run_id,
            stored.work_unit_id,
            stored.pool_id,
            stored.hold_id,
            stored.observed_at,
            json.dumps(canonical_dict, sort_keys=True, separators=(",", ":")),
            recorded_at,
        ),
    )
    eff_rev = revision if revision is not None else int(store.read_meta(conn).get("snapshot_revision", "0"))
    store.write_audit_event(
        conn,
        event_type="receipt_recorded",
        actor=actor,
        entity_type="receipt",
        entity_id=stored.receipt_id,
        revision=eff_rev,
        detail={
            "project_id": stored.project_id,
            "pool_id": stored.pool_id,
            "attempt_id": stored.attempt_id,
        },
        created_at=recorded_at,
    )
    return stored, False
