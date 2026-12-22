from __future__ import annotations

import datetime
import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ai_routing.clock import parse_utc

from ai_routing.contracts.v1 import (
    CONTRACT_VERSION,
    CapabilityProof,
    CatalogCandidate,
    ContractError,
    ExecutionIdentity,
    HoldRecord,
    IncompatibleSchemaError,
    OfflineAllocation,
    PoolState,
    ProjectLimit,
    ProtectedShare,
    UsageReceipt,
    WindowReading,
    assert_no_sensitive_payload,
    assert_write_schema_version,
    canonical_payload_hash,
)
from ai_routing.ledger.errors import IdempotencyConflictError
from ai_routing.ledger.receipts import (
    reconcile_receipt_records,
    store_receipt_in_tx,
)

STORAGE_SCHEMA_VERSION = "1"
_ACTIVE_HOLD_STATES = ("reserved", "started", "uncertain")


@dataclass(frozen=True)
class StoredCatalogState:
    revision: int
    policy_revision: str
    candidates: tuple[CatalogCandidate, ...]
    capabilities: tuple[CapabilityProof, ...]
    pools: tuple[PoolState, ...]
    project_limits: dict[str, ProjectLimit]
    active_holds: tuple[HoldRecord, ...]
    protected_shares: tuple[ProtectedShare, ...]


@dataclass(frozen=True)
class StoredCandidateVersion:
    version_id: str
    candidate_id: str
    cohort_id: str
    version_seq: int
    identity: ExecutionIdentity
    lifecycle: str
    enabled: bool
    eligible_for_revert: bool
    source: str
    observed_at: str
    is_current: bool
    superseded_at: str | None = None
    changed_dimensions: tuple[str, ...] = ()


class LedgerStore:
    def __init__(self, db_path: str | Path) -> None:
        self._raw_path = str(db_path)
        self._is_memory = self._raw_path == ":memory:"
        self._db_path: Path | None = None if self._is_memory else Path(self._raw_path)
        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._write_connection: sqlite3.Connection | None = None
        self._read_connection: sqlite3.Connection | None = None
        self._memory_conn: sqlite3.Connection | None = (
            self._open_connection() if self._is_memory else None
        )
        self._initialize_schema()

    def __enter__(self) -> LedgerStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    def _open_connection(self) -> sqlite3.Connection:
        target = ":memory:" if self._db_path is None else str(self._db_path)
        conn = sqlite3.connect(
            target,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        with self._transaction(write=write) as conn:
            yield conn

    @contextmanager
    def atomic_write(self) -> Iterator[None]:
        """Join store operations under the same reentrant lock and write transaction."""
        with self._transaction(write=True) as conn:
            previous = self._write_connection
            self._write_connection = conn
            try:
                yield
            finally:
                self._write_connection = previous

    @contextmanager
    def atomic_read(self) -> Iterator[sqlite3.Connection]:
        with self._transaction(write=False) as conn:
            previous = self._read_connection
            self._read_connection = conn
            try:
                yield conn
            finally:
                self._read_connection = previous

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._read_connection is not None:
                if write:
                    raise ContractError("Cannot write in a read transaction")
                yield self._read_connection
                return
            if self._write_connection is not None:
                yield self._write_connection
                return
            if self._is_memory:
                if self._memory_conn is None:
                    raise ContractError("In-memory LedgerStore has been closed")
                conn = self._memory_conn
                should_close = False
            else:
                conn = self._open_connection()
                should_close = True
            try:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                if should_close:
                    conn.close()

    def _initialize_schema(self) -> None:
        if not self._is_memory:
            with self._lock:
                conn = self._open_connection()
                try:
                    conn.execute("PRAGMA journal_mode = WAL")
                finally:
                    conn.close()

        with self._transaction(write=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            meta = self._read_meta_map(conn)
            existing_storage = meta.get("storage_schema_version")
            existing_legacy = meta.get("schema_version")

            if existing_storage is None and existing_legacy is None:
                self._create_v1_tables(conn)
                self._set_meta(conn, "storage_schema_version", STORAGE_SCHEMA_VERSION)
                self._set_meta(conn, "contract_version", CONTRACT_VERSION)
                self._set_meta(conn, "snapshot_revision", "0")
                self._set_meta(conn, "policy_revision", "policy-v1.0")
                return

            if existing_storage in {"0", "v0"} or existing_legacy in {"0", "v0"}:
                self._upgrade_from_v0(conn, meta)
                return

            if existing_storage == STORAGE_SCHEMA_VERSION:
                self._create_v1_tables(conn)
                return

            raise IncompatibleSchemaError(
                f"Incompatible storage schema version {existing_storage or existing_legacy!r}; "
                f"expected {STORAGE_SCHEMA_VERSION!r}"
            )

    def read_meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        return self._read_meta_map(conn)

    def write_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        self._set_meta(conn, key, value)

    def _read_meta_map(self, conn: sqlite3.Connection) -> dict[str, str]:
        rows = conn.execute("SELECT key, value FROM schema_meta").fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            """
            INSERT INTO schema_meta(key, value) VALUES(?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )

    def routing_generation(self) -> int:
        with self.transaction(write=False) as conn:
            return int(self.read_meta(conn).get("routing_generation", "0"))

    def routing_records(self, kind: str) -> tuple[dict[str, Any], ...]:
        with self.transaction(write=False) as conn:
            rows = conn.execute("SELECT payload FROM routing_records WHERE kind=? ORDER BY rowid", (kind,))
            return tuple(json.loads(row[0]) for row in rows)

    def save_routing_record(
        self, kind: str, record_id: str, payload: dict[str, Any], *, update: bool = False
    ) -> dict[str, Any]:
        from ai_routing.router.shadow import assert_no_private_shadow_material

        assert_no_private_shadow_material(payload)
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT payload FROM routing_records WHERE kind=? AND record_id=?", (kind, record_id)
            ).fetchone()
            if row is not None and not update:
                existing: dict[str, Any] = json.loads(row[0])
                if kind == "shadow":
                    payload = {**payload, "shadow_overhead_ms": existing["shadow_overhead_ms"]}
                if existing != payload:
                    raise ContractError(f"Conflicting {kind} record {record_id!r}")
                return existing
            conn.execute(
                "INSERT INTO routing_records VALUES (?, ?, ?) "
                "ON CONFLICT(kind, record_id) DO UPDATE SET payload=excluded.payload",
                (kind, record_id, json.dumps(payload, sort_keys=True)),
            )
            return payload

    def _create_v1_tables(self, conn: sqlite3.Connection) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS routing_records (
                kind TEXT NOT NULL,
                record_id TEXT NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY(kind, record_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS pools (
                pool_id TEXT PRIMARY KEY,
                entitlement_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                account_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                windows_json TEXT NOT NULL,
                concurrency_limit INTEGER NOT NULL,
                active_concurrency INTEGER NOT NULL DEFAULT 0,
                safety_margin REAL NOT NULL DEFAULT 0.0,
                unexplained_delta REAL NOT NULL DEFAULT 0.0,
                authority TEXT NOT NULL DEFAULT 'shared',
                sort_order INTEGER NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY,
                pool_id TEXT NOT NULL REFERENCES pools(pool_id),
                entitlement_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model_family TEXT NOT NULL,
                requested_alias TEXT NOT NULL,
                resolved_release TEXT,
                harness TEXT NOT NULL,
                cli_version TEXT,
                effort TEXT NOT NULL,
                role TEXT NOT NULL,
                tools_json TEXT NOT NULL,
                permission_profile TEXT NOT NULL,
                skill_revisions_json TEXT NOT NULL,
                prompt_revision TEXT,
                lifecycle TEXT NOT NULL DEFAULT 'active',
                segment_prior TEXT,
                enabled INTEGER NOT NULL DEFAULT 1,
                cost_tier TEXT NOT NULL DEFAULT 'subscription',
                tariff_revision TEXT,
                currency TEXT,
                dedicated_role INTEGER NOT NULL DEFAULT 0,
                min_risk TEXT,
                mandatory_capabilities_json TEXT NOT NULL DEFAULT '[]',
                preference_rank INTEGER,
                sort_order INTEGER NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS capabilities (
                proof_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
                capability TEXT NOT NULL,
                mode TEXT NOT NULL,
                outcome TEXT NOT NULL,
                fixture_id TEXT NOT NULL,
                scope TEXT NOT NULL,
                verified_at TEXT NOT NULL,
                expires_at TEXT,
                harness TEXT NOT NULL,
                cli_version TEXT,
                model_family TEXT NOT NULL,
                resolved_release TEXT,
                effort TEXT NOT NULL,
                permission_profile TEXT NOT NULL,
                skill_revisions_json TEXT NOT NULL,
                prompt_revision TEXT,
                invalidated INTEGER NOT NULL DEFAULT 0,
                invalidation_reason TEXT,
                sort_order INTEGER NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS project_limits (
                project_id TEXT PRIMARY KEY,
                max_cash_micros INTEGER,
                currency TEXT NOT NULL DEFAULT 'USD',
                pool_caps_json TEXT NOT NULL,
                allowed_providers_json TEXT NOT NULL,
                allowed_models_json TEXT NOT NULL,
                allow_paid_fallback INTEGER NOT NULL DEFAULT 0,
                allow_auto_topup INTEGER NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS protected_shares (
                share_id TEXT PRIMARY KEY,
                pool_id TEXT NOT NULL REFERENCES pools(pool_id),
                purpose TEXT NOT NULL,
                project_id TEXT,
                run_id TEXT,
                amount REAL NOT NULL,
                unit TEXT NOT NULL,
                convertible_once INTEGER NOT NULL DEFAULT 1,
                converted_hold_id TEXT,
                expires_at TEXT,
                sort_order INTEGER NOT NULL DEFAULT 0
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS holds (
                hold_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_hash TEXT NOT NULL,
                project_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                work_unit_id TEXT NOT NULL,
                role TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                pool_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL,
                priority INTEGER NOT NULL,
                queued_at TEXT NOT NULL,
                policy_revision TEXT NOT NULL,
                snapshot_revision INTEGER NOT NULL,
                estimated_windows_json TEXT NOT NULL,
                max_incremental_fee_micros INTEGER,
                currency TEXT,
                parent_hold_id TEXT,
                parent_share_id TEXT,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL,
                lease_expires_at TEXT NOT NULL,
                started_at TEXT,
                settled_at TEXT,
                receipt_id TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS reserve_idempotency (
                idempotency_key TEXT PRIMARY KEY,
                payload_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS receipts (
                receipt_id TEXT PRIMARY KEY,
                schema_version TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_hash TEXT NOT NULL,
                attempt_id TEXT NOT NULL,
                provider_receipt_id TEXT,
                project_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                work_unit_id TEXT NOT NULL,
                pool_id TEXT NOT NULL,
                hold_id TEXT,
                observed_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS route_benchmarks (
                record_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                detail_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS client_activity (
                project_id TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                request_count INTEGER NOT NULL,
                PRIMARY KEY (project_id, endpoint)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS candidate_versions (
                version_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
                cohort_id TEXT NOT NULL,
                version_seq INTEGER NOT NULL,
                identity_json TEXT NOT NULL,
                lifecycle TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                eligible_for_revert INTEGER NOT NULL DEFAULT 1,
                source TEXT NOT NULL DEFAULT 'catalog',
                observed_at TEXT NOT NULL,
                is_current INTEGER NOT NULL DEFAULT 1,
                superseded_at TEXT,
                changed_dimensions_json TEXT NOT NULL DEFAULT '[]'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS pool_reading_revisions (
                pool_id TEXT PRIMARY KEY REFERENCES pools(pool_id),
                reading_seq INTEGER NOT NULL DEFAULT 1
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS pool_window_reading_seqs (
                pool_id TEXT NOT NULL REFERENCES pools(pool_id),
                window_id TEXT NOT NULL,
                reading_seq INTEGER NOT NULL,
                PRIMARY KEY (pool_id, window_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS hold_settlements (
                hold_id TEXT PRIMARY KEY,
                pool_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                receipt_id TEXT NOT NULL,
                fee_micros INTEGER NOT NULL,
                currency TEXT,
                windows_json TEXT NOT NULL,
                pool_reading_seq INTEGER NOT NULL,
                overrun INTEGER NOT NULL DEFAULT 0,
                settled_via TEXT NOT NULL DEFAULT 'settle',
                settled_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS hold_adjustments (
                adjustment_id TEXT PRIMARY KEY,
                hold_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_hash TEXT NOT NULL,
                receipt_id TEXT,
                provider_receipt_id TEXT,
                project_id TEXT NOT NULL,
                pool_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                delta_fee_micros INTEGER NOT NULL,
                currency TEXT,
                delta_windows_json TEXT NOT NULL,
                overrun INTEGER NOT NULL DEFAULT 0,
                reason TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS hold_operation_idempotency (
                operation TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                hold_id TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (operation, idempotency_key)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS overrun_suspensions (
                suspension_id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                entitlement_id TEXT,
                pool_id TEXT,
                project_id TEXT,
                window_id TEXT,
                reason TEXT NOT NULL,
                hold_id TEXT NOT NULL,
                pool_reading_seq INTEGER,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                cleared_at TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS pool_outside_deltas (
                delta_id TEXT PRIMARY KEY,
                pool_id TEXT NOT NULL REFERENCES pools(pool_id),
                entitlement_id TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                delta REAL NOT NULL,
                window_deltas_json TEXT NOT NULL,
                observed_drops_json TEXT NOT NULL,
                accounted_usage_json TEXT NOT NULL,
                overlapping_hold_ids_json TEXT NOT NULL,
                overlapping_project_ids_json TEXT NOT NULL,
                source TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS mirrored_obligations (
                pool_id TEXT NOT NULL REFERENCES pools(pool_id),
                obligation_id TEXT NOT NULL,
                client_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                run_id TEXT NOT NULL DEFAULT '',
                work_unit_id TEXT NOT NULL DEFAULT '',
                amount REAL NOT NULL DEFAULT 0.0,
                unit TEXT NOT NULL DEFAULT 'percent',
                estimated_windows_json TEXT NOT NULL DEFAULT '{}',
                fee_micros INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL DEFAULT 'open',
                observed_at TEXT NOT NULL,
                reconciled_at TEXT,
                receipt_id TEXT,
                reason TEXT,
                payload_hash TEXT NOT NULL,
                PRIMARY KEY (pool_id, obligation_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS offline_allocations (
                allocation_id TEXT PRIMARY KEY,
                pool_id TEXT NOT NULL REFERENCES pools(pool_id),
                entitlement_id TEXT NOT NULL,
                worker_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                allocated_amount REAL NOT NULL,
                unit TEXT NOT NULL,
                consumed_amount REAL NOT NULL DEFAULT 0.0,
                released_amount REAL NOT NULL DEFAULT 0.0,
                expires_at TEXT NOT NULL,
                exclusive INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'active',
                reading_seq_at_alloc INTEGER NOT NULL DEFAULT 1,
                idempotency_key TEXT UNIQUE,
                payload_hash TEXT,
                created_at TEXT NOT NULL,
                reconciled_at TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS offline_replayed_receipts (
                allocation_id TEXT NOT NULL REFERENCES offline_allocations(allocation_id),
                receipt_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                consumed_amount REAL NOT NULL,
                window_usage_json TEXT NOT NULL DEFAULT '{}',
                replayed_at TEXT NOT NULL,
                PRIMARY KEY (allocation_id, receipt_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS gateway_events (
                event_id TEXT PRIMARY KEY,
                idempotency_key TEXT NOT NULL UNIQUE,
                payload_hash TEXT NOT NULL,
                attempt_id TEXT NOT NULL,
                provider_receipt_id TEXT NOT NULL,
                receipt_id TEXT NOT NULL,
                hold_id TEXT,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_receipts_idempotency_key ON receipts(idempotency_key)",
            "CREATE INDEX IF NOT EXISTS idx_receipts_provider_receipt_id ON receipts(provider_receipt_id)",
            "CREATE INDEX IF NOT EXISTS idx_receipts_project_id ON receipts(project_id)",
            "CREATE INDEX IF NOT EXISTS idx_gateway_events_pair ON gateway_events(attempt_id, provider_receipt_id)",
            "CREATE INDEX IF NOT EXISTS idx_candidate_versions_candidate ON candidate_versions(candidate_id, version_seq)",
            "CREATE INDEX IF NOT EXISTS idx_hold_adjustments_hold ON hold_adjustments(hold_id, recorded_at)",
            "CREATE INDEX IF NOT EXISTS idx_overrun_suspensions_active ON overrun_suspensions(active, scope, pool_id, project_id)",
            "CREATE INDEX IF NOT EXISTS idx_pool_outside_deltas_pool ON pool_outside_deltas(pool_id, observed_at)",
            "CREATE INDEX IF NOT EXISTS idx_mirrored_obligations_pool ON mirrored_obligations(pool_id, state)",
            "CREATE INDEX IF NOT EXISTS idx_offline_allocations_pool ON offline_allocations(pool_id, status)",
        )
        for stmt in statements:
            conn.execute(stmt)
        self._ensure_candidate_columns(conn)
        conn.execute(
            "DELETE FROM reserve_idempotency WHERE json_extract(response_json, '$.reason') IN "
            "('stale_snapshot_revision', 'insufficient_window_capacity', 'concurrency_limit_reached')"
        )
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(pools)")}
        if "protected_shares_json" in columns:
            for row in conn.execute("SELECT protected_shares_json FROM pools"):
                for item in json.loads(row[0]):
                    if not conn.execute("SELECT 1 FROM protected_shares WHERE share_id=?", (item["share_id"],)).fetchone():
                        self._upsert_protected_share(
                            conn, ProtectedShare.from_dict(item), self._next_sort_order(conn, "protected_shares")
                        )
            conn.execute("ALTER TABLE pools DROP COLUMN protected_shares_json")
        if "offline_allocations_json" in columns:
            conn.execute("ALTER TABLE pools DROP COLUMN offline_allocations_json")

    def _ensure_candidate_columns(self, conn: sqlite3.Connection) -> None:
        cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(candidates)").fetchall()
        }
        additions: tuple[tuple[str, str], ...] = (
            ("dedicated_role", "INTEGER NOT NULL DEFAULT 0"),
            ("min_risk", "TEXT"),
            ("mandatory_capabilities_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("preference_rank", "INTEGER"),
        )
        for col_name, col_def in additions:
            if col_name not in cols:
                conn.execute(f"ALTER TABLE candidates ADD COLUMN {col_name} {col_def}")

    def _upgrade_from_v0(self, conn: sqlite3.Connection, meta: Mapping[str, str]) -> None:
        existing_tables = {
            str(row["name"])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        if "receipts" in existing_tables:
            cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(receipts)").fetchall()
            }
            additions: tuple[tuple[str, str], ...] = (
                ("schema_version", "TEXT NOT NULL DEFAULT 'v0'"),
                ("idempotency_key", "TEXT"),
                ("payload_hash", "TEXT NOT NULL DEFAULT ''"),
                ("attempt_id", "TEXT NOT NULL DEFAULT ''"),
                ("provider_receipt_id", "TEXT"),
                ("project_id", "TEXT NOT NULL DEFAULT ''"),
                ("run_id", "TEXT NOT NULL DEFAULT ''"),
                ("work_unit_id", "TEXT NOT NULL DEFAULT ''"),
                ("pool_id", "TEXT NOT NULL DEFAULT ''"),
                ("hold_id", "TEXT"),
                ("observed_at", "TEXT NOT NULL DEFAULT ''"),
                ("created_at", "TEXT NOT NULL DEFAULT ''"),
            )
            for col_name, col_def in additions:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE receipts ADD COLUMN {col_name} {col_def}")
            rows = conn.execute("SELECT receipt_id, payload_json FROM receipts").fetchall()
            for row in rows:
                raw = json.loads(str(row["payload_json"]))
                parsed = UsageReceipt.from_dict(raw, strict_write=False)
                conn.execute(
                    """
                    UPDATE receipts
                    SET schema_version = ?,
                        idempotency_key = CASE WHEN idempotency_key IS NULL OR idempotency_key = '' THEN ? ELSE idempotency_key END,
                        payload_hash = CASE WHEN payload_hash = '' THEN ? ELSE payload_hash END,
                        attempt_id = CASE WHEN attempt_id = '' THEN ? ELSE attempt_id END,
                        provider_receipt_id = COALESCE(provider_receipt_id, ?),
                        project_id = CASE WHEN project_id = '' THEN ? ELSE project_id END,
                        run_id = CASE WHEN run_id = '' THEN ? ELSE run_id END,
                        work_unit_id = CASE WHEN work_unit_id = '' THEN ? ELSE work_unit_id END,
                        pool_id = CASE WHEN pool_id = '' THEN ? ELSE pool_id END,
                        hold_id = COALESCE(hold_id, ?),
                        observed_at = CASE WHEN observed_at = '' THEN ? ELSE observed_at END,
                        created_at = CASE WHEN created_at IS NULL OR created_at = '' THEN (CASE WHEN observed_at IS NULL OR observed_at = '' THEN ? ELSE observed_at END) ELSE created_at END
                    WHERE receipt_id = ?
                    """,
                    (
                        parsed.schema_version,
                        parsed.idempotency_key,
                        canonical_payload_hash(parsed.to_dict()),
                        parsed.attempt_id,
                        parsed.provider_receipt_id,
                        parsed.project_id,
                        parsed.run_id,
                        parsed.work_unit_id,
                        parsed.pool_id,
                        parsed.hold_id,
                        parsed.observed_at,
                        parsed.observed_at,
                        str(row["receipt_id"]),
                    ),
                )

        self._create_v1_tables(conn)
        self._set_meta(conn, "storage_schema_version", STORAGE_SCHEMA_VERSION)
        self._set_meta(conn, "contract_version", CONTRACT_VERSION)
        if "snapshot_revision" not in meta:
            self._set_meta(conn, "snapshot_revision", "0")
        if "policy_revision" not in meta:
            self._set_meta(conn, "policy_revision", "policy-v1.0")
        revision = int(meta.get("snapshot_revision", "0"))
        self._record_audit_event(
            conn,
            event_type="schema_upgraded",
            actor="system",
            entity_type="schema_meta",
            entity_id="storage_schema_version",
            revision=revision,
            detail={"from_version": meta.get("storage_schema_version") or meta.get("schema_version") or "v0", "to_version": STORAGE_SCHEMA_VERSION},
            created_at="",
        )

    def write_audit_event(
        self,
        conn: sqlite3.Connection,
        *,
        event_type: str,
        actor: str,
        entity_type: str,
        entity_id: str,
        revision: int,
        detail: Mapping[str, Any],
        created_at: str,
    ) -> None:
        self._record_audit_event(
            conn,
            event_type=event_type,
            actor=actor,
            entity_type=entity_type,
            entity_id=entity_id,
            revision=revision,
            detail=detail,
            created_at=created_at,
        )

    def _record_audit_event(
        self,
        conn: sqlite3.Connection,
        *,
        event_type: str,
        actor: str,
        entity_type: str,
        entity_id: str,
        revision: int,
        detail: Mapping[str, Any],
        created_at: str,
    ) -> None:
        assert_no_sensitive_payload(
            {
                "event_type": event_type,
                "actor": actor,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "detail": detail,
            }
        )
        conn.execute(
            """
            INSERT INTO audit_events(
                event_type, actor, entity_type, entity_id, revision, detail_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                actor,
                entity_type,
                entity_id,
                revision,
                json.dumps(dict(detail), sort_keys=True, separators=(",", ":")),
                created_at,
            ),
        )

    def get_catalog_state(self) -> StoredCatalogState:
        with self._transaction(write=False) as conn:
            meta = self._read_meta_map(conn)
            revision = int(meta.get("snapshot_revision", "0"))
            policy_revision = meta.get("policy_revision", "policy-v1.0")

            pools = tuple(self._row_to_pool(conn, row) for row in conn.execute("SELECT * FROM pools ORDER BY sort_order, pool_id").fetchall())
            candidates = tuple(
                self._row_to_candidate(row)
                for row in conn.execute("SELECT * FROM candidates ORDER BY sort_order, candidate_id").fetchall()
            )
            capabilities = tuple(
                self._row_to_capability(row)
                for row in conn.execute("SELECT * FROM capabilities ORDER BY sort_order, proof_id").fetchall()
            )
            limits = {
                str(row["project_id"]): self._row_to_project_limit(row)
                for row in conn.execute("SELECT * FROM project_limits ORDER BY project_id").fetchall()
            }
            holds = tuple(
                self._row_to_hold(row)
                for row in conn.execute(
                    "SELECT * FROM holds WHERE state IN (?, ?, ?) ORDER BY created_at, hold_id",
                    _ACTIVE_HOLD_STATES,
                ).fetchall()
            )
            shares = tuple(
                self._row_to_protected_share(row)
                for row in conn.execute("SELECT * FROM protected_shares ORDER BY sort_order, share_id").fetchall()
            )
            return StoredCatalogState(
                revision=revision,
                policy_revision=policy_revision,
                candidates=candidates,
                capabilities=capabilities,
                pools=pools,
                project_limits=limits,
                active_holds=holds,
                protected_shares=shares,
            )

    def replace_catalog_state(
        self,
        *,
        requested_revision: int,
        policy_revision: str,
        pools: Sequence[PoolState],
        candidates: Sequence[CatalogCandidate],
        capabilities: Sequence[CapabilityProof],
        project_limits: Mapping[str, ProjectLimit],
        protected_shares: Sequence[ProtectedShare],
        active_holds: Sequence[HoldRecord],
        recorded_at: str,
        actor: str = "service",
    ) -> int:
        with self._transaction(write=True) as conn:
            meta = self._read_meta_map(conn)
            current_rev = int(meta.get("snapshot_revision", "0"))
            next_rev = max(current_rev + 1, requested_revision)

            self._set_meta(conn, "routing_generation", str(next_rev))
            conn.execute("DELETE FROM routing_records")
            conn.execute("DELETE FROM offline_replayed_receipts")
            conn.execute("DELETE FROM offline_allocations")
            conn.execute("DELETE FROM mirrored_obligations")
            conn.execute("DELETE FROM overrun_suspensions")
            conn.execute("DELETE FROM pool_outside_deltas")
            conn.execute("DELETE FROM gateway_events")
            conn.execute("DELETE FROM hold_adjustments")
            conn.execute("DELETE FROM hold_settlements")
            conn.execute("DELETE FROM hold_operation_idempotency")
            conn.execute("DELETE FROM pool_window_reading_seqs")
            conn.execute("DELETE FROM pool_reading_revisions")
            conn.execute("DELETE FROM protected_shares")
            conn.execute("DELETE FROM capabilities")
            conn.execute("DELETE FROM candidate_versions")
            conn.execute("DELETE FROM candidates")
            conn.execute("DELETE FROM pools")
            conn.execute("DELETE FROM project_limits")
            conn.execute("DELETE FROM reserve_idempotency")
            conn.execute("DELETE FROM holds")
            conn.execute("DELETE FROM receipts")
            conn.execute("DELETE FROM route_benchmarks")
            conn.execute("DELETE FROM client_activity")
            conn.execute("DELETE FROM audit_events")
            conn.execute("DELETE FROM schema_meta WHERE key LIKE 'pool_window_unexplained:%'")

            for idx, pool in enumerate(pools):
                self._upsert_pool(conn, pool, idx)
                seq = self._bump_pool_reading_seq(conn, pool.pool_id)
                for w in pool.windows:
                    self.set_window_reading_seq(conn, pool.pool_id, w.window_id, seq)
                for alloc in pool.offline_allocations:
                    conn.execute(
                        """
                        INSERT INTO offline_allocations(
                            allocation_id, pool_id, entitlement_id, worker_id, project_id,
                            allocated_amount, unit, consumed_amount, released_amount,
                            expires_at, exclusive, status, reading_seq_at_alloc,
                            created_at, reconciled_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            alloc.allocation_id,
                            pool.pool_id,
                            pool.entitlement_id,
                            alloc.worker_id,
                            alloc.project_id,
                            alloc.amount,
                            alloc.unit,
                            alloc.consumed,
                            0.0,
                            alloc.expires_at,
                            1 if alloc.exclusive else 0,
                            "active" if alloc.exclusive else "reconciled",
                            seq,
                            recorded_at,
                            None if alloc.exclusive else recorded_at,
                        ),
                    )
            for idx, candidate in enumerate(candidates):
                self._upsert_candidate(conn, candidate, idx)
            for idx, capability in enumerate(capabilities):
                self._upsert_capability(conn, capability, idx)
            for limit in project_limits.values():
                self._upsert_project_limit(conn, limit)
            for idx, share in enumerate([*(s for p in pools for s in p.protected_shares), *protected_shares]):
                self._upsert_protected_share(conn, share, idx)
            for hold in active_holds:
                self._insert_hold(conn, hold)
                seeded_resp = {
                    "schema_version": CONTRACT_VERSION,
                    "granted": True,
                    "current_revision": next_rev,
                    "hold": hold.to_dict(),
                    "reason": None,
                    "earliest_retry_at": None,
                }
                conn.execute(
                    """
                    INSERT INTO reserve_idempotency(idempotency_key, payload_hash, response_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        hold.idempotency_key,
                        hold.payload_hash,
                        json.dumps(seeded_resp, sort_keys=True, separators=(",", ":")),
                        hold.created_at,
                    ),
                )

            self._set_meta(conn, "snapshot_revision", str(next_rev))
            self._set_meta(conn, "policy_revision", policy_revision)
            self._record_audit_event(
                conn,
                event_type="catalog_seeded",
                actor=actor,
                entity_type="snapshot",
                entity_id=str(next_rev),
                revision=next_rev,
                detail={
                    "policy_revision": policy_revision,
                    "pool_count": len(pools),
                    "candidate_count": len(candidates),
                },
                created_at=recorded_at,
            )
            return next_rev

    def upsert_catalog_entries(
        self,
        *,
        pools: Sequence[PoolState] = (),
        candidates: Sequence[CatalogCandidate] = (),
        capabilities: Sequence[CapabilityProof] = (),
        project_limits: Mapping[str, ProjectLimit] | None = None,
        protected_shares: Sequence[ProtectedShare] = (),
        policy_revision: str | None = None,
        recorded_at: str,
        actor: str = "service",
    ) -> int:
        with self._transaction(write=True) as conn:
            meta = self._read_meta_map(conn)
            current_rev = int(meta.get("snapshot_revision", "0"))
            next_rev = current_rev + 1
            effective_policy = policy_revision if policy_revision is not None else meta.get("policy_revision", "policy-v1.0")

            pool_base = self._next_sort_order(conn, "pools")
            for offset, pool in enumerate(pools):
                self._upsert_catalog_pool_in_conn(
                    conn,
                    pool,
                    pool_base + offset,
                    recorded_at=recorded_at,
                )

            cand_base = self._next_sort_order(conn, "candidates")
            for offset, candidate in enumerate(candidates):
                self._upsert_candidate(conn, candidate, cand_base + offset)

            cap_base = self._next_sort_order(conn, "capabilities")
            for offset, capability in enumerate(capabilities):
                self._upsert_capability(conn, capability, cap_base + offset)

            if project_limits is not None:
                for limit in project_limits.values():
                    self._upsert_project_limit(conn, limit)
                    self._refresh_project_cash_suspension(conn, limit, cleared_at=recorded_at)

            share_base = self._next_sort_order(conn, "protected_shares")
            for offset, share in enumerate([*(s for p in pools for s in p.protected_shares), *protected_shares]):
                self._upsert_protected_share(conn, share, share_base + offset)

            self._set_meta(conn, "snapshot_revision", str(next_rev))
            self._set_meta(conn, "policy_revision", effective_policy)
            self._record_audit_event(
                conn,
                event_type="catalog_updated",
                actor=actor,
                entity_type="snapshot",
                entity_id=str(next_rev),
                revision=next_rev,
                detail={
                    "policy_revision": effective_policy,
                    "pools_updated": len(pools),
                    "candidates_updated": len(candidates),
                    "capabilities_updated": len(capabilities),
                },
                created_at=recorded_at,
            )
            return next_rev

    def record_receipt(
        self,
        raw_payload: Mapping[str, Any],
        *,
        recorded_at: str,
        actor: str = "service",
    ) -> UsageReceipt:
        assert_write_schema_version(raw_payload)
        assert_no_sensitive_payload(raw_payload)
        receipt = UsageReceipt.from_dict(raw_payload, strict_write=True)

        with self._transaction(write=True) as conn:
            stored_receipt, _ = store_receipt_in_tx(
                self,
                conn,
                receipt=receipt,
                hold_id=receipt.hold_id,
                recorded_at=recorded_at,
                revision=None,
                actor=actor,
                allow_supersede_for_provider=True,
            )
            if (
                stored_receipt.provider_receipt_id and stored_receipt.provider_receipt_id.strip()
                and stored_receipt.cost.funding_class == "cash_spend"
                and stored_receipt.cost.amount_micros is not None
                and not stored_receipt.tokens.is_estimate
            ):
                pairs = conn.execute(
                    """SELECT s.hold_id, r.payload_json FROM hold_settlements s
                       JOIN receipts r ON r.receipt_id = s.receipt_id
                       WHERE r.project_id = ? AND r.attempt_id = ? AND r.provider_receipt_id = ?""",
                    (stored_receipt.project_id, stored_receipt.attempt_id, stored_receipt.provider_receipt_id),
                ).fetchall()
                for pair in pairs:
                    previous = UsageReceipt.from_dict(json.loads(pair["payload_json"]), strict_write=False)
                    if previous.tokens.is_estimate:
                        conn.execute(
                            "UPDATE hold_settlements SET fee_micros=?, currency=?, receipt_id=? WHERE hold_id=?",
                            (stored_receipt.cost.amount_micros, stored_receipt.cost.currency,
                             stored_receipt.receipt_id, pair["hold_id"]),
                        )
                        conn.execute("UPDATE holds SET receipt_id=? WHERE hold_id=?",
                                     (stored_receipt.receipt_id, pair["hold_id"]))
            return stored_receipt

    def ensure_receipt_stored_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        receipt: UsageReceipt,
        hold_id: str | None,
        recorded_at: str,
        revision: int | None,
        actor: str = "service",
        allow_supersede_for_provider: bool = False,
    ) -> tuple[UsageReceipt, bool]:
        return store_receipt_in_tx(
            self,
            conn,
            receipt=receipt,
            hold_id=hold_id,
            recorded_at=recorded_at,
            revision=revision,
            actor=actor,
            allow_supersede_for_provider=allow_supersede_for_provider,
        )

    def list_receipts(
        self,
        *,
        project_id: str | None = None,
        pool_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[UsageReceipt, ...]:
        clauses: list[str] = []
        params: list[str] = []
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if pool_id is not None:
            clauses.append("pool_id = ?")
            params.append(pool_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._transaction(write=False) as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM receipts {where_sql} ORDER BY observed_at, receipt_id",
                params,
            ).fetchall()
            return tuple(
                UsageReceipt.from_dict(json.loads(str(row["payload_json"])), strict_write=False)
                for row in rows
            )

    def next_sort_order(self, conn: sqlite3.Connection, table: str) -> int:
        return self._next_sort_order(conn, table)

    def import_route_benchmarks(self, records: Mapping[str, Mapping[str, Any]], *, recorded_at: str) -> int:
        imported = 0
        with self._transaction(write=True) as conn:
            for record_id, record in records.items():
                payload = json.dumps(dict(record), sort_keys=True, separators=(",", ":"))
                row = conn.execute(
                    "SELECT payload_json FROM route_benchmarks WHERE record_id = ?", (record_id,),
                ).fetchone()
                if row is not None:
                    if payload != row["payload_json"]:
                        raise IdempotencyConflictError(f"Conflicting benchmark record_id {record_id!r}")
                    continue
                conn.execute(
                    "INSERT INTO route_benchmarks (record_id, payload_json, created_at) VALUES (?, ?, ?)",
                    (record_id, payload, recorded_at),
                )
                imported += 1
        return imported

    def get_route_evidence(
        self, *, project_id: str, generated_at: str,
    ) -> tuple[tuple[UsageReceipt, ...], tuple[dict[str, Any], ...]]:
        as_of = parse_utc(generated_at)
        with self._transaction(write=False) as conn:
            receipts = conn.execute(
                "SELECT payload_json, created_at FROM receipts WHERE project_id = ? "
                "ORDER BY created_at, receipt_id",
                (project_id,),
            ).fetchall()
            benchmarks = conn.execute(
                "SELECT payload_json, created_at FROM route_benchmarks ORDER BY record_id",
            ).fetchall()
            return (
                tuple(UsageReceipt.from_dict(json.loads(row["payload_json"]))
                      for row in receipts if parse_utc(row["created_at"]) <= as_of),
                tuple(json.loads(row["payload_json"]) for row in benchmarks if parse_utc(row["created_at"]) <= as_of),
            )

    def upsert_pool(self, conn: sqlite3.Connection, pool: PoolState, sort_order: int) -> None:
        self._upsert_pool(conn, pool, sort_order)

    def upsert_protected_share(self, conn: sqlite3.Connection, share: ProtectedShare, sort_order: int) -> None:
        self._upsert_protected_share(conn, share, sort_order)

    def insert_hold(self, conn: sqlite3.Connection, hold: HoldRecord) -> None:
        self._insert_hold(conn, hold)

    def row_to_pool(self, conn: sqlite3.Connection, row: sqlite3.Row) -> PoolState:
        return self._row_to_pool(conn, row)

    def row_to_candidate(self, row: sqlite3.Row) -> CatalogCandidate:
        return self._row_to_candidate(row)

    def row_to_project_limit(self, row: sqlite3.Row) -> ProjectLimit:
        return self._row_to_project_limit(row)

    def row_to_protected_share(self, row: sqlite3.Row) -> ProtectedShare:
        return self._row_to_protected_share(row)

    def row_to_hold(self, row: sqlite3.Row) -> HoldRecord:
        return self._row_to_hold(row)

    def active_offline_unit_sum(
        self,
        pools: Sequence[PoolState],
        *,
        unit: str,
        now: datetime.datetime,
        project_id: str | None = None,
    ) -> float:
        return sum(
            max(0.0, alloc.amount - alloc.consumed)
            for pool in pools
            for alloc in pool.offline_allocations
            if alloc.exclusive
            and alloc.unit == unit
            and (project_id is None or alloc.project_id == project_id)
            and now < parse_utc(alloc.expires_at)
        )

    def active_offline_cash_micros(
        self,
        conn: sqlite3.Connection,
        *,
        project_id: str,
        now: datetime.datetime,
    ) -> int:
        pools = tuple(self._row_to_pool(conn, r) for r in conn.execute("SELECT * FROM pools").fetchall())
        return int(round(self.active_offline_unit_sum(pools, unit="usd_micros", now=now, project_id=project_id)))

    def get_pool_reading_seq(self, conn: sqlite3.Connection, pool_id: str) -> int:
        row = conn.execute(
            "SELECT reading_seq FROM pool_reading_revisions WHERE pool_id = ?",
            (pool_id,),
        ).fetchone()
        return int(row["reading_seq"]) if row is not None else 1

    def bump_pool_reading_seq(
        self,
        conn: sqlite3.Connection,
        pool_id: str,
        *,
        default_if_missing: int = 1,
    ) -> int:
        return self._bump_pool_reading_seq(conn, pool_id, default_if_missing=default_if_missing)

    def get_window_reading_seq(self, conn: sqlite3.Connection, pool_id: str, window_id: str) -> int:
        row = conn.execute(
            "SELECT reading_seq FROM pool_window_reading_seqs WHERE pool_id = ? AND window_id = ?",
            (pool_id, window_id),
        ).fetchone()
        if row is not None:
            return int(row["reading_seq"])
        return self.get_pool_reading_seq(conn, pool_id)

    def set_window_reading_seq(
        self,
        conn: sqlite3.Connection,
        pool_id: str,
        window_id: str,
        reading_seq: int,
    ) -> None:
        conn.execute(
            """
            INSERT INTO pool_window_reading_seqs(pool_id, window_id, reading_seq) VALUES(?, ?, ?)
            ON CONFLICT(pool_id, window_id) DO UPDATE SET reading_seq = excluded.reading_seq
            """,
            (pool_id, window_id, reading_seq),
        )

    def project_cash_spent(self, conn: sqlite3.Connection, project_id: str, currency: str) -> int:
        settled_rows = conn.execute(
            "SELECT fee_micros, currency FROM hold_settlements WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        total = 0
        for row in settled_rows:
            row_curr = str(row["currency"]) if row["currency"] is not None else None
            if row_curr == currency:
                total += int(row["fee_micros"])

        accounted_rows = conn.execute(
            """
            SELECT receipt_id FROM hold_settlements WHERE receipt_id IS NOT NULL
            UNION
            SELECT receipt_id FROM hold_adjustments WHERE receipt_id IS NOT NULL
            """
        ).fetchall()
        accounted_ids = {str(r["receipt_id"]) for r in accounted_rows}
        accounted_pair_rows = conn.execute(
            """
            SELECT attempt_id, provider_receipt_id FROM receipts
            WHERE receipt_id IN (
                SELECT receipt_id FROM hold_settlements WHERE receipt_id IS NOT NULL
                UNION
                SELECT receipt_id FROM hold_adjustments WHERE receipt_id IS NOT NULL
            )
            AND provider_receipt_id IS NOT NULL AND TRIM(provider_receipt_id) != ''
            """
        ).fetchall()
        accounted_pairs = {
            (str(r["attempt_id"]), str(r["provider_receipt_id"])) for r in accounted_pair_rows
        }

        receipt_rows = conn.execute(
            "SELECT receipt_id, attempt_id, provider_receipt_id, payload_json FROM receipts WHERE project_id = ?",
            (project_id,),
        ).fetchall()
        unheld_receipts: list[UsageReceipt] = []
        for row in receipt_rows:
            if str(row["receipt_id"]) in accounted_ids:
                continue
            prov_raw = row["provider_receipt_id"]
            if prov_raw is not None and str(prov_raw).strip():
                if (str(row["attempt_id"]), str(prov_raw)) in accounted_pairs:
                    continue
            unheld_receipts.append(
                UsageReceipt.from_dict(json.loads(str(row["payload_json"])), strict_write=False)
            )
        deduped_unheld, _ = reconcile_receipt_records(unheld_receipts)
        for receipt in deduped_unheld:
            if (
                receipt.cost.funding_class == "cash_spend"
                and receipt.cost.amount_micros is not None
                and receipt.cost.currency == currency
            ):
                total += receipt.cost.amount_micros
        return total

    def touch_client_activity(self, project_id: str, endpoint: str, seen_at: str) -> None:
        with self._transaction(write=True) as conn:
            conn.execute(
                """
                INSERT INTO client_activity(project_id, endpoint, last_seen_at, request_count)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(project_id, endpoint) DO UPDATE SET
                    last_seen_at = excluded.last_seen_at,
                    request_count = client_activity.request_count + 1
                """,
                (project_id, endpoint, seen_at),
            )

    def list_client_activity(self, project_id: str) -> tuple[dict[str, Any], ...]:
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                "SELECT endpoint, last_seen_at, request_count FROM client_activity WHERE project_id = ? ORDER BY endpoint",
                (project_id,),
            ).fetchall()
        return tuple(
            {"endpoint": str(row[0]), "last_seen_at": str(row[1]), "request_count": int(row[2])} for row in rows
        )

    def list_audit_events(
        self,
        *,
        entity_id: str | None = None,
        event_type: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        clauses: list[str] = []
        params: list[str] = []
        if entity_id is not None:
            clauses.append("entity_id = ?")
            params.append(entity_id)
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_events {where_sql} ORDER BY event_id",
                params,
            ).fetchall()
            return tuple(
                {
                    "event_id": int(row["event_id"]),
                    "event_type": str(row["event_type"]),
                    "actor": str(row["actor"]),
                    "entity_type": str(row["entity_type"]),
                    "entity_id": str(row["entity_id"]),
                    "revision": int(row["revision"]),
                    "detail": dict(json.loads(str(row["detail_json"]))),
                    "created_at": str(row["created_at"]),
                }
                for row in rows
            )

    def _bump_pool_reading_seq(self, conn: sqlite3.Connection, pool_id: str, *, default_if_missing: int = 1) -> int:
        conn.execute(
            """
            INSERT INTO pool_reading_revisions(pool_id, reading_seq) VALUES(?, ?)
            ON CONFLICT(pool_id) DO UPDATE SET reading_seq = pool_reading_revisions.reading_seq + 1
            """,
            (pool_id, default_if_missing),
        )
        return self.get_pool_reading_seq(conn, pool_id)

    def _refresh_project_cash_suspension(
        self,
        conn: sqlite3.Connection,
        limit: ProjectLimit,
        *,
        cleared_at: str,
    ) -> None:
        if limit.max_cash_micros is None:
            return
        spent = self.project_cash_spent(conn, limit.project_id, limit.currency)
        if spent <= limit.max_cash_micros:
            conn.execute(
                """
                UPDATE overrun_suspensions
                SET active = 0, cleared_at = ?
                WHERE active = 1 AND scope = 'cash' AND project_id = ?
                """,
                (cleared_at, limit.project_id),
            )

    def _next_sort_order(self, conn: sqlite3.Connection, table: str) -> int:
        row = conn.execute(f"SELECT COALESCE(MAX(sort_order), -1) + 1 AS next_order FROM {table}").fetchone()
        return int(row["next_order"]) if row is not None else 0

    def _upsert_catalog_pool_in_conn(
        self,
        conn: sqlite3.Connection,
        pool: PoolState,
        sort_order: int,
        *,
        recorded_at: str,
    ) -> None:
        existing_row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (pool.pool_id,)).fetchone()
        if existing_row is None:
            self._upsert_pool(conn, pool, sort_order)
            seq = self._bump_pool_reading_seq(conn, pool.pool_id, default_if_missing=1)
            for w in pool.windows:
                self.set_window_reading_seq(conn, pool.pool_id, w.window_id, seq)
            return

        existing_pool = self._row_to_pool(conn, existing_row)
        if not pool.windows:
            # A catalog-only update must not reset the live capacity counters.
            pool = replace(
                pool,
                windows=existing_pool.windows,
                active_concurrency=existing_pool.active_concurrency,
                unexplained_delta=existing_pool.unexplained_delta,
            )
        old = {w.window_id: w for w in existing_pool.windows}
        new = {w.window_id: w for w in pool.windows}
        changed_wids = {
            wid for wid, window in new.items()
            if wid not in old or replace(window, freshness=old[wid].freshness) != old[wid]
        }
        retired_wids = old.keys() - new.keys()
        if not changed_wids and not retired_wids:
            self._upsert_pool(conn, replace(pool, windows=existing_pool.windows), sort_order)
            return

        prev_seq = self.get_pool_reading_seq(conn, pool.pool_id)
        for wid in new:
            if wid not in changed_wids:
                existing_wseq = self.get_window_reading_seq(conn, pool.pool_id, wid)
                self.set_window_reading_seq(conn, pool.pool_id, wid, min(existing_wseq, prev_seq))
        for wid in retired_wids:
            conn.execute(
                "DELETE FROM pool_window_reading_seqs WHERE pool_id = ? AND window_id = ?",
                (pool.pool_id, wid),
            )
        self._upsert_pool(conn, pool, sort_order)
        seq = self._bump_pool_reading_seq(conn, pool.pool_id, default_if_missing=2)
        for wid in changed_wids:
            self.set_window_reading_seq(conn, pool.pool_id, wid, seq)
        conn.execute(
            """
            UPDATE overrun_suspensions
            SET active = 0, cleared_at = ?
            WHERE active = 1 AND pool_id = ? AND scope IN ('pool', 'project_pool')
            """,
            (recorded_at, pool.pool_id),
        )

    def _upsert_pool(self, conn: sqlite3.Connection, pool: PoolState, sort_order: int) -> None:
        conn.execute(
            """
            INSERT INTO pools(
                pool_id, entitlement_id, provider, account_id, kind, windows_json,
                concurrency_limit, active_concurrency, safety_margin, unexplained_delta,
                authority, sort_order
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pool_id) DO UPDATE SET
                entitlement_id = excluded.entitlement_id,
                provider = excluded.provider,
                account_id = excluded.account_id,
                kind = excluded.kind,
                windows_json = excluded.windows_json,
                concurrency_limit = excluded.concurrency_limit,
                active_concurrency = excluded.active_concurrency,
                safety_margin = excluded.safety_margin,
                unexplained_delta = excluded.unexplained_delta,
                authority = excluded.authority
            """,
            (
                pool.pool_id,
                pool.entitlement_id,
                pool.provider,
                pool.account_id,
                pool.kind,
                json.dumps([w.to_dict() for w in pool.windows]),
                pool.concurrency_limit,
                pool.active_concurrency,
                pool.safety_margin,
                pool.unexplained_delta,
                pool.authority,
                sort_order,
            ),
        )

    def _upsert_candidate(self, conn: sqlite3.Connection, candidate: CatalogCandidate, sort_order: int) -> None:
        ident = candidate.identity
        conn.execute(
            """
            INSERT INTO candidates(
                candidate_id, pool_id, entitlement_id, provider, model_family,
                requested_alias, resolved_release, harness, cli_version, effort, role,
                tools_json, permission_profile, skill_revisions_json, prompt_revision,
                lifecycle, segment_prior, enabled, cost_tier, tariff_revision, currency,
                dedicated_role, min_risk, mandatory_capabilities_json, preference_rank, sort_order
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(candidate_id) DO UPDATE SET
                pool_id = excluded.pool_id,
                entitlement_id = excluded.entitlement_id,
                provider = excluded.provider,
                model_family = excluded.model_family,
                requested_alias = excluded.requested_alias,
                resolved_release = excluded.resolved_release,
                harness = excluded.harness,
                cli_version = excluded.cli_version,
                effort = excluded.effort,
                role = excluded.role,
                tools_json = excluded.tools_json,
                permission_profile = excluded.permission_profile,
                skill_revisions_json = excluded.skill_revisions_json,
                prompt_revision = excluded.prompt_revision,
                lifecycle = excluded.lifecycle,
                segment_prior = excluded.segment_prior,
                enabled = excluded.enabled,
                cost_tier = excluded.cost_tier,
                tariff_revision = excluded.tariff_revision,
                currency = excluded.currency,
                dedicated_role = excluded.dedicated_role,
                min_risk = excluded.min_risk,
                mandatory_capabilities_json = excluded.mandatory_capabilities_json,
                preference_rank = excluded.preference_rank
            """,
            (
                candidate.candidate_id,
                candidate.pool_id,
                candidate.entitlement_id,
                ident.provider,
                ident.model_family,
                ident.requested_alias,
                ident.resolved_release,
                ident.harness,
                ident.cli_version,
                ident.effort,
                ident.role,
                json.dumps(list(ident.tools)),
                ident.permission_profile,
                json.dumps(dict(sorted(ident.skill_revisions.items()))),
                ident.prompt_revision,
                candidate.lifecycle,
                candidate.segment_prior,
                1 if candidate.enabled else 0,
                candidate.cost_tier,
                candidate.tariff_revision,
                candidate.currency,
                1 if candidate.dedicated_role else 0,
                candidate.min_risk,
                json.dumps(list(candidate.mandatory_capabilities)),
                candidate.preference_rank,
                sort_order,
            ),
        )

    def _upsert_capability(self, conn: sqlite3.Connection, cap: CapabilityProof, sort_order: int) -> None:
        conn.execute(
            """
            INSERT INTO capabilities(
                proof_id, candidate_id, capability, mode, outcome, fixture_id, scope,
                verified_at, expires_at, harness, cli_version, model_family,
                resolved_release, effort, permission_profile, skill_revisions_json,
                prompt_revision, invalidated, invalidation_reason, sort_order
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(proof_id) DO UPDATE SET
                candidate_id = excluded.candidate_id,
                capability = excluded.capability,
                mode = excluded.mode,
                outcome = excluded.outcome,
                fixture_id = excluded.fixture_id,
                scope = excluded.scope,
                verified_at = excluded.verified_at,
                expires_at = excluded.expires_at,
                harness = excluded.harness,
                cli_version = excluded.cli_version,
                model_family = excluded.model_family,
                resolved_release = excluded.resolved_release,
                effort = excluded.effort,
                permission_profile = excluded.permission_profile,
                skill_revisions_json = excluded.skill_revisions_json,
                prompt_revision = excluded.prompt_revision,
                invalidated = excluded.invalidated,
                invalidation_reason = excluded.invalidation_reason
            """,
            (
                cap.proof_id,
                cap.candidate_id,
                cap.capability,
                cap.mode,
                cap.outcome,
                cap.fixture_id,
                cap.scope,
                cap.verified_at,
                cap.expires_at,
                cap.harness,
                cap.cli_version,
                cap.model_family,
                cap.resolved_release,
                cap.effort,
                cap.permission_profile,
                json.dumps(dict(sorted(cap.skill_revisions.items()))),
                cap.prompt_revision,
                1 if cap.invalidated else 0,
                cap.invalidation_reason,
                sort_order,
            ),
        )

    def _upsert_project_limit(self, conn: sqlite3.Connection, limit: ProjectLimit) -> None:
        conn.execute(
            """
            INSERT INTO project_limits(
                project_id, max_cash_micros, currency, pool_caps_json,
                allowed_providers_json, allowed_models_json,
                allow_paid_fallback, allow_auto_topup
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                max_cash_micros = excluded.max_cash_micros,
                currency = excluded.currency,
                pool_caps_json = excluded.pool_caps_json,
                allowed_providers_json = excluded.allowed_providers_json,
                allowed_models_json = excluded.allowed_models_json,
                allow_paid_fallback = excluded.allow_paid_fallback,
                allow_auto_topup = excluded.allow_auto_topup
            """,
            (
                limit.project_id,
                limit.max_cash_micros,
                limit.currency,
                json.dumps(dict(sorted(limit.pool_caps.items()))),
                json.dumps(list(limit.allowed_providers)),
                json.dumps(list(limit.allowed_models)),
                1 if limit.allow_paid_fallback else 0,
                1 if limit.allow_auto_topup else 0,
            ),
        )

    def _upsert_protected_share(self, conn: sqlite3.Connection, share: ProtectedShare, sort_order: int) -> None:
        conn.execute(
            """
            INSERT INTO protected_shares(
                share_id, pool_id, purpose, project_id, run_id, amount,
                unit, convertible_once, converted_hold_id, expires_at, sort_order
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(share_id) DO UPDATE SET
                pool_id = excluded.pool_id,
                purpose = excluded.purpose,
                project_id = excluded.project_id,
                run_id = excluded.run_id,
                amount = excluded.amount,
                unit = excluded.unit,
                convertible_once = excluded.convertible_once,
                converted_hold_id = excluded.converted_hold_id,
                expires_at = excluded.expires_at
            """,
            (
                share.share_id,
                share.pool_id,
                share.purpose,
                share.project_id,
                share.run_id,
                share.amount,
                share.unit,
                1 if share.convertible_once else 0,
                share.converted_hold_id,
                share.expires_at,
                sort_order,
            ),
        )

    def _insert_hold(self, conn: sqlite3.Connection, hold: HoldRecord) -> None:
        conn.execute(
            """
            INSERT INTO holds(
                hold_id, idempotency_key, payload_hash, project_id, run_id,
                work_unit_id, role, attempt, pool_id, candidate_id, priority,
                queued_at, policy_revision, snapshot_revision, estimated_windows_json,
                max_incremental_fee_micros, currency, parent_hold_id, parent_share_id,
                state, created_at, lease_expires_at, started_at, settled_at, receipt_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                hold.hold_id,
                hold.idempotency_key,
                hold.payload_hash,
                hold.project_id,
                hold.run_id,
                hold.work_unit_id,
                hold.role,
                hold.attempt,
                hold.pool_id,
                hold.candidate_id,
                hold.priority,
                hold.queued_at,
                hold.policy_revision,
                hold.snapshot_revision,
                json.dumps(dict(sorted(hold.estimated_windows.items()))),
                hold.max_incremental_fee_micros,
                hold.currency,
                hold.parent_hold_id,
                hold.parent_share_id,
                hold.state,
                hold.created_at,
                hold.lease_expires_at,
                hold.started_at,
                hold.settled_at,
                hold.receipt_id,
            ),
        )

    def _row_to_pool(self, conn: sqlite3.Connection, row: sqlite3.Row) -> PoolState:
        return PoolState(
            pool_id=str(row["pool_id"]),
            entitlement_id=str(row["entitlement_id"]),
            provider=str(row["provider"]),
            account_id=str(row["account_id"]),
            kind=str(row["kind"]),
            windows=tuple(WindowReading.from_dict(item) for item in json.loads(str(row["windows_json"]))),
            concurrency_limit=int(row["concurrency_limit"]),
            active_concurrency=int(row["active_concurrency"]),
            safety_margin=float(row["safety_margin"]),
            unexplained_delta=float(row["unexplained_delta"]),
            authority=str(row["authority"]),
            offline_allocations=tuple(
                OfflineAllocation(
                    allocation_id=a["allocation_id"], pool_id=a["pool_id"], worker_id=a["worker_id"],
                    project_id=a["project_id"], amount=a["allocated_amount"], unit=a["unit"],
                    consumed=min(a["allocated_amount"], a["consumed_amount"]),
                    expires_at=a["expires_at"], exclusive=bool(a["exclusive"]),
                )
                for a in conn.execute(
                    "SELECT * FROM offline_allocations WHERE pool_id=? AND status='active' ORDER BY rowid",
                    (row["pool_id"],),
                )
            ),
        )

    def _row_to_candidate(self, row: sqlite3.Row) -> CatalogCandidate:
        return CatalogCandidate(
            candidate_id=str(row["candidate_id"]),
            pool_id=str(row["pool_id"]),
            entitlement_id=str(row["entitlement_id"]),
            identity=ExecutionIdentity(
                provider=str(row["provider"]),
                model_family=str(row["model_family"]),
                requested_alias=str(row["requested_alias"]),
                resolved_release=str(row["resolved_release"]) if row["resolved_release"] is not None else None,
                harness=str(row["harness"]),
                cli_version=str(row["cli_version"]) if row["cli_version"] is not None else None,
                effort=str(row["effort"]),
                role=str(row["role"]),
                tools=tuple(json.loads(str(row["tools_json"]))),
                permission_profile=str(row["permission_profile"]),
                skill_revisions=dict(json.loads(str(row["skill_revisions_json"]))),
                prompt_revision=str(row["prompt_revision"]) if row["prompt_revision"] is not None else None,
            ),
            lifecycle=str(row["lifecycle"]),
            segment_prior=str(row["segment_prior"]) if row["segment_prior"] is not None else None,
            enabled=bool(row["enabled"]),
            cost_tier=str(row["cost_tier"]),
            tariff_revision=str(row["tariff_revision"]) if row["tariff_revision"] is not None else None,
            currency=str(row["currency"]) if row["currency"] is not None else None,
            dedicated_role=bool(row["dedicated_role"]),
            min_risk=str(row["min_risk"]) if row["min_risk"] is not None else None,
            mandatory_capabilities=tuple(json.loads(str(row["mandatory_capabilities_json"]))),
            preference_rank=int(row["preference_rank"]) if row["preference_rank"] is not None else None,
        )

    def _row_to_capability(self, row: sqlite3.Row) -> CapabilityProof:
        return CapabilityProof(
            proof_id=str(row["proof_id"]),
            candidate_id=str(row["candidate_id"]),
            capability=str(row["capability"]),
            mode=str(row["mode"]),
            outcome=str(row["outcome"]),
            fixture_id=str(row["fixture_id"]),
            scope=str(row["scope"]),
            verified_at=str(row["verified_at"]),
            expires_at=str(row["expires_at"]) if row["expires_at"] is not None else None,
            harness=str(row["harness"]),
            cli_version=str(row["cli_version"]) if row["cli_version"] is not None else None,
            model_family=str(row["model_family"]),
            resolved_release=str(row["resolved_release"]) if row["resolved_release"] is not None else None,
            effort=str(row["effort"]),
            permission_profile=str(row["permission_profile"]),
            skill_revisions=dict(json.loads(str(row["skill_revisions_json"]))),
            prompt_revision=str(row["prompt_revision"]) if row["prompt_revision"] is not None else None,
            invalidated=bool(row["invalidated"]),
            invalidation_reason=str(row["invalidation_reason"]) if row["invalidation_reason"] is not None else None,
        )

    def _row_to_project_limit(self, row: sqlite3.Row) -> ProjectLimit:
        return ProjectLimit(
            project_id=str(row["project_id"]),
            max_cash_micros=int(row["max_cash_micros"]) if row["max_cash_micros"] is not None else None,
            currency=str(row["currency"]),
            pool_caps={str(k): float(v) for k, v in json.loads(str(row["pool_caps_json"])).items()},
            allowed_providers=tuple(json.loads(str(row["allowed_providers_json"]))),
            allowed_models=tuple(json.loads(str(row["allowed_models_json"]))),
            allow_paid_fallback=bool(row["allow_paid_fallback"]),
            allow_auto_topup=bool(row["allow_auto_topup"]),
        )

    def _row_to_protected_share(self, row: sqlite3.Row) -> ProtectedShare:
        return ProtectedShare(
            share_id=str(row["share_id"]),
            pool_id=str(row["pool_id"]),
            purpose=str(row["purpose"]),
            project_id=str(row["project_id"]) if row["project_id"] is not None else None,
            run_id=str(row["run_id"]) if row["run_id"] is not None else None,
            amount=float(row["amount"]),
            unit=str(row["unit"]),
            convertible_once=bool(row["convertible_once"]),
            converted_hold_id=str(row["converted_hold_id"]) if row["converted_hold_id"] is not None else None,
            expires_at=str(row["expires_at"]) if row["expires_at"] is not None else None,
        )

    def _row_to_hold(self, row: sqlite3.Row) -> HoldRecord:
        return HoldRecord(
            hold_id=str(row["hold_id"]),
            idempotency_key=str(row["idempotency_key"]),
            payload_hash=str(row["payload_hash"]),
            project_id=str(row["project_id"]),
            run_id=str(row["run_id"]),
            work_unit_id=str(row["work_unit_id"]),
            role=str(row["role"]),
            attempt=int(row["attempt"]),
            pool_id=str(row["pool_id"]),
            candidate_id=str(row["candidate_id"]),
            priority=int(row["priority"]),
            queued_at=str(row["queued_at"]),
            policy_revision=str(row["policy_revision"]),
            snapshot_revision=int(row["snapshot_revision"]),
            estimated_windows={str(k): float(v) for k, v in json.loads(str(row["estimated_windows_json"])).items()},
            max_incremental_fee_micros=(
                int(row["max_incremental_fee_micros"]) if row["max_incremental_fee_micros"] is not None else None
            ),
            currency=str(row["currency"]) if row["currency"] is not None else None,
            parent_hold_id=str(row["parent_hold_id"]) if row["parent_hold_id"] is not None else None,
            parent_share_id=str(row["parent_share_id"]) if row["parent_share_id"] is not None else None,
            state=str(row["state"]),
            created_at=str(row["created_at"]),
            lease_expires_at=str(row["lease_expires_at"]),
            started_at=str(row["started_at"]) if row["started_at"] is not None else None,
            settled_at=str(row["settled_at"]) if row["settled_at"] is not None else None,
            receipt_id=str(row["receipt_id"]) if row["receipt_id"] is not None else None,
        )

    def get_candidate(self, candidate_id: str) -> CatalogCandidate | None:
        with self._transaction(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            return self._row_to_candidate(row) if row is not None else None

    def list_capability_proofs(
        self,
        *,
        candidate_id: str | None = None,
        capability: str | None = None,
    ) -> tuple[CapabilityProof, ...]:
        clauses: list[str] = []
        params: list[str] = []
        if candidate_id is not None:
            clauses.append("candidate_id = ?")
            params.append(candidate_id)
        if capability is not None:
            clauses.append("capability = ?")
            params.append(capability)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                f"SELECT * FROM capabilities {where_sql} ORDER BY sort_order, proof_id",
                params,
            ).fetchall()
            return tuple(self._row_to_capability(row) for row in rows)

    def record_capability_proof(
        self,
        proof: CapabilityProof,
        *,
        recorded_at: str,
        actor: str = "service",
    ) -> tuple[CapabilityProof, int]:
        assert_no_sensitive_payload(proof.to_dict())
        with self._transaction(write=True) as conn:
            cand = conn.execute(
                "SELECT candidate_id FROM candidates WHERE candidate_id = ?",
                (proof.candidate_id,),
            ).fetchone()
            if cand is None:
                raise ContractError(
                    f"CapabilityProof {proof.proof_id!r} references unknown candidate {proof.candidate_id!r}"
                )
            sort_order = self._next_sort_order(conn, "capabilities")
            self._upsert_capability(conn, proof, sort_order)
            meta = self._read_meta_map(conn)
            next_rev = int(meta.get("snapshot_revision", "0")) + 1
            self._set_meta(conn, "snapshot_revision", str(next_rev))
            self._record_audit_event(
                conn,
                event_type="capability_evidence_recorded",
                actor=actor,
                entity_type="capability_proof",
                entity_id=proof.proof_id,
                revision=next_rev,
                detail={
                    "candidate_id": proof.candidate_id,
                    "capability": proof.capability,
                    "mode": proof.mode,
                    "outcome": proof.outcome,
                    "fixture_id": proof.fixture_id,
                    "scope": proof.scope,
                },
                created_at=recorded_at,
            )
            return proof, next_rev

    def get_snapshot_revision(self) -> int:
        with self._transaction(write=False) as conn:
            meta = self._read_meta_map(conn)
            return int(meta.get("snapshot_revision", "0"))

    def list_candidate_versions(
        self,
        candidate_id: str | None = None,
    ) -> tuple[StoredCandidateVersion, ...]:
        clauses: list[str] = []
        params: list[str] = []
        if candidate_id is not None:
            clauses.append("candidate_id = ?")
            params.append(candidate_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                f"SELECT * FROM candidate_versions {where_sql} ORDER BY candidate_id, version_seq",
                params,
            ).fetchall()
            return tuple(self._row_to_candidate_version(row) for row in rows)

    def apply_candidate_version_transition(
        self,
        *,
        updated_candidate: CatalogCandidate,
        catalog_revision: int | None = None,
        baseline_version: StoredCandidateVersion | None = None,
        new_version: StoredCandidateVersion | None = None,
        activate_version_id: str | None = None,
        proof_updates: Sequence[tuple[str, bool, str | None]] = (),
        event_type: str,
        event_detail: Mapping[str, Any],
        recorded_at: str,
        actor: str = "operator",
    ) -> int:
        assert_no_sensitive_payload(updated_candidate.to_dict())
        assert_no_sensitive_payload(event_detail)
        with self._transaction(write=True) as conn:
            existing_row = conn.execute(
                "SELECT sort_order FROM candidates WHERE candidate_id = ?",
                (updated_candidate.candidate_id,),
            ).fetchone()
            if existing_row is None:
                raise ContractError(f"Unknown candidate {updated_candidate.candidate_id!r}")
            sort_order = int(existing_row["sort_order"])

            if baseline_version is not None:
                exists = conn.execute(
                    "SELECT 1 FROM candidate_versions WHERE version_id = ?",
                    (baseline_version.version_id,),
                ).fetchone()
                if exists is None:
                    self._insert_candidate_version(conn, baseline_version)

            conn.execute(
                """
                UPDATE candidate_versions
                SET is_current = 0,
                    superseded_at = COALESCE(superseded_at, ?)
                WHERE candidate_id = ? AND is_current = 1
                """,
                (recorded_at, updated_candidate.candidate_id),
            )

            if new_version is not None:
                self._insert_candidate_version(conn, new_version)
            elif activate_version_id is not None:
                conn.execute(
                    """
                    UPDATE candidate_versions
                    SET is_current = 1,
                        superseded_at = NULL
                    WHERE candidate_id = ? AND version_id = ?
                    """,
                    (updated_candidate.candidate_id, activate_version_id),
                )

            self._upsert_candidate(conn, updated_candidate, sort_order)

            for proof_id, invalidated, reason in proof_updates:
                conn.execute(
                    """
                    UPDATE capabilities
                    SET invalidated = ?, invalidation_reason = ?
                    WHERE proof_id = ?
                    """,
                    (1 if invalidated else 0, reason, proof_id),
                )

            meta = self._read_meta_map(conn)
            next_rev = int(meta.get("snapshot_revision", "0"))
            if catalog_revision is None:
                next_rev += 1
                self._set_meta(conn, "snapshot_revision", str(next_rev))
            elif catalog_revision != next_rev:
                raise ContractError("Stale catalog revision")
            self._record_audit_event(
                conn,
                event_type=event_type,
                actor=actor,
                entity_type="candidate",
                entity_id=updated_candidate.candidate_id,
                revision=next_rev,
                detail=event_detail,
                created_at=recorded_at,
            )
            return next_rev

    def _insert_candidate_version(
        self,
        conn: sqlite3.Connection,
        version: StoredCandidateVersion,
    ) -> None:
        conn.execute(
            """
            INSERT INTO candidate_versions(
                version_id, candidate_id, cohort_id, version_seq, identity_json,
                lifecycle, enabled, eligible_for_revert, source, observed_at,
                is_current, superseded_at, changed_dimensions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version.version_id,
                version.candidate_id,
                version.cohort_id,
                version.version_seq,
                json.dumps(version.identity.to_dict(), sort_keys=True, separators=(",", ":")),
                version.lifecycle,
                1 if version.enabled else 0,
                1 if version.eligible_for_revert else 0,
                version.source,
                version.observed_at,
                1 if version.is_current else 0,
                version.superseded_at,
                json.dumps(list(version.changed_dimensions), separators=(",", ":")),
            ),
        )

    def _row_to_candidate_version(self, row: sqlite3.Row) -> StoredCandidateVersion:
        return StoredCandidateVersion(
            version_id=str(row["version_id"]),
            candidate_id=str(row["candidate_id"]),
            cohort_id=str(row["cohort_id"]),
            version_seq=int(row["version_seq"]),
            identity=ExecutionIdentity.from_dict(json.loads(str(row["identity_json"]))),
            lifecycle=str(row["lifecycle"]),
            enabled=bool(row["enabled"]),
            eligible_for_revert=bool(row["eligible_for_revert"]),
            source=str(row["source"]),
            observed_at=str(row["observed_at"]),
            is_current=bool(row["is_current"]),
            superseded_at=str(row["superseded_at"]) if row["superseded_at"] is not None else None,
            changed_dimensions=tuple(json.loads(str(row["changed_dimensions_json"]))),
        )

    def set_candidate_version_eligibility(
        self,
        candidate_id: str,
        version_id: str,
        *,
        eligible_for_revert: bool,
        reason: str | None = None,
        recorded_at: str,
        actor: str = "operator",
    ) -> StoredCandidateVersion:
        with self._transaction(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM candidate_versions WHERE candidate_id = ? AND version_id = ?",
                (candidate_id, version_id),
            ).fetchone()
            if row is None:
                raise ContractError(f"Unknown version {version_id!r} for candidate {candidate_id!r}")
            conn.execute(
                """
                UPDATE candidate_versions
                SET eligible_for_revert = ?
                WHERE candidate_id = ? AND version_id = ?
                """,
                (1 if eligible_for_revert else 0, candidate_id, version_id),
            )
            meta = self._read_meta_map(conn)
            revision = int(meta.get("snapshot_revision", "0"))
            self._record_audit_event(
                conn,
                event_type="candidate_version_eligibility_updated",
                actor=actor,
                entity_type="candidate_version",
                entity_id=version_id,
                revision=revision,
                detail={
                    "candidate_id": candidate_id,
                    "eligible_for_revert": eligible_for_revert,
                    "reason": reason,
                },
                created_at=recorded_at,
            )
            updated = conn.execute(
                "SELECT * FROM candidate_versions WHERE candidate_id = ? AND version_id = ?",
                (candidate_id, version_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_candidate_version(updated)
