from __future__ import annotations

import datetime
import hmac
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    CONTRACT_VERSION,
    CapabilityProof,
    CatalogCandidate,
    ContractError,
    HoldRecord,
    OfflineAllocation,
    PoolState,
    ProjectLimit,
    ProtectedShare,
    ReserveRequest,
    ReserveResponse,
    SnapshotV1,
    TaskDescriptionV1,
    UsageReceipt,
    WindowReading,
    assert_no_sensitive_payload,
    assert_write_schema_version,
)
from ai_routing.ledger.capabilities import (
    _UNSET,
    CapabilityEvaluation,
    CapabilityRegistry,
    CandidateVersion,
    ReleaseChangeResult,
    RevertVersionResult,
    VersionStatistics,
    _UnsetType,
    mismatched_dependent_dimensions,
)
from ai_routing.ledger.cutover import (
    AuthorityStatus,
    CutoverAndOfflineEngine,
    CutoverResult,
    MirroredObligation,
    MirrorObligationsResult,
    OfflineConsumptionReceipt,
    OfflineReplayResult,
)
from ai_routing.ledger.errors import IdempotencyConflictError, UnauthorizedError
from ai_routing.ledger.holds import ReservationEngine
from ai_routing.ledger.litellm import (
    GatewayReconciliationEngine,
    GatewayReconciliationResult,
    LiteLLMGatewayEvent,
)
from ai_routing.ledger.readings import (
    OutsideDeltaRecord,
    PoolCapacityEvaluation,
    ReadingIngestionResult,
    SubscriptionReadingsEngine,
    evaluate_window_reading,
)
from ai_routing.ledger.recovery import (
    HoldLifecycleEngine,
    HoldLookupResult,
    ReconciliationResult,
    SettlementResult,
    SweepResult,
    UsageAdjustment,
    has_expired_holds,
)
from ai_routing.ledger.store import LedgerStore
from ai_routing.ledger.usage_view import (
    CrossProjectUsageView,
    PrivateExportPayload,
    UsageFilter,
    UsageViewEngine,
)

if TYPE_CHECKING:
    from ai_routing.router.benchmarks import BenchmarkRecord
    from ai_routing.router.explain import OverrideStore
    from ai_routing.router.shadow import ShadowRouter
    from ai_routing.router.ranking import DeliveryOutcomeRanker

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "v1_snapshot.example.json"


class _ToDictItem(Protocol):
    def to_dict(self) -> dict[str, Any]: ...


class ResourceLedgerService:
    def __init__(
        self,
        store: LedgerStore,
        *,
        clock: Clock | None = None,
        auth_token: str | None = None,
        default_validity_seconds: int = 900,
        default_retention_days: int = 90,
        override_store: OverrideStore | None = None,
    ) -> None:
        if auth_token is not None and not auth_token.strip():
            raise ValueError("auth_token must not be empty when provided")
        if default_validity_seconds <= 0:
            raise ValueError("default_validity_seconds must be positive")
        self._store = store
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._auth_token = auth_token
        self._default_validity_seconds = default_validity_seconds
        self._capabilities = CapabilityRegistry(store, clock=self._clock)
        self._holds = ReservationEngine(store, clock=self._clock)
        self._recovery = HoldLifecycleEngine(store, clock=self._clock)
        self._readings = SubscriptionReadingsEngine(
            store,
            clock=self._clock,
            default_validity_seconds=default_validity_seconds,
        )
        self._cutover = CutoverAndOfflineEngine(store, clock=self._clock)
        self._gateway = GatewayReconciliationEngine(store, self._recovery, clock=self._clock)
        self._usage_view = UsageViewEngine(
            store,
            self._readings,
            clock=self._clock,
            default_retention_days=default_retention_days,
        )
        self._override_store = override_store

    def bind_routing_store(self, component: OverrideStore | ShadowRouter) -> None:
        component.bind_ledger(self._store)

    @property
    def override_store(self) -> OverrideStore:
        if self._override_store is None:
            from ai_routing.router.explain import OverrideStore

            self._override_store = OverrideStore(clock=self._clock)
        self.bind_routing_store(self._override_store)
        return self._override_store

    @property
    def capabilities(self) -> CapabilityRegistry:
        return self._capabilities

    @property
    def recovery(self) -> HoldLifecycleEngine:
        return self._recovery

    @property
    def readings(self) -> SubscriptionReadingsEngine:
        return self._readings

    @property
    def cutover(self) -> CutoverAndOfflineEngine:
        return self._cutover

    @property
    def gateway(self) -> GatewayReconciliationEngine:
        return self._gateway

    @property
    def usage_view(self) -> UsageViewEngine:
        return self._usage_view

    @property
    def auth_token(self) -> str | None:
        return self._auth_token

    def __enter__(self) -> ResourceLedgerService:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._store.close()

    def verify_token(self, token: str | None) -> None:
        if self._auth_token is None:
            return
        if token is None or not hmac.compare_digest(token, self._auth_token):
            raise UnauthorizedError("Invalid or missing bearer token")

    def get_snapshot(self, *, auth_token: str | None = None) -> SnapshotV1:
        self.verify_token(auth_token)
        now = self._clock.now()
        with self._store.transaction(write=False) as conn:
            needs_sweep = has_expired_holds(conn, now=now)
        if needs_sweep:
            self._recovery.sweep_expired_holds()
        return self._snapshot_at(now)

    def get_dashboard_data(self, *, auth_token: str | None = None) -> dict[str, Any]:
        from ai_routing.ledger.dashboard import render_dashboard

        self.verify_token(auth_token)
        self._sweep_if_needed()
        with self._store.atomic_read() as conn:
            snapshot = self._snapshot_at(self._clock.now())
            view = self._usage_view.build_usage_view(snapshot=snapshot)
            return render_dashboard(self, auth_token, conn, snapshot, view.to_dict())

    def _snapshot_at(self, now: datetime.datetime) -> SnapshotV1:
        state = self._store.get_catalog_state()
        generated_at = format_utc(now)
        valid_until = format_utc(now + datetime.timedelta(seconds=self._default_validity_seconds))
        pools = tuple(self._with_evaluated_freshness(pool, now) for pool in state.pools)
        return SnapshotV1(
            schema_version=CONTRACT_VERSION,
            revision=state.revision,
            policy_revision=state.policy_revision,
            generated_at=generated_at,
            valid_until=valid_until,
            candidates=state.candidates,
            capabilities=state.capabilities,
            pools=pools,
            project_limits=state.project_limits,
            active_holds=state.active_holds,
            protected_shares=state.protected_shares,
        )

    def seed_snapshot(
        self,
        snapshot: SnapshotV1 | Mapping[str, Any],
        *,
        auth_token: str | None = None,
    ) -> SnapshotV1:
        self.verify_token(auth_token)
        if isinstance(snapshot, SnapshotV1):
            raw_payload: Mapping[str, Any] = snapshot.to_dict()
            assert_write_schema_version(raw_payload)
            assert_no_sensitive_payload(raw_payload)
            parsed = snapshot
        else:
            raw_payload = snapshot
            assert_write_schema_version(raw_payload)
            assert_no_sensitive_payload(raw_payload)
            parsed = SnapshotV1.from_dict(raw_payload)

        normalized_pools = tuple(self._normalize_pool_utc(pool) for pool in parsed.pools)
        self._validate_catalog_references(
            pools=normalized_pools,
            candidates=parsed.candidates,
            capabilities=parsed.capabilities,
            protected_shares=parsed.protected_shares,
        )

        self._store.replace_catalog_state(
            requested_revision=parsed.revision,
            policy_revision=parsed.policy_revision,
            pools=normalized_pools,
            candidates=parsed.candidates,
            capabilities=parsed.capabilities,
            project_limits=parsed.project_limits,
            protected_shares=parsed.protected_shares,
            active_holds=parsed.active_holds,
            recorded_at=self._clock.now_iso(),
        )
        return self.get_snapshot(auth_token=auth_token)

    def load_fixture(
        self,
        path: str | Path | None = None,
        *,
        auth_token: str | None = None,
    ) -> SnapshotV1:
        self.verify_token(auth_token)
        fixture_path = Path(path) if path is not None else DEFAULT_FIXTURE_PATH
        raw = json.loads(fixture_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ContractError("Snapshot fixture must be a JSON object")
        return self.seed_snapshot(raw, auth_token=auth_token)

    def export_sample_snapshot(
        self,
        output_path: str | Path | None = None,
        *,
        auth_token: str | None = None,
    ) -> dict[str, Any]:
        snapshot = self.get_snapshot(auth_token=auth_token)
        payload = snapshot.to_dict()
        assert_no_sensitive_payload(payload)
        if output_path is not None:
            Path(output_path).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return payload

    def record_client_activity(self, project_id: str, endpoint: str, *, auth_token: str | None = None) -> None:
        self.verify_token(auth_token)
        self._store.touch_client_activity(project_id, endpoint, self._clock.now_iso())

    def list_client_activity(self, project_id: str, *, auth_token: str | None = None) -> tuple[dict[str, Any], ...]:
        self.verify_token(auth_token)
        return self._store.list_client_activity(project_id)

    def update_catalog(
        self,
        *,
        pools: Sequence[PoolState | Mapping[str, Any]] = (),
        candidates: Sequence[CatalogCandidate | Mapping[str, Any]] = (),
        capabilities: Sequence[CapabilityProof | Mapping[str, Any]] = (),
        project_limits: Mapping[str, ProjectLimit | Mapping[str, Any]] | None = None,
        protected_shares: Sequence[ProtectedShare | Mapping[str, Any]] = (),
        policy_revision: str | None = None,
        auth_token: str | None = None,
    ) -> SnapshotV1:
        self.verify_token(auth_token)
        with self._store.atomic_write():
            if policy_revision is not None and (not isinstance(policy_revision, str) or not policy_revision.strip()):
                raise ContractError("Expected non-empty policy_revision")
            parsed_pools = tuple(
                self._normalize_pool_utc(self._parse_item(item, PoolState.from_dict)) for item in pools
            )
            parsed_candidates = tuple(
                self._parse_item(item, CatalogCandidate.from_dict) for item in candidates
            )
            parsed_caps = tuple(
                self._parse_item(item, CapabilityProof.from_dict) for item in capabilities
            )
            parsed_limits = (
                {k: self._parse_item(v, ProjectLimit.from_dict) for k, v in project_limits.items()}
                if project_limits is not None
                else None
            )
            parsed_shares = tuple(
                self._parse_item(item, ProtectedShare.from_dict) for item in protected_shares
            )

            current = self._store.get_catalog_state()
            merged_pools = {p.pool_id: p for p in current.pools}
            for p in parsed_pools:
                merged_pools[p.pool_id] = p
            previous = {c.candidate_id: c for c in current.candidates}
            merged_candidates = previous.copy()
            if len({c.candidate_id for c in parsed_candidates}) != len(parsed_candidates):
                raise ContractError("Duplicate candidate_id in catalog update")
            for c in parsed_candidates:
                merged_candidates[c.candidate_id] = c
            self._validate_catalog_references(
                pools=tuple(merged_pools.values()),
                candidates=tuple(merged_candidates.values()),
                capabilities=parsed_caps,
                protected_shares=parsed_shares,
            )

            checked_caps = []
            for proof in parsed_caps:
                identity = merged_candidates[proof.candidate_id].identity
                mismatches = mismatched_dependent_dimensions(proof, identity)
                if mismatches and not proof.invalidated:
                    proof = replace(
                        proof, invalidated=True,
                        invalidation_reason=f"dimension_changed:{','.join(sorted(mismatches))}",
                    )
                checked_caps.append(proof)
            revision = self._store.upsert_catalog_entries(
                pools=parsed_pools,
                candidates=parsed_candidates,
                capabilities=checked_caps,
                project_limits=parsed_limits,
                protected_shares=parsed_shares,
                policy_revision=policy_revision,
                recorded_at=self._clock.now_iso(),
            )
            for updated in parsed_candidates:
                prior = previous.get(updated.candidate_id)
                if prior is not None and (
                    prior.identity != updated.identity
                    or prior.lifecycle != updated.lifecycle
                    or prior.enabled != updated.enabled
                ):
                    self._capabilities.apply_catalog_change(prior, updated, revision)
            return self.get_snapshot(auth_token=auth_token)

    def record_receipt(
        self,
        receipt: UsageReceipt | Mapping[str, Any],
        *,
        auth_token: str | None = None,
    ) -> UsageReceipt:
        self.verify_token(auth_token)
        raw_payload = receipt.to_dict() if isinstance(receipt, UsageReceipt) else receipt
        return self._store.record_receipt(raw_payload, recorded_at=self._clock.now_iso())

    def record_gateway_event(
        self,
        event: LiteLLMGatewayEvent | Mapping[str, Any],
        *,
        actor: str = "litellm-gateway",
        auth_token: str | None = None,
    ) -> GatewayReconciliationResult:
        self.verify_token(auth_token)
        return self._gateway.record_gateway_event(event, actor=actor)

    def list_receipts(
        self,
        *,
        project_id: str | None = None,
        pool_id: str | None = None,
        run_id: str | None = None,
        auth_token: str | None = None,
    ) -> tuple[UsageReceipt, ...]:
        self.verify_token(auth_token)
        return self._store.list_receipts(project_id=project_id, pool_id=pool_id, run_id=run_id)

    def import_route_benchmarks(
        self, records: Sequence[BenchmarkRecord | Mapping[str, Any]], *, auth_token: str | None = None,
    ) -> int:
        from ai_routing.router.benchmarks import BenchmarkRecord

        self.verify_token(auth_token)
        payloads: dict[str, dict[str, Any]] = {}
        for item in records:
            record = item if isinstance(item, BenchmarkRecord) else BenchmarkRecord.from_dict(item)
            payload = record.to_dict()
            assert_no_sensitive_payload(payload)
            try:
                parse_utc(record.observed_date)
            except ValueError as exc:
                raise ContractError("Benchmark observed_date must be an ISO date or timestamp") from exc
            if record.record_id in payloads and payload != payloads[record.record_id]:
                raise IdempotencyConflictError(f"Conflicting benchmark record_id {record.record_id!r}")
            payloads[record.record_id] = payload
        return self._store.import_route_benchmarks(payloads, recorded_at=self._clock.now_iso())

    def route_ranker(
        self, task: TaskDescriptionV1, snapshot: SnapshotV1, *, auth_token: str | None = None,
    ) -> DeliveryOutcomeRanker | None:
        from ai_routing.router.benchmarks import BenchmarkRecord
        from ai_routing.router.ranking import DeliveryOutcomeRanker

        self.verify_token(auth_token)
        receipts, benchmarks = self._store.get_route_evidence(
            project_id=task.project_id, generated_at=snapshot.generated_at,
        )
        if not receipts and not benchmarks:
            return None
        return DeliveryOutcomeRanker.from_ledger_evidence(
            task, snapshot, receipts, tuple(BenchmarkRecord.from_dict(record) for record in benchmarks),
        )

    def record_capability_evidence(
        self,
        proof: CapabilityProof | Mapping[str, Any],
        *,
        actor: str = "service",
        auth_token: str | None = None,
    ) -> CapabilityProof:
        self.verify_token(auth_token)
        return self._capabilities.record_evidence(proof, actor=actor)

    def discover_release_change(
        self,
        candidate_id: str,
        *,
        requested_alias: str | None = None,
        resolved_release: str | None | _UnsetType = _UNSET,
        cli_version: str | None | _UnsetType = _UNSET,
        effort: str | None = None,
        permission_profile: str | None = None,
        skill_revisions: Mapping[str, str] | None = None,
        prompt_revision: str | None | _UnsetType = _UNSET,
        tools: Sequence[str] | None = None,
        lifecycle: str | None = None,
        source: str = "catalog_discovery",
        actor: str = "operator",
        auth_token: str | None = None,
    ) -> ReleaseChangeResult:
        self.verify_token(auth_token)
        return self._capabilities.discover_release_change(
            candidate_id,
            requested_alias=requested_alias,
            resolved_release=resolved_release,
            cli_version=cli_version,
            effort=effort,
            permission_profile=permission_profile,
            skill_revisions=skill_revisions,
            prompt_revision=prompt_revision,
            tools=tools,
            lifecycle=lifecycle,
            source=source,
            actor=actor,
        )

    def discover_release_change_payload(
        self,
        payload: Mapping[str, Any],
        *,
        auth_token: str | None = None,
    ) -> ReleaseChangeResult:
        self.verify_token(auth_token)
        assert_write_schema_version(payload)
        return self._capabilities.discover_release_change_from_mapping(payload)

    def revert_candidate_version(
        self,
        candidate_id: str,
        *,
        target_version_id: str | None = None,
        target_resolved_release: str | None = None,
        target_cohort_id: str | None = None,
        actor: str = "operator",
        auth_token: str | None = None,
    ) -> RevertVersionResult:
        self.verify_token(auth_token)
        return self._capabilities.revert_candidate_version(
            candidate_id,
            target_version_id=target_version_id,
            target_resolved_release=target_resolved_release,
            target_cohort_id=target_cohort_id,
            actor=actor,
        )

    def revert_candidate_version_payload(
        self,
        payload: Mapping[str, Any],
        *,
        auth_token: str | None = None,
    ) -> RevertVersionResult:
        self.verify_token(auth_token)
        assert_write_schema_version(payload)
        return self._capabilities.revert_candidate_version_from_mapping(payload)

    def evaluate_capability(
        self,
        candidate_id: str,
        capability: str,
        *,
        now: datetime.datetime | str | None = None,
        required_mode: str | None = None,
        auth_token: str | None = None,
    ) -> CapabilityEvaluation:
        self.verify_token(auth_token)
        return self._capabilities.evaluate_capability(
            candidate_id,
            capability,
            now=now,
            required_mode=required_mode,
        )

    def list_candidate_versions(
        self,
        candidate_id: str,
        *,
        auth_token: str | None = None,
    ) -> tuple[CandidateVersion, ...]:
        self.verify_token(auth_token)
        return self._capabilities.list_candidate_versions(candidate_id)

    def get_version_statistics(
        self,
        candidate_id: str,
        *,
        version_id: str | None = None,
        auth_token: str | None = None,
    ) -> tuple[VersionStatistics, ...]:
        self.verify_token(auth_token)
        return self._capabilities.get_version_statistics(candidate_id, version_id=version_id)

    def reserve(
        self,
        request: ReserveRequest | Mapping[str, Any],
        *,
        allow_stale: bool = False,
        auth_token: str | None = None,
    ) -> ReserveResponse:
        self.verify_token(auth_token)
        return self._holds.reserve(request, allow_stale=allow_stale)

    def register_protected_share(
        self,
        share: ProtectedShare | Mapping[str, Any],
        *,
        auth_token: str | None = None,
    ) -> ProtectedShare:
        self.verify_token(auth_token)
        return self._holds.register_protected_share(share)

    def start_hold(
        self,
        hold_id: str,
        *,
        idempotency_key: str | None = None,
        actor: str = "service",
        auth_token: str | None = None,
    ) -> HoldRecord:
        self.verify_token(auth_token)
        return self._recovery.start_hold(hold_id, idempotency_key=idempotency_key, actor=actor)

    def renew_hold(
        self,
        hold_id: str,
        *,
        extend_seconds: int,
        idempotency_key: str,
        actor: str = "service",
        auth_token: str | None = None,
    ) -> HoldRecord:
        self.verify_token(auth_token)
        return self._recovery.renew_hold(hold_id, extend_seconds=extend_seconds, idempotency_key=idempotency_key, actor=actor)

    def lookup_hold_by_key(
        self,
        idempotency_key: str,
        *,
        auth_token: str | None = None,
    ) -> HoldLookupResult:
        self.verify_token(auth_token)
        return self._recovery.lookup_hold_by_key(idempotency_key)

    def sweep_expired_holds(
        self,
        *,
        actor: str = "system",
        auth_token: str | None = None,
    ) -> SweepResult:
        self.verify_token(auth_token)
        return self._recovery.sweep_expired_holds(actor=actor)

    def release_hold(
        self,
        hold_id: str,
        *,
        reason: str,
        actor: str = "service",
        auth_token: str | None = None,
    ) -> HoldRecord:
        self.verify_token(auth_token)
        return self._recovery.release_hold(hold_id, reason=reason, actor=actor)

    def settle_hold(
        self,
        hold_id: str,
        receipt: UsageReceipt | Mapping[str, Any],
        *,
        actual_windows: Mapping[str, float] | None = None,
        actor: str = "service",
        auth_token: str | None = None,
    ) -> SettlementResult:
        self.verify_token(auth_token)
        return self._recovery.settle_hold(
            hold_id,
            receipt,
            actual_windows=actual_windows,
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
        auth_token: str | None = None,
    ) -> ReconciliationResult:
        self.verify_token(auth_token)
        return self._recovery.reconcile_hold(
            hold_id,
            late_receipt=late_receipt,
            confirmed_unused=confirmed_unused,
            reason=reason,
            actual_windows=actual_windows,
            actor=actor,
        )

    def list_adjustments(
        self,
        *,
        hold_id: str | None = None,
        project_id: str | None = None,
        pool_id: str | None = None,
        auth_token: str | None = None,
    ) -> tuple[UsageAdjustment, ...]:
        self.verify_token(auth_token)
        return self._recovery.list_adjustments(
            hold_id=hold_id,
            project_id=project_id,
            pool_id=pool_id,
        )

    def ingest_reading(
        self,
        *,
        source_kind: str,
        payload: Any,
        pool_id: str | None = None,
        observed_at: datetime.datetime | str | None = None,
        source: str | None = None,
        validity_seconds: int | None = None,
        confidence: str = "high",
        actor: str = "cli-adapter",
        auth_token: str | None = None,
    ) -> ReadingIngestionResult:
        self.verify_token(auth_token)
        return self._readings.ingest_reading(
            source_kind=source_kind,
            payload=payload,
            pool_id=pool_id,
            observed_at=observed_at,
            source=source,
            validity_seconds=validity_seconds,
            confidence=confidence,
            actor=actor,
        )

    def evaluate_pool_capacity(
        self,
        pool_id: str,
        *,
        refresh_permitted: bool = False,
        bounded_allowance: float | None = None,
        role: str = "background",
        now: datetime.datetime | str | None = None,
        auth_token: str | None = None,
    ) -> PoolCapacityEvaluation:
        self.verify_token(auth_token)
        return self._readings.evaluate_pool_capacity(
            pool_id,
            refresh_permitted=refresh_permitted,
            bounded_allowance=bounded_allowance,
            role=role,
            now=now,
        )

    def list_outside_deltas(
        self,
        *,
        pool_id: str | None = None,
        auth_token: str | None = None,
    ) -> tuple[OutsideDeltaRecord, ...]:
        self.verify_token(auth_token)
        return self._readings.list_outside_deltas(pool_id=pool_id)

    def mirror_open_obligations(
        self,
        pool_id: str,
        obligations: Sequence[MirroredObligation | Mapping[str, Any]],
        *,
        actor: str = "service",
        auth_token: str | None = None,
    ) -> MirrorObligationsResult:
        self.verify_token(auth_token)
        return self._cutover.mirror_open_obligations(pool_id, obligations, actor=actor)

    def reconcile_mirrored_obligation(
        self,
        pool_id: str,
        obligation_id: str,
        *,
        receipt: UsageReceipt | Mapping[str, Any] | None = None,
        confirmed_unused: bool = False,
        reason: str = "",
        actor: str = "service",
        auth_token: str | None = None,
    ) -> MirroredObligation:
        self.verify_token(auth_token)
        return self._cutover.reconcile_mirrored_obligation(
            pool_id,
            obligation_id,
            receipt=receipt,
            confirmed_unused=confirmed_unused,
            reason=reason,
            actor=actor,
        )

    def cutover_pool(
        self,
        pool_id: str,
        target_authority: str,
        *,
        allow_budget_increase: bool = False,
        actor: str = "service",
        auth_token: str | None = None,
    ) -> CutoverResult:
        self.verify_token(auth_token)
        return self._cutover.cutover_pool(
            pool_id,
            target_authority,
            allow_budget_increase=allow_budget_increase,
            actor=actor,
        )

    def get_authority_status(
        self,
        pool_id: str,
        *,
        auth_token: str | None = None,
    ) -> AuthorityStatus:
        self.verify_token(auth_token)
        return self._cutover.get_authority_status(pool_id)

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
        auth_token: str | None = None,
    ) -> OfflineAllocation:
        self.verify_token(auth_token)
        return self._cutover.allocate_offline(
            pool_id,
            worker_id,
            project_id,
            amount,
            unit,
            ttl_seconds,
            idempotency_key=idempotency_key,
            currency=currency,
            actor=actor,
        )

    def replay_offline_receipts(
        self,
        allocation_id: str,
        receipts: Sequence[OfflineConsumptionReceipt | UsageReceipt | Mapping[str, Any]],
        *,
        release_unused: bool = True,
        actor: str = "worker",
        auth_token: str | None = None,
    ) -> OfflineReplayResult:
        self.verify_token(auth_token)
        return self._cutover.replay_offline_receipts(
            allocation_id,
            receipts,
            release_unused=release_unused,
            actor=actor,
        )

    def _sweep_if_needed(self) -> None:
        now = self._clock.now()
        with self._store.transaction(write=False) as conn:
            needs_sweep = has_expired_holds(conn, now=now)
        if needs_sweep:
            self._recovery.sweep_expired_holds()

    def get_usage_view(
        self,
        filters: UsageFilter | Mapping[str, Any] | None = None,
        *,
        extra_receipts: Sequence[UsageReceipt] = (),
        scoring_basis_by_receipt: Mapping[str, str] | None = None,
        auth_token: str | None = None,
    ) -> CrossProjectUsageView:
        self.verify_token(auth_token)
        self._sweep_if_needed()
        return self._usage_view.build_usage_view(
            filters,
            extra_receipts=extra_receipts,
            scoring_basis_by_receipt=scoring_basis_by_receipt,
        )

    def export_usage(
        self,
        filters: UsageFilter | Mapping[str, Any] | None = None,
        *,
        extra_receipts: Sequence[UsageReceipt] = (),
        scoring_basis_by_receipt: Mapping[str, str] | None = None,
        auth_token: str | None = None,
    ) -> PrivateExportPayload:
        self.verify_token(auth_token)
        return self._usage_view.export_usage(
            filters,
            extra_receipts=extra_receipts,
            scoring_basis_by_receipt=scoring_basis_by_receipt,
        )

    def prune_expired_usage(
        self,
        *,
        retention_days: int | None = None,
        auth_token: str | None = None,
    ) -> int:
        self.verify_token(auth_token)
        return self._usage_view.prune_expired_records(retention_days=retention_days)

    def _with_evaluated_freshness(self, pool: PoolState, now: datetime.datetime) -> PoolState:
        evaluated_windows = tuple(self._evaluate_window(w, now) for w in pool.windows)
        if evaluated_windows == pool.windows:
            return pool
        return replace(pool, windows=evaluated_windows)

    def _evaluate_window(self, window: WindowReading, now: datetime.datetime) -> WindowReading:
        return evaluate_window_reading(window, now)

    def _validate_catalog_references(
        self,
        *,
        pools: Sequence[PoolState],
        candidates: Sequence[CatalogCandidate],
        capabilities: Sequence[CapabilityProof],
        protected_shares: Sequence[ProtectedShare],
    ) -> None:
        pool_map = {pool.pool_id: pool for pool in pools}
        candidate_ids = {cand.candidate_id for cand in candidates}
        for cand in candidates:
            pool = pool_map.get(cand.pool_id)
            if pool is None:
                raise ContractError(f"Candidate {cand.candidate_id!r} references unknown pool {cand.pool_id!r}")
            if cand.entitlement_id != pool.entitlement_id:
                raise ContractError(
                    f"Candidate {cand.candidate_id!r} entitlement {cand.entitlement_id!r} "
                    f"does not match pool entitlement {pool.entitlement_id!r}"
                )
        for cap in capabilities:
            if cap.candidate_id not in candidate_ids:
                raise ContractError(
                    f"CapabilityProof {cap.proof_id!r} references unknown candidate {cap.candidate_id!r}"
                )
        for share in protected_shares:
            if share.pool_id not in pool_map:
                raise ContractError(
                    f"ProtectedShare {share.share_id!r} references unknown pool {share.pool_id!r}"
                )

    def _normalize_pool_utc(self, pool: PoolState) -> PoolState:
        normalized_windows = tuple(
            replace(
                w,
                observed_at=format_utc(parse_utc(w.observed_at)),
                resets_at=format_utc(parse_utc(w.resets_at)) if w.resets_at is not None else None,
            )
            for w in pool.windows
        )
        return replace(pool, windows=normalized_windows)

    def _parse_item[T: _ToDictItem](
        self,
        item: T | Mapping[str, Any],
        from_dict: Callable[[Mapping[str, Any]], T],
    ) -> T:
        if isinstance(item, Mapping):
            assert_no_sensitive_payload(item)
            return from_dict(item)
        assert_no_sensitive_payload(item.to_dict())
        return item
