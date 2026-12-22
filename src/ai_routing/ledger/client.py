from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode, urlsplit

from ai_routing.contracts.v1 import (
    CONTRACT_VERSION,
    CapabilityProof,
    ContractError,
    HoldRecord,
    IncompatibleSchemaError,
    OfflineAllocation,
    ProjectPolicyV1,
    ProtectedShare,
    ReserveRequest,
    ReserveResponse,
    RouteDecisionV1,
    SensitiveDataError,
    SnapshotV1,
    TaskDescriptionV1,
    UsageReceipt,
)
from ai_routing.ledger.capabilities import (
    _UNSET,
    ReleaseChangeResult,
    RevertVersionResult,
    _UnsetType,
)
from ai_routing.ledger.cutover import (
    AuthorityStatus,
    CutoverResult,
    MirroredObligation,
    MirrorObligationsResult,
    OfflineConsumptionReceipt,
    OfflineReplayResult,
)
from ai_routing.ledger.errors import (
    HoldNotFoundError,
    HoldStateError,
    IdempotencyConflictError,
    LedgerHttpError,
    StaleSnapshotRevisionError,
    UnauthorizedError,
)
from ai_routing.ledger.litellm import (
    GatewayReconciliationResult,
    LiteLLMGatewayEvent,
)
from ai_routing.ledger.readings import (
    PoolCapacityEvaluation,
    ReadingIngestionResult,
)
from ai_routing.ledger.recovery import (
    HoldLookupResult,
    ReconciliationResult,
    SettlementResult,
    SweepResult,
)
from ai_routing.ledger.server import (
    evaluate_route_decide_payload,
    evaluate_route_override_payload,
    is_loopback_host,
)
from ai_routing.ledger.service import ResourceLedgerService
from ai_routing.ledger.usage_view import (
    CrossProjectUsageView,
    PrivateExportPayload,
    UsageFilter,
)

if TYPE_CHECKING:
    from ai_routing.router.benchmarks import BenchmarkRecord
    from ai_routing.router.explain import (
        OperatorOverride,
        OverrideAction,
        OverrideScope,
        OverrideStore,
    )
    from ai_routing.router.forecast import ForecastContext
    from ai_routing.router.shadow import ShadowRouter


class LedgerClient:
    def __init__(
        self,
        *,
        service: ResourceLedgerService | None = None,
        base_url: str | None = None,
        auth_token: str | None = None,
        timeout_seconds: float = 5.0,
        allow_remote: bool = False,
        override_store: OverrideStore | None = None,
    ) -> None:
        if (service is None) == (base_url is None):
            raise ValueError("Provide exactly one of 'service' or 'base_url'")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._service = service
        self._base_url: str | None = None
        self._auth_token = auth_token
        self._timeout_seconds = timeout_seconds
        self._override_store = override_store

        if base_url is not None:
            if auth_token is None or not auth_token.strip():
                raise ValueError("auth_token is required for HTTP LedgerClient")
            parsed = urlsplit(base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError(f"Invalid base_url {base_url!r}")
            if not allow_remote and not is_loopback_host(parsed.hostname):
                raise ValueError(f"Refusing non-loopback client target {parsed.hostname!r} unless allow_remote=True")
            self._base_url = base_url.rstrip("/")
            # The loopback bearer belongs only to the local ledger.
            self._http = urllib.request.build_opener(
                urllib.request.ProxyHandler({}) if is_loopback_host(parsed.hostname) else urllib.request.ProxyHandler(),
            )

    @classmethod
    def from_service(
        cls,
        service: ResourceLedgerService,
        *,
        auth_token: str | None = None,
        override_store: OverrideStore | None = None,
    ) -> LedgerClient:
        return cls(service=service, auth_token=auth_token, override_store=override_store)

    @classmethod
    def from_http(
        cls,
        base_url: str,
        *,
        auth_token: str,
        timeout_seconds: float = 5.0,
        allow_remote: bool = False,
    ) -> LedgerClient:
        return cls(
            base_url=base_url,
            auth_token=auth_token,
            timeout_seconds=timeout_seconds,
            allow_remote=allow_remote,
        )

    def __enter__(self) -> LedgerClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        return

    def get_snapshot(self) -> SnapshotV1:
        if self._service is not None:
            return self._service.get_snapshot(auth_token=self._auth_token)
        payload = self._request_json("GET", "/v1/snapshot")
        return SnapshotV1.from_dict(payload)

    def record_receipt(self, receipt: UsageReceipt | Mapping[str, Any]) -> UsageReceipt:
        if self._service is not None:
            return self._service.record_receipt(receipt, auth_token=self._auth_token)
        raw_payload = receipt.to_dict() if isinstance(receipt, UsageReceipt) else dict(receipt)
        payload = self._request_json("POST", "/v1/receipts", body=raw_payload)
        return UsageReceipt.from_dict(payload, strict_write=True)

    def record_gateway_event(
        self,
        event: LiteLLMGatewayEvent | Mapping[str, Any],
        *,
        actor: str = "litellm-gateway",
    ) -> GatewayReconciliationResult:
        if self._service is not None:
            return self._service.record_gateway_event(
                event,
                actor=actor,
                auth_token=self._auth_token,
            )
        raw_payload = event.to_dict() if isinstance(event, LiteLLMGatewayEvent) else dict(event)
        payload = self._request_json("POST", "/v1/gateway/events", body=raw_payload)
        return GatewayReconciliationResult.from_dict(payload)

    def list_receipts(
        self,
        *,
        project_id: str | None = None,
        pool_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[UsageReceipt, ...]:
        if self._service is not None:
            return self._service.list_receipts(
                project_id=project_id,
                pool_id=pool_id,
                run_id=run_id,
                auth_token=self._auth_token,
            )
        params: dict[str, str] = {}
        if project_id is not None:
            params["project_id"] = project_id
        if pool_id is not None:
            params["pool_id"] = pool_id
        if run_id is not None:
            params["run_id"] = run_id
        suffix = f"?{urlencode(params)}" if params else ""
        payload = self._request_json("GET", f"/v1/receipts{suffix}")
        raw_receipts = payload.get("receipts", ())
        if not isinstance(raw_receipts, list):
            raise ContractError("Expected receipts list in /v1/receipts response")
        return tuple(UsageReceipt.from_dict(item, strict_write=False) for item in raw_receipts)

    def record_capability_evidence(
        self,
        proof: CapabilityProof | Mapping[str, Any],
    ) -> CapabilityProof:
        if self._service is not None:
            return self._service.record_capability_evidence(proof, auth_token=self._auth_token)
        if isinstance(proof, CapabilityProof):
            raw_payload: dict[str, Any] = {"schema_version": CONTRACT_VERSION, **proof.to_dict()}
        else:
            raw_payload = dict(proof)
            if "schema_version" not in raw_payload:
                raw_payload["schema_version"] = CONTRACT_VERSION
        payload = self._request_json("POST", "/v1/capabilities/evidence", body=raw_payload)
        return CapabilityProof.from_dict(payload)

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
    ) -> ReleaseChangeResult:
        if self._service is not None:
            return self._service.discover_release_change(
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
                auth_token=self._auth_token,
            )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "candidate_id": candidate_id,
            "source": source,
            "actor": actor,
        }
        if requested_alias is not None:
            body["requested_alias"] = requested_alias
        if not isinstance(resolved_release, _UnsetType):
            body["resolved_release"] = resolved_release
        if not isinstance(cli_version, _UnsetType):
            body["cli_version"] = cli_version
        if effort is not None:
            body["effort"] = effort
        if permission_profile is not None:
            body["permission_profile"] = permission_profile
        if skill_revisions is not None:
            body["skill_revisions"] = dict(skill_revisions)
        if not isinstance(prompt_revision, _UnsetType):
            body["prompt_revision"] = prompt_revision
        if tools is not None:
            body["tools"] = list(tools)
        if lifecycle is not None:
            body["lifecycle"] = lifecycle
        payload = self._request_json("POST", "/v1/capabilities/discover", body=body)
        return ReleaseChangeResult.from_dict(payload)

    def revert_candidate_version(
        self,
        candidate_id: str,
        *,
        target_version_id: str | None = None,
        target_resolved_release: str | None = None,
        target_cohort_id: str | None = None,
        actor: str = "operator",
    ) -> RevertVersionResult:
        if self._service is not None:
            return self._service.revert_candidate_version(
                candidate_id,
                target_version_id=target_version_id,
                target_resolved_release=target_resolved_release,
                target_cohort_id=target_cohort_id,
                actor=actor,
                auth_token=self._auth_token,
            )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "candidate_id": candidate_id,
            "actor": actor,
        }
        if target_version_id is not None:
            body["target_version_id"] = target_version_id
        if target_resolved_release is not None:
            body["target_resolved_release"] = target_resolved_release
        if target_cohort_id is not None:
            body["target_cohort_id"] = target_cohort_id
        payload = self._request_json("POST", "/v1/capabilities/revert", body=body)
        return RevertVersionResult.from_dict(payload)

    def reserve(self, request: ReserveRequest | Mapping[str, Any]) -> ReserveResponse:
        if self._service is not None:
            return self._service.reserve(request, auth_token=self._auth_token)
        raw_payload = request.to_dict() if isinstance(request, ReserveRequest) else dict(request)
        payload = self._request_json("POST", "/v1/reserve", body=raw_payload)
        return ReserveResponse.from_dict(payload)

    def decide_route(
        self,
        task: TaskDescriptionV1 | Mapping[str, Any],
        *,
        project_policy: ProjectPolicyV1 | Mapping[str, Any] | None = None,
        shadow_policy: ProjectPolicyV1 | Mapping[str, Any] | None = None,
        forecast_context: ForecastContext | Mapping[str, Any] | None = None,
        policy_revision: str | None = None,
        snapshot_revision: int | None = None,
        mode: str = "active",
        group_id: str | None = None,
        assignment_probability: float = 1.0,
        shadow_router: ShadowRouter | None = None,
        use_ledger_evidence: bool = True,
    ) -> RouteDecisionV1:
        raw_task = task.to_dict() if isinstance(task, TaskDescriptionV1) else dict(task)
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "mode": mode,
            "task": raw_task,
            "assignment_probability": assignment_probability,
        }
        if project_policy is not None:
            body["project_policy"] = (
                project_policy.to_dict() if isinstance(project_policy, ProjectPolicyV1) else dict(project_policy)
            )
        if shadow_policy is not None:
            body["shadow_policy"] = (
                shadow_policy.to_dict() if isinstance(shadow_policy, ProjectPolicyV1) else dict(shadow_policy)
            )
        if forecast_context is not None:
            body["forecast_context"] = (
                dict(forecast_context) if isinstance(forecast_context, Mapping) else forecast_context.to_dict()
            )
        if policy_revision is not None:
            body["policy_revision"] = policy_revision
        if snapshot_revision is not None:
            body["snapshot_revision"] = snapshot_revision
        if group_id is not None:
            body["group_id"] = group_id

        if self._service is not None:
            snapshot = self._service.get_snapshot(auth_token=self._auth_token)
            if shadow_router is not None:
                router = shadow_router
            else:
                from ai_routing.router.forecast import ForecastRouteSelector
                from ai_routing.router.shadow import ShadowRouter

                router = ShadowRouter(ForecastRouteSelector())
            self._service.bind_routing_store(router)
            return evaluate_route_decide_payload(
                body, snapshot, router, override_store=self._local_override_store(),
                load_ranker=(partial(self._service.route_ranker, auth_token=self._auth_token)
                             if use_ledger_evidence else None),
            )

        payload = self._request_json("POST", "/v1/route/decide", body=body)
        return RouteDecisionV1.from_dict(payload)

    def import_route_benchmarks(self, records: Sequence[BenchmarkRecord | Mapping[str, Any]]) -> int:
        from ai_routing.router.benchmarks import BenchmarkRecord

        if self._service is not None:
            return self._service.import_route_benchmarks(records, auth_token=self._auth_token)
        payload = self._request_json("POST", "/v1/route/benchmarks", body={
            "schema_version": CONTRACT_VERSION,
            "records": [record.to_dict() if isinstance(record, BenchmarkRecord) else dict(record) for record in records],
        })
        imported = payload.get("imported")
        if isinstance(imported, bool) or not isinstance(imported, int) or imported < 0:
            raise ContractError("Expected non-negative benchmark import count")
        return imported

    def _local_override_store(self) -> OverrideStore:
        if self._service is not None:
            self._service.verify_token(self._auth_token)
        if self._override_store is None:
            if self._service is not None:
                self._override_store = self._service.override_store
            else:
                from ai_routing.router.explain import OverrideStore

                self._override_store = OverrideStore()
        if self._service is not None:
            self._service.bind_routing_store(self._override_store)
        return self._override_store

    def create_route_override(
        self,
        *,
        action: OverrideAction | str,
        scope: OverrideScope | Mapping[str, Any],
        actor: str,
        policy_revision: str,
        reason: str,
        candidate_id: str | None = None,
        family: str | None = None,
        ordered_preferences: Sequence[str] = (),
        rollback_policy: ProjectPolicyV1 | Mapping[str, Any] | None = None,
        target_policy_revision: str | None = None,
        override_id: str | None = None,
        created_at: str | None = None,
    ) -> OperatorOverride:
        from ai_routing.router.explain import OperatorOverride

        raw_action = action.value if hasattr(action, "value") else str(action)
        raw_scope = scope.to_dict() if hasattr(scope, "to_dict") else dict(scope)
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "action": raw_action,
            "scope": raw_scope,
            "actor": actor,
            "policy_revision": policy_revision,
            "reason": reason,
            "ordered_preferences": list(ordered_preferences),
        }
        if candidate_id is not None:
            body["candidate_id"] = candidate_id
        if family is not None:
            body["family"] = family
        if rollback_policy is not None:
            body["rollback_policy"] = (
                rollback_policy.to_dict()
                if isinstance(rollback_policy, ProjectPolicyV1)
                else dict(rollback_policy)
            )
        if target_policy_revision is not None:
            body["target_policy_revision"] = target_policy_revision
        if override_id is not None:
            body["override_id"] = override_id
        if created_at is not None:
            body["created_at"] = created_at

        if self._service is not None:
            _, created = evaluate_route_override_payload(body, self._local_override_store())
            return created
        payload = self._request_json("POST", "/v1/route/overrides", body=body)
        return OperatorOverride.from_dict(payload)

    def revert_route_override(
        self,
        override_id: str,
        *,
        actor: str,
        reason: str = "reverted",
        reverted_at: str | None = None,
    ) -> OperatorOverride:
        from ai_routing.router.explain import OperatorOverride

        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "operation": "revert",
            "override_id": override_id,
            "actor": actor,
            "reason": reason,
        }
        if reverted_at is not None:
            body["reverted_at"] = reverted_at
        if self._service is not None:
            _, reverted = evaluate_route_override_payload(body, self._local_override_store())
            return reverted
        payload = self._request_json("POST", "/v1/route/overrides", body=body)
        return OperatorOverride.from_dict(payload)

    def list_route_overrides(
        self,
        *,
        active_only: bool = False,
        project_id: str | None = None,
    ) -> tuple[OperatorOverride, ...]:
        from ai_routing.router.explain import OperatorOverride

        if self._service is not None:
            return self._local_override_store().list_overrides(
                active_only=active_only,
                project_id=project_id,
            )
        params: dict[str, str] = {}
        if active_only:
            params["active_only"] = "true"
        if project_id is not None:
            params["project_id"] = project_id
        suffix = f"?{urlencode(params)}" if params else ""
        payload = self._request_json("GET", f"/v1/route/overrides{suffix}")
        raw_items = payload.get("overrides", ())
        if not isinstance(raw_items, list):
            raise ContractError("Expected overrides list in /v1/route/overrides response")
        return tuple(OperatorOverride.from_dict(item) for item in raw_items)

    def register_protected_share(self, share: ProtectedShare | Mapping[str, Any]) -> ProtectedShare:
        if self._service is not None:
            return self._service.register_protected_share(share, auth_token=self._auth_token)
        if isinstance(share, ProtectedShare):
            raw_payload: dict[str, Any] = {"schema_version": CONTRACT_VERSION, **share.to_dict()}
        else:
            raw_payload = dict(share)
            if "schema_version" not in raw_payload:
                raw_payload["schema_version"] = CONTRACT_VERSION
        payload = self._request_json("POST", "/v1/protected-shares", body=raw_payload)
        return ProtectedShare.from_dict(payload)

    def start_hold(self, hold_id: str, *, idempotency_key: str | None = None) -> HoldRecord:
        if self._service is not None:
            return self._service.start_hold(
                hold_id,
                idempotency_key=idempotency_key,
                auth_token=self._auth_token,
            )
        body: dict[str, Any] = {"schema_version": CONTRACT_VERSION}
        if idempotency_key is not None:
            body["idempotency_key"] = idempotency_key
        payload = self._request_json("POST", f"/v1/holds/{quote(hold_id, safe='')}/start", body=body)
        return HoldRecord.from_dict(payload)

    def renew_hold(self, hold_id: str, *, extend_seconds: int, idempotency_key: str) -> HoldRecord:
        if self._service is not None:
            return self._service.renew_hold(
                hold_id,
                extend_seconds=extend_seconds, idempotency_key=idempotency_key,
                auth_token=self._auth_token,
            )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "extend_seconds": extend_seconds,
            "idempotency_key": idempotency_key,
        }
        payload = self._request_json("POST", f"/v1/holds/{quote(hold_id, safe='')}/renew", body=body)
        return HoldRecord.from_dict(payload)

    def lookup_hold_by_key(self, idempotency_key: str) -> HoldLookupResult:
        if self._service is not None:
            return self._service.lookup_hold_by_key(idempotency_key, auth_token=self._auth_token)
        payload = self._request_json("GET", f"/v1/holds/by-key/{quote(idempotency_key, safe='')}")
        return HoldLookupResult.from_dict(payload)

    def sweep_expired_holds(self) -> SweepResult:
        if self._service is not None:
            return self._service.sweep_expired_holds(auth_token=self._auth_token)
        payload = self._request_json("POST", "/v1/holds/sweep", body={"schema_version": CONTRACT_VERSION})
        return SweepResult.from_dict(payload)

    def release_hold(self, hold_id: str, *, reason: str) -> HoldRecord:
        if self._service is not None:
            return self._service.release_hold(hold_id, reason=reason, auth_token=self._auth_token)
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "reason": reason,
        }
        payload = self._request_json("POST", f"/v1/holds/{quote(hold_id, safe='')}/release", body=body)
        return HoldRecord.from_dict(payload)

    def settle_hold(
        self,
        hold_id: str,
        receipt: UsageReceipt | Mapping[str, Any],
        *,
        actual_windows: Mapping[str, float] | None = None,
    ) -> SettlementResult:
        if self._service is not None:
            return self._service.settle_hold(
                hold_id,
                receipt,
                actual_windows=actual_windows,
                auth_token=self._auth_token,
            )
        raw_receipt = receipt.to_dict() if isinstance(receipt, UsageReceipt) else dict(receipt)
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "receipt": raw_receipt,
            "actual_windows": dict(actual_windows) if actual_windows is not None else None,
        }
        payload = self._request_json("POST", f"/v1/holds/{quote(hold_id, safe='')}/settle", body=body)
        return SettlementResult.from_dict(payload)

    def reconcile_hold(
        self,
        hold_id: str,
        *,
        late_receipt: UsageReceipt | Mapping[str, Any] | None = None,
        confirmed_unused: bool = False,
        reason: str = "",
        actual_windows: Mapping[str, float] | None = None,
    ) -> ReconciliationResult:
        if self._service is not None:
            return self._service.reconcile_hold(
                hold_id,
                late_receipt=late_receipt,
                confirmed_unused=confirmed_unused,
                reason=reason,
                actual_windows=actual_windows,
                auth_token=self._auth_token,
            )
        raw_late = (
            late_receipt.to_dict()
            if isinstance(late_receipt, UsageReceipt)
            else (dict(late_receipt) if late_receipt is not None else None)
        )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "late_receipt": raw_late,
            "confirmed_unused": confirmed_unused,
            "reason": reason,
            "actual_windows": dict(actual_windows) if actual_windows is not None else None,
        }
        payload = self._request_json("POST", f"/v1/holds/{quote(hold_id, safe='')}/reconcile", body=body)
        return ReconciliationResult.from_dict(payload)

    def ingest_reading(
        self,
        *,
        source_kind: str,
        payload: Any,
        pool_id: str | None = None,
        observed_at: str | None = None,
        source: str | None = None,
        validity_seconds: int | None = None,
        confidence: str = "high",
        actor: str = "cli-adapter",
    ) -> ReadingIngestionResult:
        if self._service is not None:
            return self._service.ingest_reading(
                source_kind=source_kind,
                payload=payload,
                pool_id=pool_id,
                observed_at=observed_at,
                source=source,
                validity_seconds=validity_seconds,
                confidence=confidence,
                actor=actor,
                auth_token=self._auth_token,
            )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "source_kind": source_kind,
            "payload": payload,
            "confidence": confidence,
            "actor": actor,
        }
        if pool_id is not None:
            body["pool_id"] = pool_id
        if observed_at is not None:
            body["observed_at"] = observed_at
        if source is not None:
            body["source"] = source
        if validity_seconds is not None:
            body["validity_seconds"] = validity_seconds
        resp = self._request_json("POST", "/v1/readings", body=body)
        return ReadingIngestionResult.from_dict(resp)

    def evaluate_pool_capacity(
        self,
        pool_id: str,
        *,
        refresh_permitted: bool = False,
        bounded_allowance: float | None = None,
        role: str = "background",
        now: str | None = None,
    ) -> PoolCapacityEvaluation:
        if self._service is not None:
            return self._service.evaluate_pool_capacity(
                pool_id,
                refresh_permitted=refresh_permitted,
                bounded_allowance=bounded_allowance,
                role=role,
                now=now,
                auth_token=self._auth_token,
            )
        params: dict[str, str] = {}
        if refresh_permitted:
            params["refresh_permitted"] = "true"
        if bounded_allowance is not None:
            params["bounded_allowance"] = str(bounded_allowance)
        if role != "background":
            params["role"] = role
        if now is not None:
            params["now"] = now
        suffix = f"?{urlencode(params)}" if params else ""
        resp = self._request_json("GET", f"/v1/pools/{quote(pool_id, safe='')}/capacity{suffix}")
        return PoolCapacityEvaluation.from_dict(resp)

    def mirror_open_obligations(
        self,
        pool_id: str,
        obligations: Sequence[MirroredObligation | Mapping[str, Any]],
        *,
        actor: str = "service",
    ) -> MirrorObligationsResult:
        if self._service is not None:
            return self._service.mirror_open_obligations(
                pool_id,
                obligations,
                actor=actor,
                auth_token=self._auth_token,
            )
        serialized = [
            ob.to_dict() if isinstance(ob, MirroredObligation) else dict(ob)
            for ob in obligations
        ]
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "pool_id": pool_id,
            "obligations": serialized,
            "actor": actor,
        }
        resp = self._request_json("POST", "/v1/cutover/mirror", body=body)
        return MirrorObligationsResult.from_dict(resp)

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
        if self._service is not None:
            return self._service.reconcile_mirrored_obligation(
                pool_id,
                obligation_id,
                receipt=receipt,
                confirmed_unused=confirmed_unused,
                reason=reason,
                actor=actor,
                auth_token=self._auth_token,
            )
        raw_receipt = (
            receipt.to_dict()
            if isinstance(receipt, UsageReceipt)
            else (dict(receipt) if receipt is not None else None)
        )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "pool_id": pool_id,
            "obligation_id": obligation_id,
            "receipt": raw_receipt,
            "confirmed_unused": confirmed_unused,
            "reason": reason,
            "actor": actor,
        }
        resp = self._request_json("POST", "/v1/cutover/reconcile", body=body)
        return MirroredObligation.from_dict(resp)

    def cutover_pool(
        self,
        pool_id: str,
        target_authority: str,
        *,
        allow_budget_increase: bool = False,
        actor: str = "service",
    ) -> CutoverResult:
        if self._service is not None:
            return self._service.cutover_pool(
                pool_id,
                target_authority,
                allow_budget_increase=allow_budget_increase,
                actor=actor,
                auth_token=self._auth_token,
            )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "pool_id": pool_id,
            "target_authority": target_authority,
            "allow_budget_increase": allow_budget_increase,
            "actor": actor,
        }
        resp = self._request_json("POST", "/v1/cutover/switch", body=body)
        return CutoverResult.from_dict(resp)

    def get_authority_status(self, pool_id: str) -> AuthorityStatus:
        if self._service is not None:
            return self._service.get_authority_status(pool_id, auth_token=self._auth_token)
        resp = self._request_json("GET", f"/v1/cutover/status/{quote(pool_id, safe='')}")
        return AuthorityStatus.from_dict(resp)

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
        if self._service is not None:
            return self._service.allocate_offline(
                pool_id,
                worker_id,
                project_id,
                amount,
                unit,
                ttl_seconds,
                idempotency_key=idempotency_key,
                currency=currency,
                actor=actor,
                auth_token=self._auth_token,
            )
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "pool_id": pool_id,
            "worker_id": worker_id,
            "project_id": project_id,
            "amount": amount,
            "unit": unit,
            "ttl_seconds": ttl_seconds,
            "actor": actor,
        }
        if idempotency_key is not None:
            body["idempotency_key"] = idempotency_key
        if not isinstance(currency, _UnsetType):
            body["currency"] = currency
        resp = self._request_json("POST", "/v1/offline/allocate", body=body)
        return OfflineAllocation.from_dict(resp)

    def replay_offline_receipts(
        self,
        allocation_id: str,
        receipts: Sequence[OfflineConsumptionReceipt | UsageReceipt | Mapping[str, Any]],
        *,
        release_unused: bool = True,
        actor: str = "worker",
    ) -> OfflineReplayResult:
        if self._service is not None:
            return self._service.replay_offline_receipts(
                allocation_id,
                receipts,
                release_unused=release_unused,
                actor=actor,
                auth_token=self._auth_token,
            )
        serialized: list[dict[str, Any]] = []
        for item in receipts:
            if isinstance(item, (OfflineConsumptionReceipt, UsageReceipt)):
                serialized.append(item.to_dict())
            else:
                serialized.append(dict(item))
        body: dict[str, Any] = {
            "schema_version": CONTRACT_VERSION,
            "allocation_id": allocation_id,
            "receipts": serialized,
            "release_unused": release_unused,
            "actor": actor,
        }
        resp = self._request_json("POST", "/v1/offline/replay", body=body)
        return OfflineReplayResult.from_dict(resp)

    def _build_usage_filter(
        self,
        filters: UsageFilter | Mapping[str, Any] | None,
        *,
        project_id: str | None,
        run_id: str | None,
        role: str | None,
        task_class: str | None,
        period_start: str | None,
        period_end: str | None,
        resolved_release: str | None,
        harness: str | None,
        effort: str | None,
        pool_id: str | None,
        retention_days: int | None,
        min_sample_size: int | None,
    ) -> UsageFilter:
        if filters is not None:
            base = filters if isinstance(filters, UsageFilter) else UsageFilter.from_dict(filters)
            data = base.to_dict()
        else:
            data = {}
        overrides: dict[str, Any] = {
            "project_id": project_id,
            "run_id": run_id,
            "role": role,
            "task_class": task_class,
            "period_start": period_start,
            "period_end": period_end,
            "resolved_release": resolved_release,
            "harness": harness,
            "effort": effort,
            "pool_id": pool_id,
            "retention_days": retention_days,
            "min_sample_size": min_sample_size,
        }
        for key, val in overrides.items():
            if val is not None:
                data[key] = val
        return UsageFilter.from_dict(data)

    def _usage_query_params(self, usage_filter: UsageFilter) -> dict[str, str]:
        params: dict[str, str] = {}
        for key, val in usage_filter.to_dict().items():
            if val is None:
                continue
            if key == "min_sample_size" and val == 5:
                continue
            params[key] = str(val)
        return params

    def get_usage_view(
        self,
        filters: UsageFilter | Mapping[str, Any] | None = None,
        *,
        project_id: str | None = None,
        run_id: str | None = None,
        role: str | None = None,
        task_class: str | None = None,
        period_start: str | None = None,
        period_end: str | None = None,
        resolved_release: str | None = None,
        harness: str | None = None,
        effort: str | None = None,
        pool_id: str | None = None,
        retention_days: int | None = None,
        min_sample_size: int | None = None,
    ) -> CrossProjectUsageView:
        usage_filter = self._build_usage_filter(
            filters,
            project_id=project_id,
            run_id=run_id,
            role=role,
            task_class=task_class,
            period_start=period_start,
            period_end=period_end,
            resolved_release=resolved_release,
            harness=harness,
            effort=effort,
            pool_id=pool_id,
            retention_days=retention_days,
            min_sample_size=min_sample_size,
        )
        if self._service is not None:
            return self._service.get_usage_view(usage_filter, auth_token=self._auth_token)
        params = self._usage_query_params(usage_filter)
        suffix = f"?{urlencode(params)}" if params else ""
        resp = self._request_json("GET", f"/v1/usage/report{suffix}")
        return CrossProjectUsageView.from_dict(resp)

    def prune_expired_usage(self, *, retention_days: int | None = None) -> int:
        if self._service is not None:
            return self._service.prune_expired_usage(retention_days=retention_days, auth_token=self._auth_token)
        body: dict[str, Any] = {"schema_version": CONTRACT_VERSION}
        if retention_days is not None:
            body["retention_days"] = retention_days
        return int(self._request_json("POST", "/v1/usage/prune", body=body)["pruned"])

    def export_usage(
        self,
        filters: UsageFilter | Mapping[str, Any] | None = None,
        *,
        project_id: str | None = None,
        run_id: str | None = None,
        role: str | None = None,
        task_class: str | None = None,
        period_start: str | None = None,
        period_end: str | None = None,
        resolved_release: str | None = None,
        harness: str | None = None,
        effort: str | None = None,
        pool_id: str | None = None,
        retention_days: int | None = None,
        min_sample_size: int | None = None,
    ) -> PrivateExportPayload:
        usage_filter = self._build_usage_filter(
            filters,
            project_id=project_id,
            run_id=run_id,
            role=role,
            task_class=task_class,
            period_start=period_start,
            period_end=period_end,
            resolved_release=resolved_release,
            harness=harness,
            effort=effort,
            pool_id=pool_id,
            retention_days=retention_days,
            min_sample_size=min_sample_size,
        )
        if self._service is not None:
            return self._service.export_usage(
                usage_filter,
                auth_token=self._auth_token,
            )
        params = self._usage_query_params(usage_filter)
        suffix = f"?{urlencode(params)}" if params else ""
        resp = self._request_json("GET", f"/v1/usage/export{suffix}")
        return PrivateExportPayload.from_dict(resp)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert self._base_url is not None
        assert self._auth_token is not None
        url = f"{self._base_url}{path}"
        headers = {
            "Accept": "application/json",
        }
        data: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
            data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        req.add_unredirected_header("Authorization", f"Bearer {self._auth_token}")
        try:
            with self._http.open(req, timeout=self._timeout_seconds) as resp:
                decoded = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                raw_err = exc.read().decode("utf-8")
                err_payload = json.loads(raw_err) if raw_err else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                err_payload = {}
            finally:
                exc.close()
            self._raise_mapped_http_error(exc.code, err_payload)
        if not isinstance(decoded, dict):
            raise ContractError("Expected JSON object response from ledger server")
        return decoded

    def _raise_mapped_http_error(self, status_code: int, payload: Mapping[str, Any]) -> None:
        error_code = str(payload.get("error", f"http_{status_code}"))
        message = str(payload.get("message", f"HTTP {status_code}"))
        if status_code == 401:
            raise UnauthorizedError(message)
        if error_code == "hold_not_found":
            raise HoldNotFoundError(message)
        if error_code == "hold_state_error":
            raise HoldStateError(message)
        if error_code == "stale_snapshot_revision":
            raise StaleSnapshotRevisionError(message)
        if status_code == 409 or error_code == "idempotency_conflict":
            raise IdempotencyConflictError(message)
        if status_code == 400:
            if error_code == "incompatible_schema":
                raise IncompatibleSchemaError(message)
            if error_code == "sensitive_data_rejected":
                raise SensitiveDataError(message)
            raise ContractError(message)
        raise LedgerHttpError(status_code, error_code, message)
