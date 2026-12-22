from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    CatalogCandidate,
    ContractError,
    CostBreakdown,
    HoldRecord,
    PoolState,
    ProjectLimit,
    ReserveRequest,
    ReserveResponse,
    SnapshotV1,
    UsageReceipt,
    assert_no_sensitive_payload,
    assert_write_schema_version,
)
from ai_routing.ledger.cutover import LocalSpendingDecision
from ai_routing.ledger.litellm import (
    GatewayProviderFn,
    GatewayReconciliationResult,
    LiteLLMCallRequest,
    LiteLLMDispatchResult,
    LiteLLMGatewayEvent,
    LiteLLMPolicy,
    LocalSpendingCheck,
    _EPSILON,
)
from ai_routing.ledger.receipts import reconcile_receipt_records
from ai_routing.offline.cutover import LocalProjectSpendingGuard

if TYPE_CHECKING:
    from ai_routing.ledger.client import LedgerClient


class LiteLLMAdapter:
    """Simulated LiteLLM gateway adapter enforcing fail-closed budgets and native CLI separation."""

    def __init__(
        self,
        client: LedgerClient,
        *,
        policy: LiteLLMPolicy,
        clock: Clock | None = None,
        provider: GatewayProviderFn | None = None,
        local_guard: LocalProjectSpendingGuard | LocalSpendingCheck | None = None,
    ) -> None:
        self._client = client
        self._policy = policy
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._provider = provider
        self._local_guard = local_guard

    @property
    def policy(self) -> LiteLLMPolicy:
        return self._policy

    def ingest_gateway_event(
        self,
        event: LiteLLMGatewayEvent | Mapping[str, Any],
    ) -> GatewayReconciliationResult:
        return self._client.record_gateway_event(event)

    def dispatch(
        self,
        request: LiteLLMCallRequest,
        *,
        provider: GatewayProviderFn | None = None,
        settle_immediately: bool = True,
    ) -> LiteLLMDispatchResult:
        assert_write_schema_version(request.to_dict())
        assert_no_sensitive_payload(request.to_dict())
        effective_provider = provider if provider is not None else self._provider

        if (
            request.native_cli_session
            or request.auth_mode == "native_cli"
            or request.execution_identity.harness in self._policy.native_cli_harnesses
        ):
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason="native_cli_subscription_bypass",
                routed_via_gateway=False,
                native_auth_preserved=True,
            )

        if request.auto_topup_requested or request.allow_auto_topup or request.role == "auto_topup":
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason="auto_topup_forbidden",
                routed_via_gateway=False,
                native_auth_preserved=True,
            )

        if request.max_incremental_fee_micros is None:
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason="unknown_maximum_fee",
                routed_via_gateway=False,
                native_auth_preserved=True,
            )

        snapshot = self._client.get_snapshot()
        receipts, _ = reconcile_receipt_records(self._client.list_receipts())
        denial = self._evaluate_pre_reserve_policy(request, snapshot=snapshot, receipts=receipts)
        if denial is not None:
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason=denial,
                routed_via_gateway=False,
                native_auth_preserved=True,
            )

        candidate, pool = self._resolve_candidate_and_pool(request, snapshot)
        effective_tariff = request.tariff_revision or (candidate.tariff_revision if candidate else None)
        reserve_req = ReserveRequest(
            idempotency_key=request.idempotency_key,
            project_id=request.project_id,
            run_id=request.run_id,
            work_unit_id=request.work_unit_id,
            role=request.role,
            attempt=request.attempt,
            execution_identity=request.execution_identity,
            pool_id=request.pool_id,
            candidate_id=request.candidate_id,
            priority=request.priority,
            policy_revision=request.policy_revision or self._policy.policy_revision,
            snapshot_revision=(
                request.snapshot_revision if request.snapshot_revision is not None else snapshot.revision
            ),
            estimated_windows=dict(request.estimated_windows),
            max_incremental_fee_micros=request.max_incremental_fee_micros,
            currency=request.currency,
            parent_hold_id=request.parent_hold_id,
            parent_share_id=request.parent_share_id,
            lease_seconds=request.lease_seconds,
            queued_at=request.queued_at,
        )

        reserve_response = self._client.reserve(reserve_req)
        if not reserve_response.granted or reserve_response.hold is None:
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason=self._map_reserve_denial(reserve_response.reason, pool=pool),
                earliest_retry_at=reserve_response.earliest_retry_at,
                routed_via_gateway=False,
                native_auth_preserved=True,
            )

        hold = reserve_response.hold
        live_lookup = self._client.lookup_hold_by_key(request.idempotency_key)
        live_hold = live_lookup.hold if live_lookup.hold is not None else hold
        if live_hold.state == "settled":
            return LiteLLMDispatchResult(
                allowed=True,
                granted=True,
                dispatched=False,
                hold=live_hold,
                receipt=live_lookup.receipt,
                routed_via_gateway=True,
                native_auth_preserved=True,
            )
        if live_hold.state == "released":
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason="hold_already_released",
                released_hold=live_hold,
                routed_via_gateway=False,
                native_auth_preserved=True,
            )
        if live_hold.state == "started":
            return LiteLLMDispatchResult(
                allowed=False,
                granted=True,
                dispatched=False,
                reason="hold_already_started_pending_reconciliation",
                hold=live_hold,
                routed_via_gateway=False,
                native_auth_preserved=True,
            )
        if live_hold.state == "uncertain":
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason="uncertain_paid_call_pending",
                hold=live_hold,
                routed_via_gateway=False,
                native_auth_preserved=True,
            )
        hold = live_hold

        local_refusal = self._apply_local_guard(reserve_response, reserve_req, hold, request)
        if local_refusal is not None:
            return local_refusal

        if effective_provider is None:
            self._client.release_hold(hold.hold_id, reason="no_gateway_provider_configured")
            raise ContractError("LiteLLMAdapter requires a simulated provider callable to dispatch")

        if self._has_pre_start_currency_mismatch(
            request=request,
            hold=hold,
            snapshot=snapshot,
            candidate=candidate,
            pool=pool,
        ):
            released = self._client.release_hold(hold.hold_id, reason="currency_mismatch")
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason="currency_mismatch",
                hold=None,
                released_hold=released,
                routed_via_gateway=False,
                native_auth_preserved=True,
            )

        started_hold = self._client.start_hold(
            hold.hold_id,
            idempotency_key=f"start:{request.idempotency_key}",
        )
        prov_resp = effective_provider(request, started_hold)

        resp_currency = prov_resp.currency if prov_resp.currency is not None else request.currency
        resp_funding = prov_resp.funding_class or request.funding_class
        if resp_funding == "cash_spend" and (resp_currency is None or not resp_currency.strip()):
            raise ContractError("Currency is required in provider response for cash_spend")
        if request.currency is not None and resp_currency is not None and resp_currency != request.currency:
            raise ContractError(
                f"Currency mismatch in provider response: expected {request.currency!r}, got {resp_currency!r}"
            )

        resp_tariff = prov_resp.tariff_revision if prov_resp.tariff_revision is not None else effective_tariff
        resp_tokens = (
            replace(prov_resp.tokens, is_estimate=True)
            if prov_resp.is_provisional_estimate and not prov_resp.tokens.is_estimate
            else prov_resp.tokens
        )
        observed_iso = (
            format_utc(parse_utc(prov_resp.observed_at))
            if prov_resp.observed_at is not None
            else self._clock.now_iso()
        )
        receipt = UsageReceipt(
            receipt_id=f"rcpt-gw-{uuid.uuid4().hex[:16]}",
            idempotency_key=f"client:{request.idempotency_key}:{request.attempt_id}",
            attempt_id=request.attempt_id,
            provider_receipt_id=prov_resp.provider_receipt_id,
            project_id=request.project_id,
            run_id=request.run_id,
            work_unit_id=request.work_unit_id,
            parent_work_unit_id=request.parent_work_unit_id,
            role=request.role,
            task_class=request.task_class,
            attribution_kind=request.attribution_kind,
            outcome=prov_resp.outcome,
            identity=request.execution_identity,
            pool_id=started_hold.pool_id,
            hold_id=started_hold.hold_id,
            tokens=resp_tokens,
            cost=CostBreakdown(
                funding_class=resp_funding,
                amount_micros=prov_resp.amount_micros,
                currency=resp_currency,
                tariff_revision=resp_tariff,
                hypothetical_api_equivalent_micros=prov_resp.hypothetical_api_equivalent_micros,
            ),
            latency=prov_resp.latency,
            observed_at=observed_iso,
            source=prov_resp.source,
        )

        if not settle_immediately or not prov_resp.settle_on_client:
            return LiteLLMDispatchResult(
                allowed=True,
                granted=True,
                dispatched=True,
                hold=started_hold,
                receipt=None,
                settlement=None,
                provider_response=prov_resp,
                routed_via_gateway=True,
                native_auth_preserved=True,
            )

        settled = self._client.settle_hold(
            started_hold.hold_id,
            receipt,
            actual_windows=prov_resp.actual_windows,
        )
        if (
            isinstance(self._local_guard, LocalProjectSpendingGuard)
            and not settled.idempotent
            and settled.receipt.cost.funding_class == "cash_spend"
            and settled.receipt.cost.amount_micros is not None
        ):
            self._local_guard.record_spend(
                settled.receipt.run_id,
                settled.receipt.cost.amount_micros,
                observed_at=settled.receipt.observed_at,
                currency=settled.receipt.cost.currency,
            )
        return LiteLLMDispatchResult(
            allowed=True,
            granted=True,
            dispatched=True,
            hold=settled.hold,
            receipt=settled.receipt,
            settlement=settled,
            provider_response=prov_resp,
            routed_via_gateway=True,
            native_auth_preserved=True,
        )

    def _evaluate_pre_reserve_policy(
        self,
        request: LiteLLMCallRequest,
        *,
        snapshot: SnapshotV1,
        receipts: Sequence[UsageReceipt],
    ) -> str | None:
        candidate, pool = self._resolve_candidate_and_pool(request, snapshot)
        limit = snapshot.project_limits.get(request.project_id)

        providers_to_check = [request.execution_identity.provider]
        if candidate is not None:
            providers_to_check.append(candidate.identity.provider)
        if pool is not None:
            providers_to_check.append(pool.provider)

        for provider in providers_to_check:
            if provider not in self._policy.approved_providers:
                return "unapproved_provider"
            if limit is not None and limit.allowed_providers and provider not in limit.allowed_providers:
                return "unapproved_provider"

        is_paid_call = (
            request.funding_class == "cash_spend"
            or (request.max_incremental_fee_micros or 0) > 0
            or (candidate is not None and candidate.cost_tier == "paid_api")
            or (pool is not None and pool.kind == "api_budget")
        )

        if request.fallback_providers:
            for fb in request.fallback_providers:
                if fb not in self._policy.approved_fallback_providers or fb not in self._policy.approved_providers:
                    return "unapproved_fallback_provider"
                if limit is not None and limit.allowed_providers and fb not in limit.allowed_providers:
                    return "unapproved_fallback_provider"
            if is_paid_call and (
                not self._policy.allow_paid_fallback or (limit is not None and not limit.allow_paid_fallback)
            ):
                return "unapproved_fallback_provider"

        if request.is_fallback or request.role in {"fallback", "paid_fallback"}:
            if request.execution_identity.provider not in self._policy.approved_fallback_providers:
                return "unapproved_fallback_provider"
            if is_paid_call and (
                not self._policy.allow_paid_fallback or (limit is not None and not limit.allow_paid_fallback)
            ):
                return "unapproved_fallback_provider"

        if self._policy.approved_models:
            ident = request.execution_identity
            if not (
                request.candidate_id in self._policy.approved_models
                or ident.requested_alias in self._policy.approved_models
                or ident.model_family in self._policy.approved_models
            ):
                return "unapproved_model"

        eff_currency = request.currency
        if is_paid_call and (eff_currency is None or not eff_currency.strip()):
            return "currency_mismatch"
        configured_currencies = {
            c
            for c in (
                self._policy.currency,
                limit.currency if limit is not None else None,
                candidate.currency if candidate is not None else None,
            )
            if c is not None
        }
        if len(configured_currencies) > 1:
            return "currency_mismatch"
        if eff_currency is not None and eff_currency not in configured_currencies:
            return "currency_mismatch"

        eff_tariff = request.tariff_revision or (candidate.tariff_revision if candidate else None)
        if self._policy.require_tariff_revision and (eff_tariff is None or not eff_tariff.strip()):
            return "unknown_tariff_revision"
        if self._policy.allowed_tariff_revisions and eff_tariff not in self._policy.allowed_tariff_revisions:
            return "unapproved_tariff_revision"
        if (
            candidate is not None
            and candidate.tariff_revision is not None
            and request.tariff_revision is not None
            and request.tariff_revision != candidate.tariff_revision
        ):
            return "tariff_revision_mismatch"

        fee = request.max_incremental_fee_micros or 0
        if self._policy.max_call_fee_micros is not None and fee > self._policy.max_call_fee_micros:
            return "call_fee_limit_exceeded"

        if is_paid_call:
            check_currency = eff_currency or self._policy.currency
            proj_cap = self._effective_project_cash_limit(request.project_id, limit)
            if proj_cap is None:
                return "unknown_paid_ceiling"

            proj_spent = self._cash_spent_for_project(receipts, request.project_id, check_currency)
            proj_reserved = self._active_reserved_cash_for_project(
                snapshot.active_holds,
                snapshot.pools,
                request.project_id,
                currency=check_currency,
            )
            if proj_spent + proj_reserved + fee > proj_cap:
                return "project_cash_limit_exceeded"

            if limit is not None and pool is not None and pool.pool_id in limit.pool_caps:
                cap = limit.pool_caps[pool.pool_id]
                for window in pool.windows:
                    if window.unit == "usd_micros":
                        req_w = request.estimated_windows.get(window.window_id, float(fee))
                        if proj_spent + proj_reserved + req_w > cap + _EPSILON:
                            return "project_cash_limit_exceeded"

            if pool is not None:
                acct_budget = self._policy.account_budgets_micros.get(pool.account_id)
                if acct_budget is not None:
                    acct_pool_ids = {p.pool_id for p in snapshot.pools if p.account_id == pool.account_id}
                    acct_spent = self._cash_spent_for_pools(receipts, acct_pool_ids, check_currency)
                    acct_reserved = self._active_reserved_cash_for_pools(
                        snapshot.active_holds,
                        [p for p in snapshot.pools if p.pool_id in acct_pool_ids],
                        currency=check_currency,
                    )
                    if acct_spent + acct_reserved + fee > acct_budget:
                        return "account_budget_exceeded"

                for window in pool.windows:
                    if window.unit == "usd_micros" and window.remaining is not None:
                        req_w = request.estimated_windows.get(window.window_id, float(fee))
                        ent_pools = [p for p in snapshot.pools if p.entitlement_id == pool.entitlement_id]
                        ent_pool_ids = {p.pool_id for p in ent_pools}
                        active_win = sum(
                            h.estimated_windows.get(window.window_id, 0.0)
                            for h in snapshot.active_holds
                            if h.pool_id in ent_pool_ids
                        )
                        usable = window.remaining - pool.safety_margin - active_win
                        if usable + _EPSILON < req_w:
                            return "account_budget_exceeded"

        return None

    def _apply_local_guard(
        self,
        reserve_response: ReserveResponse,
        reserve_req: ReserveRequest,
        hold: HoldRecord,
        request: LiteLLMCallRequest,
    ) -> LiteLLMDispatchResult | None:
        if self._local_guard is None:
            return None
        if isinstance(self._local_guard, LocalProjectSpendingGuard):
            guarded = self._local_guard.evaluate_and_release_if_refused(
                self._client,
                reserve_response,
                reserve_req,
                estimated_fee_micros=request.max_incremental_fee_micros,
            )
            if not guarded.allowed:
                return LiteLLMDispatchResult(
                    allowed=False,
                    granted=False,
                    dispatched=False,
                    reason=guarded.reason,
                    hold=None,
                    released_hold=guarded.released_hold,
                    routed_via_gateway=False,
                    native_auth_preserved=True,
                )
            return None

        verdict = self._local_guard(reserve_req, hold)
        if isinstance(verdict, LocalSpendingDecision):
            allowed = verdict.allowed
            reason = verdict.reason
        elif isinstance(verdict, tuple):
            allowed, reason = verdict
        else:
            allowed = bool(verdict)
            reason = None
        if not allowed:
            released = self._client.release_hold(
                hold.hold_id,
                reason=reason or "local_project_limit_refused",
            )
            return LiteLLMDispatchResult(
                allowed=False,
                granted=False,
                dispatched=False,
                reason=reason or "local_project_limit_refused",
                hold=None,
                released_hold=released,
                routed_via_gateway=False,
                native_auth_preserved=True,
            )
        return None

    def _effective_project_cash_limit(self, project_id: str, limit: ProjectLimit | None) -> int | None:
        ledger_cap = limit.max_cash_micros if limit is not None else None
        policy_cap = self._policy.project_cash_limits_micros.get(project_id)
        if ledger_cap is None:
            return policy_cap
        if policy_cap is None:
            return ledger_cap
        return min(ledger_cap, policy_cap)

    def _sum_cash_receipts(
        self,
        receipts: Sequence[UsageReceipt],
        currency: str,
        predicate: Callable[[UsageReceipt], bool],
    ) -> int:
        return sum(
            r.cost.amount_micros
            for r in receipts
            if predicate(r)
            and r.cost.funding_class == "cash_spend"
            and r.cost.amount_micros is not None
            and r.cost.currency == currency
        )

    def _sum_reserved_cash(
        self,
        active_holds: Sequence[HoldRecord],
        pools: Sequence[PoolState],
        *,
        hold_pred: Callable[[HoldRecord], bool],
        alloc_project_id: str | None = None,
    ) -> int:
        now = self._clock.now()
        hold_cash = sum(
            (h.max_incremental_fee_micros or 0)
            for h in active_holds
            if hold_pred(h)
        )
        offline_cash = sum(
            int(round(max(0.0, alloc.amount - alloc.consumed)))
            for p in pools
            for alloc in p.offline_allocations
            if alloc.exclusive
            and alloc.unit == "usd_micros"
            and (alloc_project_id is None or alloc.project_id == alloc_project_id)
            and now < parse_utc(alloc.expires_at)
        )
        return hold_cash + offline_cash

    def _cash_spent_for_project(
        self,
        receipts: Sequence[UsageReceipt],
        project_id: str,
        currency: str,
    ) -> int:
        return self._sum_cash_receipts(receipts, currency, lambda r: r.project_id == project_id)

    def _cash_spent_for_pools(
        self,
        receipts: Sequence[UsageReceipt],
        pool_ids: set[str],
        currency: str,
    ) -> int:
        return self._sum_cash_receipts(receipts, currency, lambda r: r.pool_id in pool_ids)

    def _has_pre_start_currency_mismatch(
        self,
        *,
        request: LiteLLMCallRequest,
        hold: HoldRecord,
        snapshot: SnapshotV1,
        candidate: CatalogCandidate | None,
        pool: PoolState | None,
    ) -> bool:
        limit = snapshot.project_limits.get(request.project_id)
        expected_currencies = {
            c
            for c in (
                request.currency,
                self._policy.currency,
                limit.currency if limit is not None else None,
                candidate.currency if candidate is not None else None,
            )
            if c is not None
        }
        if len(expected_currencies) > 1:
            return True
        if hold.currency is not None and expected_currencies and hold.currency not in expected_currencies:
            return True
        is_paid_hold = (
            (hold.max_incremental_fee_micros is not None and hold.max_incremental_fee_micros > 0)
            or request.funding_class == "cash_spend"
            or (candidate is not None and candidate.cost_tier == "paid_api")
            or (pool is not None and pool.kind == "api_budget")
        )
        return is_paid_hold and (hold.currency is None or not hold.currency.strip())

    def _active_reserved_cash_for_project(
        self,
        active_holds: Sequence[HoldRecord],
        pools: Sequence[PoolState],
        project_id: str,
        *,
        currency: str | None = None,
    ) -> int:
        return self._sum_reserved_cash(
            active_holds,
            pools,
            hold_pred=lambda h: (
                h.project_id == project_id and (currency is None or h.currency == currency)
            ),
            alloc_project_id=project_id,
        )

    def _active_reserved_cash_for_pools(
        self,
        active_holds: Sequence[HoldRecord],
        pools: Sequence[PoolState],
        *,
        currency: str | None = None,
    ) -> int:
        pool_ids = {p.pool_id for p in pools}
        return self._sum_reserved_cash(
            active_holds,
            pools,
            hold_pred=lambda h: (
                h.pool_id in pool_ids and (currency is None or h.currency == currency)
            ),
        )

    def _resolve_candidate_and_pool(
        self,
        request: LiteLLMCallRequest,
        snapshot: SnapshotV1,
    ) -> tuple[CatalogCandidate | None, PoolState | None]:
        candidate = next((c for c in snapshot.candidates if c.candidate_id == request.candidate_id), None)
        if candidate is None:
            alias_matches = [
                c
                for c in snapshot.candidates
                if c.identity.requested_alias in {request.candidate_id, request.execution_identity.requested_alias}
            ]
            if alias_matches:
                candidate = alias_matches[0]
        pool_id = candidate.pool_id if candidate is not None else request.pool_id
        pool = next((p for p in snapshot.pools if p.pool_id == pool_id), None)
        return candidate, pool

    def _map_reserve_denial(self, reason: str | None, *, pool: PoolState | None) -> str | None:
        if reason is None:
            return None
        if reason in {"cash_budget_exceeded", "cash_overrun_suspended"}:
            return "project_cash_limit_exceeded"
        if reason in {"insufficient_window_capacity", "pool_overrun_suspended"} and pool is not None and pool.kind == "api_budget":
            return "account_budget_exceeded"
        if reason == "unknown_incremental_fee":
            return "unknown_maximum_fee"
        if reason == "auto_topup_not_allowed":
            return "auto_topup_forbidden"
        if reason == "provider_not_allowed":
            return "unapproved_provider"
        if reason == "paid_fallback_not_allowed":
            return "unapproved_fallback_provider"
        return reason
