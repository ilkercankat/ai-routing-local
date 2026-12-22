from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ai_routing.clock import FakeClock
from ai_routing.contracts.v1 import (
    CatalogCandidate,
    CostBreakdown,
    LatencyBreakdown,
    ProjectPolicyV1,
    TaskDescriptionV1,
    TokenBreakdown,
    UsageReceipt,
)
from ai_routing.ledger import LedgerClient, LedgerHttpServer, LedgerStore, ResourceLedgerService
from ai_routing.ledger.errors import IdempotencyConflictError, UnauthorizedError
from ai_routing.router import ForecastRouteSelector, RouteSelector, ShadowRouter
from ai_routing.router.benchmarks import BenchmarkProvenance, BenchmarkRecord


TOKEN = "fixture"
CHEAP = "demo-lt"
STRONG = "demo-hq"
TASK = TaskDescriptionV1(
    project_id="demo", job_id="route-evidence", work_unit_id="new-work",
    role="implement", domain="backend", task_class="implement",
    risk="medium", complexity="medium", uncertainty="low",
)
POLICY = ProjectPolicyV1(
    policy_revision="evidence-test", project_id=TASK.project_id, permitted_candidates=(CHEAP, STRONG),
)


def _receipt(
    candidate: CatalogCandidate, number: int, outcome: str, *,
    task_id: str | None = None, attribution: str = "direct", tokens: int = 4_200,
) -> UsageReceipt:
    return UsageReceipt(
        receipt_id=f"receipt-{number}", idempotency_key=f"idem-{number}", attempt_id=f"attempt-{number}",
        provider_receipt_id=None, project_id=TASK.project_id, run_id="past-run",
        work_unit_id=task_id or f"past-task-{number}", parent_work_unit_id=None,
        role="implement", task_class="implement", attribution_kind=attribution, outcome=outcome,
        identity=candidate.identity, pool_id=candidate.pool_id, hold_id=None,
        tokens=TokenBreakdown(reported_total=tokens), cost=CostBreakdown("subscription", None),
        latency=LatencyBreakdown(end_to_end_ms=14_000), observed_at="2026-12-14T00:00:00Z",
        source=f"demo:{candidate.identity.harness}",
    )


def test_default_http_decisions_rank_stored_work_outcomes_and_keep_gates(tmp_path: Path) -> None:
    path = tmp_path / "delivery.sqlite3"
    clock = FakeClock("2026-12-14T00:00:00Z")
    with LedgerStore(path) as store:
        service = ResourceLedgerService(store, clock=clock, auth_token=TOKEN)
        snapshot = service.load_fixture(auth_token=TOKEN)
        candidates = {candidate.candidate_id: candidate for candidate in snapshot.candidates}
        cheap, strong = candidates[CHEAP], candidates[STRONG]
        with LedgerHttpServer(service) as server, LedgerClient.from_http(server.base_url, auth_token=TOKEN) as client:
            baseline = client.decide_route(TASK, project_policy=POLICY)
            assert baseline.selected_candidate_id == CHEAP
            assert baseline.evidence_revision.startswith("priors-v1:")

            for ignored in (
                replace(_receipt(cheap, 90, "accepted"), source="litellm-gateway"),
                replace(_receipt(cheap, 91, "success"), project_id="other-project"),
                replace(_receipt(cheap, 92, "success"), role="planning"),
                replace(_receipt(cheap, 93, "success"), attribution_kind="shadow"),
                replace(_receipt(cheap, 94, "success"), observed_at="2026-12-15T00:00:00Z"),
                replace(_receipt(cheap, 95, "success"), identity=replace(cheap.identity, cli_version="older-cli")),
            ):
                client.record_receipt(ignored)
            assert client.decide_route(TASK, project_policy=POLICY) == baseline

            for index in range(6):
                task_id = f"retry-task-{index}"
                first_attempt = _receipt(cheap, 10 + index, "model_failure", task_id=task_id)
                retry = _receipt(cheap, 20 + index, "success", task_id=task_id, attribution="retry")
                client.record_receipt(first_attempt)
                client.record_receipt(replace(retry, observed_at="2026-12-14T00:00:01Z"))
                client.record_receipt(_receipt(strong, 30 + index, "success", tokens=5_000))
            clock.advance(seconds=2)
            routed = client.decide_route(TASK, project_policy=POLICY)
            assert routed.selected_candidate_id == STRONG
            assert routed.evidence_revision.startswith("evidence-v1:")
            assert routed.predicted_tokens == 5_000
            assert routed.predicted_elapsed_ms == 14_000
            assert "source=local_role_evidence" in routed.reason
            assert client.get_snapshot().active_holds == ()
            assert client.decide_route(TASK, project_policy=POLICY) == routed
            custom = ShadowRouter(ForecastRouteSelector(clock=clock), clock=clock)
            with LedgerHttpServer(service, shadow_router=custom) as shadow_server:
                with LedgerClient.from_http(shadow_server.base_url, auth_token=TOKEN) as shadow_client:
                    assert shadow_client.decide_route(TASK, project_policy=POLICY) == routed
            with LedgerClient.from_service(service, auth_token=TOKEN) as local:
                assert local.decide_route(TASK, project_policy=POLICY, shadow_router=custom) == routed
                routed_plain = local.decide_route(
                    TASK, project_policy=POLICY, shadow_router=ShadowRouter(RouteSelector(), clock=clock)
                )
                assert routed_plain.evidence_revision == routed.evidence_revision
                disabled = local.decide_route(
                    TASK, project_policy=POLICY, shadow_router=custom, use_ledger_evidence=False
                )
                assert disabled.evidence_revision.startswith("priors-v1:")

            pinned = client.decide_route(TASK, project_policy=replace(POLICY, strict_pin=CHEAP))
            assert pinned.selected_candidate_id == CHEAP
            assert pinned.predicted_tokens == 8_400
            critical = client.decide_route(replace(TASK, risk="critical"), project_policy=POLICY)
            assert critical.outcome == "decline"

    with LedgerStore(path) as store:
        service = ResourceLedgerService(store, clock=clock, auth_token=TOKEN)
        with LedgerHttpServer(service) as server, LedgerClient.from_http(server.base_url, auth_token=TOKEN) as client:
            assert client.decide_route(TASK, project_policy=POLICY) == routed


def test_benchmarks_import_over_http_match_provenance_and_survive_restart(tmp_path: Path) -> None:
    path = tmp_path / "benchmark.sqlite3"
    clock = FakeClock("2026-12-14T00:00:00Z")
    pin = replace(POLICY, strict_pin=CHEAP)
    with LedgerStore(path) as store:
        service = ResourceLedgerService(store, clock=clock, auth_token=TOKEN)
        snapshot = service.load_fixture(auth_token=TOKEN)
        identity = next(candidate.identity for candidate in snapshot.candidates if candidate.candidate_id == CHEAP)
        assert identity.resolved_release is not None
        benchmark = BenchmarkRecord(
            record_id="suite-result", model_family=identity.model_family, resolved_release=identity.resolved_release,
            task_type="coding", score=0.99, uncertainty=0.02, sample_size=30,
            provenance=BenchmarkProvenance(
                source="local-import", observed_date="2026-12-12", dataset="fixture-suite",
                scoring_method="pass-fraction", harness=identity.harness, effort=identity.effort, tools=identity.tools,
            ),
        )
        with LedgerHttpServer(service) as server, LedgerClient.from_http(server.base_url, auth_token=TOKEN) as client:
            with LedgerClient.from_http(server.base_url, auth_token="wrong-token") as unauthorized:
                with pytest.raises(UnauthorizedError):
                    unauthorized.import_route_benchmarks((benchmark,))

            baseline = client.decide_route(TASK, project_policy=pin)
            wrong_harness = replace(
                benchmark, record_id="wrong-harness", provenance=replace(benchmark.provenance, harness="other"),
            )
            future = replace(
                benchmark, record_id="future", provenance=replace(benchmark.provenance, observed_date="2026-12-15"),
            )
            assert client.import_route_benchmarks((wrong_harness, future)) == 2
            assert client.decide_route(TASK, project_policy=pin) == baseline

            assert client.import_route_benchmarks((benchmark,)) == 1
            assert client.import_route_benchmarks((benchmark,)) == 0
            with pytest.raises(IdempotencyConflictError):
                client.import_route_benchmarks((replace(benchmark, score=0.10),))
            ranked = client.decide_route(TASK, project_policy=pin)
            assert ranked.evidence_revision != baseline.evidence_revision
            assert ranked.predicted_quality_range != baseline.predicted_quality_range
            assert "source=external_benchmark_prior" in ranked.reason

    with LedgerStore(path) as store:
        service = ResourceLedgerService(store, clock=clock, auth_token=TOKEN)
        with LedgerHttpServer(service) as server, LedgerClient.from_http(server.base_url, auth_token=TOKEN) as client:
            assert client.decide_route(TASK, project_policy=pin) == ranked
            assert LedgerClient.from_service(service, auth_token=TOKEN).decide_route(TASK, project_policy=pin) == ranked


def test_unclassified_and_provider_failures_supply_overhead_without_quality_labels(tmp_path: Path) -> None:
    clock = FakeClock("2026-12-14T00:00:00Z")
    with LedgerStore(tmp_path / "unclassified.sqlite3") as store:
        service = ResourceLedgerService(store, clock=clock, auth_token=TOKEN)
        snapshot = service.load_fixture(auth_token=TOKEN)
        candidate = next(item for item in snapshot.candidates if item.candidate_id == CHEAP)
        with LedgerHttpServer(service) as server, LedgerClient.from_http(server.base_url, auth_token=TOKEN) as client:
            pin = replace(POLICY, strict_pin=CHEAP)
            client.record_receipt(_receipt(candidate, 1, "failed"))
            client.record_receipt(_receipt(candidate, 2, "provider_infra"))
            decision = client.decide_route(TASK, project_policy=pin)
            assert decision.selected_candidate_id == CHEAP
            assert "reasoning_samples=0" in decision.reason
            assert "source=local_delivery_overhead" in decision.reason
            assert decision.predicted_elapsed_ms is not None and decision.predicted_elapsed_ms > 28_000
