from __future__ import annotations

from ai_routing.contracts.v1 import (
    CostBreakdown,
    ExecutionIdentity,
    LatencyBreakdown,
    TokenBreakdown,
    UsageReceipt,
    assert_no_sensitive_payload,
)
from ai_routing.ledger.reporting import (
    TokenReportEngine,
    compute_distribution,
    render_turkish_report,
)


def _make_identity(
    *,
    provider: str = "openai",
    model_family: str = "gpt-5",
    requested_alias: str = "gpt-5-codex",
    resolved_release: str | None = "gpt-5-2026-10",
    harness: str = "codex",
    cli_version: str | None = "0.42.0",
    effort: str = "medium",
    role: str = "implement",
) -> ExecutionIdentity:
    return ExecutionIdentity(
        provider=provider,
        model_family=model_family,
        requested_alias=requested_alias,
        resolved_release=resolved_release,
        harness=harness,
        cli_version=cli_version,
        effort=effort,
        role=role,
    )


def _make_receipt(
    *,
    receipt_id: str,
    attempt_id: str,
    tokens: TokenBreakdown,
    provider_receipt_id: str | None = None,
    project_id: str = "demo",
    run_id: str = "run-1",
    work_unit_id: str = "wu-1",
    parent_work_unit_id: str | None = None,
    role: str = "implement",
    task_class: str = "code",
    attribution_kind: str = "direct",
    outcome: str = "accepted",
    identity: ExecutionIdentity | None = None,
    pool_id: str = "codex",
    cost: CostBreakdown | None = None,
    latency: LatencyBreakdown | None = None,
    observed_at: str = "2026-12-13T12:00:00Z",
    source: str = "codex-cli",
) -> UsageReceipt:
    return UsageReceipt(
        receipt_id=receipt_id,
        idempotency_key=f"idem-{receipt_id}",
        attempt_id=attempt_id,
        provider_receipt_id=provider_receipt_id,
        project_id=project_id,
        run_id=run_id,
        work_unit_id=work_unit_id,
        parent_work_unit_id=parent_work_unit_id,
        role=role,
        task_class=task_class,
        attribution_kind=attribution_kind,
        outcome=outcome,
        identity=identity or _make_identity(role=role),
        pool_id=pool_id,
        hold_id=None,
        tokens=tokens,
        cost=cost or CostBreakdown(funding_class="subscription", amount_micros=0, currency="USD"),
        latency=latency or LatencyBreakdown(),
        observed_at=observed_at,
        source=source,
    )


def test_mixed_token_normalization_avoids_double_counting_and_preserves_unknowns() -> None:
    receipts = [
        _make_receipt(
            receipt_id="r-nested",
            attempt_id="a-1",
            tokens=TokenBreakdown(
                input_tokens=1000,
                output_tokens=600,
                cache_read_tokens=400,
                cache_write_tokens=100,
                reasoning_tokens=200,
                reasoning_included_in_output=True,
                cache_read_included_in_input=True,
            ),
        ),
        _make_receipt(
            receipt_id="r-separate",
            attempt_id="a-2",
            tokens=TokenBreakdown(
                input_tokens=500,
                output_tokens=300,
                cache_read_tokens=250,
                cache_write_tokens=50,
                reasoning_tokens=150,
                reasoning_included_in_output=False,
                cache_read_included_in_input=False,
            ),
        ),
        _make_receipt(
            receipt_id="r-reported-total",
            attempt_id="a-3",
            tokens=TokenBreakdown(
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_write_tokens=None,
                reasoning_tokens=None,
                reported_total=850,
                is_estimate=True,
            ),
        ),
        _make_receipt(
            receipt_id="r-unknown",
            attempt_id="a-4",
            tokens=TokenBreakdown(),
        ),
    ]

    engine = TokenReportEngine()
    totals = engine.aggregate_tokens(receipts)

    assert totals.total_tokens == 3800
    assert totals.input_tokens == 1500
    assert totals.output_tokens == 900
    assert totals.cache_read_tokens == 650
    assert totals.cache_write_tokens == 150
    assert totals.reasoning_tokens == 350
    assert totals.reported_total == 850
    assert totals.receipt_count == 4
    assert totals.known_total_count == 3
    assert totals.unknown_total_count == 1
    assert totals.coverage_ratio == 0.75
    assert totals.is_estimate is True
    assert totals.partial_coverage is True
    assert totals.unknown_field_counts["input_tokens"] == 2
    assert totals.unknown_field_counts["output_tokens"] == 2
    assert totals.unknown_field_counts["cache_read_tokens"] == 2
    assert totals.unknown_field_counts["cache_write_tokens"] == 2
    assert totals.unknown_field_counts["reasoning_tokens"] == 2
    assert totals.unknown_field_counts["reported_total"] == 3
    assert totals.unknown_field_counts["total_tokens"] == 1


def test_all_unknown_tokens_remain_none_never_zero() -> None:
    receipts = [
        _make_receipt(
            receipt_id="r-missing-1",
            attempt_id="a-1",
            tokens=TokenBreakdown(),
        ),
        _make_receipt(
            receipt_id="r-missing-2",
            attempt_id="a-2",
            tokens=TokenBreakdown(input_tokens=300, output_tokens=None, reported_total=None),
        ),
    ]

    engine = TokenReportEngine()
    only_missing = engine.aggregate_tokens([receipts[0]])
    assert only_missing.total_tokens is None
    assert only_missing.input_tokens is None
    assert only_missing.output_tokens is None
    assert only_missing.cache_read_tokens is None
    assert only_missing.cache_write_tokens is None
    assert only_missing.reasoning_tokens is None
    assert only_missing.reported_total is None
    assert only_missing.known_total_count == 0
    assert only_missing.unknown_total_count == 1
    assert only_missing.coverage_ratio == 0.0
    assert only_missing.partial_coverage is True

    partial_primary = engine.aggregate_tokens([receipts[1]])
    assert partial_primary.total_tokens is None
    assert partial_primary.known_total_count == 0
    assert partial_primary.unknown_total_count == 1
    assert partial_primary.input_tokens == 300
    assert partial_primary.output_tokens is None
    assert partial_primary.partial_coverage is True
    assert partial_primary.unknown_field_counts["output_tokens"] == 1
    assert partial_primary.unknown_field_counts["total_tokens"] == 1


def test_latency_partial_coverage_includes_queue_and_first_response() -> None:
    engine = TokenReportEngine()
    missing_queue = _make_receipt(
        receipt_id="r-lat-no-queue",
        attempt_id="a-lat-1",
        tokens=TokenBreakdown(input_tokens=10, output_tokens=5),
        latency=LatencyBreakdown(
            first_response_ms=100,
            execution_ms=500,
            queue_ms=None,
            end_to_end_ms=600,
        ),
    )
    missing_first = _make_receipt(
        receipt_id="r-lat-no-first",
        attempt_id="a-lat-2",
        tokens=TokenBreakdown(input_tokens=10, output_tokens=5),
        latency=LatencyBreakdown(
            first_response_ms=None,
            execution_ms=500,
            queue_ms=50,
            end_to_end_ms=550,
        ),
    )
    complete = _make_receipt(
        receipt_id="r-lat-complete",
        attempt_id="a-lat-3",
        tokens=TokenBreakdown(input_tokens=10, output_tokens=5),
        latency=LatencyBreakdown(
            first_response_ms=100,
            execution_ms=500,
            queue_ms=50,
            end_to_end_ms=550,
        ),
    )
    assert engine.aggregate_latency([missing_queue]).partial_coverage is True
    assert engine.aggregate_latency([missing_first]).partial_coverage is True
    assert engine.aggregate_latency([complete]).partial_coverage is False


def test_deduplication_work_unit_attribution_overhead_and_latency_separation() -> None:
    r1 = _make_receipt(
        receipt_id="r1",
        attempt_id="att-1",
        provider_receipt_id="prov-1",
        run_id="run-alpha",
        work_unit_id="t-01",
        attribution_kind="direct",
        outcome="failed",
        tokens=TokenBreakdown(
            input_tokens=1000,
            output_tokens=400,
            reasoning_tokens=100,
            reasoning_included_in_output=True,
        ),
        latency=LatencyBreakdown(
            first_response_ms=120,
            execution_ms=800,
            queue_ms=200,
            end_to_end_ms=1000,
        ),
        cost=CostBreakdown(
            funding_class="subscription",
            amount_micros=0,
            currency="USD",
            tariff_revision="tariff-2026-12",
            hypothetical_api_equivalent_micros=150_000,
        ),
    )
    r1_dup_id = _make_receipt(
        receipt_id="r1",
        attempt_id="att-1",
        provider_receipt_id="prov-1",
        run_id="run-alpha",
        work_unit_id="t-01",
        attribution_kind="direct",
        outcome="failed",
        tokens=TokenBreakdown(input_tokens=1000, output_tokens=400),
    )
    r1_dup_gateway = _make_receipt(
        receipt_id="r1-gw",
        attempt_id="att-1",
        provider_receipt_id="prov-1",
        run_id="run-alpha",
        work_unit_id="t-01",
        attribution_kind="direct",
        outcome="failed",
        tokens=TokenBreakdown(
            input_tokens=1000,
            output_tokens=400,
            reasoning_tokens=100,
            reasoning_included_in_output=True,
        ),
        latency=LatencyBreakdown(
            first_response_ms=120,
            execution_ms=800,
            queue_ms=200,
            end_to_end_ms=1000,
        ),
        cost=CostBreakdown(
            funding_class="subscription",
            amount_micros=0,
            currency="USD",
            tariff_revision="tariff-2026-12",
            hypothetical_api_equivalent_micros=150_000,
        ),
        source="litellm-gateway",
    )
    r2 = _make_receipt(
        receipt_id="r2",
        attempt_id="att-2",
        provider_receipt_id="prov-2",
        run_id="run-alpha",
        work_unit_id="t-01",
        attribution_kind="retry",
        outcome="accepted",
        tokens=TokenBreakdown(input_tokens=900, output_tokens=500),
        latency=LatencyBreakdown(
            first_response_ms=100,
            execution_ms=700,
            queue_ms=150,
            end_to_end_ms=850,
        ),
        cost=CostBreakdown(
            funding_class="subscription",
            amount_micros=0,
            currency="USD",
            hypothetical_api_equivalent_micros=140_000,
        ),
    )
    r3 = _make_receipt(
        receipt_id="r3",
        attempt_id="att-3",
        provider_receipt_id="prov-3",
        run_id="run-alpha",
        work_unit_id="t-01-sub",
        parent_work_unit_id="t-01",
        attribution_kind="child",
        outcome="completed",
        tokens=TokenBreakdown(input_tokens=200, output_tokens=100),
        latency=LatencyBreakdown(
            first_response_ms=50,
            execution_ms=200,
            queue_ms=50,
            end_to_end_ms=250,
        ),
        cost=CostBreakdown(
            funding_class="cash_spend",
            amount_micros=45_000,
            currency="USD",
            hypothetical_api_equivalent_micros=45_000,
        ),
    )
    r4 = _make_receipt(
        receipt_id="r4",
        attempt_id="att-4",
        run_id="run-alpha",
        work_unit_id="t-01-teach",
        parent_work_unit_id="t-01",
        attribution_kind="teaching",
        outcome="completed",
        tokens=TokenBreakdown(input_tokens=150, output_tokens=50),
        latency=LatencyBreakdown(
            first_response_ms=40,
            execution_ms=100,
            queue_ms=20,
            end_to_end_ms=120,
        ),
        cost=CostBreakdown(funding_class="included_credits", amount_micros=10_000, currency="USD"),
    )
    r5 = _make_receipt(
        receipt_id="r5",
        attempt_id="att-5",
        run_id="run-alpha",
        work_unit_id="t-01-probe",
        parent_work_unit_id="t-01",
        attribution_kind="probe",
        outcome="pass",
        tokens=TokenBreakdown(input_tokens=100, output_tokens=50),
        latency=LatencyBreakdown(
            first_response_ms=30,
            execution_ms=80,
            queue_ms=10,
            end_to_end_ms=90,
        ),
        cost=CostBreakdown(funding_class="free_allowance", amount_micros=0, currency="USD"),
    )
    r6 = _make_receipt(
        receipt_id="r6",
        attempt_id="att-6",
        run_id="run-alpha",
        work_unit_id="t-01-rev",
        parent_work_unit_id="t-01",
        attribution_kind="review",
        outcome="rejected",
        tokens=TokenBreakdown(input_tokens=400, output_tokens=200),
        latency=LatencyBreakdown(
            first_response_ms=90,
            execution_ms=300,
            queue_ms=60,
            end_to_end_ms=360,
        ),
        cost=CostBreakdown(funding_class="cash_spend", amount_micros=80_000, currency="USD"),
    )
    r7 = _make_receipt(
        receipt_id="r7",
        attempt_id="att-7",
        run_id="run-alpha",
        work_unit_id="t-01",
        attribution_kind="rework",
        outcome="accepted",
        tokens=TokenBreakdown(input_tokens=500, output_tokens=250),
        latency=LatencyBreakdown(
            first_response_ms=80,
            execution_ms=400,
            queue_ms=70,
            end_to_end_ms=470,
        ),
        cost=CostBreakdown(
            funding_class="subscription",
            amount_micros=0,
            currency="USD",
            hypothetical_api_equivalent_micros=75_000,
        ),
    )
    r8 = _make_receipt(
        receipt_id="r8",
        attempt_id="att-8",
        run_id="run-alpha",
        work_unit_id="t-01-cls",
        parent_work_unit_id="t-01",
        attribution_kind="classification",
        outcome="completed",
        tokens=TokenBreakdown(input_tokens=80, output_tokens=20),
        latency=LatencyBreakdown(
            first_response_ms=20,
            execution_ms=40,
            queue_ms=5,
            end_to_end_ms=45,
        ),
        cost=CostBreakdown(funding_class="free_allowance", amount_micros=0, currency="USD"),
    )
    r9 = _make_receipt(
        receipt_id="r9",
        attempt_id="att-9",
        run_id="run-alpha",
        work_unit_id="t-01-shd",
        parent_work_unit_id="t-01",
        attribution_kind="shadow",
        outcome="completed",
        tokens=TokenBreakdown(input_tokens=120, output_tokens=80),
        latency=LatencyBreakdown(
            first_response_ms=25,
            execution_ms=60,
            queue_ms=15,
            end_to_end_ms=75,
        ),
        cost=CostBreakdown(funding_class="subscription", amount_micros=0, currency="USD"),
    )
    r10 = _make_receipt(
        receipt_id="r10",
        attempt_id="att-10",
        run_id="run-alpha",
        work_unit_id="t-01",
        attribution_kind="correction",
        outcome="completed",
        tokens=TokenBreakdown(input_tokens=100, output_tokens=100),
        latency=LatencyBreakdown(
            first_response_ms=35,
            execution_ms=90,
            queue_ms=10,
            end_to_end_ms=100,
        ),
        cost=CostBreakdown(funding_class="cash_spend", amount_micros=25_000, currency="USD"),
    )
    r_oh = _make_receipt(
        receipt_id="r-oh-1",
        attempt_id="att-oh-1",
        provider_receipt_id="prov-oh-1",
        run_id="run-alpha",
        work_unit_id="__run__",
        attribution_kind="run_overhead",
        outcome="completed",
        tokens=TokenBreakdown(input_tokens=600, output_tokens=300),
        latency=LatencyBreakdown(
            first_response_ms=110,
            execution_ms=500,
            queue_ms=100,
            end_to_end_ms=600,
        ),
        cost=CostBreakdown(
            funding_class="cash_spend",
            amount_micros=100_000,
            currency="USD",
            hypothetical_api_equivalent_micros=100_000,
        ),
    )
    r_oh_dup = _make_receipt(
        receipt_id="r-oh-1-gw",
        attempt_id="att-oh-1",
        provider_receipt_id="prov-oh-1",
        run_id="run-alpha",
        work_unit_id="__run__",
        attribution_kind="run_overhead",
        outcome="completed",
        tokens=TokenBreakdown(input_tokens=600, output_tokens=300),
        latency=LatencyBreakdown(
            first_response_ms=110,
            execution_ms=500,
            queue_ms=100,
            end_to_end_ms=600,
        ),
        cost=CostBreakdown(
            funding_class="cash_spend",
            amount_micros=100_000,
            currency="USD",
            hypothetical_api_equivalent_micros=100_000,
        ),
        source="litellm-gateway",
    )

    engine = TokenReportEngine()
    report = engine.build_run_report(
        [
            r1,
            r1_dup_id,
            r1_dup_gateway,
            r2,
            r3,
            r4,
            r5,
            r6,
            r7,
            r8,
            r9,
            r10,
            r_oh,
            r_oh_dup,
        ],
        run_id="run-alpha",
    )

    assert report.run_id == "run-alpha"
    assert report.total_receipt_count == 14
    assert report.deduplicated_receipt_count == 11
    assert report.duplicate_receipt_count == 3
    assert report.work_unit_count == 1
    assert len(report.work_units) == 1

    wu = report.work_units[0]
    assert wu.work_unit_id == "t-01"
    assert wu.accepted is True
    assert wu.receipt_count == 10
    assert wu.tokens.total_tokens == 5300
    assert wu.receipt_counts_by_attribution_kind == {
        "child": 1,
        "classification": 1,
        "correction": 1,
        "direct": 1,
        "probe": 1,
        "retry": 1,
        "review": 1,
        "rework": 1,
        "shadow": 1,
        "teaching": 1,
    }
    assert wu.latency.active_ms == 2770
    assert wu.latency.end_to_end_ms == 3360
    assert wu.latency.queue_ms == 590
    assert wu.latency.first_response_ms == 590

    assert report.direct_tokens.total_tokens == 5300
    assert report.run_overhead_tokens.total_tokens == 900
    assert report.total_tokens.total_tokens == 6200

    assert report.direct_latency.active_ms == 2770
    assert report.direct_latency.end_to_end_ms == 3360
    assert report.run_overhead_latency.active_ms == 500
    assert report.run_overhead_latency.end_to_end_ms == 600
    assert report.total_latency.active_ms == 3270
    assert report.total_latency.end_to_end_ms == 3960
    assert report.total_latency.active_ms != report.total_latency.end_to_end_ms

    assert report.total_cost.cash_spend_micros("USD") == 250_000
    assert report.total_cost.subscription_micros("USD") == 0
    assert report.total_cost.included_credits_micros("USD") == 10_000
    assert report.total_cost.free_allowance_micros("USD") == 0
    assert report.total_cost.hypothetical_api_equivalent_micros("USD") == 510_000


def test_accepted_work_ratio_includes_failed_attempts_and_handles_zero_acceptances() -> None:
    receipts = [
        _make_receipt(
            receipt_id="rt-1a",
            attempt_id="att-1a",
            run_id="run-ratio",
            work_unit_id="t-1",
            attribution_kind="direct",
            outcome="failed",
            tokens=TokenBreakdown(input_tokens=700, output_tokens=300),
        ),
        _make_receipt(
            receipt_id="rt-1b",
            attempt_id="att-1b",
            run_id="run-ratio",
            work_unit_id="t-1",
            attribution_kind="retry",
            outcome="accepted",
            tokens=TokenBreakdown(input_tokens=500, output_tokens=300),
        ),
        _make_receipt(
            receipt_id="rt-1c",
            attempt_id="att-1c",
            run_id="run-ratio",
            work_unit_id="t-1-rev",
            parent_work_unit_id="t-1",
            attribution_kind="review",
            outcome="accepted",
            tokens=TokenBreakdown(input_tokens=150, output_tokens=50),
        ),
        _make_receipt(
            receipt_id="rt-2a",
            attempt_id="att-2a",
            run_id="run-ratio",
            work_unit_id="t-2",
            attribution_kind="direct",
            outcome="accepted",
            tokens=TokenBreakdown(input_tokens=800, output_tokens=400),
        ),
        _make_receipt(
            receipt_id="rt-3a",
            attempt_id="att-3a",
            run_id="run-ratio",
            work_unit_id="t-3",
            attribution_kind="direct",
            outcome="failed",
            tokens=TokenBreakdown(input_tokens=600, output_tokens=300),
        ),
        _make_receipt(
            receipt_id="rt-3b",
            attempt_id="att-3b",
            run_id="run-ratio",
            work_unit_id="t-3",
            attribution_kind="retry",
            outcome="abandoned",
            tokens=TokenBreakdown(input_tokens=500, output_tokens=200),
        ),
        _make_receipt(
            receipt_id="rt-3c",
            attempt_id="att-3c",
            run_id="run-ratio",
            work_unit_id="t-3-probe",
            parent_work_unit_id="t-3",
            attribution_kind="probe",
            outcome="accepted",
            tokens=TokenBreakdown(input_tokens=120, output_tokens=80),
        ),
        _make_receipt(
            receipt_id="rt-oh",
            attempt_id="att-oh",
            run_id="run-ratio",
            work_unit_id="__run__",
            attribution_kind="run_overhead",
            outcome="completed",
            tokens=TokenBreakdown(input_tokens=700, output_tokens=300),
        ),
        _make_receipt(
            receipt_id="other-run",
            attempt_id="att-other",
            run_id="run-other",
            work_unit_id="other-1",
            attribution_kind="direct",
            outcome="accepted",
            tokens=TokenBreakdown(input_tokens=9000, output_tokens=999),
        ),
    ]

    engine = TokenReportEngine()
    report = engine.build_run_report(receipts, run_id="run-ratio")

    assert report.work_unit_count == 3
    assert report.accepted_ticket_count == 2
    assert report.unaccepted_ticket_count == 1
    assert report.direct_tokens.total_tokens == 5000
    assert report.run_overhead_tokens.total_tokens == 1000
    assert report.total_tokens.total_tokens == 6000
    assert report.total_run_tokens_per_accepted_ticket == 3000.0
    assert report.direct_tokens_per_accepted_ticket == 2500.0

    by_id = {wu.work_unit_id: wu for wu in report.work_units}
    assert by_id["t-1"].accepted is True
    assert by_id["t-1"].tokens.total_tokens == 2000
    assert by_id["t-2"].accepted is True
    assert by_id["t-2"].tokens.total_tokens == 1200
    assert by_id["t-3"].accepted is False
    assert by_id["t-3"].tokens.total_tokens == 1800

    zero_receipts = [
        _make_receipt(
            receipt_id="z-1",
            attempt_id="att-z1",
            run_id="run-zero",
            work_unit_id="z-1",
            attribution_kind="direct",
            outcome="failed",
            tokens=TokenBreakdown(input_tokens=1000, output_tokens=400),
            cost=CostBreakdown(
                funding_class="cash_spend",
                amount_micros=120_000,
                currency="USD",
                hypothetical_api_equivalent_micros=120_000,
            ),
        ),
        _make_receipt(
            receipt_id="z-2",
            attempt_id="att-z2",
            run_id="run-zero",
            work_unit_id="z-2",
            attribution_kind="direct",
            outcome="abandoned",
            tokens=TokenBreakdown(input_tokens=400, output_tokens=200),
            cost=CostBreakdown(
                funding_class="subscription",
                amount_micros=0,
                currency="USD",
                hypothetical_api_equivalent_micros=90_000,
            ),
        ),
        _make_receipt(
            receipt_id="z-oh",
            attempt_id="att-zoh",
            run_id="run-zero",
            work_unit_id="__run__",
            attribution_kind="run_overhead",
            outcome="completed",
            tokens=TokenBreakdown(input_tokens=300, output_tokens=100),
            cost=CostBreakdown(funding_class="cash_spend", amount_micros=30_000, currency="USD"),
        ),
    ]

    zero_report = engine.build_run_report(zero_receipts, run_id="run-zero")
    assert zero_report.accepted_ticket_count == 0
    assert zero_report.unaccepted_ticket_count == 2
    assert zero_report.total_run_tokens_per_accepted_ticket is None
    assert zero_report.direct_tokens_per_accepted_ticket is None
    assert zero_report.direct_tokens.total_tokens == 2000
    assert zero_report.run_overhead_tokens.total_tokens == 400
    assert zero_report.total_tokens.total_tokens == 2400
    assert zero_report.total_cost.cash_spend_micros("USD") == 150_000
    assert zero_report.total_cost.hypothetical_api_equivalent_micros("USD") == 210_000

    override_zero = engine.build_run_report(
        receipts,
        run_id="run-ratio",
        accepted_work_unit_ids=set(),
    )
    assert override_zero.accepted_ticket_count == 0
    assert override_zero.total_run_tokens_per_accepted_ticket is None
    assert override_zero.total_tokens.total_tokens == 6000


def test_cohort_distributions_hand_checked_percentiles_coverage_and_insufficient_flag() -> None:
    ten = compute_distribution([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], min_sample_size=5)
    assert ten.sample_count == 10
    assert ten.known_count == 10
    assert ten.unknown_count == 0
    assert ten.coverage_ratio == 1.0
    assert ten.mean == 55.0
    assert ten.median == 55.0
    assert ten.p90 == 91.0
    assert ten.p95 == 95.5
    assert ten.insufficient_data is False

    all_missing = compute_distribution([None, None, None], min_sample_size=5)
    assert all_missing.sample_count == 3
    assert all_missing.known_count == 0
    assert all_missing.unknown_count == 3
    assert all_missing.coverage_ratio == 0.0
    assert all_missing.mean is None
    assert all_missing.median is None
    assert all_missing.p90 is None
    assert all_missing.p95 is None
    assert all_missing.insufficient_data is True

    id_a = _make_identity(
        provider="openai",
        model_family="gpt-5",
        resolved_release="gpt-5-2026-10",
        harness="codex",
        effort="medium",
        role="implement",
    )
    id_b = _make_identity(
        provider="anthropic",
        model_family="opus",
        requested_alias="claude-opus",
        resolved_release="claude-opus-4-6",
        harness="claude",
        effort="high",
        role="implement",
    )

    cohort_a_receipts = [
        _make_receipt(
            receipt_id=f"ca-{idx}",
            attempt_id=f"att-ca-{idx}",
            provider_receipt_id=f"prov-ca-{idx}",
            run_id="run-cohorts",
            work_unit_id=f"wu-a-{idx}",
            identity=id_a,
            tokens=TokenBreakdown(input_tokens=tok, output_tokens=0) if tok is not None else TokenBreakdown(),
            latency=LatencyBreakdown(execution_ms=act, end_to_end_ms=e2e),
        )
        for idx, (tok, act, e2e) in enumerate(
            [
                (100, 100, 150),
                (200, 200, 250),
                (300, 300, 350),
                (400, 400, 450),
                (500, 500, 550),
                (None, None, 650),
            ],
            start=1,
        )
    ]
    duplicate_ca = _make_receipt(
        receipt_id="ca-1-gw",
        attempt_id="att-ca-1",
        provider_receipt_id="prov-ca-1",
        run_id="run-cohorts",
        work_unit_id="wu-a-1",
        identity=id_a,
        tokens=TokenBreakdown(input_tokens=100, output_tokens=0),
        latency=LatencyBreakdown(execution_ms=100, end_to_end_ms=150),
    )
    cohort_b_receipts = [
        _make_receipt(
            receipt_id=f"cb-{idx}",
            attempt_id=f"att-cb-{idx}",
            run_id="run-cohorts",
            work_unit_id=f"wu-b-{idx}",
            identity=id_b,
            tokens=TokenBreakdown(input_tokens=tok, output_tokens=0) if tok is not None else TokenBreakdown(),
            latency=LatencyBreakdown(execution_ms=1000, end_to_end_ms=1200),
        )
        for idx, tok in enumerate([1000, 2000, 3000, None, None], start=1)
    ]
    overhead_receipt = _make_receipt(
        receipt_id="co-oh",
        attempt_id="att-co-oh",
        run_id="run-cohorts",
        work_unit_id="__run__",
        attribution_kind="run_overhead",
        outcome="completed",
        identity=id_a,
        tokens=TokenBreakdown(input_tokens=9999, output_tokens=0),
    )

    engine = TokenReportEngine(min_sample_size=5)
    report = engine.build_run_report(
        [*cohort_a_receipts, duplicate_ca, *cohort_b_receipts, overhead_receipt],
        run_id="run-cohorts",
    )

    assert len(report.cohorts) == 2
    by_family = {c.cohort.model_family: c for c in report.cohorts}

    ca = by_family["gpt-5"]
    assert ca.sample_count == 6
    assert ca.tokens.sample_count == 6
    assert ca.tokens.known_count == 5
    assert ca.tokens.unknown_count == 1
    assert abs(ca.tokens.coverage_ratio - (5 / 6)) < 1e-9
    assert ca.tokens.mean == 300.0
    assert ca.tokens.median == 300.0
    assert ca.tokens.p90 == 460.0
    assert ca.tokens.p95 == 480.0
    assert ca.insufficient_data is False

    assert ca.active_latency_ms.mean == 300.0
    assert ca.active_latency_ms.p90 == 460.0
    assert ca.end_to_end_latency_ms.mean == 400.0
    assert ca.end_to_end_latency_ms.median == 400.0
    assert ca.end_to_end_latency_ms.p90 == 600.0
    assert ca.end_to_end_latency_ms.p95 == 625.0
    assert ca.end_to_end_latency_ms.coverage_ratio == 1.0

    cb = by_family["opus"]
    assert cb.sample_count == 5
    assert cb.tokens.known_count == 3
    assert cb.tokens.unknown_count == 2
    assert cb.tokens.coverage_ratio == 0.6
    assert cb.tokens.mean == 2000.0
    assert cb.tokens.median == 2000.0
    assert cb.tokens.p90 == 2800.0
    assert cb.tokens.p95 == 2900.0
    assert cb.insufficient_data is True

    relaxed_cohorts = TokenReportEngine(min_sample_size=3).build_cohort_reports(cohort_b_receipts)
    assert len(relaxed_cohorts) == 1
    assert relaxed_cohorts[0].insufficient_data is False


def test_turkish_report_renders_all_breakdowns_zero_acceptance_and_safe_export() -> None:
    receipts = [
        _make_receipt(
            receipt_id="tr-1",
            attempt_id="att-tr-1",
            run_id="run-tr",
            work_unit_id="is-01",
            attribution_kind="direct",
            outcome="accepted",
            tokens=TokenBreakdown(
                input_tokens=1000,
                output_tokens=500,
                cache_read_tokens=200,
                reasoning_tokens=100,
                reasoning_included_in_output=True,
                cache_read_included_in_input=True,
                is_estimate=True,
            ),
            latency=LatencyBreakdown(
                first_response_ms=120,
                execution_ms=900,
                queue_ms=300,
                end_to_end_ms=1200,
            ),
            cost=CostBreakdown(
                funding_class="subscription",
                amount_micros=0,
                currency="USD",
                tariff_revision="t-2026",
                hypothetical_api_equivalent_micros=250_000,
            ),
        ),
        _make_receipt(
            receipt_id="tr-2",
            attempt_id="att-tr-2",
            run_id="run-tr",
            work_unit_id="is-02",
            attribution_kind="direct",
            outcome="failed",
            tokens=TokenBreakdown(),
            latency=LatencyBreakdown(execution_ms=None, end_to_end_ms=400),
            cost=CostBreakdown(
                funding_class="cash_spend",
                amount_micros=500_000,
                currency="USD",
                hypothetical_api_equivalent_micros=500_000,
            ),
        ),
        _make_receipt(
            receipt_id="tr-oh",
            attempt_id="att-tr-oh",
            run_id="run-tr",
            work_unit_id="__run__",
            attribution_kind="run_overhead",
            outcome="completed",
            tokens=TokenBreakdown(input_tokens=300, output_tokens=200),
            latency=LatencyBreakdown(execution_ms=150, end_to_end_ms=250),
            cost=CostBreakdown(
                funding_class="cash_spend",
                amount_micros=100_000,
                currency="USD",
            ),
        ),
    ]

    engine = TokenReportEngine(min_sample_size=5)
    report = engine.build_run_report(receipts, run_id="run-tr")
    exported = report.to_dict()
    assert_no_sensitive_payload(exported)
    assert exported["total_tokens"]["total_tokens"] == 2000
    assert exported["total_run_tokens_per_accepted_ticket"] == 2000.0

    rendered = render_turkish_report(report)
    assert "run-tr" in rendered
    assert "Doğrudan iş tüketimi" in rendered
    assert "Paylaşılan koşu ek yükü" in rendered
    assert "Toplam koşu tüketimi" in rendered
    assert "2000" in rendered
    assert "Aktif süre" in rendered
    assert "Uçtan uca süre" in rendered
    assert "1050 ms" in rendered
    assert "1850 ms" in rendered
    assert "Abonelik" in rendered
    assert "Gerçek nakit harcama" in rendered
    assert "0.60 USD" in rendered
    assert "Varsayımsal API eşdeğeri" in rendered
    assert "0.75 USD" in rendered
    assert "kısmi kapsam" in rendered
    assert "tahmin" in rendered
    assert "bilinmiyor" in rendered
    assert "is-01" in rendered
    assert "is-02" in rendered
    assert "ortalama" in rendered
    assert "medyan" in rendered
    assert "P90" in rendered
    assert "P95" in rendered
    assert "örneklem" in rendered
    assert "kapsam" in rendered
    assert "yetersiz veri" in rendered

    zero_report = engine.build_run_report(
        receipts,
        run_id="run-tr",
        accepted_work_unit_ids=set(),
    )
    zero_rendered = render_turkish_report(zero_report)
    assert "tanımsız (kabul edilen iş yok)" in zero_rendered
    assert "2000" in zero_rendered
    assert "0.60 USD" in zero_rendered
    assert "0.75 USD" in zero_rendered


def test_cohorts_stay_separated_by_release_effort_and_scoring_basis_and_handle_empty_run() -> None:
    r_rel1 = _make_receipt(
        receipt_id="s-1",
        attempt_id="att-s1",
        run_id="run-sep",
        work_unit_id="wu-1",
        identity=_make_identity(resolved_release="gpt-5-2026-09", effort="medium"),
        tokens=TokenBreakdown(input_tokens=400, output_tokens=100),
    )
    r_rel2 = _make_receipt(
        receipt_id="s-2",
        attempt_id="att-s2",
        run_id="run-sep",
        work_unit_id="wu-2",
        identity=_make_identity(resolved_release="gpt-5-2026-10", effort="medium"),
        tokens=TokenBreakdown(input_tokens=800, output_tokens=200),
    )
    r_eff = _make_receipt(
        receipt_id="s-3",
        attempt_id="att-s3",
        run_id="run-sep",
        work_unit_id="wu-3",
        identity=_make_identity(resolved_release="gpt-5-2026-10", effort="high"),
        tokens=TokenBreakdown(input_tokens=1200, output_tokens=300),
    )
    r_basis = _make_receipt(
        receipt_id="s-4",
        attempt_id="att-s4",
        run_id="run-sep",
        work_unit_id="wu-4",
        identity=_make_identity(resolved_release="gpt-5-2026-10", effort="high"),
        tokens=TokenBreakdown(input_tokens=1600, output_tokens=400),
    )

    engine = TokenReportEngine(min_sample_size=2)
    report = engine.build_run_report(
        [r_rel1, r_rel2, r_eff, r_basis],
        run_id="run-sep",
        scoring_basis_by_receipt={"s-3": "rubric-v1", "s-4": "rubric-v2"},
    )
    assert len(report.cohorts) == 4
    assert all(c.sample_count == 1 and c.insufficient_data for c in report.cohorts)

    empty = engine.build_run_report([], run_id="run-empty")
    assert empty.total_tokens.total_tokens is None
    assert empty.total_run_tokens_per_accepted_ticket is None
    assert empty.cohorts == ()
    empty_text = render_turkish_report(empty)
    assert "tanımsız (kabul edilen iş yok)" in empty_text
    assert "Kohort verisi yok" in empty_text
